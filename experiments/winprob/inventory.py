"""Outcome-free accounting of new VCT replays and disjoint, complete blind series."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from src.lightgbm.protocol import BLIND_MIN_SERIES, LAST_EVALUATED_DAY, file_digest

from .acquire import compatible, independent_snapshots, replay_profile
from .data import read, write
from .replay import path_for

MIN_SERIES = BLIND_MIN_SERIES
AFTER = LAST_EVALUATED_DAY


def json_lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def eligibility(rows, previous):
    old = {str(r["series_id"]) for r in previous}
    cutoff = max([AFTER, *(date.fromisoformat(r["start_date"][:10]) for r in previous)])
    groups = defaultdict(list)
    for entry in rows:
        sid = str(entry["series_id"])
        played = date.fromisoformat(entry["start_date"][:10])
        if (
            not sid.isdecimal()
            or sid != str(int(sid))
            or sid in old
            or played <= cutoff
            or entry["tier"] != "VCT"
            or entry["completed"] is not True
        ):
            raise ValueError(f"non-VCT, incomplete, seen or non-forward series {sid}")
        if entry["map_id"] != f"{sid}-m{int(entry['map_number'])}":
            raise ValueError("map key mismatch")
        groups[sid].append(entry)
    for sid, series in groups.items():
        sizes = {int(r["series_maps"]) for r in series}
        ordinals = sorted(int(r["map_number"]) for r in series)
        if (
            sizes != {len(series)}
            or not 1 <= len(series) <= 5
            or ordinals != list(range(1, len(series) + 1))
            or len({r["event_id"] for r in series}) != 1
            or len({r["start_date"] for r in series}) != 1
            or len({tuple(r["teams"]) for r in series}) != 1
        ):
            raise ValueError(f"partial or duplicated series {sid}")
    return cutoff.isoformat(), len(groups)


def inventory(run, artifact):
    root = run / "blind"
    manifest = read(run / "manifest.json")
    split = artifact / "split_manifest.json"
    if file_digest(split) != manifest["split_sha256"]:
        raise ValueError("blind exclusion set differs from training")
    previous = read(split)["series"]
    events, batches, rows = [], {}, []
    total, observed_ids, digests = Counter(), set(), set()
    for folder in sorted(root.glob("event-*")):
        if not folder.is_dir():
            continue
        item = read(folder / "inventory.json")
        inputs = {k: file_digest(folder / k) for k in ("inventory.json", "catalog.jsonl", "observed.jsonl")}
        if inputs["catalog.jsonl"] != item["catalog_sha256"]:
            raise ValueError("blind catalog checksum mismatch")
        batches[folder.name] = inputs
        catalog = json_lines(folder / "catalog.jsonl")
        accepted = {r["map_id"]: r for r in catalog}
        if (
            set(accepted) != set(item["hashes"])
            or len(accepted) != item["maps"]
            or len(catalog) != len(accepted)
        ):
            raise ValueError("incomplete blind catalog")
        observed = json_lines(folder / "observed.jsonl")
        eligibility(observed, previous)
        if len(observed) != item["observed_maps"]:
            raise ValueError("incomplete inventory")
        counts = Counter()
        event_ids = set()
        valid_maps = defaultdict(list)
        for row in observed:
            mid, sid = row["map_id"], str(row["series_id"])
            path = path_for(folder, row)
            if (
                row["event_id"] != item["event_id"]
                or folder.name != f"event-{row['event_id']}"
                or mid in observed_ids
                or row["sha256"] in digests
                or file_digest(path) != row["sha256"]
            ):
                raise ValueError("duplicate, mismatched or altered replay")
            observed_ids.add(mid)
            digests.add(row["sha256"])
            event_ids.add(sid)
            payload = read(path)
            profile = replay_profile(payload)
            if profile != row["profile"]:
                raise ValueError("altered replay profile")
            counts.update({k: v for k, v in profile.items() if k != "source"})
            counts["independent_snapshots"] += independent_snapshots(payload)
            if compatible(row, payload):
                valid_maps[sid].append(row)
            if mid in accepted:
                if item["hashes"][mid] != row["sha256"] or accepted[mid] != {
                    k: v for k, v in row.items() if k not in ("profile", "sha256")
                }:
                    raise ValueError("catalog and raw evidence disagree")
                rows.append({**accepted[mid], "sha256": row["sha256"], "batch": folder.name})
        complete = [
            r for group in valid_maps.values() if len(group) == group[0]["series_maps"] for r in group
        ]
        issues = {str(i["series_id"]) for i in item["issues"]}
        if len(event_ids | issues) != item["eligible"]:
            raise ValueError("missing eligible series in the blind inventory")
        if set(accepted) != {r["map_id"] for r in complete} or item["complete"] != len(
            {r["series_id"] for r in complete}
        ):
            raise ValueError("inventory selectively omits or adds maps")
        total.update(counts)
        events.append(
            {
                "id": item["event_id"],
                "series": len(event_ids),
                "eligible": item["eligible"],
                "complete": item["complete"],
                "maps": len(observed),
                **dict(counts),
            }
        )
    cutoff, count = eligibility(rows, previous)
    availability = {
        "after": cutoff,
        "excluded_previous_series": len(previous),
        "observed_series": sum(e["series"] for e in events),
        "observed_maps": len(observed_ids),
        "complete_series": count,
        "valid_maps": len(rows),
        "minimum": MIN_SERIES,
        "enough": count >= MIN_SERIES,
        "events": events,
        "coverage": dict(total),
        "batches": batches,
    }
    return availability, sorted(rows, key=lambda r: (r["start_date"], int(r["series_id"]), r["map_number"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    report, _ = inventory(args.run, args.artifact)
    write(args.run / "blind" / "availability.json", report)
    print({k: v for k, v in report.items() if k not in ("batches", "events")})
