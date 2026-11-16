"""Resume-safe direct refresh for the current RIB VCT 2026 replay dataset.

RIB's current replay endpoint can be read directly from this environment.  The
older browser workflow remains useful when RIB enables its Vercel challenge;
this script is deliberately small and shares its output contract:
``catalog.jsonl`` is append-only and map files keep the event/stage/match tree.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from lightgbm.harvest import validate_replay_payload
from vct_harvest_bundle import write_match_sidecar


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "exports" / "vct_2026"
CATALOG = OUT_DIR / "catalog.jsonl"
EVENTS_PATH = OUT_DIR / "events.json"
EXISTING_PATH = OUT_DIR / "_existing_ids.json"
FAILURES_PATH = OUT_DIR / "harvest_failures.jsonl"
REFRESH_PATH = OUT_DIR / "refresh_latest.json"
SUMMARY_PATH = OUT_DIR / "run_summary.json"
BASE_URL = "https://rib.gg/api"

VCT_CIRCUIT = "Valorant Champions Tour 2026"
EVENTS = (
    (35, "VCT 2026: Americas Stage 1", "vct-2026-americas-stage-1"),
    (115, "VCT 2026: EMEA Stage 1", "vct-2026-emea-stage-1"),
    (43, "VCT 2026: Americas Stage 2", "vct-2026-americas-stage-2"),
    (76, "VCT 2026: EMEA Stage 2", "vct-2026-emea-stage-2"),
    (85, "VCT 2026: Pacific Stage 2", "vct-2026-pacific-stage-2"),
    (104, "VCT 2026: China Stage 2", "vct-2026-china-stage-2"),
    (151, "Valorant Champions 2026", "valorant-champions-2026"),
)


def slug(value: str, fallback: str = "unknown") -> str:
    value = re.sub(r'[<>:"/\\|?*]+', "", (value or "").strip())
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._")
    return value[:80] or fallback


def load_existing_ids() -> set[str]:
    ids: set[str] = set()
    if CATALOG.exists():
        with CATALOG.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                map_id = str(row.get("map_id") or "").strip()
                if map_id:
                    ids.add(map_id)
    return ids


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def request(session: requests.Session, url: str, timeout: int) -> requests.Response:
    last: requests.Response | None = None
    for attempt in range(5):
        try:
            response = session.get(url, timeout=timeout)
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
            continue
        last = response
        if response.status_code in {200, 404}:
            return response
        if attempt < 4:
            time.sleep(1.5 * (attempt + 1))
    assert last is not None
    return last


def refresh_events(events: list[dict[str, Any]]) -> None:
    payload = json.loads(EVENTS_PATH.read_text(encoding="utf-8"))
    known = {int(item["event_id"]): item for item in payload.get("events", [])}
    for item in events:
        known[int(item["event_id"])] = item
    payload["events"] = [known[key] for key in sorted(known)]
    payload["refreshed_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    EVENTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_existing(ids: set[str]) -> None:
    temp = EXISTING_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(sorted(ids), ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(EXISTING_PATH)


def refresh_summary(refreshed_at: str) -> None:
    """Update derived VCT totals while preserving the historic VCL summary."""
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    latest: dict[str, dict[str, Any]] = {}
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            map_id = str(row.get("map_id") or "")
            if map_id:
                latest[map_id] = row
    known_vct_events = {name for _, name, _ in EVENTS}
    vct_rows = [
        row
        for row in latest.values()
        if row.get("tier") == "VCT" or str(row.get("event_name") or "") in known_vct_events
    ]
    by_event = Counter(slug(str(row.get("event_name") or "unknown")) for row in vct_rows)
    summary["status"] = "refreshed_on_rib"
    summary["finished_at"] = refreshed_at
    summary["maps_on_disk"] = len(vct_rows)
    summary["maps_on_disk_vct"] = len(vct_rows)
    summary["by_event"] = dict(sorted(by_event.items()))
    summary["refresh_note"] = (
        "Refreshed against RIB event endpoints. Available completed-map replay files "
        "are on disk; current HTTP 404 responses are recorded in harvest_failures.jsonl."
    )
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def catalog_row(event: dict[str, Any], match: dict[str, Any], map_number: int, replay: dict[str, Any]) -> dict[str, Any]:
    team_a = str((match.get("teamA") or {}).get("name") or "TBD").strip()
    team_b = str((match.get("teamB") or {}).get("name") or "TBD").strip()
    series_id = int(match["id"])
    map_id = f"{series_id}-m{map_number}"
    map_name = str(replay.get("map") or "unknown")
    stage = str(match.get("stage") or "Unknown Stage")
    event_dir = slug(str(event["event_name"]))
    match_dir = f"{event_dir}/{slug(stage, 'Stage')}/{series_id}_{slug(team_a)}_vs_{slug(team_b)}"
    rel_path = f"{match_dir}/m{map_number}_{slug(map_name)}.json"
    return {
        "event_id": event["event_id"],
        "event_name": event["event_name"],
        "circuit": VCT_CIRCUIT,
        "tier": "VCT",
        "vlr_url": None,
        "stage": stage,
        "series_id": series_id,
        "match_name": f"{team_a} vs {team_b}",
        "teams": [team_a, team_b],
        "map_number": map_number,
        "map_id": map_id,
        "map_name": map_name,
        "start_date": match.get("dayId"),
        "completed": True,
        "rounds": len(replay["rounds"]),
        "source_url": f"https://rib.gg/matches/{series_id}?map={map_id}&mstab=Replay",
        "api_url": f"{BASE_URL}/matches/{series_id}/replay-data?mapId={map_id}",
        "download_status": "downloaded",
        "rel_path": rel_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh the RIB VCT 2026 replay dump")
    parser.add_argument("--event", type=int, action="append", help="Only refresh this RIB event id; repeatable")
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--delay", type=float, default=0.35, help="Seconds between replay requests")
    parser.add_argument("--limit", type=int, help="Stop after this many newly downloaded maps")
    parser.add_argument("--dry-run", action="store_true", help="Discover and validate maps without writing them")
    args = parser.parse_args()

    selected = [item for item in EVENTS if not args.event or item[0] in args.event]
    if not selected:
        parser.error("no known VCT event matched --event")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_existing_ids()
    session = requests.Session()
    session.headers.update({"User-Agent": "vlr-dataset-refresh/1.0 (+https://rib.gg)"})
    event_records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for event_id, event_name, event_slug in selected:
        if args.limit is not None and stats["downloaded"] >= args.limit:
            break
        response = request(session, f"{BASE_URL}/events/{event_id}/matches", args.timeout)
        if response.status_code != 200:
            raise RuntimeError(f"event {event_id}: HTTP {response.status_code}")
        listed = response.json()
        matches = listed.get("matches") or []
        completed = [item for item in matches if item.get("status") == "completed"]
        stages = sorted({str(item.get("stage")) for item in completed if item.get("stage")})
        event = {
            "event_id": event_id,
            "event_name": event_name,
            "slug": event_slug,
            "circuit": VCT_CIRCUIT,
            "tier": "VCT",
            "stages": stages,
            "completed_matches": len(completed),
            "other_matches": len(matches) - len(completed),
            "source": f"https://rib.gg/events/{event_id}/{event_slug}",
        }
        event_records.append(event)
        for match in completed:
            if args.limit is not None and stats["downloaded"] >= args.limit:
                break
            series_id = int(match["id"])
            for map_number in range(1, 6):
                if args.limit is not None and stats["downloaded"] >= args.limit:
                    break
                map_id = f"{series_id}-m{map_number}"
                if map_id in existing:
                    stats["skipped_existing"] += 1
                    continue
                url = f"{BASE_URL}/matches/{series_id}/replay-data?mapId={map_id}"
                response = request(session, url, args.timeout)
                if response.status_code == 404:
                    if map_number == 1:
                        failure = {"event_id": event_id, "series_id": series_id, "map_id": map_id, "status": 404, "phase": "get", "source_url": url}
                        failures.append(failure)
                    break
                if response.status_code != 200:
                    failure = {"event_id": event_id, "series_id": series_id, "map_id": map_id, "status": response.status_code, "phase": "get", "source_url": url}
                    failures.append(failure)
                    break
                try:
                    payload = response.json()
                    replay = payload["replayData"]
                    row = catalog_row(event, match, map_number, replay)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    failures.append({"event_id": event_id, "series_id": series_id, "map_id": map_id, "status": "bad-json", "phase": "decode", "source_url": url, "error": str(exc)})
                    break
                verdict = validate_replay_payload(row, payload, path=row["rel_path"])
                if not verdict.valid:
                    failures.append({"event_id": event_id, "series_id": series_id, "map_id": map_id, "status": "bad-file", "phase": "validate", "source_url": url, "issues": list(verdict.issues)})
                    break
                stats["validated"] += 1
                if not args.dry_run:
                    destination = OUT_DIR / row["rel_path"]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(response.content)
                    row["details_file"] = str(destination.relative_to(ROOT)).replace("\\", "/")
                    append_jsonl(CATALOG, row)
                    write_match_sidecar(row["rel_path"], row)
                    existing.add(map_id)
                    stats["downloaded"] += 1
                    print(f"saved {row['rel_path']}", flush=True)
                time.sleep(args.delay)

    if not args.dry_run:
        refresh_events(event_records)
        write_existing(existing)
        for failure in failures:
            append_jsonl(FAILURES_PATH, failure)
    report = {
        "refreshed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "events_checked": [item[0] for item in selected],
        "completed_series_by_event": {str(item["event_id"]): item["completed_matches"] for item in event_records},
        "stats": dict(stats),
        "failures": failures,
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        REFRESH_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        refresh_summary(report["refreshed_at"])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
