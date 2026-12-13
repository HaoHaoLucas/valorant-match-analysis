"""Score pinned predictions on common original RIB snapshots under three clocks."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
from pathlib import Path

import orjson

from .evidence_io import publish

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import ClockPolicy, fit_clock
from src.vod_enrichment.trajectory_latency import delay_evidence
from .adaptive import _load, calibrate
from .archive_contract import check_grid, check_windows, verify_predictions
from .expanded import expire, retained, score, sha
from .paired import cells
from .sensitivity import by_snapshot, matched_counts


def check_timeline(key, original, candidate):
    """A point change must not silently change the sample grid or player set."""
    for field in ("asset_id", "map_uid", "roster", "coordinate_space"):
        if original[field] != candidate[field]:
            raise ValueError("Mismatched " + field)
    source = original["provenance"]["upstream"]
    other = candidate["provenance"]["upstream"]
    if (
        not source["media_sha256"]
        or source["media_sha256"] != other["media_sha256"]
        or source.get("matched_replay_positions_used") is not False
        or other.get("matched_replay_positions_used") is not False
        or original["map_uid"] != key.split("-r")[0]
        or original["coordinate_space"] != "plot_percent"
    ):
        raise ValueError("Mismatched prediction provenance")
    roster = {p["player_uid"] for p in original["roster"]}
    if not roster or len(roster) != len(original["roster"]) or not original["frames"]:
        raise ValueError("Empty timeline or invalid roster")
    check_grid(key, original["frames"], candidate["frames"])
    for a, b in zip(original["frames"], candidate["frames"], strict=True):
        if (
            a["video_ms"] != b["video_ms"]
            or valid_minimap_frame(a) != valid_minimap_frame(b)
            or a["round_uid"] != key
            or b["round_uid"] != key
            or any(
                len(frame["players"]) != len(roster)
                or {p["player_uid"] for p in frame["players"]} != roster
                for frame in (a, b)
            )
        ):
            raise ValueError("Mismatched native grid or identities")
        observed = {p["player_uid"]: p for p in a["players"]}
        for p in b["players"]:
            old = observed[p["player_uid"]]
            if any(
                old.get(name) != p.get(name)
                for name in ("life_state", "life_segment_id", "life_observed_at_ms")
            ):
                raise ValueError("Changed life timeline for " + key)


def matched(rows):
    """Intersect clock arms by snapshot, never by video PTS or outcome."""
    samples = {}
    for name, (before, after) in rows.items():
        a, b = by_snapshot(before), by_snapshot(after)
        if a.keys() != b.keys():
            raise ValueError("Different candidate coverage")
        samples[name] = a, b
    common = sorted(set.intersection(*(set(a) for a, _ in samples.values())))
    result = {}
    for name, (a, b) in samples.items():
        base, trial = [a[k] for k in common], [b[k] for k in common]
        counts, changes = score(base, trial)
        counts.update(considered=len(a), scored_rounds=int(bool(common)))
        result[name] = dict(
            counts=counts,
            changes=changes,
            remaining=[item for item in trial if item["severe"]],
        )
    return result


def compare_round(rep, rnd, original, candidate, feed, delay):
    media = original["provenance"]["upstream"]["media_sha256"]
    policies = dict(
        original=ClockPolicy(),
        fixed=ClockPolicy(latency_ms=300),
        adaptive=delay.policy(media),
    )
    full = {}
    scopes = {"early": {}, "main": {}}
    for name, policy in policies.items():
        fit = fit_clock(rnd["events"], feed["events"], policy)
        sync = fit.sync()
        base = cells(rep, rnd, original, sync, 0)
        trial = (
            cells(rep, rnd, candidate, sync, 0) if candidate is not original else base
        )
        full[name] = dict(sync=sync, audit=fit.audit())
        for i, (scope, rows) in enumerate(scopes.items()):
            full[name][scope] = score(base[i], trial[i])[0]
            rows[name] = (base[i], trial[i])
    return dict(
        coverage=full,
        common={k: matched(rows) for k, rows in scopes.items()},
        overall={k: compare_recipes(rows) for k, rows in scopes.items()},
    )


def compare_recipes(rows):
    """Keep route-only, clock-only and combined changes distinguishable.

    A new clock may select a different PTS, including one with an unavailable
    position. Always join on the original snapshot, with a common denominator.
    """
    arms = {
        f"{name}/{route}": by_snapshot(samples)
        for name, pair in rows.items()
        for route, samples in zip(("before", "after"), pair, strict=True)
    }
    return matched_counts(arms, "original/before")


def summarize_recipes(records):
    totals = defaultdict(Counter)
    for record in records:
        for phase, arms in record["overall"].items():
            for name, part in arms.items():
                totals[f"{phase}/{name}"].update(part)
    return dict(totals)


def summarize(records):
    totals = defaultdict(Counter)
    for record in records:
        for phase, arms in record["common"].items():
            for arm, part in arms.items():
                counts = totals[f"{phase}/{arm}"]
                counts.update(part["counts"])
                counts["aligned_rounds"] += int(bool(record["coverage"][arm]["sync"]))
                counts["rounds"] += 1
    return dict(totals)


def frozen_candidate(folder, key, pin, original):
    digest = pin["candidate"]
    if digest == pin["route"]:
        return original
    blob = gzip.decompress((folder / (key + ".gz")).read_bytes())
    if sha(blob) != digest:
        raise ValueError("Changed candidate " + key)
    return orjson.loads(blob)


def run(archive, capture, references, predictions, freeze, output, *, selection):
    payload = freeze.read_bytes()
    protocol_id, _ = verify_predictions(predictions, selection, payload)
    pins = orjson.loads(payload)
    evidence, groups = {}, defaultdict(list)
    windows = []
    for key, pin in pins.items():
        if (
            "done" in pin
            and sha((archive / key / "done.json").read_bytes()) != pin["done"]
        ):
            raise ValueError("Changed capture manifest " + key)
        original, feed, _, raw = _load(archive, capture, key, pin)
        trial = frozen_candidate(predictions, key, pin, original)
        check_timeline(key, original, trial)
        times = raw["frames"]
        windows.append((key, pin["media"], times[0]["video_ms"], times[-1]["video_ms"]))
        evidence[key] = delay_evidence(raw, feed)
        groups[key.split("-")[0]].append(key)
    check_windows(windows)
    delays = calibrate(evidence)
    records = {}
    for key, pin in pins.items():
        original, feed, _, _ = _load(archive, capture, key, pin)
        trial = frozen_candidate(predictions, key, pin, original)
        expire(original, retained(original))
        if trial is not original:
            expire(trial, retained(trial))
        mid, num = key.split("-r")
        data = (references / (mid + ".json")).read_bytes()
        if sha(data) != pin["replay"]:
            raise ValueError("Changed reference " + mid)
        rep = orjson.loads(data)["replayData"]
        (rnd,) = (r for r in rep["rounds"] if r["roundNum"] == int(num))
        records[key] = compare_round(
            rep, rnd, original, trial, feed, delays[evidence[key].media_sha256]
        )
        records[key]["media_sha256"] = evidence[key].media_sha256
    result = dict(
        freeze=sha(payload),
        protocol=protocol_id,
        delays={k: asdict(v) for k, v in delays.items()},
        rounds=records,
        summary=summarize(records.values()),
        overall=summarize_recipes(records.values()),
        series={s: summarize(records[k] for k in keys) for s, keys in groups.items()},
    )
    publish(output, orjson.dumps(result, option=orjson.OPT_INDENT_2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "capture", "references", "predictions", "freeze", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    run(**vars(parser.parse_args()))
