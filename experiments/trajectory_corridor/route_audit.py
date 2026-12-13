"""Audit all native frames and stress-test frozen predictions across clock shifts.

Tail samples extrapolate the feed clock beyond its last matched death. They
are diagnostics only and are kept separate from the matched benchmark.
"""

import argparse
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import numpy as np
import orjson

from .evidence_io import publish

from experiments.trajectory_attribution.validation import (
    reference_samples,
    score_samples,
)
from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import FrameIndex, RoundClock
from src.vod_enrichment.trajectory_v2 import SPEED

from .adaptive import _load
from .archive_contract import check_windows, verify_predictions
from .countdown_audit import _reference
from .expanded import expire, retained, score, sha
from .matched_archive import check_timeline, frozen_candidate
from .sensitivity import by_snapshot

SHIFTS = (-250, -100, 0, 100, 250)


def _jump(prev, state, dt):
    if (
        not prev
        or not 0 < dt <= 250
        or state.get("break_before")
        or state.get("verified_displacement")
        or prev.get("life_segment_id") != state.get("life_segment_id")
        or prev["life_state"] != "alive"
        or state["life_state"] != "alive"
        or prev.get("position") is None
        or state.get("position") is None
    ):
        return False
    # Flag abrupt unmarked changes well above the solver's speed budget.
    # A flag is a video review candidate, never proof of a wrong location.
    return dist(prev["position"], state["position"]) > 4 + dt * SPEED


def native_audit(original, candidate):
    """Count lost, gained and changed points on delivered routes before scoring filters."""
    counts = Counter()
    flags = []
    prior = None
    for f, g in zip(original["frames"], candidate["frames"], strict=True):
        t = f["video_ms"]
        if t != g["video_ms"]:
            raise ValueError("Different frame time")
        a, b = ({p["player_uid"]: p for p in frame["players"]} for frame in (f, g))
        if a.keys() != b.keys():
            raise ValueError("Different player sets")
        counts["player_frames"] += len(a)
        valid = valid_minimap_frame(f) and valid_minimap_frame(g)
        if not valid or f.get("cut") or g.get("cut"):
            prior = None
        for uid, p in a.items():
            q = b[uid]
            if any(
                p.get(k) != q.get(k)
                for k in ("life_state", "life_segment_id", "life_observed_at_ms")
            ):
                counts["life_changes"] += 1
            if not valid:
                continue
            old_live = p["life_state"] == "alive"
            new_live = q["life_state"] == "alive"
            if old_live != new_live:
                counts["lost_to_life_change"] += (
                    old_live and p.get("position") is not None
                )
                counts["gained_from_life_change"] += (
                    new_live and q.get("position") is not None
                )
            if not old_live or not new_live:
                continue
            counts["common_live"] += 1
            counts["new_breaks"] += bool(q.get("break_before")) and not p.get(
                "break_before"
            )
            counts["removed_breaks"] += bool(p.get("break_before")) and not q.get(
                "break_before"
            )
            x, y = p.get("position"), q.get("position")
            counts["available"] += x is not None
            counts["new_available"] += y is not None
            counts["lost_available"] += x is not None and y is None
            counts["gained_available"] += x is None and y is not None
            if x is not None and y is not None:
                counts["moved"] += dist(x, y) > 1e-8
            if not prior:
                continue
            stamp, left, right = prior
            old = _jump(left.get(uid), p, t - stamp)
            new = _jump(right.get(uid), q, t - stamp)
            counts["flags"] += old
            counts["new_flags"] += new
            if old and not new:
                previous = right[uid]
                if previous.get("position") is None or y is None:
                    counts["withdrawn_flags"] += 1
                elif (
                    q.get("break_before")
                    or q.get("verified_displacement")
                    or previous["life_state"] != "alive"
                    or previous.get("life_segment_id") != q.get("life_segment_id")
                ):
                    counts["segmented_flags"] += 1
                else:
                    counts["resolved_flags"] += 1
            if new and not old:
                counts["introduced_flags"] += 1
                flags.append(dict(player_uid=uid, video_ms=t, method=q.get("method")))
        if valid and not f.get("cut") and not g.get("cut"):
            prior = (t, a, b)
    return dict(counts=counts, introduced=flags)


def _stats(pairs):
    if not pairs:
        return dict(n=0)
    values = np.asarray(pairs)

    def part(a):
        median, p95, p99 = np.quantile(a, [0.5, 0.95, 0.99])
        return dict(
            mean=float(np.mean(a)), median=float(median), p95=float(p95), p99=float(p99)
        )

    return dict(n=len(values), before=part(values[:, 0]), after=part(values[:, 1]))


def stress(samples, original, candidate, sync, *, shifts=SHIFTS):
    """A single key set per phase across all shifts and both motion recipes."""
    if not shifts or 0 not in shifts or len(set(shifts)) != len(shifts):
        raise ValueError("Use distinct shifts including zero")
    data = {}
    distances = defaultdict(list)
    if not sync or not samples:
        return {}, distances
    indexes = FrameIndex(original["frames"]), FrameIndex(candidate["frames"])
    phases = defaultdict(set)
    for pid, t, *_ in samples:
        name = (
            "opening"
            if t < sync["first"]
            else "tail"
            if t > sync["last"]
            else "anchored"
        )
        phases[name].add((pid, t))
    rows = {}
    last = max(s[1] for s in samples)
    for dt in shifts:
        clock = RoundClock(sync["offset"], 0, last, shift_ms=dt)
        before, after = (
            by_snapshot(score_samples(samples, index, clock)) for index in indexes
        )
        if before.keys() != after.keys() or any(
            before[k]["pts"] != after[k]["pts"] for k in before
        ):
            raise ValueError("Different native measurements between arms")
        rows[dt] = before, after
    common = set.intersection(*(set(p[0]) for p in rows.values()))
    for phase, ids in phases.items():
        keys = sorted(ids & common)
        for dt, (before, after) in rows.items():
            a, b = [before[k] for k in keys], [after[k] for k in keys]
            counts, _ = score(a, b)
            counts.update(
                snapshots=len(ids),
                available_frames=len(before.keys() & ids),
                scored_rounds=int(bool(keys)),
            )
            name = f"{phase}/{dt}"
            data[name] = counts
            if dt == 0:
                distances[phase].extend(
                    (x["err"], y["err"])
                    for x, y in zip(a, b)
                    if x["available"] and y["available"]
                )
    return data, distances


def run(
    archive, capture, references, predictions, freeze, scored, output, *, selection
):
    payload = freeze.read_bytes()
    protocol_id, _ = verify_predictions(predictions, selection, payload)
    pins = orjson.loads(payload)
    scores = scored.read_bytes()
    baseline = orjson.loads(scores)
    if (
        not isinstance(pins, dict)
        or not pins
        or sha(payload) != baseline["freeze"]
        or pins.keys() != baseline["rounds"].keys()
        or baseline.get("protocol") != protocol_id
    ):
        raise ValueError("Mismatched round selection")
    records = {}
    windows = []
    all_frames = Counter()
    coverage = Counter()
    totals = defaultdict(Counter)
    errors = defaultdict(list)
    for key, pin in pins.items():
        if (
            "done" in pin
            and sha((archive / key / "done.json").read_bytes()) != pin["done"]
        ):
            raise ValueError("Changed input manifest")
        original, _, _, _raw = _load(archive, capture, key, pin)
        del _raw
        trial = frozen_candidate(predictions, key, pin, original)
        check_timeline(key, original, trial)
        times = original["frames"]
        windows.append((key, pin["media"], times[0]["video_ms"], times[-1]["video_ms"]))
        record = native_audit(original, trial)
        all_frames.update(record["counts"])
        for route in (original,) if original is trial else (original, trial):
            expire(route, retained(route))
        rep, rnd = _reference(references, key, pin)
        sync = baseline["rounds"][key]["coverage"]["adaptive"]["sync"]
        samples = list(reference_samples(rep, rnd))
        coverage.update(rounds=1, snapshots=len(samples))
        if sync is None:
            coverage.update(unresolved_rounds=1, unresolved_snapshots=len(samples))
        comparisons, distances = stress(samples, original, trial, sync)
        for k, v in comparisons.items():
            totals[k].update(v)
        for k, pairs in distances.items():
            errors[k].extend(pairs)
        record.update(stress=comparisons, aligned=bool(sync))
        records[key] = record
    check_windows(windows)
    result = dict(
        freeze=sha(payload),
        score_sha256=sha(scores),
        native=all_frames,
        coverage=coverage,
        shifts_ms=SHIFTS,
        stress=totals,
        paired_errors={k: _stats(v) for k, v in errors.items()},
        rounds=records,
    )
    publish(output, orjson.dumps(result, option=orjson.OPT_INDENT_2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "archive",
        "capture",
        "references",
        "predictions",
        "freeze",
        "scored",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    run(**vars(parser.parse_args()))
