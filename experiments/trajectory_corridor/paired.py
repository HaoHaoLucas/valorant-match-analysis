"""Pair candidate and reference recipes on exactly the same native frames."""

import argparse
from functools import partial
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import math
import re
import orjson

from experiments.trajectory_attribution.validation import (
    align,
    reference_samples,
    score_samples,
)
from src.vod_enrichment.trajectory_clock import (
    ClockPolicy,
    FrameIndex,
    RoundClock,
    fit_clock,
)
from src.vod_enrichment.trajectory_countdown import observe_clock
from src.vod_enrichment.trajectory_v2 import SPEED
from .expanded import archived_observations, inputs, expire, retained, score, sha
from .evaluate import load_round
from .excursions import bracket_candidates, repair_excursions
from .revised import refine
from .pre_anchor import assess
from .repair import repair
from .sensitivity import by_snapshot, matched_counts


def matching_events(left, right):
    """Permit last-digit OCR score noise only. All event times and names must match."""
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if {k: v for k, v in a.items() if k != "readings"} != {
            k: v for k, v in b.items() if k != "readings"
        }:
            return False
        x, y = a.get("readings", []), b.get("readings", [])
        if len(x) != len(y):
            return False
        for u, v in zip(x, y):
            if u == v:
                continue
            if (
                "ocr_score" not in u
                or "ocr_score" not in v
                or not math.isclose(
                    u["ocr_score"], v["ocr_score"], rel_tol=0.0, abs_tol=0.000100001
                )
            ):
                return False
            if dict(u, ocr_score=v["ocr_score"]) != v:
                return False
    return True


def direct(folder, route, feed, source):
    meta = orjson.loads((folder / "context.json").read_bytes())
    data = gzip.decompress((folder / "raw.json.gz").read_bytes())
    digest = sha(data)
    if digest != meta["initial_sha256"]:
        raise ValueError("Detector archive mismatch")
    raw = orjson.loads(data)
    if (
        raw["provenance"].get("matched_replay_positions_used") is not False
        or raw["provenance"]["media_sha256"]
        != route["provenance"]["upstream"]["media_sha256"]
        or raw["roster"] != route["roster"]
        or raw["asset_id"] != route["asset_id"]
        or meta["source"]["registration"]["overview_sha256"]
        != source["registration"]["overview_sha256"]
        or not matching_events(meta["feed"]["events"], feed["events"])
    ):
        raise ValueError("Unmatched visual evidence")
    raw["visual_relocations"] = meta["returns"]
    return raw, digest


def cells(rep, rnd, route, sync, shift):
    if not sync:
        return [], []
    return _cells(reference_samples(rep, rnd), FrameIndex(route["frames"]), sync, shift)


def _cells(samples, index, sync, shift):
    if not sync:
        return [], []
    clock = RoundClock.from_sync(sync, shift_ms=shift, first=0)
    early, main = [], []
    for row in score_samples(samples, index, clock):
        (early if row["rib_ms"] < sync["first"] else main).append(row)
    return early, main


def contrast(baseline, candidate):
    early, main = baseline
    early2, main2 = candidate
    counts, changes = score(main, main2)
    counts["scored_rounds"] = int(bool(main))
    return dict(
        main=dict(
            counts=counts, changes=changes, remaining=[r for r in main2 if r["severe"]]
        ),
        early=assess(early, early2),
    )


def check(route, action):
    by_uid = {p["player_uid"]: i for i, p in enumerate(route["frames"][0]["players"])}
    for a in action:
        if a["status"] != "applied":
            continue
        prev = None
        for f in route["frames"]:
            t = f["video_ms"]
            if not a["start"] <= t <= a["end"]:
                continue
            p = f["players"][by_uid[a["uid"]]]
            if a["start"] < t < a["end"] or (
                a.get("kind") == "reacquisition" and t == a["start"]
            ):
                if (
                    p["identity_status"] != "ambiguous"
                    or p["observation_ids"]
                    or p["life_state"] != "alive"
                ):
                    raise ValueError("Unsupported identity claim")
            if not p.get("position") or not all(
                math.isfinite(c) and 0 <= c <= 100 for c in p["position"]
            ):
                raise ValueError("Invalid repair position")
            if (
                prev is not None
                and math.dist(prev[1], p["position"]) > SPEED * (t - prev[0]) + 1e-6
            ):
                raise ValueError("Speed limit exceeded")
            prev = t, p["position"]


def guarded_clock(folder, key, route, feed, rnd, policy):
    """Match raw countdown readings to the frozen route by recording and round."""
    media = route["provenance"]["upstream"]["media_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", media) or feed["round_uid"] != key:
        raise ValueError("Invalid timer recording or feed identity")
    payload = (folder / (media + ".json")).read_bytes()
    source = orjson.loads(payload)
    if (
        source["media_sha256"] != media
        or not re.fullmatch(r"[a-f0-9]{64}", source["atlas_sha256"])
        or key not in source["rounds"]
    ):
        raise ValueError("No matching countdown capture for " + key)
    sample = source["rounds"][key]
    observed = observe_clock(
        media_sha256=media,
        round_uid=key,
        start_ms=sample["start_ms"],
        readings=sample["readings"],
        frames=route["frames"],
        feed=feed["events"],
        roster=route["roster"],
        policy=policy,
        timer_preroll=True,
    )
    action = rnd.get("freezetimeEndT")
    fit = observed.guarded_fit(action, rnd["events"])
    origin = observed.timer.origin_ms
    residual = None
    if origin is not None and fit.feed_offset_ms is not None and action is not None:
        residual = fit.feed_offset_ms - policy.latency_ms + action - origin
    return fit, dict(
        countdown_guard=True,
        timer_sha256=sha(payload),
        timer_origin_ms=origin,
        timer_edges=len(observed.timer.transitions),
        timer_residual_ms=residual,
    )


def run(job, *, policy=ClockPolicy(), countdown_guard=None):
    (
        key,
        tag,
        expected,
        archive,
        references,
        capture,
        additional,
        cached,
        out,
        shifts,
        export,
    ) = job
    legacy_pin = None
    if cached:
        legacy_pin, raw, route, meta = load_round(archive / key)
        if legacy_pin["route"] != expected:
            raise ValueError("Changed cached route")
        feed, source = meta["feed"], meta["source"]
        raw_hash = legacy_pin["raw"]
    else:
        route, feed, source = inputs(archive / key, expected)
        raw, raw_hash = retained(route), None
        if capture is not None:
            raw, raw_hash = direct(capture / key, route, feed, source)
        elif additional is not None:
            raw, raw_hash = archived_observations(
                archive / key, route, archive=additional
            )
    expire(route, retained(route))
    # Snapshot the baseline before any treatment, including the shared pass.
    base = orjson.loads(orjson.dumps(route))
    shared = repair(raw, route) if raw_hash else []
    incumbent = orjson.loads(orjson.dumps(route))
    old = repair_excursions(raw, incumbent, source, propose=bracket_candidates)
    new = refine(
        raw, route, source, base=base, shared=shared, detectors=raw_hash is not None
    )
    check(route, shared + new)
    mid, num = key.split("-r")
    payload = (references / (mid + ".json")).read_bytes()
    rep = orjson.loads(payload)["replayData"]
    rnd = next(r for r in rep["rounds"] if r["roundNum"] == int(num))
    timer = {}
    if countdown_guard is None:
        fit = fit_clock(rnd["events"], feed["events"], policy)
    else:
        fit, timer = guarded_clock(countdown_guard, key, route, feed, rnd, policy)
    sync = fit.sync()
    if legacy_pin and (
        legacy_pin["replay"] != sha(payload)
        or legacy_pin["sync"] != align(rnd["events"], feed["events"])
    ):
        raise ValueError("Changed cached reference or synchronization")
    pin = dict(
        key=key, tag=tag, route=expected, raw=raw_hash, replay=sha(payload), sync=sync
    )
    record = dict(
        pin=pin,
        clock=dict(fit.audit(), **timer),
        audit=dict(corridor=shared, previous=old, current=new),
        scores={},
    )
    changed = any(a["status"] == "applied" for a in new + old) or any(
        a.get("taper") for a in shared
    )
    if export and any(a["status"] == "applied" for a in shared + new):
        route["provenance"]["experimental_repair"] = dict(
            base_sha256=expected, raw_sha256=raw_hash, recipe="motion"
        )
        blob = orjson.dumps(route)
        pin["candidate_sha256"] = sha(blob)
        (out / (key + ".routes.json.gz")).write_bytes(
            gzip.compress(blob, compresslevel=1, mtime=0)
        )
    # Keep the reference set for the early interval fixed to the original
    # route even when the shared pass updates other players.
    samples = list(reference_samples(rep, rnd)) if sync else []
    baseline_index = FrameIndex(base["frames"])
    candidate_index = FrameIndex(route["frames"])
    previous_index = FrameIndex(incumbent["frames"]) if changed else None
    grid = {}
    for shift in shifts:
        b = _cells(samples, baseline_index, sync, shift)
        c = _cells(samples, candidate_index, sync, shift)
        p = _cells(samples, previous_index, sync, shift) if changed else c
        if len(shifts) > 1 and 0 in shifts:
            grid[shift] = by_snapshot(c[1])
        stats = contrast(b, c)
        before = contrast(b, p)
        record["scores"][str(shift)] = dict(current=stats, previous=before)
    if grid:
        record["matched_main"] = matched_counts(grid, 0)
    (out / (key + ".json")).write_bytes(orjson.dumps(record))
    return (
        key,
        tag,
        {
            (s, arm, scope): e["counts"]
            for s, arms in record["scores"].items()
            for arm, both in arms.items()
            for scope, e in both.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "references", "freeze", "selection", "output"):
        parser.add_argument(k, type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--capture", type=Path)
    sources.add_argument("--additional", type=Path)
    sources.add_argument("--cached", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shifts", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--clock-mode", choices=["legacy", "consensus"], default="legacy"
    )
    parser.add_argument(
        "--minimap-delay-ms",
        type=int,
        default=0,
        help="Subtract this many ms from killfeed PTS for minimap sampling",
    )
    parser.add_argument(
        "--countdown-guard",
        type=Path,
        help="Require timer evidence in DIR/<media SHA-256>.json and majority feed support",
    )
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    policy = ClockPolicy(args.clock_mode, args.minimap_delay_ms)
    lock_data = args.freeze.read_bytes()
    selection_data = args.selection.read_bytes()
    lock = orjson.loads(lock_data)
    tags = orjson.loads(selection_data)
    if (
        args.workers < 1
        or len(set(args.shifts)) != len(args.shifts)
        or not isinstance(tags, dict)
        or not tags
        or any(
            not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", v)
            for v in tags.values()
        )
        or not set(tags) <= set(lock["sha"])
        or any(not re.fullmatch(r"\d+-m\d+-r\d+", k) for k in tags)
    ):
        parser.error("Invalid or empty selection")
    jobs = [
        (
            k,
            tag,
            lock["sha"][k],
            args.archive,
            args.references,
            args.capture,
            args.additional,
            args.cached,
            args.output,
            args.shifts,
            args.export,
        )
        for k, tag in sorted(tags.items())
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(args.workers) as pool:
        worker = partial(run, policy=policy, countdown_guard=args.countdown_guard)
        for key, tag, reports in pool.map(worker, jobs):
            for parts, counts in reports.items():
                totals["/".join((tag, *parts))].update(counts)
            print(key, tag, flush=True)
    result = dict(
        clock=dict(mode=policy.mode, latency_ms=policy.latency_ms),
        freeze=sha(lock_data),
        selection=sha(selection_data),
        totals=totals,
    )
    if args.countdown_guard is not None:
        result["clock"]["countdown_guard"] = True
    (args.output / "summary.json").write_bytes(
        orjson.dumps(result, option=orjson.OPT_INDENT_2)
    )


if __name__ == "__main__":
    main()
