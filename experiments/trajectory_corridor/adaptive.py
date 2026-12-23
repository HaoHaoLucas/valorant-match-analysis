"""Evaluate a frozen V2 archive under a fixed and an offline per-video clock."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import re

import orjson

from src.vod_enrichment.trajectory_clock import ClockPolicy
from src.vod_enrichment.trajectory_latency import (
    delay_evidence,
    portrait_gaps,
    source_delay,
)
from .clock_audit import compare_clocks, compare_snapshot_timing
from .discontinuity import repair_discontinuities
from .expanded import expire, inputs, retained, sha
from .paired import cells, contrast, direct


def calibrate(evidence):
    groups = defaultdict(list)
    for key, item in evidence.items():
        if item.round_uid != key:
            raise ValueError("Round key mismatch")
        groups[item.media_sha256].append(item)
    return {media: source_delay(rows) for media, rows in groups.items()}


def evaluate(
    rep,
    rnd,
    route,
    feed,
    delay,
    *,
    raw=None,
    source=None,
    snapshot_precision=False,
    portrait_precision=False,
    portrait_witnesses=False,
    portrait_calibration=False,
):
    """Measure timing first, then isolate motion changes under each identical clock."""
    media = route["provenance"]["upstream"]["media_sha256"]
    policies = dict(
        original=ClockPolicy(),
        fixed=ClockPolicy(latency_ms=300),
        adaptive=delay.policy(media),
    )
    extra = {}
    if (
        sum(
            (
                snapshot_precision,
                portrait_precision,
                portrait_witnesses,
                portrait_calibration,
            )
        )
        > 1
    ):
        raise ValueError("Choose one timing comparison")
    if portrait_precision or portrait_witnesses or portrait_calibration:
        if (
            raw is None
            or raw["provenance"]["media_sha256"] != media
            or feed["round_uid"] != route["frames"][0]["round_uid"]
        ):
            raise ValueError("Expected matching portrait capture")
        key = "witness_comparison" if portrait_witnesses else "portrait_comparison"
        if portrait_calibration:
            key = "calibration_comparison"
        extra[key] = compare_snapshot_timing(
            rep,
            rnd,
            route["frames"],
            feed["events"],
            policies["adaptive"],
            gaps=portrait_gaps(raw, feed) if portrait_precision else None,
            witness_capture=None if portrait_precision else (raw, feed),
            calibrate=portrait_calibration,
        )
    elif snapshot_precision:
        extra["snapshot_comparison"] = compare_snapshot_timing(
            rep, rnd, route["frames"], feed["events"], policies["adaptive"]
        )
    clocks = compare_clocks(
        rep, rnd, route["frames"], feed["events"], policies, baseline="original"
    )
    syncs = {k: v["sync"] for k, v in clocks["coverage"].items()}
    before = {k: cells(rep, rnd, route, sync, 0) for k, sync in syncs.items()}
    audit = repair_discontinuities(raw, route, source) if raw is not None else []
    changed = any(x["status"] == "applied" for x in audit)
    motion = {}
    for k, sync in syncs.items():
        after = cells(rep, rnd, route, sync, 0) if changed else before[k]
        motion[k] = contrast(before[k], after)
    return dict(clocks=clocks, audit=audit, motion=motion, media=media, **extra)


def summary(records):
    common = defaultdict(Counter)
    coverage = defaultdict(Counter)
    motion = defaultdict(Counter)
    comparisons = defaultdict(lambda: defaultdict(Counter))
    for record in records:
        for key, receipt in (
            ("snapshot_comparison", "timing"),
            ("portrait_comparison", "portrait_timing"),
            ("witness_comparison", "witness_timing"),
            ("calibration_comparison", "calibrated_timing"),
        ):
            if key not in record:
                continue
            comparison = record[key]
            snapshots = comparisons[key]
            snapshots["reasons"][comparison[receipt]["reason"]] += 1
            for scope in ("wide", "strict"):
                for arm, counts in comparison.get(scope, {}).items():
                    snapshots[scope + "/" + arm].update(counts)
        for arm, counts in record["clocks"]["common"].items():
            common[arm].update(counts)
            c = record["clocks"]["coverage"][arm]
            coverage[arm].update(
                {k: c[k] for k in ("eligible", "available", "accurate", "severe")}
            )
            coverage[arm].update(
                aligned=int(bool(c["sync"])), scored=int(c["eligible"] > 0)
            )
            for scope, rows in record["motion"][arm].items():
                motion[arm + "/" + scope].update(rows["counts"])
    result = dict(common=common, coverage=coverage, motion=motion)
    result.update(comparisons)
    return result


def _load(archive, capture, key, pin):
    route, feed, source = inputs(archive / key, pin["route"])
    from .archive_contract import check_grid

    raw, digest = direct(capture / key, route, feed, source)
    check_grid(key, raw["frames"], route["frames"])
    if (
        digest != pin["raw"]
        or sha((archive / key / "receipt.json").read_bytes()) != pin["receipt"]
        or sha((capture / key / "context.json").read_bytes()) != pin["context"]
        or sha((archive / key / "feed.json").read_bytes()) != pin["feed"]
    ):
        raise ValueError("Changed capture or feed: " + key)
    return route, feed, source, raw


def run(
    archive,
    capture,
    references,
    freeze,
    output,
    *,
    snapshot_precision=False,
    portrait_precision=False,
    portrait_witnesses=False,
    portrait_calibration=False,
):
    payload_freeze = freeze.read_bytes()
    pins = orjson.loads(payload_freeze)
    if (
        not pins
        or not isinstance(pins, dict)
        or any(not re.fullmatch(r"\d+-m\d+-r\d+", key) for key in pins)
    ):
        raise ValueError("Invalid frozen selection")
    evidence = {}
    for key, pin in pins.items():
        _, feed, _, raw = _load(archive, capture, key, pin)
        evidence[key] = delay_evidence(raw, feed)
    delays = calibrate(evidence)
    records = {}
    for key, pin in pins.items():
        route, feed, source, raw = _load(archive, capture, key, pin)
        expire(route, retained(route))
        media = evidence[key].media_sha256
        mid, num = key.split("-r")
        payload = (references / (mid + ".json")).read_bytes()
        if sha(payload) != pin["replay"]:
            raise ValueError("Changed reference: " + mid)
        rep = orjson.loads(payload)["replayData"]
        rnd = next(r for r in rep["rounds"] if r["roundNum"] == int(num))
        records[key] = evaluate(
            rep,
            rnd,
            route,
            feed,
            delays[media],
            raw=raw,
            source=source,
            snapshot_precision=snapshot_precision,
            portrait_precision=portrait_precision,
            portrait_witnesses=portrait_witnesses,
            portrait_calibration=portrait_calibration,
        )
    result = dict(
        freeze=sha(payload_freeze),
        delays={k: asdict(v) for k, v in delays.items()},
        rounds=records,
        summary=summary(records.values()),
    )
    with output.open("xb") as f:
        f.write(orjson.dumps(result, option=orjson.OPT_INDENT_2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--portrait-calibration",
        action="store_true",
        help="Compare calibrated portrait timing with the witness clock",
    )
    comparison.add_argument(
        "--portrait-witnesses",
        action="store_true",
        help="Compare additional portrait disappearances against paired portrait timing",
    )
    comparison.add_argument(
        "--portrait-precision",
        action="store_true",
        help="Compare matched portrait timing against guarded snapshot timing",
    )
    comparison.add_argument(
        "--snapshot-precision",
        action="store_true",
        help="Compare guarded snapshot timing with the adaptive feed clock",
    )
    for name in ("archive", "capture", "references", "freeze", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
