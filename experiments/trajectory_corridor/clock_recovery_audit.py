"""Replay frozen timing checks with additional video-only witnesses.

This diagnostic writes a separate receipt. It never updates the original
clocks, predicted routes, reference bindings or baseline denominators.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
import re

import orjson

from src.vod_enrichment.trajectory_clock import ClockPolicy
from src.vod_enrichment.trajectory_clock_inset import trace_inset
from .clock_inset_capture import gallery_images, inset_images
from src.vod_enrichment.trajectory_countdown import observe_clock
from src.vod_enrichment.trajectory_event_drift import later_edges
from src.vod_enrichment.trajectory_latency import portrait_gaps
from .adaptive import _load
from .clock_recovery import recover_clock, witnessed_events
from .clock_recovery_capture import ClockReader
from .countdown_audit import _bind, _compatible_origin, _fit, _reference
from .evidence_io import publish
from .expanded import sha
from .scoreboard_capture import opening_ms, ordinal_status


def _json(value):
    return orjson.loads(orjson.dumps(asdict(value)))


def _timing_rows(replay):
    return [
        dict(
            roundNum=row["roundNum"],
            winner=row.get("winner"),
            attackerTeam=row.get("attackerTeam"),
            freezetimeEndT=row.get("freezetimeEndT"),
            events=[
                dict(type="kill", t=e["t"], targetId=e["targetId"])
                for e in row.get("events", ())
                if e["type"] == "kill"
            ],
        )
        for row in replay["rounds"]
    ]


def _evaluate(evidence, peers, rows, order, opening, frozen, *, witnesses=None):
    key = evidence.original.round_uid
    number = int(key.split("-r")[1])
    if set(frozen["mismatches"]) != {str(n) for n in order.usable if n != number}:
        raise ValueError("Incomplete mismatch challenge for " + key)
    changes = {}
    result = None
    extra = {}
    for n in order.usable:
        # A substituted row cannot provide its own independent calibration.
        others = [p for i, p in peers.items() if i not in (number, n)]
        row = rows[n - 1]
        value = recover_clock(
            evidence,
            row["freezetimeEndT"],
            row["events"],
            order,
            others,
            opening=opening,
        )
        old = value.primary
        event = None
        if witnesses is not None:
            event = witnessed_events(
                evidence,
                row["freezetimeEndT"],
                row["events"],
                order,
                others,
                opening,
                value,
                *witnesses,
            )
        if n == number:
            if _json(old) != frozen["decision"]:
                raise ValueError("Primary timing decision changed for " + key)
            result = value
            if witnesses is not None:
                extra["event_window"] = asdict(event) if event else None
                extra["portrait_gaps"] = [asdict(g) for g in witnesses[0]]
                extra["later_edges"] = [asdict(e) for e in witnesses[1]]
            continue
        previous = frozen["mismatches"][str(n)]
        if (
            old.source != previous["source"]
            or old.reason != previous["reason"]
            or previous["feed_fit"]
            is not (_fit(evidence.original, row).feed_sync is not None)
        ):
            raise ValueError("Primary mismatch decision changed for " + key)
        if value.method != "original" or value.decision.sync or event:
            changes[str(n)] = _json(value)
            if event:
                changes[str(n)]["event_window"] = asdict(event)
    if result is None:
        raise ValueError("Unbound video round " + key)
    resumption = None
    if evidence.resumption:
        resumption = asdict(evidence.resumption)
        resumption["observed"]["blocked_pts"] = sorted(
            evidence.resumption.observed.blocked_pts
        )
    return dict(
        method=result.method,
        decision=asdict(result.decision),
        primary_reason=result.primary.reason,
        repeats=[asdict(t) for t in evidence.repeats],
        overflow=[asdict(t) for t in evidence.overflow],
        inset=[asdict(t) for t in evidence.inset],
        resumption=resumption,
        tested=len(frozen["mismatches"]),
        accepted_wrong=changes,
        **extra,
    )


def audit_map(
    keys,
    pins,
    clocks,
    links,
    *,
    archive,
    capture,
    references,
    timers,
    scoreboards,
    videos,
    atlas,
    event_witnesses=False,
):
    sid = keys[0].split("-")[0]
    original = clocks["rounds"]
    timer_bytes = (timers / (sid + ".json")).read_bytes()
    board_bytes = (scoreboards / (sid + ".json")).read_bytes()
    timer, board = orjson.loads(timer_bytes), orjson.loads(board_bytes)
    reader = ClockReader.open(videos / (sid + ".mp4"), atlas, timer)
    replay, _ = _reference(references, keys[0], pins[keys[0]])
    rows = _timing_rows(replay)
    del replay
    evidence, peers, gates, result = {}, {}, {}, {}
    records, insets, witnesses = {}, {}, {}
    for key in keys:
        pin = pins[key]
        frozen = original[key]
        receipt = clocks["scoreboards"][key]
        if (
            (
                "done" in pin
                and sha((archive / key / "done.json").read_bytes()) != pin["done"]
            )
            or sha(timer_bytes) != clocks["timers"][key]
            or sha(board_bytes) != receipt["sha256"]
            or pin["replay"] != pins[keys[0]]["replay"]
            or pin.get("media", reader.media_sha256) != reader.media_sha256
        ):
            raise ValueError("Changed source for " + key)
        _, feed, _, raw = _load(archive, capture, key, pin)
        start = timer["rounds"][key]
        observation = observe_clock(
            media_sha256=raw["provenance"]["media_sha256"],
            round_uid=key,
            feed=feed["events"],
            frames=raw["frames"],
            start_ms=start["start_ms"],
            readings=start["readings"],
            roster=raw.get("roster"),
            policy=ClockPolicy(latency_ms=frozen["check"]["latency_ms"]),
        )
        order, video_round = _bind(key, rows, observation, links)
        status = ordinal_status(
            board, key, reader.media_sha256, start["start_ms"], video_round
        )
        opening = opening_ms(board, video_round) if status == "verified" else None
        number = int(key.split("-r")[1])
        check = _fit(observation, rows[number - 1])
        if (
            observation.media_sha256 != reader.media_sha256
            or video_round != frozen["video_round"]
            or order.shift != frozen["round_shift"]
            or status != receipt["status"]
            or opening != receipt["opening_ms"]
            or _json(check) != frozen["check"]
            or check.calibration_delta != frozen["delta"]
        ):
            raise ValueError("Changed primary clock or round binding for " + key)
        if status != "verified" or video_round is None:
            if frozen["decision"]["sync"] or frozen["mismatches"]:
                raise ValueError("Unexpected unverified round " + key)
            result[key] = dict(
                method="original",
                decision=frozen["decision"],
                tested=0,
                primary_reason=frozen["decision"]["reason"],
                accepted_wrong={},
            )
            continue
        if number in gates:
            raise ValueError("Duplicate replay row")
        gates[number] = (key, order, opening)
        if _compatible_origin(check, check.feed_sync, opening) and (
            not order.shift or check.calibration_delta is not None
        ):
            peers[number] = check
        evidence[key] = reader.observe(observation, raw["frames"], feed)
        if order.shift == 0:
            if event_witnesses:
                witnesses[key] = (
                    portrait_gaps(raw, feed),
                    later_edges(reader.later_readings(observation)),
                )
            records[key] = observation, feed
            inset = inset_images(reader.video, observation, feed)
            if inset:
                insets[key] = raw["frames"], inset
    if insets:
        gallery = gallery_images(reader.video, records)
        for key, (frames, (width, table)) in insets.items():
            traces = trace_inset(
                evidence[key].original, frames, records, gallery, width, table
            )
            evidence[key] = replace(evidence[key], inset=traces)
    for key, order, opening in gates.values():
        result[key] = _evaluate(
            evidence[key],
            peers,
            rows,
            order,
            opening,
            original[key],
            witnesses=witnesses.get(key),
        )
    return result


def run(freeze, primary, output, *, links=None, **sources):
    config, clock_bytes = freeze.read_bytes(), primary.read_bytes()
    pins, clocks = orjson.loads(config), orjson.loads(clock_bytes)
    bindings = links.read_bytes() if links else None
    if (
        not pins
        or sha(config) != clocks["freeze"]
        or (sha(bindings) if bindings is not None else None) != clocks["links_sha256"]
        or pins.keys() != clocks["rounds"].keys()
        or pins.keys() != clocks["scoreboards"].keys()
        or pins.keys() != clocks["timers"].keys()
    ):
        raise ValueError("Expected the complete frozen clock input set")
    groups = defaultdict(list)
    for key in pins:
        if not re.fullmatch(r"\d+-m\d+-r\d+", key):
            raise ValueError("Invalid round key")
        groups[key.split("-r")[0]].append(key)
    records = {}
    links_data = orjson.loads(bindings) if bindings is not None else {}
    if not isinstance(links_data, dict) or links_data.keys() - groups.keys():
        raise ValueError("Unexpected round binding")
    for keys in groups.values():
        records.update(audit_map(keys, pins, clocks, links_data, **sources))
    summary = dict(
        methods=Counter(r["method"] for r in records.values()),
        tested=sum(r["tested"] for r in records.values()),
        accepted_wrong=sum(len(r["accepted_wrong"]) for r in records.values()),
    )
    if sources.get("event_witnesses"):
        windows = [r["event_window"] for r in records.values() if r.get("event_window")]
        summary["event_windows"] = Counter(w["source"] for w in windows)
        summary["drift_windows"] = sum(len(w["drift"]) for w in windows)
    expected = Counter()
    for key, row in clocks["rounds"].items():
        if (
            row["video_round"] is None
            or clocks["scoreboards"][key]["status"] != "verified"
        ):
            expected["unbound_rounds"] += 1
            continue
        checks = row["mismatches"].values()
        expected.update(
            tested=len(checks),
            feed_fits=sum(case["feed_fit"] for case in checks),
            accepted=sum(case["source"] != "unresolved" for case in checks),
        )
    if dict(expected) != clocks["challenge"] or summary["tested"] != expected["tested"]:
        raise ValueError("Mismatch set changed")
    receipt = dict(
        primary=sha(clock_bytes),
        freeze=sha(config),
        rounds=records,
        summary=summary,
    )
    publish(output, orjson.dumps(receipt, option=orjson.OPT_SORT_KEYS), resume=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "primary", "output"):
        parser.add_argument(name, type=Path)
    for name in (
        "archive",
        "capture",
        "references",
        "timers",
        "scoreboards",
        "videos",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--atlas", type=Path, action="append", required=True)
    parser.add_argument("--links", type=Path)
    parser.add_argument(
        "--event-witnesses",
        action="store_true",
        help="Audit sparse HUD clocks and bounded changes in countdown phase",
    )
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
