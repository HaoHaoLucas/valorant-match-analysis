"""Freeze clock decisions before scoring fallback coverage on original snapshots."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import re

import orjson

from .evidence_io import publish

from src.vod_enrichment.trajectory_clock import inspect_round_order
from src.vod_enrichment.trajectory_countdown import (
    TimingDecision,
    decide_clock,
    observe_clock,
)
from src.vod_enrichment.trajectory_latency import delay_evidence
from src.vod_enrichment.trajectory_precision_clock import EventTiming, event_timing
from .adaptive import _load, calibrate
from .expanded import expire, retained, score, sha
from .matched_archive import check_timeline, frozen_candidate
from .paired import cells
from .sensitivity import by_snapshot, matched_counts
from .scoreboard_capture import opening_ms, ordinal_status


def _reference(path, key, pin):
    mid, num = key.split("-r")
    data = (path / (mid + ".json")).read_bytes()
    if sha(data) != pin["replay"]:
        raise ValueError("Changed replay " + mid)
    rep = orjson.loads(data)["replayData"]
    (rnd,) = [r for r in rep["rounds"] if r["roundNum"] == int(num)]
    return rep, rnd


def _fit(observation, rnd):
    return observation.match(rnd["freezetimeEndT"], rnd["events"])


def _bind(key, rows, observation, links):
    """Never repair an ordinal by selecting whichever motion scores best."""
    mid, num = key.split("-r")
    number = int(num)
    link = links.get(mid)
    order = inspect_round_order(rows, link["winners"] if link is not None else None)
    if link is not None:
        mapping = link["video_rounds"]
        if not isinstance(mapping, dict):
            raise ValueError("Invalid video round receipt")
        seen = set()
        for entry, recorded in mapping.items():
            match = re.fullmatch(re.escape(mid) + r"-r(\d+)", entry)
            mapped = int(match[1]) if match else None
            if (
                mapped in seen
                or mapped not in order.usable
                or order.shift is None
                or type(recorded) is not int
                or recorded != order.video_round(mapped)
            ):
                raise ValueError("Conflicting video round receipt " + entry)
            seen.add(mapped)
        if (
            link["media_sha256"] != observation.media_sha256
            or order.shift is None
            or (number not in order.usable and key in mapping)
            or (
                number in order.usable
                and (
                    type(mapping.get(key)) is not int
                    or mapping[key] != order.video_round(number)
                )
            )
        ):
            raise ValueError("Conflicting video round receipt " + key)
    if order.shift is None or number not in order.usable:
        return order, None
    return order, order.video_round(number)


def _compatible_origin(check, sync, opening):
    return opening is None or (
        sync is not None
        and check.action_ms is not None
        and abs(sync["offset"] + check.action_ms - opening) <= 1000
    )


def _decide(check, order, peers, *, opening=None):
    if order.shift and check.calibration_delta is None:
        return TimingDecision(None, "unresolved", reason="unconfirmed_round_shift")
    decision = decide_clock(check, peers)
    # A group of mutually consistent banners can all belong to the wrong
    # video time. Compare the induced action origin to the independent HUD.
    if decision.sync and not _compatible_origin(check, decision.sync, opening):
        return TimingDecision(None, "unresolved", reason="scoreboard_time_conflict")
    return decision


def _event_timing(check, decision, opening):
    """The event offset must independently pass the scoreboard check."""
    timing = event_timing(check, decision)
    if timing.source == "countdown" and not _compatible_origin(
        check, {"offset": timing.offset_ms}, opening
    ):
        return EventTiming(
            decision.sync["offset"], "baseline", "scoreboard_time_conflict"
        )
    return timing


def _challenge(rows, order, observation, number, peers, *, opening=None):
    """Hold all video evidence fixed and substitute every other usable round."""
    results = {}
    for n in order.usable:
        if n == number:
            continue
        other = _fit(observation, rows[n - 1])
        # Neither this video nor the replay row being substituted may also
        # contribute a supposedly independent calibration observation.
        others = [
            p
            for p in peers
            if p.round_uid != observation.round_uid
            and not (
                p.round_uid.rpartition("-r")[2].isdigit()
                and int(p.round_uid.rpartition("-r")[2]) == n
            )
        ]
        decision = _decide(other, order, others, opening=opening)
        results[str(n)] = dict(
            feed_fit=other.feed_sync is not None,
            source=decision.source,
            reason=decision.reason,
        )
    return results


def freeze_clocks(
    archive,
    capture,
    references,
    timers,
    freeze,
    scored,
    output,
    *,
    links=None,
    scoreboards=None,
    event_precision=False,
):
    """Calibrate from the frozen video evidence before any position scoring."""
    config = freeze.read_bytes()
    pins = orjson.loads(config)
    baseline = orjson.loads(scored.read_bytes()) if scored is not None else None
    if (
        (baseline is not None and sha(config) != baseline["freeze"])
        or not pins
        or any(not re.fullmatch(r"\d+-m\d+-r\d+", k) for k in pins)
    ):
        raise ValueError("Different frozen prediction set")
    link_data = links.read_bytes() if links else None
    bindings = orjson.loads(link_data) if link_data is not None else {}
    if not isinstance(bindings, dict) or bindings.keys() - {
        k.split("-r")[0] for k in pins
    }:
        raise ValueError("Unknown round binding")
    evidence = {}
    observations = {}
    starts = {}
    ordinal_receipts = {}
    groups = defaultdict(list)
    references_by_map = {}
    hashes = {}
    windows = defaultdict(list)
    ordinals = set()
    for k, pin in pins.items():
        if (
            "done" in pin
            and sha((archive / k / "done.json").read_bytes()) != pin["done"]
        ):
            raise ValueError("Changed capture manifest " + k)
        route, feed, _, raw = _load(archive, capture, k, pin)
        evidence[k] = delay_evidence(raw, feed)
        media = raw["provenance"]["media_sha256"]
        if (
            route["provenance"]["upstream"]["media_sha256"] != media
            or feed["round_uid"] != k
            or pin.get("media", media) != media
        ):
            raise ValueError("Mismatched capture")
        atlas_path = timers / (k.split("-")[0] + ".json")
        payload = atlas_path.read_bytes()
        source = orjson.loads(payload)
        if (
            source["media_sha256"] != media
            or not source["atlas_sha256"]
            or k not in source["rounds"]
        ):
            raise ValueError("No matching timer capture")
        hashes[k] = sha(payload)
        current = source["rounds"][k]
        starts[k] = current["start_ms"]
        mid, num = k.split("-r")
        ordinal = mid, int(num)
        if ordinal in ordinals:
            raise ValueError("Duplicate numeric replay round " + k)
        ordinals.add(ordinal)
        cache_key = mid, pin["replay"]
        if cache_key not in references_by_map:
            rep, _ = _reference(references, k, pin)
            references_by_map[cache_key] = [
                dict(
                    roundNum=r["roundNum"],
                    winner=r.get("winner"),
                    attackerTeam=r.get("attackerTeam"),
                    freezetimeEndT=r.get("freezetimeEndT"),
                    events=[
                        dict(type="kill", targetId=e["targetId"], t=e["t"])
                        for e in r.get("events", ())
                        if e["type"] == "kill"
                    ],
                )
                for r in rep["rounds"]
            ]
            del rep
        observations[k] = observe_clock(
            media_sha256=media,
            round_uid=k,
            readings=current["readings"],
            start_ms=current["start_ms"],
            feed=feed["events"],
            frames=raw["frames"],
            roster=raw.get("roster"),
        )
    delays = calibrate(evidence)
    if baseline is not None and baseline["delays"] != {
        k: asdict(v) for k, v in delays.items()
    }:
        raise ValueError("Video delay mismatch")
    for k, recorded in observations.items():
        media = recorded.media_sha256
        mid, num = k.split("-r")
        cache_key = mid, pins[k]["replay"]
        rows = references_by_map[cache_key]
        observation = replace(recorded, policy=delays[media].policy(media))
        order, video_round = _bind(k, rows, observation, bindings)
        if not 1 <= int(num) <= len(rows):
            raise ValueError("Unknown replay round " + k)
        if scoreboards is not None:
            payload = (scoreboards / (k.split("-")[0] + ".json")).read_bytes()
            scoreboard = orjson.loads(payload)
            status = ordinal_status(scoreboard, k, media, starts[k], video_round)
            ordinal_receipts[k] = dict(
                sha256=sha(payload),
                status=status,
                opening_ms=opening_ms(scoreboard, video_round)
                if status == "verified"
                else None,
            )
        check = _fit(observation, rows[int(num) - 1])
        windows[media].append((*check.video_window, mid, int(num)))
        groups[media, cache_key].append((check, observation, order, video_round))
    for intervals in windows.values():
        last_round = {}
        previous_end = None
        for start, end, mid, number in sorted(intervals):
            if previous_end is not None and start <= previous_end:
                raise ValueError("Overlapping round captures")
            if number <= last_round.get(mid, 0):
                raise ValueError("Non-monotonic video rounds")
            last_round[mid] = number
            previous_end = end
    records = {}
    challenge = Counter()
    for (_, cache_key), group in groups.items():
        peers = [
            check
            for check, _, order, n in group
            if n is not None
            and (
                scoreboards is None
                or ordinal_receipts[check.round_uid]["status"] == "verified"
            )
            and _compatible_origin(
                check,
                check.feed_sync,
                ordinal_receipts.get(check.round_uid, {}).get("opening_ms"),
            )
            and (not order.shift or check.calibration_delta is not None)
        ]
        for row, observation, order, video_round in group:
            status = (
                ordinal_receipts[row.round_uid]["status"]
                if scoreboards is not None
                else None
            )
            opening = ordinal_receipts.get(row.round_uid, {}).get("opening_ms")
            if status in ("ordinal_conflict", "unverified"):
                decision = TimingDecision(
                    None, "unresolved", reason="scoreboard_" + status
                )
            elif video_round is None:
                decision = TimingDecision(
                    None, "unresolved", reason=order.reason or "missing_round_identity"
                )
            else:
                decision = _decide(row, order, peers, opening=opening)
            # A malformed reference has no known negative labels. Report it,
            # without counting arbitrary combinations as verified mismatches.
            cases = {}
            if video_round is not None and status in (None, "verified"):
                cases = _challenge(
                    references_by_map[cache_key],
                    order,
                    observation,
                    int(row.round_uid.split("-r")[1]),
                    peers,
                    opening=opening,
                )
                challenge.update(
                    tested=len(cases),
                    feed_fits=sum(rr["feed_fit"] for rr in cases.values()),
                    accepted=sum(rr["source"] != "unresolved" for rr in cases.values()),
                )
            else:
                challenge["unbound_rounds"] += 1
            records[row.round_uid] = dict(
                check=asdict(row),
                decision=asdict(decision),
                delta=row.calibration_delta,
                video_round=video_round,
                round_shift=order.shift,
                mismatches=cases,
            )
            if event_precision:
                records[row.round_uid]["event_timing"] = asdict(
                    _event_timing(row, decision, opening)
                )
    result = dict(
        freeze=sha(config),
        timers=hashes,
        links_sha256=sha(link_data) if link_data is not None else None,
        challenge=challenge,
        rounds=records,
    )
    if scoreboards is not None:
        result["scoreboards"] = ordinal_receipts
    publish(output, orjson.dumps(result))


def evaluate(archive, capture, references, predictions, freeze, clocks, output):
    config = freeze.read_bytes()
    pins = orjson.loads(config)
    data = clocks.read_bytes()
    frozen = orjson.loads(data)
    if sha(config) != frozen["freeze"] or pins.keys() != frozen["rounds"].keys():
        raise ValueError("Unmatched clock receipt")
    totals = Counter()
    records = {}
    for k, record in frozen["rounds"].items():
        check = record["check"]
        decision = record["decision"]
        totals["rounds"] += 1
        totals[decision["source"]] += 1
        totals["timer_fits"] += int(check["timer"]["origin_ms"] is not None)
        if decision["source"] == "feed":
            continue
        result = dict(decision=decision, previous=check["feed_sync"])
        records[k] = result
        # A rejected feed clock can remove an entire previously scored round.
        if not decision["sync"] and not check["feed_sync"]:
            continue
        pin = pins[k]
        base, _, _, _ = _load(archive, capture, k, pin)
        trial = frozen_candidate(predictions, k, pin, base)
        check_timeline(k, base, trial)
        expire(base, retained(base))
        if trial is not base:
            expire(trial, retained(trial))
        rep, rnd = _reference(references, k, pin)

        def samples(route, clock):
            early, main = cells(rep, rnd, route, clock, 0)
            return early + main

        before = samples(base, decision["sync"])
        after = samples(trial, decision["sync"])
        result["positions"] = score(before, after)[0]
        prior = by_snapshot(samples(trial, check["feed_sync"]))
        updated = by_snapshot(after)
        result["clock_comparison"] = matched_counts(
            dict(prior=prior, updated=updated), "prior"
        )
        result["added"] = len(updated.keys() - prior.keys())
        result["removed"] = len(prior.keys() - updated.keys())
        totals.update({("fallback_" + k): v for k, v in result["positions"].items()})
        totals.update(added=result["added"], removed=result["removed"])
    publish(
        output,
        orjson.dumps(
            dict(
                freeze=sha(config),
                decisions=sha(data),
                counts=totals,
                rounds=records,
            ),
            option=orjson.OPT_INDENT_2,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-precision",
        action="store_true",
        help="Record an independent HUD offset for replay events",
    )
    parser.add_argument(
        "--links", type=Path, help="Checked scoreboard and video ordinals"
    )
    for name in (
        "archive",
        "capture",
        "references",
        "timers",
        "predictions",
        "freeze",
        "scored",
        "clocks",
        "output",
    ):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    freeze_clocks(
        a.archive,
        a.capture,
        a.references,
        a.timers,
        a.freeze,
        a.scored,
        a.clocks,
        links=a.links,
        event_precision=a.event_precision,
    )
    evaluate(
        a.archive, a.capture, a.references, a.predictions, a.freeze, a.clocks, a.output
    )
