"""Bind original replay events to a frozen, countdown-checked video grid."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_banner_clock import banner_evidence, fit_banner_clock
from src.vod_enrichment.trajectory_clock import (
    MAX_FRAME_ERROR_MS,
    FrameIndex,
    RoundClock,
    _finite,
)
from src.vod_enrichment.trajectory_countdown import observe_clock
from src.vod_enrichment.trajectory_precision_clock import (
    SnapshotClock,
    snapshot_boundaries,
)

from .clock_audit import _snapshot_corrections


def check_frozen_route(route, routes_sha256):
    """Check the untouched compact V2 export before using its breakpoints."""
    provenance = route["provenance"]
    if (
        route.get("mode") != "video_only"
        or provenance.get("engine") != "v2_offline_assignment"
        or provenance.get("video_recovery", {}).get("pipeline") != "v2"
    ):
        raise ValueError("Expected the original video-only V2 route")
    # Same wire format as trajectory_route_export.compact_json. Checking the
    # input object also catches changes made after the file was loaded.
    data = json.dumps(route, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if sha256(data.encode("utf-8")).hexdigest() != routes_sha256:
        raise ValueError("Unmatched frozen V2 route")


def snapshot_windows(frames, rnd, sync, shift_ms, *, raw=None):
    """One row per action-phase tick. Keep rejected ticks and original indices.

    The pre-anchor portion is reported separately. There is no extrapolation
    beyond the final anchor, no synthetic player position and no second search
    when the nearest decoded frame is hidden. For supervision, require the
    original visibility as well as the frozen route. A recovered route through
    a picture cut is not independent evidence for a new visual label.
    """
    index = FrameIndex(frames)
    replays = ()
    if raw is not None:
        original = {f["video_ms"]: f for f in raw["frames"]}
        if len(original) != len(raw["frames"]) or tuple(original) != index.times:
            raise ValueError("Unmatched native timeline")
        roster = {p["player_uid"].rsplit("-", 1)[-1] for p in raw["roster"]}
        replays = raw.get("broadcast_replay_intervals_ms", ())
        if any(_finite(start) >= _finite(end) for start, end in replays):
            raise ValueError("Invalid broadcast replay interval")
    anchored = RoundClock.from_sync(sync)
    clock = SnapshotClock(
        RoundClock.from_sync(sync, first=0),
        _finite(shift_ms),
        snapshot_boundaries(index),
    )
    start = _finite(rnd["freezetimeEndT"])
    groups = defaultdict(dict)
    for i, event in enumerate(rnd["events"]):
        if event["type"] != "snapshot" or _finite(event["t"]) < start:
            continue
        actors = groups[event["t"]]
        pid = str(event["actorId"])
        if raw is not None and pid not in roster:
            raise ValueError("Snapshot actor not in the round roster")
        if pid in actors:
            raise ValueError("Duplicate snapshot for one player and timestamp")
        actors[pid] = i

    for t, actors in sorted(groups.items()):
        row = dict(
            t=t,
            event_indices=list(actors.values()),
            strict=anchored.contains(t),
            target_ms=None,
            pts=None,
            bracket_ms=None,
            dt=None,
            timing_uncertainty_ms=None,
            view_valid=False,
            reason=None,
        )
        if not clock.contains(t):
            yield dict(row, reason="outside_clock")
            continue
        target = clock.video_ms(t)
        row["target_ms"] = target
        i = bisect_left(index.times, target)
        if i == 0 and len(index.times) > 1 and target == index.times[0]:
            row["bracket_ms"] = index.times[:2]
        elif 0 < i < len(index.times):
            row["bracket_ms"] = index.times[i - 1 : i + 1]
        frame = index.native_frame(target)
        if frame is None:
            yield dict(row, reason="missing_native_frame")
            continue
        pts = frame["video_ms"]
        row.update(pts=pts, dt=pts - target)
        bracket = row["bracket_ms"]
        if bracket is None:
            yield dict(row, reason="missing_native_bracket")
        elif bracket[1] - bracket[0] > 2 * MAX_FRAME_ERROR_MS:
            yield dict(row, reason="native_frame_gap")
        elif any(a <= max(pts, target) and min(pts, target) < b for a, b in replays):
            yield dict(row, reason="broadcast_replay")
        elif not valid_minimap_frame(frame) or (
            raw is not None and not valid_minimap_frame(original[pts])
        ):
            yield dict(row, reason="hidden_minimap")
        else:
            yield dict(row, view_valid=True)


def _event_times(replay, number):
    """Remove coordinates before matching or computing snapshot phase."""
    fields = ("type", "t", "actorId", "targetId")
    rounds = [
        dict(
            roundNum=r["roundNum"],
            freezetimeEndT=r.get("freezetimeEndT"),
            events=[{k: e[k] for k in fields if k in e} for e in r.get("events", ())],
        )
        for r in replay["rounds"]
    ]
    (rnd,) = (r for r in rounds if r["roundNum"] == number)
    return dict(rounds=rounds), rnd


def align_banner_snapshots(
    raw,
    route,
    replay,
    episodes,
    countdown,
    *,
    baseline_receipt,
    reference_map_id,
    policy,
    phase_latency_ms,
):
    """Freeze one alignment for all treatments using the untreated V2 grid.

    Supply the original V2 receipt from the frozen capture, the video-only
    episodes, a separately captured countdown and the policy calibrated on
    other series. The original snapshot phase budget is
    distinct from the measured delay between game events and banner onsets.
    """
    evidence = banner_evidence(raw, episodes)
    key = evidence.round_uid
    frames = route["frames"]
    if (
        baseline_receipt.get("pipeline") != "v2"
        or baseline_receipt["round_uid"] != key
        or baseline_receipt["media_sha256"] != evidence.media_sha256
        or reference_map_id != raw["map_uid"]
        or route["provenance"]["upstream"] != raw["provenance"]
        or any(raw[k] != route[k] for k in ("map_uid", "asset_id", "roster"))
        or len(frames) != len(raw["frames"])
        or any(
            f["round_uid"] != key or f["video_ms"] != g["video_ms"]
            for f, g in zip(frames, raw["frames"])
        )
        or countdown["round_uid"] != key
        or countdown["media_sha256"] != evidence.media_sha256
        or set(replay["roster"])
        != {p["player_uid"].rsplit("-", 1)[-1] for p in raw["roster"]}
    ):
        raise ValueError("Unmatched replay, video grid or countdown")
    check_frozen_route(route, baseline_receipt["routes_sha256"])
    feed = evidence.feed
    replays = raw.get("broadcast_replay_intervals_ms", ())
    # The countdown starts before the first minimap frame. An explicit
    # replay veto applies to that preroll as well as to the live grid.
    readings = (
        (t, None if any(a <= t < b for a, b in replays) else digit)
        for t, digit in countdown["readings"]
    )
    observed = observe_clock(
        media_sha256=evidence.media_sha256,
        round_uid=key,
        start_ms=countdown["start_ms"],
        readings=readings,
        feed=feed["events"],
        frames=raw["frames"],
        policy=policy,
        roster=raw["roster"],
        timer_preroll=True,
    )
    slim, rnd = _event_times(replay, int(key.rpartition("-r")[2]))
    result = fit_banner_clock(rnd["events"], evidence, policy)
    fit = result.guarded_fit(rnd["freezetimeEndT"], observed)
    receipt = dict(
        round_uid=key,
        media_sha256=evidence.media_sha256,
        routes_sha256=baseline_receipt["routes_sha256"],
        audit=fit.audit(),
        sync=fit.sync(),
        rejected=result.rejected,
        timer=asdict(observed.timer),
        phase_latency_ms=phase_latency_ms,
        windows=[],
    )
    if fit.reason:
        return receipt

    corrections, _, shift = _snapshot_corrections(
        slim,
        rnd,
        frames,
        feed["events"],
        fit,
        phase_latency_ms=phase_latency_ms,
        gaps=None,
        witness_capture=(raw, feed),
        calibrate=True,
    )
    receipt.update(
        corrections=corrections,
        shift_ms=shift,
        windows=list(snapshot_windows(frames, rnd, fit.sync(), shift, raw=raw)),
    )
    return receipt
