"""Separate HUD event timing from the sampling delay of RIB positions.

Only timestamps and actor identities enter the estimators. Neither estimator
creates an alignment for a round rejected by the caller.
"""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

from .alignment import valid_minimap_frame
from .trajectory_clock import MAX_FRAME_ERROR_MS, RoundClock, _finite


@dataclass(frozen=True)
class SnapshotTiming:
    baseline: dict | None
    reason: str
    shift_ms: float = 0
    witnesses: int = 0
    lower_ms: float | None = None
    upper_ms: float | None = None
    first_snapshot_ms: float | None = None


def snapshot_support(events):
    """Collect the round reset and independent disappearance intervals."""
    deaths = defaultdict(list)
    last = {}
    ticks = defaultdict(set)
    for event in events:
        kind = event["type"]
        if kind == "kill":
            deaths[str(event["targetId"])].append(_finite(event["t"]))
        elif kind == "snapshot":
            uid = str(event["actorId"])
            t = _finite(event["t"])
            last[uid] = max(last.get(uid, t), t)
            ticks[t].add(uid)
    times = sorted(ticks)
    bounds = []
    unique = {uid: ks[0] for uid, ks in deaths.items() if len(ks) == 1}
    for uid, death in unique.items():
        if uid not in last:
            continue
        t = last[uid]
        i = bisect_right(times, t)
        if i == len(times) or not 800 <= times[i] - t <= 1200:
            continue
        bounds.append((t - death, times[i] - death))
    return times, len(ticks[times[0]]) if times else 0, bounds, unique


def snapshot_timing(round_number, events, sync, *, latency_ms):
    """Advance only demonstrably late snapshots on an existing feed clock.

    If a victim appears at S but is gone at the next tick T, the apparent
    snapshot delay is bounded by S - death and T - death. Use the intersection
    across distinct victims. The first snapshot is a consistency check only.
    """
    if sync is None:
        return SnapshotTiming(None, "unresolved")
    if _finite(latency_ms) < 0:
        raise ValueError("Negative feed latency")
    if type(round_number) is not int or round_number < 1:
        raise ValueError("Expected a one-based round number")
    if round_number == 1:
        # The opening snapshot of a map often follows the regular 1 Hz
        # cadence rather than the short pair seen at round resets.
        return SnapshotTiming(sync, "opening_round")
    times, first_count, bounds, _ = snapshot_support(events)
    if (
        len(times) < 3
        or not 0 <= times[0] <= 700
        or times[1] - times[0] > 800
        or first_count < 5
    ):
        return SnapshotTiming(sync, "no_reset_pair")
    if len(bounds) < 4:
        return SnapshotTiming(
            sync,
            "insufficient_deaths",
            witnesses=len(bounds),
            first_snapshot_ms=times[0],
        )
    lower = max(x for x, _ in bounds)
    upper = min(y for _, y in bounds)
    evidence = dict(
        witnesses=len(bounds),
        lower_ms=lower,
        upper_ms=upper,
        first_snapshot_ms=times[0],
    )
    if lower > upper or not lower - 20 <= times[0] <= upper + 20:
        return SnapshotTiming(sync, "inconsistent_bounds", **evidence)
    if not 200 <= lower <= 600 or upper > 1000:
        return SnapshotTiming(sync, "no_confirmed_late_sampling", **evidence)
    # The original offset already subtracts latency_ms. Allow 200 ms for
    # feed presentation and detection, and never apply that delay twice.
    delta = min(0, latency_ms - (200 + lower))
    if not delta:
        return SnapshotTiming(sync, "already_compensated", **evidence)
    return SnapshotTiming(sync, "late_snapshots", shift_ms=delta, **evidence)


@dataclass(frozen=True)
class EventTiming:
    offset_ms: float | None
    source: str
    reason: str | None = None


def event_timing(check, decision):
    """Map RIB events to the broadcast HUD, independent of snapshot sampling."""
    if decision.sync is None:
        return EventTiming(None, "unresolved", decision.reason)
    timer = check.timer
    if (
        decision.source == "feed"
        and check.feed_sync == decision.sync
        and check.conflict is None
        and not check.blocked
        and check.action_ms is not None
        and timer.origin_ms is not None
        and check.feed_sync["last"] - check.feed_sync["first"] >= 2000
        and timer.reason is None
        and len(timer.transitions) >= 8
        and timer.mad_ms is not None
        and timer.mad_ms <= 20
        and timer.max_error_ms is not None
        and timer.max_error_ms <= 75
    ):
        return EventTiming(timer.origin_ms - check.action_ms, "countdown")
    return EventTiming(decision.sync["offset"], "baseline", "uncorroborated_countdown")


def _state(frame):
    return valid_minimap_frame(frame), tuple(
        (
            p["player_uid"],
            p["life_state"],
            p.get("life_segment_id"),
            p.get("position_source") is None,
        )
        for p in frame["players"]
    )


def snapshot_boundaries(index):
    """Freeze discontinuities once on the untreated video timeline."""
    if not index.times:
        return ()
    times = index.times
    boundaries = {times[0], times[-1]}
    previous = _state(index.frames[0])
    for i, frame in enumerate(index.frames[1:], 1):
        state = _state(frame)
        if (
            times[i] - times[i - 1] > 120
            or previous != state
            or any(
                p.get("break_before") or p.get("boundary_reason")
                for p in frame["players"]
            )
        ):
            boundaries.update(times[i - 1 : i + 1])
        previous = state
    return tuple(sorted(boundaries))


@dataclass(frozen=True)
class SnapshotClock:
    """Apply a shared monotone correction inside continuous video segments."""

    base: RoundClock
    shift_ms: float
    boundaries: tuple

    def contains(self, rib_ms):
        return self.base.contains(rib_ms)

    def video_ms(self, rib_ms):
        pts = self.base.video_ms(rib_ms)
        edges = self.boundaries
        i = bisect_right(edges, pts)
        if not i or i == len(edges):
            return pts
        distance = min(pts - edges[i - 1], edges[i] - pts)
        # Keep the nearest-frame tolerance at either edge. The ramp limits
        # the correction's slope to 1/2, so samples cannot change order.
        width = max(500, 2 * abs(self.shift_ms))
        weight = min(1, max(0, (distance - MAX_FRAME_ERROR_MS) / width))
        return pts + weight * self.shift_ms
