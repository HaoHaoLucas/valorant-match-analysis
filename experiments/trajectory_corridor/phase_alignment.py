"""Opt-in offline snapshot timing on top of an accepted feed and life timeline."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_clock import (
    MAX_ANCHOR_RESIDUAL_MS,
    MAX_FRAME_ERROR_MS,
    FrameIndex,
    _finite,
)
from src.vod_enrichment.trajectory_countdown import CountdownFit
from src.vod_enrichment.trajectory_precision_clock import (
    SnapshotClock,
    snapshot_boundaries,
    snapshot_support,
)
from src.vod_enrichment.trajectory_snapshot_phase import _reset_phase

from . import phase_motion


@dataclass(frozen=True)
class PhaseClock:
    """Only the listed snapshot queries change. Retain the original event clock."""

    baseline: SnapshotClock
    target_shift_ms: float
    reason: str
    ticks: tuple[float, ...]
    native_ms: tuple[float, ...]

    def contains(self, rib_ms):
        return self.baseline.contains(rib_ms)

    def video_ms(self, rib_ms):
        i = bisect_left(self.ticks, _finite(rib_ms))
        if i < len(self.ticks) and self.ticks[i] == rib_ms:
            return self.native_ms[i]
        return self.baseline.video_ms(rib_ms)


def _timer_offset(index, clock, countdown, action):
    if (
        countdown is None
        or countdown.reason is not None
        or countdown.origin_ms is None
        or len(countdown.transitions) < 8
        or countdown.mad_ms is None
        or countdown.max_error_ms is None
        or not 0 <= _finite(countdown.mad_ms) <= 20
        or not 0 <= _finite(countdown.max_error_ms) <= MAX_FRAME_ERROR_MS
        or action is None
    ):
        return None
    # Freeze the estimate before any artificial timeline perturbation.
    base = clock.base.feed_offset_ms - clock.base.latency_ms
    origin = _finite(countdown.origin_ms)
    offset = origin - _finite(action) - base
    if abs(offset) > MAX_ANCHOR_RESIDUAL_MS:
        return None
    errors = []
    previous = None
    for edge in countdown.transitions:
        a, b = _finite(edge.last_old_ms), _finite(edge.first_new_ms)
        if (
            type(edge.seconds) is not int
            or not 80 <= edge.seconds <= 98
            or not 0 < b - a <= MAX_FRAME_ERROR_MS
            or previous is not None
            and (previous.seconds <= edge.seconds or previous.first_new_ms >= a)
        ):
            return None
        # Timer observations and the minimap index can round native PTS differently.
        for t in (a, b):
            f = index.native_frame(t)
            if f is None or abs(f["video_ms"] - t) > 1:
                return None
        errors.append(abs(edge.origin_ms - origin))
        previous = edge
    if (
        countdown.transitions[0].seconds < 97
        or abs(median(edge.origin_ms for edge in countdown.transitions) - origin) > 1
        or median(errors) > 20
        or max(errors) > MAX_FRAME_ERROR_MS
    ):
        return None
    return offset


def _phase(number, times, first_count, bounds):
    if len(times) < 2 or first_count < 5 or len(bounds) < 4:
        return None
    lo = max(a for a, _ in bounds)
    hi = min(b for _, b in bounds)
    if not -1100 <= lo <= hi <= 1100:
        return None
    start = times[0]
    if number == 1:
        return _reset_phase(number, start, bounds)
    if not lo - 20 <= start <= hi + 20:
        return None
    # A positive initial tick can also describe ordinary play. Require a
    # shortened first interval and independent evidence excluding phase zero.
    if start == 0 or (150 <= start <= 500 and times[1] - start <= 800 and lo > 20):
        return start
    return None


def _reserved(player):
    return (
        protected_player(player)
        or player.get("identity_conflict")
        or player.get("rejected_observation_ids")
    )


def _check_round(frames, round_number=None):
    """A clock may use an unlabelled grid or a single identified round."""
    if not frames:
        return
    uid = frames[0].get("round_uid")
    if any(frame.get("round_uid") != uid for frame in frames):
        raise ValueError("Multiple rounds in phase grid")
    if uid is None:
        return
    if not isinstance(uid, str) or not uid.strip():
        raise ValueError("Invalid round identifier in phase grid")
    _, marker, number = uid.rpartition("-r")
    if (
        round_number is not None
        and marker
        and number.isascii()
        and number.isdecimal()
        and int(number) != round_number
    ):
        raise ValueError("Mismatched round number in phase grid")


def protected_times(raw, route, *, previous=None):
    """Protect the entire frame when any player's time is already committed."""
    if (
        raw["provenance"] != route["provenance"]["upstream"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or route["provenance"].get("matched_replay_positions_used")
    ):
        raise ValueError("Unmatched phase capture")
    _check_round(raw["frames"])
    result = set()
    for a, b in zip(raw["frames"], route["frames"], strict=True):
        if (
            a["video_ms"] != b["video_ms"]
            or a.get("round_uid") is None
            or a["round_uid"] != b.get("round_uid")
        ):
            raise ValueError("Mismatched phase grid")
        if any(_reserved(p) for f in (a, b) for p in f["players"]):
            result.add(b["video_ms"])
    if previous is not None:
        result.update(p["video_ms"] for w in previous["accepted"] for p in w["points"])
        result.update(c["video_ms"] for c in previous.get("invalidated_positions", ()))
    return frozenset(result)


def _trusted(frame, protected):
    if not valid_minimap_frame(frame) or frame["video_ms"] in protected:
        return False
    present = False
    for p in frame["players"]:
        if _reserved(p):
            return False
        if p["life_state"] == "dead" or p.get("position_source") is None:
            continue
        present = True
        if p.get("identity_status") != "assigned" or p["position_source"] not in (
            "observed",
            "interpolated",
            "tracked",
        ):
            return False
    return present


def motion_support(index, raw, route, *, previous=None):
    """Freeze native video checks once, before testing alternative clocks."""
    reserved = protected_times(raw, route, previous=previous)
    return phase_motion.prepare(index, raw, route, reserved)


def _candidate(index, clock, t, old, target, protected):
    times = index.times
    i = bisect_left(times, old)
    edge = bisect_left(clock.boundaries, old)
    if (
        edge == 0
        or edge == len(clock.boundaries)
        or clock.boundaries[edge] == old
        or not _trusted(index.frames[i], protected)
    ):
        return old
    # Split the correction equally between the existing tapered clock and
    # the full phase target. Clamp on actual frames in the same segment.
    goal = (clock.video_ms(t) + (clock.base.video_ms(t) + target)) / 2
    step = 1 if goal > old else -1
    stop = clock.boundaries[edge if step == 1 else edge - 1]
    while times[i] != stop and step * (goal - times[i]) > 0:
        j = i + step
        if abs(times[j] - old) > MAX_FRAME_ERROR_MS or not _trusted(
            index.frames[j], protected
        ):
            return times[i]
        if step * (times[j] - goal) >= 0:
            # Delegate the native midpoint and tie rule to the shared index.
            return index.nearest(goal)["video_ms"]
        i = j
    return times[i]


def align_phase(
    index: FrameIndex,
    baseline: SnapshotClock,
    *,
    events,
    round_number,
    action_ms,
    countdown: CountdownFit | None = None,
    protected_pts=(),
    motion: phase_motion.MotionSupport | None = None,
) -> PhaseClock:
    """Return a separate snapshot clock. Use the original index including cuts.

    Only event types, actor/victim IDs and timestamps are read from the replay.
    A weak timer retains the accepted shift as the phase target. A rejected
    round, missing frame or unobserved actor gains no new coverage.
    """
    if type(round_number) is not int or round_number < 1:
        raise ValueError("Expected a positive round number")
    if not isinstance(baseline, SnapshotClock):
        raise ValueError("Expected an accepted snapshot clock")
    _check_round(index.frames, round_number)
    if baseline.boundaries != snapshot_boundaries(index):
        raise ValueError("Snapshot boundaries must match the original frame index")
    protected = frozenset(_finite(t) for t in protected_pts)
    if motion is not None:
        if motion.index is not index:
            raise ValueError("Motion evidence must match the original frame index")
        protected |= motion.protected
    if not protected.issubset(index.times):
        raise ValueError("Protected timestamps must be native frames")
    times, first_count, bounds, _ = snapshot_support(events)
    target = _finite(baseline.shift_ms)
    reason = "accepted_shift"
    timer = _timer_offset(index, baseline, countdown, action_ms)
    if timer is not None:
        phase = _phase(round_number, times, first_count, bounds)
        if phase is not None:
            target = timer - phase
            reason = "countdown"
    old = {}
    for t in times:
        if baseline.contains(t):
            frame = index.nearest(baseline.video_ms(t))
            if frame is not None:
                old[t] = frame["video_ms"]
    # Suppress both changes if the two possible native windows could overlap.
    dense = {
        t
        for a, b in pairwise(old)
        if old[b] - old[a] <= 2 * MAX_FRAME_ERROR_MS
        for t in (a, b)
    }
    edits = {}
    for t, pts in old.items():
        if t not in dense:
            new = _candidate(index, baseline, t, pts, target, protected)
            if motion is not None:
                new = motion.refine(
                    pts, baseline.base.video_ms(t) + target, new, protected
                )
            if new != pts:
                edits[t] = new
    return PhaseClock(baseline, target, reason, tuple(edits), tuple(edits.values()))
