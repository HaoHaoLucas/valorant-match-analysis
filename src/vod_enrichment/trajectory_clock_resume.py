"""Observe an independent action countdown after a long broadcast interruption."""

from dataclasses import dataclass
from itertools import pairwise

from .alignment import nonlive_frame, valid_minimap_frame
from .trajectory_clock import FrameIndex, _finite
from .trajectory_countdown import ObservedClock, _outages, observe_clock


@dataclass(frozen=True)
class ResumedClock:
    observed: ObservedClock
    phase_ms: int
    begin_ms: float
    last_action_ms: float
    seconds: tuple[tuple[int, float, float, int], ...]


def resume_window(original):
    """Choose once from video coverage, without searching for aligned deaths."""
    end = original.video_window[1]
    for start, stop in original.outages:
        if stop - start >= 1500 and end - stop >= 6000:
            # Request enough native frames to check the last banner. No part
            # of a later death can extend a suffix beyond the measured clock.
            last = max((t for _, t in original.appearances), default=stop)
            return stop + 500, min(max(stop + 16500, last + 1000), stop + 100500, end)
    return None


def _plateaus(index, readings, begin, limit):
    if not readings or not 0 <= _finite(readings[0][0]) - begin + 0.001 <= 75.001:
        return None
    previous = None
    stable = []
    valid = []
    for t, digit in readings:
        _finite(t)
        if previous is not None and not 0 < t - previous <= 100:
            return None
        previous = t
        frame = index.native_frame(t)
        if t > limit + 0.001 or frame is None or abs(t - frame["video_ms"]) > 0.01:
            return None
        if nonlive_frame(frame) or not valid_minimap_frame(frame) or frame.get("cut"):
            return None
        valid.append((t, digit))
        if digit is None:
            continue
        if type(digit) is not int or not 0 <= digit < 600:
            return None
        # Four red digits flicker as the hundredths change. They can extend
        # an already fitted clock, never provide the opening fit by themselves.
        max_gap = 200 if digit < 15 else 80
        if stable and stable[-1][0] == digit and t - stable[-1][2] <= max_gap:
            stable[-1][2] = t
            stable[-1][3] += 1
        else:
            stable.append([digit, t, t, 1])
    if previous < limit - 100:
        return None
    return valid, [
        p for p in stable if p[3] >= (6 if p[0] < 15 else 3) and p[2] - p[1] >= 120
    ]


def observe_resumption(original, frames, readings):
    """Rebase the first reliable timer tick to reuse the opening clock tests.

    A jump to another countdown ends support at the last old-phase frame.
    A banner arriving shortly afterwards may still confirm an earlier event.
    """
    interval = resume_window(original)
    if interval is None:
        return None
    begin, limit = interval
    index = FrameIndex(frames)
    if (
        any(f["round_uid"] != original.round_uid for f in frames)
        or (index.times[0], index.times[-1]) != original.video_window
        or _outages(index) != original.outages
    ):
        raise ValueError("Mismatched original observer timeline")
    result = _plateaus(index, readings, begin, limit)
    if result is None:
        return None
    valid, stable = result
    if len(stable) < 8:
        return None
    first, second = stable[:2]
    if (
        not 10 <= second[0] < first[0] <= 99
        or second[0] + 1 != first[0]
        or second[1] - first[2] > 75
        or second[1] - begin > 2000
    ):
        return None
    phase = 99 - second[0]
    # Stop at the first jump, freeze, missing interval or phase change.
    # A new stable run is never used to resume a second time.
    origin = original.timer.origin_ms
    if origin is None:
        return None
    witnessed = []
    for digit, first_pts, last_pts, count in stable:
        expected = origin + (99 - digit) * 1000
        if (
            first_pts < expected - 150
            or last_pts > expected + 1150
            or (
                witnessed
                and (
                    first_pts - witnessed[-1][2] > 250
                    or witnessed[-1][0] - digit not in (0, 1)
                )
            )
        ):
            break
        witnessed.append((digit, first_pts, last_pts, count))
    if len(witnessed) < 8:
        return None
    last = witnessed[-1][2]
    end = min(limit, last + 1000)
    native = [f for f in frames if begin <= f["video_ms"] <= end]
    if (
        not native
        or any(
            nonlive_frame(f) or not valid_minimap_frame(f) or f.get("cut")
            for f in native
        )
        or any(
            not 0 < b["video_ms"] - a["video_ms"] <= 100 for a, b in pairwise(native)
        )
    ):
        return None
    # Do not discard inconvenient later banners. An unexplained appearance
    # after the phase boundary invalidates the suffix.
    late = [
        dict(player_uid=uid, video_ms=t)
        for uid, t in original.appearances
        if t >= begin
    ]
    if not late or any(not second[1] <= e["video_ms"] <= end for e in late):
        return None
    digits = [
        # Only the regular white display may establish a phase. Red decimal
        # observations can support the end but cannot seed a new clock.
        (t, None if d is None or d < 15 or d + phase >= 600 else d + phase)
        for t, d in valid
        if begin <= t <= last
    ]
    observed = observe_clock(
        media_sha256=original.media_sha256,
        round_uid=original.round_uid,
        policy=original.policy,
        readings=digits,
        start_ms=second[1],
        feed=late,
        frames=native,
    )
    if observed.timer.origin_ms is None or observed.outages or observed.blocked_pts:
        return None
    if (
        original.timer.origin_ms is None
        or abs(observed.timer.origin_ms - 1000 * phase - original.timer.origin_ms) > 100
    ):
        return None
    return ResumedClock(observed, phase * 1000, begin, last, tuple(witnessed))
