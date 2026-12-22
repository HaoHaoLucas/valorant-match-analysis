"""Offline snapshot timing from raw portrait losses paired with replay deaths."""

from collections import Counter
from dataclasses import dataclass
from math import copysign
from statistics import median

from .trajectory_precision_clock import snapshot_support


@dataclass(frozen=True)
class PortraitTiming:
    shift_ms: float
    reason: str
    phase_ms: float | None = None
    portrait_offset_ms: float | None = None
    support: int = 0


def zero_reset_profile(rounds):
    """Identify repeated zero-time resets by cadence alone, independent of region."""
    starts = {}
    for rnd in rounds:
        n = rnd["roundNum"]
        if n <= 1:
            continue
        first = min(
            (e["t"] for e in rnd.get("events", ()) if e["type"] == "snapshot"),
            default=None,
        )
        if first is not None:
            if n in starts:
                return False
            starts[n] = first
    count = sum(t == 0 for t in starts.values())
    return count >= 3 and 3 * count >= len(starts)


def _reset_phase(number, first, bounds):
    # Empirical offsets in ms for streams with repeated zero-time resets.
    # A positive opening timestamp can be a real sample or a delayed reset.
    if number == 1:
        options = [95] if 500 <= first <= 600 else []
    elif first == 0:
        options = [-20]
    elif 150 <= first <= 500:
        options = [-20, first - 20]
    else:
        return None
    lo = max(a for a, _ in bounds)
    hi = min(b for _, b in bounds)
    if not -1100 <= lo <= hi <= 1100:
        return None
    supported = [v for v in options if lo - 15 <= v <= hi + 15]
    return supported[0] if len(supported) == 1 else None


def _portrait_offset(deaths, fit, gaps, *, allow_pair):
    # Match by victim and retain only anchors in the existing feed fit.
    # Subtracting the per-victim gap cancels that banner's OCR polling delay.
    ids = [v.player_uid.rsplit("-", 1)[-1] for v in gaps]
    counts = Counter(ids)
    points = []
    for pid, vote in zip(ids, gaps):
        t = deaths.get(pid)
        if counts[pid] == 1 and (t, vote.video_ms) in fit.inliers:
            points.append((t, vote.video_ms - vote.gap_ms - t))
    n = len(points)
    if n < 2:
        return None, n
    center = median(x for _, x in points)
    good = [(t, x) for t, x in points if abs(x - center) <= 100]
    if n == 2:
        if not allow_pair or abs(points[0][1] - points[1][1]) > 50:
            return None, n
    elif (
        len(good) < 3
        or 2 * len(good) <= n
        or median(abs(x - center) for _, x in points) > 60
    ):
        return None, len(good)
    if max(t for t, _ in good) - min(t for t, _ in good) < 2000:
        return None, len(good)
    return median(x for _, x in good), len(good)


def portrait_timing(replay, rnd, fit, timing, gaps):
    """Refine an accepted feed clock, preserving any existing late-sample shift."""
    if timing.baseline != fit.sync():
        raise ValueError("Snapshot timing and feed fit disagree")
    if timing.baseline is None or timing.shift_ms:
        return PortraitTiming(timing.shift_ms, timing.reason)
    times, first_count, bounds, deaths = snapshot_support(rnd["events"])
    if not times or first_count < 5 or len(bounds) < 4:
        return PortraitTiming(0, "insufficient_reset_evidence")
    reset = zero_reset_profile(replay["rounds"])
    if reset:
        phase = _reset_phase(rnd["roundNum"], times[0], bounds)
    elif timing.reason == "no_confirmed_late_sampling" and timing.lower_ms > 20:
        phase = times[0]
    else:
        phase = None
    if phase is None:
        return PortraitTiming(0, "unconfirmed_phase")
    offset, support = _portrait_offset(deaths, fit, gaps, allow_pair=reset)
    if offset is None:
        return PortraitTiming(0, "weak_portrait_support", phase, None, support)
    delta = offset - phase - timing.baseline["offset"]
    # Leave 25 ms for detector quantization. Away from repeated zero resets,
    # require a discrepancy of at least one 100 ms detector period.
    if abs(delta) <= 25 or (not reset and abs(delta) < 100):
        return PortraitTiming(0, "within_tolerance", phase, offset, support)
    shift = delta - copysign(25, delta)
    return PortraitTiming(
        shift, "zero_reset" if reset else "regular_reset", phase, offset, support
    )
