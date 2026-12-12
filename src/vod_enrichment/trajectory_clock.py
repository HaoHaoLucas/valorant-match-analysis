"""Offline round clocks. The fit reads kill identities and timestamps only."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import median

from .alignment import valid_minimap_frame

MAX_FRAME_ERROR_MS = 75
MAX_ANCHOR_RESIDUAL_MS = 500


def _finite(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError("Expected finite milliseconds")
    return value


@dataclass(frozen=True)
class RoundClock:
    """RIB round time to minimap PTS. Positive feed latency samples earlier."""

    feed_offset_ms: float
    first: float
    last: float
    latency_ms: float = 0
    shift_ms: float = 0

    def __post_init__(self):
        for v in (
            self.feed_offset_ms,
            self.first,
            self.last,
            self.latency_ms,
            self.shift_ms,
        ):
            _finite(v)
        if self.first > self.last or self.latency_ms < 0:
            raise ValueError("Invalid anchor interval or negative latency")
        _finite(self.offset)

    @property
    def offset(self):
        return self.feed_offset_ms - self.latency_ms + self.shift_ms

    def video_ms(self, rib_ms):
        return _finite(rib_ms) + self.offset

    def rib_ms(self, pts):
        return _finite(pts) - self.offset

    def contains(self, rib_ms):
        return self.first <= rib_ms <= self.last

    @classmethod
    def from_sync(cls, sync, *, shift_ms=0, first=None):
        """Archived offsets already include any configured latency."""
        start = sync["first"] if first is None else first
        return cls(sync["offset"], start, sync["last"], shift_ms=shift_ms)


def shifted(sync, shift_ms=0, *, first=None, last=None):
    """Project a diagnostic shift from a saved sync without modifying its anchors."""
    result = dict(sync, offset=_finite(_finite(sync["offset"]) + _finite(shift_ms)))
    if first is not None:
        result["first"] = _finite(first)
    if last is not None:
        result["last"] = _finite(last)
    return result


@dataclass(frozen=True)
class ClockPolicy:
    mode: str = "legacy"
    latency_ms: float = 0

    def __post_init__(self):
        if self.mode not in ("legacy", "consensus") or _finite(self.latency_ms) < 0:
            raise ValueError("Invalid clock policy")


@dataclass(frozen=True)
class ClockFit:
    policy: ClockPolicy
    # Each pair contains RIB round time and the first detected video PTS.
    pairs: tuple
    inliers: tuple
    feed_offset_ms: float | None
    reason: str | None = None

    @property
    def clock(self):
        if self.reason:
            return None
        times = [t for t, _ in self.inliers]
        return RoundClock(
            self.feed_offset_ms, min(times), max(times), self.policy.latency_ms
        )

    def sync(self):
        """Historical serialization, including the effective offset used by readers."""
        c = self.clock
        if c is None:
            return None
        return dict(
            offset=c.offset,
            first=c.first,
            last=c.last,
            inliers=len(self.inliers),
            pairs=len(self.pairs),
        )

    def audit(self):
        residuals = [v - t - self.feed_offset_ms for t, v in self.inliers]
        return dict(
            mode=self.policy.mode,
            latency_ms=self.policy.latency_ms,
            feed_offset_ms=self.feed_offset_ms,
            reason=self.reason,
            pairs=len(self.pairs),
            inliers=len(self.inliers),
            max_residual_ms=max(map(abs, residuals), default=None),
            median_abs_residual_ms=median(map(abs, residuals)) if residuals else None,
        )


def fit_clock(events, feed, policy=ClockPolicy()):
    """Match only unique victims. Never look at positions or fit a per-round delay."""
    deaths, detections = defaultdict(list), defaultdict(list)
    for event in events:
        if event["type"] == "kill":
            deaths[str(event["targetId"])].append(_finite(event["t"]))
    for event in feed:
        pid = event["player_uid"].rsplit("-", 1)[-1]
        detections[pid].append(_finite(event["video_ms"]))
    pairs = tuple(
        (times[0], detections[pid][0])
        for pid, times in deaths.items()
        if len(times) == len(detections[pid]) == 1
    )
    if len(pairs) < 2:
        return ClockFit(policy, pairs, (), None, "insufficient_unique_victims")
    offset = median(v - t for t, v in pairs)
    good = tuple(
        (t, v) for t, v in pairs if abs(v - t - offset) <= MAX_ANCHOR_RESIDUAL_MS
    )
    if policy.mode == "consensus":
        # Require a unique majority cluster within one tolerance-width band.
        # Overlapping or tied best bands are ambiguous. Do not choose by scores.
        ordered = sorted(pairs, key=lambda p: p[1] - p[0])
        bands = []
        for i, (t, v) in enumerate(ordered):
            band = tuple(
                (u, w)
                for u, w in ordered[i:]
                if (w - u) - (v - t) <= MAX_ANCHOR_RESIDUAL_MS
            )
            bands.append(band)
        size = max(map(len, bands))
        best = [b for b in bands if len(b) == size]
        if 2 * size <= len(pairs) or len(best) != 1:
            return ClockFit(policy, pairs, (), None, "ambiguous_offsets")
        good = best[0]
        offset = median(v - t for t, v in good)
        if len({v for _, v in good}) < 2:
            return ClockFit(policy, pairs, good, offset, "insufficient_video_span")
        if any(t0 < t1 and v0 > v1 for t0, v0 in good for t1, v1 in good):
            return ClockFit(policy, pairs, good, offset, "reversed_anchors")
    if len({t for t, _ in good}) < 2:
        return ClockFit(policy, pairs, good, offset, "insufficient_replay_span")
    return ClockFit(policy, pairs, good, offset)


def align(events, feed):
    """Compatibility entry point for archived evaluations."""
    return fit_clock(events, feed).sync()


class FrameIndex:
    """Choose the nearest actual frame, preferring the later PTS on a tie."""

    def __init__(self, frames):
        self.frames = frames
        self.times = tuple(_finite(f["video_ms"]) for f in frames)
        if any(a >= b for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Expected increasing video time")

    def nearest(self, pts):
        times = self.times
        if not times:
            return None
        i = bisect_left(times, _finite(pts))
        if i == len(times) or (i and pts - times[i - 1] < times[i] - pts):
            i -= 1
        # Do not skip over cuts to find a more convenient valid frame.
        if abs(times[i] - pts) > MAX_FRAME_ERROR_MS or not valid_minimap_frame(
            self.frames[i]
        ):
            return None
        return self.frames[i]
