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
    # Each pair contains RIB round time and one observed video PTS.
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
    return _fit_pairs(pairs, policy)


def _fit_pairs(pairs, policy, *, native_onsets=False):
    """Keep individual victims in the receipt, even for a multi-kill."""
    if len(pairs) < 2:
        return ClockFit(policy, pairs, (), None, "insufficient_unique_victims")

    def center(rows):
        if not native_onsets:
            return median(v - t for t, v in rows)
        offsets = defaultdict(list)
        for t, v in rows:
            offsets[t].append(v - t)
        return median(median(row) for row in offsets.values())

    offset = center(pairs)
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
        offset = center(good)
        if len({v for _, v in good}) < 2:
            return ClockFit(policy, pairs, good, offset, "insufficient_video_span")
    if (policy.mode == "consensus" or native_onsets) and any(
        t0 < t1 and v0 > v1 for t0, v0 in good for t1, v1 in good
    ):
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

    def native_frame(self, pts):
        """Nearest decoded frame even when its minimap is not visible."""
        times = self.times
        if not times:
            return None
        i = bisect_left(times, _finite(pts))
        if i == len(times) or (i and pts - times[i - 1] < times[i] - pts):
            i -= 1
        # Do not skip over cuts to find a more convenient valid frame.
        if abs(times[i] - pts) > MAX_FRAME_ERROR_MS:
            return None
        return self.frames[i]

    def nearest(self, pts):
        frame = self.native_frame(pts)
        if frame and not frame.get("cut") and valid_minimap_frame(frame):
            return frame
        return None


@dataclass(frozen=True)
class RoundOrder:
    """A non-zero shift is only a proposal for a new capture and clock check."""

    shift: int | None
    usable: tuple[int, ...]
    missing: tuple[int, ...]
    reason: str | None

    def video_round(self, replay_round):
        if self.shift is None or replay_round not in self.usable:
            raise ValueError("Unbound replay round")
        return replay_round + self.shift


def inspect_round_order(rounds, winners=None):
    """Check regulation halves before treating a replay ordinal as a video ordinal.

    A dump can have a valid roster and a missing prefix of actual play, with
    empty entries at its end. Only an independent, complete winner sequence in
    replay team order can suggest a shift. Never infer one from player positions,
    an estimated match duration, or a single burst of kills.
    """
    rows = list(rounds)
    if not rows or any(
        type(r.get("roundNum")) is not int or r["roundNum"] != i
        for i, r in enumerate(rows, 1)
    ):
        raise ValueError("Expected consecutive replay round numbers")
    if winners is not None:
        winners = tuple(winners)
        if len(winners) != len(rows) or any(w not in ("A", "B") for w in winners):
            raise ValueError("Expected a complete independent winner sequence")
    known = tuple(
        r["roundNum"]
        for r in rows
        if r.get("winner") in ("A", "B")
        and r.get("attackerTeam") in ("A", "B")
        and r.get("freezetimeEndT") is not None
    )
    missing = tuple(i for i in range(1, len(rows) + 1) if i not in known)
    if not known:
        return RoundOrder(None, known, missing, "no_playable_rounds")

    def consistent(shift):
        sides = set()
        for i in known:
            row = rows[i - 1]
            num = i + shift
            if winners is not None and winners[num - 1] != row["winner"]:
                return False
            if num <= 24:
                sides.add((row["attackerTeam"] == "A") == (num <= 12))
        return len(sides) <= 1

    if consistent(0):
        return RoundOrder(0, known, missing, None)
    if winners is None:
        return RoundOrder(None, known, missing, "inconsistent_regulation_sides")
    # Only a contiguous block spanning both halves can support renumbering.
    # Overtime sides follow different rules. Leave them out of shift discovery.
    if len(known) < 8 or known[-1] - known[0] + 1 != len(known):
        return RoundOrder(None, known, missing, "insufficient_contiguous_rounds")
    possible = [
        shift
        for shift in range(1 - known[0], min(len(rows), 24) - known[-1] + 1)
        if known[0] + shift <= 12 < known[-1] + shift and consistent(shift)
    ]
    if len(possible) != 1:
        return RoundOrder(None, known, missing, "no_unique_round_shift")
    return RoundOrder(possible[0], known, missing, "requires_video_confirmation")
