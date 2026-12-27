"""Offline observer clock checks using HUD second transitions and unique deaths.

Countdown PTS and killfeed PTS describe different display layers. Calibrate their
relative delay only on other rounds of the same video. Neither fit reads positions.
"""

from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

from .alignment import nonlive_frame, valid_minimap_frame
from .trajectory_clock import (
    MAX_ANCHOR_RESIDUAL_MS,
    ClockPolicy,
    FrameIndex,
    _finite,
    fit_clock,
)

MAX_LAYER_DELAY_MS = 450
# A banner already on screen when the observer returns may have aged during
# the cut. A longer outage is not evidence that it was present throughout.
MAX_BANNER_AGE_MS = 5000


@dataclass(frozen=True)
class Transition:
    seconds: int
    last_old_ms: float
    first_new_ms: float

    @property
    def origin_ms(self):
        # At the first whole second the display changes from 1:39 to 1:38.
        # The first appearance of 1:39 can be delayed by the phase transition.
        return (self.last_old_ms + self.first_new_ms) / 2 - 1000 * (99 - self.seconds)


@dataclass(frozen=True)
class CountdownFit:
    origin_ms: float | None
    transitions: tuple[Transition, ...]
    reason: str | None = None
    mad_ms: float | None = None
    max_error_ms: float | None = None


def fit_countdown(readings, start_ms):
    """Require distinct, well-sampled downward edges near a coarse round start."""
    _finite(start_ms)
    runs = []
    last = None
    for pts, seconds in readings:
        _finite(pts)
        if last is not None and pts <= last:
            raise ValueError("Non-increasing countdown PTS")
        last = pts
        if seconds is None:
            continue
        if type(seconds) is not int or not 0 <= seconds < 600:
            raise ValueError("Invalid timer reading")
        if not start_ms - 1500 <= pts <= start_ms + 18000 or not 80 <= seconds <= 99:
            continue
        if runs and seconds == runs[-1][0] and pts - runs[-1][2] <= 80:
            runs[-1][2] = pts
            runs[-1][3] += 1
        else:
            runs.append([seconds, pts, pts, 1])
    stable = [x for x in runs if x[3] >= 3 and x[2] - x[1] >= 120]
    edges = tuple(
        Transition(b[0], a[2], b[1])
        for a, b in pairwise(stable)
        if a[0] == b[0] + 1 and b[1] - a[2] <= 75
    )
    if len(edges) < 6:
        return CountdownFit(None, edges, "insufficient_edges")
    if any(a[0] < b[0] for a, b in pairwise(stable)):
        return CountdownFit(None, edges, "non_monotonic_countdown")
    if edges[0].seconds < 97:
        return CountdownFit(None, edges, "missing_opening_edges")
    start = median(e.origin_ms for e in edges)
    errors = [abs(e.origin_ms - start) for e in edges]
    if abs(start - start_ms) > 1500:
        return CountdownFit(None, edges, "wrong_window")
    if median(errors) > 40 or max(errors) > 100:
        return CountdownFit(None, edges, "inconsistent_edges")
    return CountdownFit(start, edges, None, median(errors), max(errors))


def _outages(index):
    """Track long non-live windows and missing PTS, including a cut between ticks."""
    start = previous = None
    result = []
    for frame in index.frames:
        t = frame["video_ms"]
        if previous is not None and t - previous > 500 and start is None:
            start = previous
        if not valid_minimap_frame(frame) or frame.get("cut"):
            if start is None:
                start = t
        elif start is not None:
            if t - start >= 500:
                result.append((start, t))
            start = None
        previous = t
    if start is not None and previous - start >= 500:
        result.append((start, previous))
    return tuple(result)


@dataclass(frozen=True)
class ClockCheck:
    media_sha256: str
    round_uid: str
    action_ms: float | None
    timer: CountdownFit
    feed_sync: dict | None
    pairs: tuple
    clean: tuple
    blocked: tuple
    latency_ms: float
    outages: tuple
    detected_victims: int
    video_window: tuple[float, float]
    inliers: tuple

    @property
    def conflict(self):
        """A plausible median alone cannot establish which round is showing."""
        if self.action_ms is None:
            return "no_action_start"
        sync = self.feed_sync
        if not sync:
            return None
        if 2 * sync["inliers"] <= len(self.pairs):
            return "minority_feed_support"
        if len({v for _, v in self.inliers}) < 2:
            return "no_distinct_feed_times"
        if self.timer.origin_ms is None and sync["last"] - sync["first"] < 2000:
            return "insufficient_feed_span"
        # A reversed pair cannot time a round on its own. With corroborating
        # anchors a single OCR sample period of jitter is possible.
        reversed_pairs = [
            (a, b)
            for a in self.inliers
            for b in self.inliers
            if a[0] < b[0] and a[1] > b[1]
        ]
        if reversed_pairs:
            disputed = {p for pair in reversed_pairs for p in pair}
            ordered = [v for t, v in self.inliers if (t, v) not in disputed]
            if (
                self.timer.origin_ms is None
                or len(set(ordered)) < 3
                or max(ordered) - min(ordered) < 2000
                or any(a[1] - b[1] > MAX_ANCHOR_RESIDUAL_MS for a, b in reversed_pairs)
            ):
                return "reversed_anchors"
        if not self.blocked and self.outages:
            segments = {}
            for t, v in self.inliers:
                segment = sum(v > b for _, b in self.outages)
                segments.setdefault(segment, []).append(v - t)
            offsets = [median(values) for values in segments.values()]
            if max(offsets) - min(offsets) > 250:
                return "inconsistent_cut_offsets"
        if sync["inliers"] < 3 and (
            self.timer.origin_ms is None or self.detected_victims != sync["inliers"]
        ):
            return "unconfirmed_sparse_feed"
        if self.timer.origin_ms is not None:
            delta = self.timer.origin_ms - self.action_ms - sync["offset"]
            if abs(delta) > MAX_LAYER_DELAY_MS:
                return "feed_timer_conflict"
        return None

    @property
    def calibration_delta(self):
        """Delay between the action HUD and the minimap, in this recording only."""
        if (
            self.feed_sync is None
            or self.timer.origin_ms is None
            or self.blocked
            or self.conflict
            or self.feed_sync["inliers"] < 3
            or self.feed_sync["last"] - self.feed_sync["first"] < 2000
        ):
            return None
        delta = self.timer.origin_ms - self.action_ms - self.feed_sync["offset"]
        return delta


@dataclass(frozen=True)
class ObservedClock:
    """Video evidence that can be reused without decoding or retaining frames."""

    media_sha256: str
    round_uid: str
    timer: CountdownFit
    policy: ClockPolicy
    appearances: tuple[tuple[str, float], ...]
    blocked_pts: frozenset[float]
    outages: tuple
    video_window: tuple[float, float]

    def _fit(self, events):
        feed = (dict(player_uid=uid, video_ms=t) for uid, t in self.appearances)
        return fit_clock(events, feed, self.policy)

    def guarded_fit(self, action_ms, events):
        """Veto a feed-only alignment without shifting or extending its anchors.

        This deliberately has no peer fallback. Call match and decide_clock
        instead for the separate multi-round calibration and outage checks.
        """
        return self._guard(action_ms, self._fit(events))

    def _guard(self, action_ms, fit):
        """Apply the same countdown veto after matching the observed feed."""
        if fit.reason:
            return fit
        if action_ms is None or _finite(action_ms) < 0:
            return replace(fit, reason="no_action_start")
        if self.timer.origin_ms is None or self.timer.reason:
            return replace(fit, reason=self.timer.reason or "no_countdown")
        if 2 * len(fit.inliers) <= len(fit.pairs):
            return replace(fit, reason="minority_feed_support")
        delta = fit.clock.video_ms(action_ms) - _finite(self.timer.origin_ms)
        if abs(delta) > MAX_ANCHOR_RESIDUAL_MS:
            return replace(fit, reason="feed_timer_conflict")
        return fit

    def match(self, action_ms, events):
        if action_ms is not None and _finite(action_ms) < 0:
            raise ValueError("Invalid action start")
        fit = self._fit(events)
        return ClockCheck(
            self.media_sha256,
            self.round_uid,
            action_ms,
            self.timer,
            fit.sync(),
            fit.pairs,
            tuple(p for p in fit.pairs if p[1] not in self.blocked_pts),
            tuple(p for p in fit.pairs if p[1] in self.blocked_pts),
            self.policy.latency_ms,
            self.outages,
            len({uid.rsplit("-", 1)[-1] for uid, _ in self.appearances}),
            self.video_window,
            fit.inliers,
        )


def observe_clock(
    *,
    media_sha256,
    round_uid,
    readings,
    start_ms,
    feed,
    frames,
    policy=ClockPolicy(),
    roster=None,
    timer_preroll=False,
):
    """Classify feed appearances before considering any replay round.

    For a separately captured live timer, allow the opening second before
    the cropped trajectory. The coarse hint is never substituted for digits.
    """
    if not media_sha256 or not round_uid or not frames:
        raise ValueError("Missing media or round identity")
    if any(f.get("round_uid") != round_uid for f in frames):
        raise ValueError("Clock check spans different rounds")
    feed = tuple(feed)
    if any(e.get("round_uid", round_uid) != round_uid for e in feed):
        raise ValueError("Mismatched feed round")
    mid, sep, _ = round_uid.rpartition("-r")
    ids = {p["player_uid"] for p in roster} if roster is not None else None
    if any(
        (sep and e["player_uid"].rpartition("-")[0] != mid)
        or (ids is not None and e["player_uid"] not in ids)
        for e in feed
    ):
        raise ValueError("Mismatched feed player")
    index = FrameIndex(frames)
    if _finite(start_ms) < index.times[0] - 1500 or start_ms > index.times[-1]:
        raise ValueError("Countdown window outside round")
    outages = _outages(index)
    window = index.times[0], index.times[-1]

    def live_readings():
        for t, digit in readings:
            if timer_preroll and window[0] - 1000 <= _finite(t) < window[0]:
                yield t, digit
                continue
            f = index.native_frame(t)
            visible = (
                window[0] <= t <= window[1]
                and f is not None
                and not f.get("cut")
                and not f.get("validity", {}).get("cut")
                and not nonlive_frame(f)
            )
            yield t, digit if visible else None

    timer = fit_countdown(live_readings(), start_ms)
    appearances = tuple((e["player_uid"], _finite(e["video_ms"])) for e in feed)
    blocked = set()
    for _, pts in appearances:
        frame = index.nearest(pts)
        if (
            frame is None
            or frame.get("cut")
            or any(a <= pts <= b + MAX_ANCHOR_RESIDUAL_MS for a, b in outages)
        ):
            blocked.add(pts)
    return ObservedClock(
        media_sha256,
        round_uid,
        timer,
        policy,
        appearances,
        frozenset(blocked),
        outages,
        window,
    )


def check_clock(*, action_ms, events, **observations):
    """Fit a single replay round without considering other candidate matches."""
    return observe_clock(**observations).match(action_ms, events)


@dataclass(frozen=True)
class TimingDecision:
    sync: dict | None
    source: str
    supporting_rounds: tuple[str, ...] = ()
    delay_ms: float | None = None
    reason: str | None = None


def decide_clock(check, peers):
    """Preserve clean fits and bound fallback coverage by actual observations.

    A recovered interval is a separate diagnostic. Its start and end are not
    reported as matched kill observations, even when one death confirms it.
    """
    rows = list(peers)
    if any(
        r.media_sha256 != check.media_sha256 or r.latency_ms != check.latency_ms
        for r in rows
    ) or len({r.round_uid for r in rows}) != len(rows):
        raise ValueError("Expected distinct rounds from one calibrated recording")
    intervals = sorted(
        [check.video_window]
        + [r.video_window for r in rows if r.round_uid != check.round_uid]
    )
    if any(a[1] >= b[0] for a, b in pairwise(intervals)):
        raise ValueError("Overlapping calibration video windows")
    if check.action_ms is None:
        return TimingDecision(None, "unresolved", reason="no_action_start")
    if check.feed_sync is not None and not check.blocked:
        if check.conflict:
            return TimingDecision(None, "unresolved", reason=check.conflict)
        return TimingDecision(check.feed_sync, "feed")
    if check.timer.origin_ms is None:
        return TimingDecision(None, "unresolved", reason=check.timer.reason)
    support = {
        r.round_uid: r.calibration_delta
        for r in rows
        if r.round_uid != check.round_uid and r.calibration_delta is not None
    }
    if len(support) < 2 or max(support.values()) - min(support.values()) > 150:
        return TimingDecision(None, "unresolved", reason="insufficient_peer_agreement")
    delay = median(support.values())
    offset = check.timer.origin_ms - check.action_ms - delay
    if not check.pairs:
        return TimingDecision(None, "unresolved", reason="no_matching_victim")
    clean = check.clean
    if len(check.pairs) < 3 and len(check.pairs) != check.detected_victims:
        return TimingDecision(None, "unresolved", reason="unmatched_victims")
    if any(
        abs(v - t - check.latency_ms - offset) > MAX_ANCHOR_RESIDUAL_MS
        for t, v in clean
    ):
        return TimingDecision(None, "unresolved", reason="conflicting_clean_death")
    if check.blocked:
        # A single coincident kill somewhere in a long outage is insufficient.
        # Every blocked pair must be explainable by the same cut as its banner.
        if (not clean and len(check.blocked) < 2) or not all(
            0 <= v - t - offset <= MAX_BANNER_AGE_MS
            and any(
                a <= v <= b + MAX_ANCHOR_RESIDUAL_MS and a <= t + offset <= b
                for a, b in check.outages
            )
            for t, v in check.blocked
        ):
            return TimingDecision(None, "unresolved", reason="unexplained_feed_gap")
    # A blocked outlier need not erase the clean feed *after* the cut. Keep
    # the original timebase only if the clean matches alone explain every
    # inlier, in one continuous section, with independent countdown support.
    sync = check.feed_sync
    if (
        sync
        and not check.conflict
        and len(clean) == sync["inliers"] >= 3
        and sync["first"] == min(t for t, _ in clean)
        and sync["last"] == max(t for t, _ in clean)
        and sync["last"] - sync["first"] >= 2000
        and abs(sync["offset"] - offset) <= 150
        and all(
            abs(v - t - check.latency_ms - sync["offset"]) <= MAX_ANCHOR_RESIDUAL_MS
            for t, v in clean
        )
        and all(
            b + MAX_ANCHOR_RESIDUAL_MS < sync["first"] + sync["offset"]
            for a, b in check.outages
            if a <= sync["last"] + sync["offset"]
        )
    ):
        return TimingDecision(sync, "feed", tuple(sorted(support)), delay)
    # Do not extend a visual estimate into a later camera layout or across a cut.
    end = check.timer.transitions[-1].last_old_ms
    if clean:
        end = max(end, max(t + offset for t, _ in clean))
    start = check.action_ms + offset
    for a, b in check.outages:
        if b < start:
            continue
        end = min(end, a)
        break
    end = min(end, check.video_window[1])
    if clean and not any(start <= t + offset <= end for t, _ in clean):
        return TimingDecision(None, "unresolved", reason="no_continuous_death_anchor")
    if end - start < 5000:
        return TimingDecision(None, "unresolved", reason="insufficient_continuous_view")
    sync = dict(
        offset=offset,
        first=check.action_ms,
        last=end - offset,
        pairs=len(check.pairs),
        inliers=sum(start <= t + offset <= end for t, _ in clean),
    )
    return TimingDecision(sync, "countdown", tuple(sorted(support)), delay)
