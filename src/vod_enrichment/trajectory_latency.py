"""Estimate an offline sampling delay from independent minimap and killfeed signals."""

from collections import Counter
from dataclasses import dataclass
from statistics import median

from .alignment import valid_minimap_frame
from .trajectory_clock import ClockPolicy, _finite


@dataclass(frozen=True)
class DelayEvidence:
    media_sha256: str
    round_uid: str
    gaps_ms: tuple[float, ...]


@dataclass(frozen=True)
class SourceDelay:
    media_sha256: str
    latency_ms: int
    rounds: int
    votes: int
    median_gap_ms: float | None
    mad_ms: float | None
    fallback: str | None

    def policy(self, media_sha256, mode="legacy"):
        if media_sha256 != self.media_sha256:
            raise ValueError("Clock belongs to another video")
        return ClockPolicy(mode, self.latency_ms)


def _disappearance(window, uid, feed_ms):
    """Locate a sustained loss of the victim portrait at detector cadence."""
    if (
        not window
        or window[0]["video_ms"] > feed_ms - 850
        or window[-1]["video_ms"] < feed_ms + 200
    ):
        return None
    if any(not valid_minimap_frame(f) or f.get("cut") for f in window):
        return None
    if any(b["video_ms"] - a["video_ms"] > 150 for a, b in zip(window, window[1:])):
        return None
    visible = [
        any(
            d.get("detector_score", 0) >= 0.5
            and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.55
            for d in frame["detections"]
        )
        for frame in window
    ]
    last = max((i for i, seen in enumerate(visible) if seen), default=-1)
    if last < 3 or sum(visible[last - 3 : last + 1]) < 3 or len(visible) - last - 1 < 3:
        return None
    # A scene-wide detector failure is not a death observation.
    if any(not f["detections"] for f in window[last + 1 : last + 4]):
        return None
    midpoint = (window[last]["video_ms"] + window[last + 1]["video_ms"]) / 2
    gap = feed_ms - midpoint
    return gap if 0 <= gap <= 700 else None


@dataclass(frozen=True)
class PortraitGap:
    player_uid: str
    video_ms: float
    gap_ms: float


def portrait_gaps(raw, feed):
    """Only use pre-solver detections. Death-truncated tracks are circular evidence."""
    media = raw["provenance"]["media_sha256"]
    key = feed["round_uid"]
    if (
        not media
        or raw["asset_id"] != feed["asset_id"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
    ):
        raise ValueError("Unmatched or assisted capture")
    ticks = raw["observations"]
    previous = None
    for tick in ticks:
        t = _finite(tick["video_ms"])
        if tick["round_uid"] != key or (previous is not None and t <= previous):
            raise ValueError("Invalid detector timeline")
        previous = t
    # Upstream segment IDs also change on a death anywhere on screen.
    # Reject actual discontinuities, including cuts between detector ticks.
    frames = raw["frames"]
    invalid = []
    previous = None
    for frame in frames:
        t = _finite(frame["video_ms"])
        if frame["round_uid"] != key or (previous is not None and t <= previous):
            raise ValueError("Invalid native timeline")
        if not valid_minimap_frame(frame) or (
            previous is not None and t - previous > 180
        ):
            invalid.append(t)
        previous = t
    counts = Counter(e["player_uid"] for e in feed["events"])
    votes = []
    for event in feed["events"]:
        uid = event["player_uid"]
        if counts[uid] != 1 or event.get("source") != "named_opponent_killfeed":
            continue
        t = _finite(event["video_ms"])
        if not frames or any(t - 1100 <= x <= t + 350 for x in invalid):
            continue
        window = [f for f in ticks if t - 1100 <= f["video_ms"] <= t + 350]
        gap = _disappearance(window, uid, t)
        if gap is not None:
            votes.append(PortraitGap(uid, t, gap))
    return tuple(votes)


def delay_evidence(raw, feed):
    votes = portrait_gaps(raw, feed)
    return DelayEvidence(
        raw["provenance"]["media_sha256"],
        feed["round_uid"],
        tuple(v.gap_ms for v in votes),
    )


def source_delay(evidence):
    """One frozen correction per video. Sparse or inconsistent evidence uses 300 ms."""
    rows = list(evidence)
    if len({r.media_sha256 for r in rows}) != 1 or len(
        {r.round_uid for r in rows}
    ) != len(rows):
        raise ValueError("Expected distinct rounds from one source")
    votes = [_finite(t) for r in rows for t in r.gaps_ms]
    supported = sum(bool(r.gaps_ms) for r in rows)
    center = median(votes) if votes else None
    mad = median(abs(x - center) for x in votes) if votes else None
    fallback = None
    if len(votes) < 5 or supported < 2:
        fallback = "insufficient_support"
    elif mad > 150:
        fallback = "inconsistent_gaps"
    # The portrait gap alone is not the replay clock. Add the fixed development
    # correction and bound the adjustment to limit the influence of occlusions.
    delay = 300 if fallback else min(500, max(200, round(center + 150)))
    return SourceDelay(
        rows[0].media_sha256, delay, supported, len(votes), center, mad, fallback
    )
