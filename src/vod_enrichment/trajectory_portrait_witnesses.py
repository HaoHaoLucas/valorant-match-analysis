"""Second-pass snapshot timing from independently observed portrait losses."""

from dataclasses import dataclass
from math import copysign
from statistics import median

from .alignment import valid_minimap_frame
from .trajectory_precision_clock import snapshot_support
from .trajectory_snapshot_phase import zero_reset_profile


@dataclass(frozen=True)
class WitnessTiming:
    shift_ms: float
    reason: str
    phase_ms: float | None = None
    support: int = 0
    offset_ms: float | None = None


def _loss(ticks, invalid, uid, expected):
    """Find one sustained disappearance near a death on the frozen feed clock."""
    window = []
    for tick in ticks:
        dt = tick["video_ms"] - expected
        if abs(dt) > 1800:
            continue
        strong = possible = False
        for det in tick["detections"]:
            scores = det.get("visual_identity_scores", {})
            identity = scores.get(uid, 0)
            score = det.get("detector_score", 0)
            possible |= identity > 0.35 and score >= 0.35
            if identity >= 0.75 and score >= 0.6:
                other = max((x for name, x in scores.items() if name != uid), default=0)
                strong |= identity >= other + 0.25
        visible = bool(tick["detections"]) and valid_minimap_frame(tick)
        window.append((dt, strong, possible, visible))
    matches = []
    for i in range(3, len(window) - 4):
        mid = (window[i][0] + window[i + 1][0]) / 2
        if not -600 <= mid <= 50 or not window[i][1]:
            continue
        segment = window[i - 3 : i + 5]
        start, end = segment[0][0], segment[-1][0]
        if (
            sum(x[1] for x in segment[:4]) < 3
            or any(x[2] for x in segment[4:])
            or any(x[2] for x in window[i + 5 :] if x[0] < 600)
            or min(mid - start, end - mid) < 175
            or not all(x[3] for x in segment)
            or any(b[0] - a[0] > 150 for a, b in zip(segment, segment[1:]))
            or any(start <= t - expected <= end for t in invalid)
        ):
            continue
        matches.append(mid)
    return matches[0] if len(matches) == 1 else None


def witness_timing(replay, rnd, fit, timing, previous, raw, gaps):
    """Require an existing fit and corroboration from a unique feed victim.

    The caller must supply the same validated capture used by portrait_gaps.
    No new death, feed match or anchor interval is created here.
    """
    prior = previous.shift_ms
    if timing.baseline != fit.sync():
        raise ValueError("Inconsistent witness clock")
    if not timing.baseline or previous.reason in (
        "zero_reset",
        "regular_reset",
        "within_tolerance",
    ):
        return WitnessTiming(prior, "retained")
    reset = zero_reset_profile(replay["rounds"])
    phase = previous.phase_ms
    times, _, _, deaths = snapshot_support(rnd["events"])
    if not reset and timing.reason in ("no_confirmed_late_sampling", "late_snapshots"):
        # These streams begin with a short reset pair. Require independent
        # confirmation of the candidate phase even for an existing correction.
        phase = times[0] - 20
        if not timing.lower_ms - 15 <= phase <= timing.upper_ms + 15:
            phase = None
    if phase is None:
        return WitnessTiming(prior, "unconfirmed_phase")
    frames = raw["frames"]
    invalid = [
        f["video_ms"]
        for i, f in enumerate(frames)
        if not valid_minimap_frame(f)
        or (i and f["video_ms"] - frames[i - 1]["video_ms"] > 180)
    ]
    anchors = {
        g.player_uid
        for g in gaps
        if (deaths.get(g.player_uid.rsplit("-", 1)[-1]), g.video_ms) in fit.inliers
    }
    votes = []
    seen = set()
    for player in raw["roster"]:
        uid = player["player_uid"]
        pid = uid.rsplit("-", 1)[-1]
        if pid in seen:
            raise ValueError("Duplicate portrait identity")
        seen.add(pid)
        t = deaths.get(pid)
        if t is None:
            continue
        delta = _loss(raw["observations"], invalid, uid, t + fit.feed_offset_ms)
        if delta is not None:
            votes.append((t, delta, uid in anchors))
    center = median(v[1] for v in votes) if votes else None
    good = [v for v in votes if abs(v[1] - center) <= 65]
    n = len(good)
    if (
        n < (2 if reset else 3)
        or n * 2 <= len(votes)
        or not any(v[2] for v in good)
        or (n == 2 and abs(good[0][1] - good[1][1]) > 40)
        or max(v[0] for v in good) - min(v[0] for v in good) < 2000
    ):
        return WitnessTiming(prior, "insufficient_witnesses", phase, n)
    offset = fit.feed_offset_ms + median(v[1] for v in good)
    delta = offset - phase - timing.baseline["offset"] - prior
    if abs(delta) <= 75:
        return WitnessTiming(prior, "within_tolerance", phase, n, offset)
    return WitnessTiming(
        prior + delta - copysign(25, delta), "portrait_witnesses", phase, n, offset
    )
