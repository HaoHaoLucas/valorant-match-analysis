"""Offline refinements for validated, pre-solver portrait captures."""

from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from .alignment import nonlive_frame, valid_minimap_frame
from .trajectory_clock import _finite
from .trajectory_event_drift import EventWindow
from .trajectory_portrait_witnesses import _loss
from .trajectory_snapshot_phase import zero_reset_profile


@dataclass(frozen=True)
class CalibratedTiming:
    shift_ms: float
    reason: str
    event_window: EventWindow | None = None


def _badge_interval(samples, frames, uid, target):
    """Bracket a sustained loss of a named spike badge, allowing no cuts."""
    ticks = [(t, v) for t, v in samples if abs(t - target) <= 1350]
    for i in range(2, len(ticks) - 4):
        seg = ticks[i - 2 : i + 5]
        left, right = ticks[i][0], ticks[i + 1][0]
        if abs((left + right) / 2 - target) > 100:
            continue
        if any(
            not v
            or v.get("method") != "named_hud_and_minimap_spike"
            or v.get("player_uid") != uid
            or not v.get("hud_badge_score", 0) >= 0.70
            for _, v in seg[:3]
        ):
            continue
        if (
            any(v is not None for _, v in seg[3:])
            or any(v and v.get("player_uid") == uid for _, v in ticks[i + 5 :])
            or any(not 70 <= b[0] - a[0] <= 125 for a, b in pairwise(seg))
        ):
            continue
        native = [f for f in frames if seg[0][0] <= f["video_ms"] <= seg[-1][0]]
        if (
            len(native) >= 8
            and all(map(valid_minimap_frame, native))
            and all(b["video_ms"] - a["video_ms"] <= 100 for a, b in pairwise(native))
        ):
            return left, right
    return None


def _badges_agree(raw, events, offset, old):
    samples = sorted(
        (
            (_finite(float(q)), v)
            for q, v in (raw.get("spike_carrier_samples") or {}).items()
        ),
        key=lambda item: item[0],
    )
    if not samples or any(a[0] == b[0] for a, b in pairwise(samples)):
        return False
    roster = {
        p["player_uid"].rsplit("-", 1)[-1]: p["player_uid"] for p in raw["roster"]
    }
    support = {}
    for e in events:
        kind = e["type"]
        if kind not in ("plant", "kill"):
            continue
        uid = roster.get(str(e["actorId" if kind == "plant" else "targetId"]))
        if uid is None:
            continue
        t = _finite(e["t"])
        gap = _badge_interval(samples, raw["frames"], uid, t + offset)
        if gap is None:
            continue
        if kind in support or not gap[0] <= t + old <= gap[1]:
            return False
        support[kind] = uid
    return len(set(support.values())) == 2


def _continuous(frames, left, right):
    # A single missed minimap away from a vote does not interrupt video time.
    if (
        not frames
        or not frames[0]["video_ms"] <= left < right <= frames[-1]["video_ms"]
    ):
        return False
    segment = [f for f in frames if left <= f["video_ms"] <= right]
    if not segment or any(
        nonlive_frame(f) or f.get("cut") or f.get("validity", {}).get("cut")
        for f in segment
    ):
        return False
    if any(
        not valid_minimap_frame(a) and not valid_minimap_frame(b)
        for a, b in pairwise(segment)
    ):
        return False
    pts = [left, *(f["video_ms"] for f in segment if valid_minimap_frame(f)), right]
    return all(b - a <= 180 for a, b in pairwise(pts))


def _delayed_banners(raw, feed, rnd, gaps):
    """Estimate event time from unique votes and check every other victim."""
    action = rnd.get("freezetimeEndT")
    if len(gaps) < 2 or action is None or _finite(action) < 0:
        return None
    deaths = {}
    for e in rnd["events"]:
        if e["type"] == "kill":
            pid = str(e["targetId"])
            if pid in deaths or _finite(e["t"]) < action:
                return None
            deaths[pid] = e["t"]
    roster = {
        p["player_uid"].rsplit("-", 1)[-1]: p["player_uid"] for p in raw["roster"]
    }
    if len(roster) != len(raw["roster"]) or not deaths.keys() <= roster.keys():
        return None
    times = {roster[pid]: t for pid, t in deaths.items()}
    first = {}
    for e in feed["events"]:
        uid, t = e["player_uid"], _finite(e["video_ms"])
        if uid not in times or e.get("source") != "named_opponent_killfeed":
            return None
        first[uid] = min(first.get(uid, t), t)
    if any(first.get(g.player_uid) != g.video_ms for g in gaps):
        return None
    fit = {g.player_uid: g.video_ms - g.gap_ms - times[g.player_uid] for g in gaps}
    remaining = times.keys() - fit.keys()
    if (
        first.keys() != times.keys()
        or len(fit) != len(gaps)
        or len(remaining) < 2
        or max(fit.values()) - min(fit.values()) > 50
    ):
        return None
    offset = median(fit.values())
    lo, hi = min(times[u] for u in fit), max(times[u] for u in fit)
    if (
        hi - lo < 2000
        or min(times.values()) < lo
        or max(times.values()) > hi
        or any(not -50 <= first[u] - times[u] - offset <= 2500 for u in times)
        or not _continuous(raw["frames"], lo + offset, hi + offset)
    ):
        return None
    frames = raw["frames"]
    invalid = [
        f["video_ms"]
        for i, f in enumerate(frames)
        if not valid_minimap_frame(f)
        or (i and f["video_ms"] - frames[i - 1]["video_ms"] > 180)
    ]
    for uid in remaining:
        # Center the existing feed-relative search at a nominal 200 ms delay.
        delta = _loss(raw["observations"], invalid, uid, times[uid] + offset + 200)
        if delta is None or abs(delta + 200) > 100:
            return None
    return EventWindow("delayed_banners", offset, action, lo, hi)


def calibrate_portraits(replay, rnd, raw, feed, fit, gaps, previous, witness):
    """Use the same capture, fit and validated gaps as the witness comparison."""
    prior = witness.shift_ms
    if fit.reason == "insufficient_replay_span":
        window = _delayed_banners(raw, feed, rnd, gaps)
        return CalibratedTiming(prior, "event_only" if window else "unresolved", window)
    if fit.reason:
        return CalibratedTiming(prior, "unresolved")
    unchanged = CalibratedTiming(prior, "retained")
    if witness.reason not in (
        "portrait_witnesses",
        "within_tolerance",
    ) or zero_reset_profile(replay["rounds"]):
        return unchanged
    base = fit.clock.offset
    if prior > previous.shift_ms:
        old = base + previous.shift_ms + witness.phase_ms
        if _badges_agree(raw, rnd["events"], witness.offset_ms, old):
            return CalibratedTiming(previous.shift_ms, "badge_agreement")
        return unchanged
    target = witness.offset_ms - witness.phase_ms - base
    if prior - target < 25 - 1e-6:
        return unchanged
    # On regular reset streams an earlier sample already compensates for
    # late portrait loss. Adding the allowance back delays it a second time.
    return CalibratedTiming(max(prior - 75, target - 25), "earlier_sample")
