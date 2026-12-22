"""Opt-in, second-pass clock decisions on immutable video observations.

The primary decision, peer pool, feed and life records remain unchanged. Only
an unresolved round can gain a separate, bounded comparison interval.
"""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

from src.vod_enrichment.alignment import nonlive_frame

from src.vod_enrichment.trajectory_clock import MAX_ANCHOR_RESIDUAL_MS, _finite
from src.vod_enrichment.trajectory_clock_repeats import BannerTrace, trace_repeats
from src.vod_enrichment.trajectory_clock_inset import InsetTrace, valid_inset
from src.vod_enrichment.trajectory_clock_overflow import OverflowTrace, coherent
from src.vod_enrichment.trajectory_clock_resume import (
    ResumedClock,
    observe_resumption,
    resume_window,
)
from src.vod_enrichment.trajectory_countdown import (
    MAX_BANNER_AGE_MS,
    ObservedClock,
    TimingDecision,
)
from src.vod_enrichment.trajectory_event_drift import EventWindow, drift_windows
from .countdown_audit import _decide, _event_timing


@dataclass(frozen=True)
class ClockEvidence:
    original: ObservedClock
    repeats: tuple[BannerTrace, ...] = ()
    resumption: ResumedClock | None = None
    nonlive: tuple[float, ...] = ()
    overflow: tuple[OverflowTrace, ...] = ()
    inset: tuple[InsetTrace, ...] = ()


@dataclass(frozen=True)
class ClockResult:
    primary: TimingDecision
    decision: TimingDecision
    method: str = "original"


def observe_evidence(original, frames, feed, *, images=None, readings=None):
    """Freeze observations independently of the candidate replay time and row."""
    if (
        feed["round_uid"] != original.round_uid
        or tuple((e["player_uid"], e["video_ms"]) for e in feed["events"])
        != original.appearances
        or any(f["round_uid"] != original.round_uid for f in frames)
        or not frames
        or (frames[0]["video_ms"], frames[-1]["video_ms"]) != original.video_window
    ):
        raise ValueError("Clock evidence from a different round")
    repeats = ()
    resumption = None
    if images and not original.blocked_pts:
        repeats = trace_repeats(feed, frames, images)
    if readings and original.blocked_pts:
        resumption = observe_resumption(original, frames, readings)
    nonlive = tuple(f["video_ms"] for f in frames if nonlive_frame(f))
    return ClockEvidence(original, repeats, resumption, nonlive)


def _verified_appearances(evidence, base, events, remove):
    """Only a full seven-row trace may revise a previously inconsistent PTS."""
    old = Counter(base.pairs)
    changes = {}
    times = {}
    for e in events:
        if e["type"] == "kill":
            times.setdefault(str(e["targetId"]), []).append(e["t"])
    raw = evidence.original
    for trace in evidence.overflow:
        uid = trace.player_uid
        pair = uid, trace.appearance
        matches = times.get(uid.rsplit("-", 1)[-1], [])
        if (
            not coherent(trace)
            or pair in changes
            or [t for u, t in raw.appearances if uid == u] != [trace.appearance]
            or len(matches) != 1
            or not raw.video_window[0]
            <= trace.preceding[0]
            < trace.last_seen_ms
            <= raw.video_window[1]
        ):
            return None
        original = matches[0], trace.appearance
        if original in base.inliers or old[original] != 1:
            return None
        old[original] -= 1
        old[matches[0], trace.onset] += 1
        changes[pair] = trace.onset
    observed = tuple(
        (uid, changes.get((uid, t), t))
        for uid, t in raw.appearances
        if (uid, t) not in remove
    )
    return replace(raw, appearances=observed), old


def _repeat_fit(evidence, base, events):
    raw = evidence.original
    if not evidence.repeats or raw.blocked_pts:
        return None
    deaths = Counter(str(e["targetId"]) for e in events if e["type"] == "kill")
    remove = set()
    for trace in evidence.repeats:
        uid = trace.player_uid
        times = tuple(t for u, t in raw.appearances if uid == u)
        if (
            len(times) < 2
            or times != trace.appearances
            or deaths[uid.rsplit("-", 1)[-1]] != 1
            or len(trace.support) < 2 * len(times)
            or trace.support[0][0] != round(times[0], 3)
            or trace.support[-1][0] < times[-1] + 119.999
            or any(
                not (
                    raw.video_window[0] - 0.001 <= t <= raw.video_window[1] + 0.001
                    and 0 <= row < 6
                )
                for t, row in trace.support
            )
            or any(
                not 0 < round(y - x, 3) <= 250 or not 0 <= a - b <= 1
                for (x, a), (y, b) in pairwise(trace.support)
            )
            or min(times) != times[0]
            or len(set(times)) != len(times)
        ):
            return None
        remove.update((uid, t) for t in times[1:])
    revised = _verified_appearances(evidence, base, events, remove)
    if revised is None:
        return None
    reduced, retained = revised
    updated = reduced.match(base.action_ms, events)
    # At least one additional repeated victim must now vote. No unique
    # appearance may fall outside either the new fit or the peer calibration.
    if (
        updated.detected_victims != base.detected_victims
        or not retained < Counter(updated.pairs)
        or Counter(updated.pairs) != Counter(updated.inliers)
    ):
        return None
    return updated


def _repeat_decision(evidence, base, events, order, peers, opening):
    raw = evidence.original
    support = {
        p.round_uid: p.calibration_delta
        for p in peers
        if p.round_uid != base.round_uid and p.calibration_delta is not None
    }
    if len(support) < 2 or max(support.values()) - min(support.values()) > 150:
        return None
    updated = _repeat_fit(evidence, base, events)
    if updated is None:
        return None
    delay = median(support.values())
    expected = base.timer.origin_ms - base.action_ms - delay
    if any(
        t < base.action_ms
        or abs(v - t - expected - base.latency_ms) > MAX_ANCHOR_RESIDUAL_MS
        for t, v in updated.pairs
    ):
        return None
    decision = _decide(updated, order, peers, opening=opening)
    if (
        not decision.sync
        or decision.source != "feed"
        or abs(decision.sync["offset"] - expected) > MAX_ANCHOR_RESIDUAL_MS
    ):
        return None
    start = decision.sync["offset"] + decision.sync["first"]
    end = decision.sync["offset"] + decision.sync["last"]
    if (
        not raw.video_window[0] <= start < end <= raw.video_window[1]
        or any(start <= t <= end for t in evidence.nonlive)
        or any(a <= end and b >= start for a, b in raw.outages)
    ):
        return None
    return replace(decision, supporting_rounds=tuple(sorted(support)), delay_ms=delay)


def _resume_decision(evidence, base, events, order, peers, opening):
    suffix = evidence.resumption
    if suffix is None or base.conflict or not base.blocked or not base.clean:
        return None
    obs = suffix.observed
    expected = resume_window(evidence.original)
    if (
        expected is None
        or suffix.begin_ms != expected[0]
        or obs.round_uid != base.round_uid
        or obs.media_sha256 != base.media_sha256
        or obs.policy != evidence.original.policy
        or obs.outages
        or obs.blocked_pts
        or obs.timer.origin_ms is None
        or suffix.phase_ms <= 0
        or suffix.phase_ms % 1000
        or abs(obs.timer.origin_ms - suffix.phase_ms - base.timer.origin_ms) > 100
        or not all(v < suffix.begin_ms for _, v in base.blocked)
        or obs.appearances
        != tuple(
            pair for pair in evidence.original.appearances if pair[1] >= suffix.begin_ms
        )
    ):
        return None
    sub = obs.match(base.action_ms + suffix.phase_ms, events)
    if (
        sub.clean != base.clean
        or sub.detected_victims != len(sub.clean)
        or any(t < sub.action_ms for t, _ in sub.clean)
    ):
        return None
    decision = _decide(sub, order, peers, opening=opening + suffix.phase_ms)
    if (
        decision.source != "countdown"
        or not decision.sync
        or decision.sync["inliers"] < 1
    ):
        return None
    offset = decision.sync["offset"]
    # A locally convincing suffix cannot overrule a conflict before the cut.
    # Re-check the blocked deaths against the independently inferred offset.
    if not all(
        0 <= v - t - offset <= MAX_BANNER_AGE_MS
        and any(
            a <= v <= b + MAX_ANCHOR_RESIDUAL_MS and a <= t + offset <= b
            for a, b in base.outages
        )
        for t, v in base.blocked
    ):
        return None
    start = offset + decision.sync["first"]
    end = offset + decision.sync["last"]
    if (
        not suffix.begin_ms
        <= obs.video_window[0]
        <= start
        < end
        <= obs.video_window[1]
        <= base.video_window[1]
    ):
        return None
    last = suffix.last_action_ms
    if (
        last is None
        or not suffix.seconds
        or last != suffix.seconds[-1][2]
        or not obs.video_window[0] <= last <= obs.video_window[1]
        or (
            end > last
            or any(
                t + offset > last or v > last + base.latency_ms + MAX_ANCHOR_RESIDUAL_MS
                for t, v in sub.clean
            )
        )
    ):
        return None
    return decision


def _inset_result(evidence, primary, base, events, order, peers, opening):
    """A resized banner can veto timing or explain a blocked vote, never extend past the outage."""
    obs = evidence.original
    previous = ClockResult(primary, primary)
    traces = evidence.inset
    if (
        not traces
        or order.shift != 0
        or not obs.appearances
        or any(t not in obs.blocked_pts for _, t in obs.appearances)
        or not base.blocked
        or base.clean
        or len(base.blocked) != base.detected_victims
        or not (
            primary.reason == "unexplained_feed_gap"
            or primary.source == "countdown"
            and primary.sync
            and not primary.sync["inliers"]
        )
    ):
        return previous
    if len({p.player_uid for p in traces}) != len(traces):
        return previous
    votes, new = [], []
    for p in traces:
        if not valid_inset(p, obs):
            return previous
        onset = p.support[0][0]
        deaths = [
            e["t"]
            for e in events
            if e["type"] == "kill"
            and str(e["targetId"]) == p.player_uid.rsplit("-", 1)[-1]
        ]
        if len(deaths) != 1 or deaths[0] < base.action_ms:
            return previous
        votes.append((deaths[0], onset))
        if not p.earlier:
            new.append((p.player_uid, onset))
    candidate = primary
    if not primary.sync:
        if len(new) != 1:
            return previous
        uid, t = new[0]
        added = replace(
            obs,
            appearances=obs.appearances + ((uid, t),),
            blocked_pts=obs.blocked_pts | frozenset((t,)),
        )
        amended = added.match(base.action_ms, events)
        if amended.clean or Counter(amended.blocked) != Counter(base.blocked) + Counter(
            pair for pair in votes if pair[1] == t
        ):
            return previous
        candidate = _decide(amended, order, peers, opening=opening)
        if (
            candidate.source != "countdown"
            or not candidate.sync
            or candidate.sync["inliers"]
        ):
            return previous
    offset = candidate.sync["offset"]
    if any(
        abs(v - t - offset - base.latency_ms) > MAX_ANCHOR_RESIDUAL_MS for t, v in votes
    ):
        if not primary.sync:
            return previous
        veto = TimingDecision(None, "unresolved", reason="inset_banner_conflict")
        return ClockResult(primary, veto, "inset_veto")
    return (
        previous if primary.sync else ClockResult(primary, candidate, "inset_countdown")
    )


def recover_clock(evidence, action_ms, events, order, peers, *, opening):
    """Recompute the entire primary verdict before considering any new witness.

    Supply only original calibration checks from the same recording. Exclude
    both the video row and any substituted replay row from the peer pool.
    """
    peers, events = tuple(peers), tuple(events)
    base = evidence.original.match(action_ms, events)
    primary = _decide(base, order, peers, opening=opening)
    original = ClockResult(primary, primary)
    if (
        order.shift != 0
        or opening is None
        or base.timer.origin_ms is None
        or base.action_ms is None
    ):
        return original
    _finite(opening)
    if primary.sync or primary.reason == "unexplained_feed_gap":
        return _inset_result(evidence, primary, base, events, order, peers, opening)
    if primary.reason == "no_continuous_death_anchor":
        method = "resumed_countdown"
        decision = _resume_decision(evidence, base, events, order, peers, opening)
    elif primary.reason in ("unconfirmed_sparse_feed", "unmatched_victims"):
        method = "continuous_banner"
        decision = _repeat_decision(evidence, base, events, order, peers, opening)
    else:
        return original
    return ClockResult(primary, decision, method) if decision else original


def _portrait_event_window(evidence, base, events, order, peers, opening, gaps):
    """Corroborate the event layer only. Never add a calibration peer."""
    if (
        len(base.inliers) != 2
        or len(base.pairs) != 2
        or evidence.overflow
        or evidence.inset
        or any(p.calibration_delta is not None for p in peers)
        or abs(base.timer.origin_ms - opening) > 150
    ):
        return None
    updated = _repeat_fit(evidence, base, events)
    if updated is None or len(updated.inliers) < 3:
        return None
    decision = _decide(updated, order, peers, opening=opening)
    event = _event_timing(updated, decision, opening)
    if event.source != "countdown":
        return None
    offset = event.offset_ms
    deaths = {}
    for e in events:
        if e["type"] == "kill":
            deaths.setdefault(str(e["targetId"]), []).append(e["t"])
    # Even a duplicate that lacks a continuous trace can veto the row.
    # Only its first appearance is checked, and it never earns extra votes.
    first = {}
    for uid, pts in evidence.original.appearances:
        first[uid] = min(pts, first.get(uid, pts))
    for uid, pts in first.items():
        times = deaths.get(uid.rsplit("-", 1)[-1], [])
        if (
            len(times) != 1
            or times[0] < base.action_ms
            or not -50 <= pts - times[0] - offset <= 400
        ):
            return None
    witnesses = set()
    for gap in gaps:
        if gap.player_uid not in first or gap.video_ms != first[gap.player_uid]:
            continue
        pid = gap.player_uid.rsplit("-", 1)[-1]
        t = deaths[pid][0]
        if (t, gap.video_ms) not in base.inliers:
            continue
        if not abs(gap.video_ms - gap.gap_ms - t - offset) <= 100:
            return None
        witnesses.add(pid)
    if len(witnesses) != 2:
        return None
    lo, hi = sorted(t for t, _ in base.inliers)
    start, end = lo + offset, hi + offset
    if (
        hi - lo < 2000
        or not base.video_window[0] <= start < end <= base.video_window[1]
        or any(not lo <= t <= hi for t, _ in updated.inliers)
        or any(start <= t <= end for t in evidence.nonlive)
        or any(a <= end and b >= start for a, b in base.outages)
    ):
        return None
    return EventWindow("portrait_countdown", offset, base.action_ms, lo, hi)


def witnessed_events(
    evidence, action_ms, events, order, peers, opening, result, gaps, edges
):
    """Attach a diagnostic event clock without revising either route verdict."""
    if order.shift != 0 or opening is None or action_ms is None:
        return None
    check = evidence.original.match(action_ms, events)
    if check.timer.origin_ms is None or result.method != "original":
        return None
    if result.primary.reason == "unconfirmed_sparse_feed":
        return _portrait_event_window(
            evidence, check, events, order, peers, opening, gaps
        )
    event = _event_timing(check, result.primary, opening)
    if event.source != "countdown":
        return None
    origin = check.timer.origin_ms
    start, end = check.video_window
    if not start <= origin < end:
        return None
    windows = drift_windows(
        edges, origin, outages=check.outages, nonlive=evidence.nonlive
    )
    return EventWindow(
        "countdown",
        event.offset_ms,
        action_ms,
        action_ms,
        end - event.offset_ms,
        windows,
    )
