"""Read-only, grouped time holdouts and RIB life-evidence diagnostics.

Use the same banner projection and countdown veto as the frozen run.
The tests never feed coordinates or inferred player paths into a clock fit.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict

from src.vod_enrichment.trajectory_banner_clock import fit_banner_clock
from src.vod_enrichment.trajectory_clock import _finite


def _kill_events(rnd):
    keys = set()
    for event in rnd["events"]:
        if event["type"] == "kill":
            t = _finite(event["t"])
            pid = str(event["targetId"])
            if (t, pid) in keys:
                raise ValueError("Duplicate kill time for one victim")
            keys.add((t, pid))
            yield dict(type="kill", t=t, targetId=pid)


def anchor_distance(times, t):
    """Describe a query on an ordered, deduplicated list of RIB inlier times."""
    i = bisect_left(times, _finite(t))
    if not times:
        return dict(region="unsupported", nearest_ms=None, span_ms=None)
    if i < len(times) and times[i] == t:
        return dict(region="anchor", nearest_ms=0, span_ms=0)
    if not i:
        return dict(region="prefix", nearest_ms=times[0] - t, span_ms=None)
    if i == len(times):
        return dict(region="suffix", nearest_ms=t - times[-1], span_ms=None)
    return dict(
        region="interior",
        nearest_ms=min(t - times[i - 1], times[i] - t),
        span_ms=times[i] - times[i - 1],
    )


def held_out_banners(rnd, evidence, observed, *, radius_ms=0):
    """One row per RIB kill, including missing targets and failed holdout fits.

    Exclude every death of every victim within the requested temporal radius.
    Other victims sharing the held-out native onset cannot act as anchors.
    Keep the countdown as a veto only. We report extrapolation separately.
    """
    if _finite(radius_ms) < 0:
        raise ValueError("Negative holdout radius")
    if evidence.round_uid.rpartition("-r")[2] != f"{rnd['roundNum']:03d}":
        raise ValueError("Wrong replay round")
    events = list(_kill_events(rnd))
    original = fit_banner_clock(events, evidence, observed.policy)
    if original.guarded_fit(rnd["freezetimeEndT"], observed).reason:
        raise ValueError("Cannot audit a rejected full clock")
    targets = {
        (m.t, m.banner.player_uid.rsplit("-", 1)[1]): m.banner for m in original.matches
    }
    rejected = dict(original.rejected)
    victims = defaultdict(list)
    for event in events:
        victims[event["t"]].append(event["targetId"])
    for t, group in sorted(victims.items()):
        excluded = {e["targetId"] for e in events if abs(e["t"] - t) <= radius_ms}
        withheld = {b.onset_ms for (_, pid), b in targets.items() if pid in excluded}
        excluded.update(
            pid for (_, pid), b in targets.items() if b.onset_ms in withheld
        )
        remaining = [e for e in events if e["targetId"] not in excluded]
        fold = fit_banner_clock(remaining, evidence, observed.policy)
        fit = fold.guarded_fit(rnd["freezetimeEndT"], observed)
        anchors = sorted({stamp for stamp, _ in fit.inliers})
        for pid in sorted(group):
            banner = targets.get((t, pid))
            predicted = fit.clock.video_ms(t) if fit.clock else None
            error = None
            if banner and predicted is not None:
                error = banner.onset_ms - (predicted + observed.policy.latency_ms)
            yield dict(
                t=t,
                pid=pid,
                radius_ms=radius_ms,
                excluded=sorted(excluded),
                target_reason=None if banner else rejected[pid],
                fit_reason=fit.reason,
                prediction_ms=predicted,
                onset_ms=banner.onset_ms if banner else None,
                previous_ms=banner.previous_ms if banner else None,
                first_read_ms=banner.first_read_ms if banner else None,
                confirmation_ms=banner.confirmation_ms if banner else None,
                error_ms=error,
                anchors=anchors,
                **anchor_distance(anchors if fit.clock else (), t),
            )


def state_changes(rnd):
    """Check death flags against original kill records and subsequent snapshots.

    A false-to-true transition is only a return candidate if a kill preceded
    the change in that same dead interval. Conflicting rows at one timestamp
    are unknown. A subsequent position is corroboration, never a time label.
    """
    kills = defaultdict(list)
    snapshots = defaultdict(list)
    for event in _kill_events(rnd):
        kills[event["targetId"]].append(event["t"])
    for event in rnd["events"]:
        if event["type"] == "snapshot":
            snapshots[str(event["actorId"])].append(_finite(event["t"]))
    for pid, rows in rnd["playerStates"].items():
        by_time = defaultdict(set)
        for row in rows:
            value = row.get("alive")
            by_time[_finite(row["t"])].add(value if type(value) is bool else None)
        times = sorted(kills[pid])
        positions = sorted(snapshots[pid])
        state = dead_since = None
        for t, values in sorted(by_time.items()):
            current = next(iter(values)) if len(values) == 1 else None
            if current is None:
                state = dead_since = None
                yield dict(t=t, pid=pid, kind="unknown")
                continue
            i = bisect_left(times, t)
            next_kill = times[i] if i < len(times) else None
            start = bisect_right(positions, t)
            stop = (
                len(positions)
                if next_kill is None
                else bisect_left(positions, next_kill)
            )
            if state is True and not current:
                dead_since = t
                yield dict(
                    t=t,
                    pid=pid,
                    kind="dead",
                    kill_at_t=next_kill == t,
                    next_kill=next_kill,
                    later_snapshots=max(0, stop - start),
                )
            elif state is False and current:
                has_kill = (
                    dead_since is not None and i > 0 and times[i - 1] >= dead_since
                )
                yield dict(
                    t=t,
                    pid=pid,
                    kind="return",
                    prior_kill=times[i - 1] if has_kill else None,
                    dead_since=dead_since,
                    next_kill=next_kill,
                    later_snapshots=max(0, stop - start),
                )
                dead_since = None
            state = current
