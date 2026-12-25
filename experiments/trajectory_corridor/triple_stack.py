"""Estimate two hidden positions inside a stationary three-player stack.

Both players have to join the same small area, lose their independent
portraits, and separate again with verified identities. A still teammate
and unclaimed detections support holding their last verified positions.
Never claim the teammate's observation or join paths across layout loss.
"""

from itertools import combinations, groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .opening_overlap import _vote
from .physical_paths import _SPEED, _clear
from .recovery_guards import portrait_evidence
from .sustained_overlap import _segments, _strong, _visible_team
from .weak_observation import _grid


def _gaps(rows, times, live, u):
    for missing, indices in groupby(
        range(len(rows)), lambda i: rows[i][u]["position"] is None
    ):
        if not missing:
            continue
        group = list(indices)
        lo, hi = group[0], group[-1]
        if not lo or hi + 1 == len(rows) or not 4000 <= times[hi] - times[lo] <= 40000:
            continue
        prev = rows[lo - 1][u]
        if (
            not live[lo]
            or rows[lo][u].get("method") != "expired_observer_prior"
            or prev.get("position_source") != "prior_only"
            or prev.get("method") != "v2_last_or_next_location"
            or prev.get("identity_status") != "ambiguous"
            or prev.get("observation_ids")
            or not valid_point(prev.get("position"))
        ):
            continue
        for visible, run in groupby(group, live.__getitem__):
            if visible:
                part = list(run)
                if times[part[-1]] - times[part[0]] >= 4000:
                    yield lo, hi, u
                    break


def _pair(rows, times, live, u, v, start, step, ev):
    """Locate two simultaneous readings while the players are close."""
    near = None
    for i in range(start + step, len(rows) if step > 0 else -1, step):
        if abs(times[i] - times[start]) > 6500 or not live[i]:
            return
        p, q = rows[i][u], rows[i][v]
        if not valid_point(p["position"]) or not valid_point(q["position"]):
            return
        if not _strong(rows[i], times[i], u, ev) or not _strong(
            rows[i], times[i], v, ev
        ):
            continue
        if dist(p["position"], q["position"]) > 4.5:
            return
        if near is not None:
            if abs(times[near] - times[i]) <= 600:
                return i, near
            return
        near = i


def _contacts(raw, rows, times, ticks, targets, guide, start, stop, ev):
    """Both identities must lead repeated votes on free boxes upon merging."""
    votes = {u: [] for u in targets}
    for i in range(start, stop):
        tick = ticks.get(times[i])
        if not tick:
            continue
        for d in tick["detections"]:
            oid = d["detection_id"]
            if (
                d.get("visual_team_uid") != ev.teams[guide]
                or not 0.65 <= d.get("detector_score", 0) <= 1
                or not valid_point(d.get("center_plot"))
                or any(
                    oid in p.get("observation_ids", ())
                    for p in (*rows[i].values(), *raw["frames"][i]["players"])
                )
            ):
                continue
            for u, position in targets.items():
                if _vote(d, u) < 0.1 or not ev.allows(times[i], oid, u):
                    continue
                xy = d["center_plot"]
                if (
                    dist(xy, position) > 1.5
                    or dist(xy, rows[i][guide]["position"]) > 3.5
                    or (votes[u] and votes[u][-1] == i)
                ):
                    return False
                votes[u].append(i)
    return all(
        len(seq) >= 4
        and times[stop] - times[seq[-1]] <= 1000
        and times[seq[-1]] - times[seq[0]] >= 200
        and all(times[j] - times[i] <= 160 for i, j in pairwise(seq))
        for seq in votes.values()
    )


def _hidden(raw, rows, times, ticks, live, u, lo, hi):
    indices = []
    disputed = False
    for i in range(lo, hi + 1):
        p = rows[i][u]
        q = next(q for q in raw["frames"][i]["players"] if q["player_uid"] == u)
        if q.get("position") is not None or any(
            x.get("identity_status") == "assigned" or x.get("observation_ids")
            for x in (p, q)
        ):
            return
        if not live[i]:
            continue
        tick = ticks.get(times[i])
        if tick and any(
            d.get("visual_identity_scores", {}).get(u, 0) >= 0.2
            for d in tick["detections"]
        ):
            return
        if any(
            x.get("position_candidates") or x.get("identity_status") != "unassigned"
            for x in (p, q)
        ):
            # A disputed reading may close the interval, never bridge it.
            if times[hi] - times[i] > 200:
                return
            disputed = True
        if not disputed:
            indices.append(i)
    return indices


def _held_position(raw, rows, times, who, anchors, prior, stop, ev):
    """Prefer the last direct reading when two original portraits agree.

    The held prior can originate from a blended detection during the merge.
    A tracked or changing anchor offers no reason to shift that prior.
    """
    positions = []
    for i in anchors:
        p = rows[i][who]
        q = next(q for q in raw["frames"][i]["players"] if q["player_uid"] == who)
        if (
            p.get("position_source") != "observed"
            or q.get("position_source") != "observed"
            or q.get("identity_status") != "assigned"
            or q.get("position") != p["position"]
            or q.get("observation_ids") != p["observation_ids"]
            or dist(p["position"], prior) > 1
        ):
            return prior
        positions.append(p["position"])
    if dist(*positions) > 0.5 or any(
        _strong(rows[i], times[i], who, ev) for i in range(anchors[-1] + 1, stop)
    ):
        return prior
    return positions[-1]


def _hold(times, live, indices, prior, position):
    """Constrain the small entry correction from the last retained frame."""
    origin = times[indices[0] - 1]
    delta = dist(prior, position)
    points = []
    for i in indices:
        allowance = _SPEED * (times[i] - origin)
        xy = list(position)
        if allowance < delta:
            xy = [a + (b - a) * allowance / delta for a, b in zip(prior, position)]
        point = dict(video_ms=times[i], position=xy)
        if not live[i - 1]:
            point["break_before"] = True
        points.append(point)
    return points


def _block(raw, fs, rows, times, ticks, live, team, first, second, ev, surface):
    lo, hi, u = first
    next_lo, _, v = second
    left = rows[lo - 1][u]["position"]
    right = rows[next_lo - 1][v]["position"]
    if not 0.25 <= dist(left, right) <= 3:
        return
    entering = _pair(rows, times, live, u, v, lo, -1, ev)
    if not entering:
        return
    a, entry = entering
    visible = team - {u, v}
    guides = [
        q
        for q in visible
        if all(
            valid_point(rows[i][q]["position"])
            and dist(rows[i][q]["position"], left) <= 3.5
            and dist(rows[i][q]["position"], right) <= 3.5
            for i in range(lo, hi + 1)
            if live[i]
        )
    ]
    if len(guides) != 1:
        return
    guide = guides[0]
    if any(
        dist(rows[i][guide]["position"], rows[lo][guide]["position"]) > 1.25
        for i in range(lo, hi + 1)
        if live[i]
    ):
        return
    merging = _pair(rows, times, live, v, guide, next_lo, -1, ev)
    exit_u = _pair(rows, times, live, u, guide, hi, 1, ev)
    exit_v = _pair(rows, times, live, v, guide, hi, 1, ev)
    if (
        not merging
        or not exit_u
        or not exit_v
        or not entry < merging[0] < merging[1] < lo
    ):
        return
    b = max(exit_u[0], exit_v[0])
    # Each disappearance must follow a steady, observed position. The
    # second player may leave with the guide before becoming visible again.
    for who, start, anchor, returned, prior in (
        (u, lo, entry, exit_u, left),
        (v, next_lo, merging[1], exit_v, right),
    ):
        if any(
            not valid_point(rows[i][who]["position"])
            or dist(rows[i][who]["position"], prior) > 1.5
            for i in range(anchor, start)
        ):
            return
        # A raw reading discarded by the solver can contradict a static
        # entry even when the held prior itself never changes.
        for frame in raw["frames"][anchor:start]:
            measured = next(
                (p.get("position") for p in frame["players"] if p["player_uid"] == who),
                None,
            )
            if measured is not None and (
                not valid_point(measured) or dist(measured, prior) > 1.5
            ):
                return
        if dist(rows[hi + 1][who]["position"], prior) > 2.5:
            return
        if any(rows[i][who].get("break_before") for i in range(anchor + 1, start)):
            return
        if any(
            not valid_point(rows[i][who]["position"])
            or (i > hi + 1 and rows[i][who].get("break_before"))
            or dist(rows[i][who]["position"], rows[i][guide]["position"]) > 4.5
            for i in range(hi + 1, returned[0] + 1)
        ):
            return
        if not _segments(raw, fs, rows, times, live, visible | {who}, who, a, b):
            return
    if any(
        nonlive_frame(t) or t.get("cut") or t.get("validity", {}).get("cut")
        for t in ticks.values()
        if times[a] <= t["video_ms"] <= times[b]
    ):
        return
    for i in range(a, b + 1):
        native = raw["frames"][i]
        if any(f.get("validity", {}).get("cut") for f in (fs[i], native)) or any(
            rows[i][q].get("boundary_reason") for q in (u, v)
        ):
            return
        # The solver can retain an assignment rejected by the original
        # observation stream. Do not use a box owned by someone else.
        for q in team:
            ids = rows[i][q].get("observation_ids", ())
            if ids and any(
                oid in p.get("observation_ids", ())
                for oid in ids
                for p in native["players"]
                if p["player_uid"] != q
            ):
                return
    valid = [i for i in range(a, b + 1) if live[i]]
    if not _visible_team(rows, times, valid, visible, guide, ev):
        return
    estimates = {
        u: _held_position(raw, rows, times, u, entering, left, lo, ev),
        v: _held_position(raw, rows, times, v, merging, right, next_lo, ev),
    }
    if not 0.25 <= dist(estimates[u], estimates[v]) <= 3:
        return
    # Keep the original free-box support and veto a correction if the same
    # identity votes no longer agree with the proposed positions.
    for targets in ({u: left, v: right}, estimates):
        if not _contacts(raw, rows, times, ticks, targets, guide, merging[1], lo, ev):
            return
    result = []
    for who, start, prior in ((u, lo, left), (v, next_lo, right)):
        indices = _hidden(raw, rows, times, ticks, live, who, start, hi)
        position = estimates[who]
        if (
            not indices
            or not _clear(surface, prior, position)
            or any(dist(rows[i][guide]["position"], position) > 3.5 for i in indices)
        ):
            return
        # Do not leave a speed or wall violation at a retained exit.
        if indices[-1] == hi and not rows[hi + 1][who].get("break_before"):
            end = rows[hi + 1][who]["position"]
            if dist(position, end) > _SPEED * (times[hi + 1] - times[hi]) or not _clear(
                surface, position, end
            ):
                return
        result.append(
            dict(
                player_uid=who,
                guide=guide,
                reason="stationary_triple_stack",
                start_ms=times[a],
                end_ms=times[b],
                points=_hold(times, live, indices, prior, position),
            )
        )
    return result


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    fs = route["frames"]
    live = list(map(valid_minimap_frame, fs))
    ev = None
    out = []
    for team_id in dict.fromkeys(p.get("team_uid") for p in roster.values()):
        team = {q for q, p in roster.items() if p.get("team_uid") == team_id}
        agents = {(roster[q].get("agent") or "").casefold() for q in team}
        if not team_id or len(team) != 5 or len(agents) != 5 or "" in agents:
            continue
        gaps = sorted(
            gap
            for q in team
            if not teleport_agent(roster[q]["agent"])
            for gap in _gaps(rows, times, live, q)
        )
        for first, second in combinations(gaps, 2):
            if (
                first[1] != second[1]
                or not 0 < times[second[0]] - times[first[0]] <= 6000
            ):
                continue
            if ev is None:
                ev = portrait_evidence(raw)
                ticks = {t["video_ms"]: t for t in obs}
                surface = load(source, fs)
                if surface is None:
                    return []
            stack = _block(
                raw, fs, rows, times, ticks, live, team, first, second, ev, surface
            )
            if stack:
                out.extend(stack)
    return out
