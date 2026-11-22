"""Follow an isolated visible portrait from its last named reading to a killfeed death."""

from bisect import bisect_left, bisect_right
from itertools import combinations, pairwise
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_prior_recheck import _rejoin
from .trajectory_routes import SPEED, _estimate


def _follow(samples, times, root, position, stop, uid, team, diameter, surface):
    reachable = [position]
    last = root
    knots = []
    for t in times[bisect_right(times, root) : bisect_left(times, stop)]:
        if t - last > 850:
            return
        candidates, owners, colors = samples[t]
        possible = [
            point
            for point in candidates
            if point.get("id")
            and point.get("position")
            and all(0 <= v <= 100 for v in point["position"])
            and any(
                math.dist(point["position"], xy) <= SPEED * (t - last) + 0.2 * diameter
                for xy in reachable
            )
        ]
        if not possible:
            continue
        if any(
            owners.get(p["id"], set()) - {uid}
            or colors.get(p.get("color")) not in (None, team)
            for p in possible
        ):
            return
        reachable = [p["position"] for p in possible]
        if any(
            math.dist(a, b) > 0.65 * diameter for a, b in combinations(reachable, 2)
        ):
            return
        last = t
        xy = [sum(p[i] for p in reachable) / len(reachable) for i in (0, 1)]
        if not surface or surface.distance_at(xy) <= 1:
            knots.append((t, xy, [p["id"] for p in possible]))
    if len(knots) < 4 or stop - knots[-1][0] > 300:
        return
    if any(b - a > 850 for a, b in pairwise([root, *(k[0] for k in knots)])):
        return
    return knots


def _apply_span(states, times, start, end, root, knots, diameter, surface):
    ticks = [t for t, _, _ in knots]
    proposal = [(states[start - 1]["position"], [])]
    for t in times[start : end + 1]:
        j = bisect_right(ticks, t) - 1
        a, x, ids = knots[j]
        b, y, other = knots[min(j + 1, len(knots) - 1)]
        weight = (t - a) / (b - a) if b > a else 0
        proposal.append(
            ([u + (v - u) * weight for u, v in zip(x, y)], sorted(set(ids + other)))
        )
    if all(
        math.dist(q[0], states[start - 1 + j]["position"]) < diameter
        for j, q in enumerate(proposal)
    ):
        return
    updates = _rejoin(states, times, start - 1, proposal, 1, end - start + 1)
    if (
        not updates
        or surface
        and any(surface.distance_at(xy) > 1 for _, xy, _ in updates)
    ):
        return
    # Check the join and every interior step at the native video frame rate.
    positions = [
        (start - 1, states[start - 1]["position"]),
        *((i, xy) for i, xy, _ in updates),
    ]
    if any(
        math.dist(x, y) > SPEED * (times[j] - times[i]) + 0.001
        for (i, x), (j, y) in pairwise(positions)
    ):
        return
    support = [
        dict(
            video_ms=knots[0][0],
            source="observed",
            observation_ids=root["observation_ids"],
        )
    ]
    for i, xy, ids in updates:
        state = states[i]
        _estimate(
            state,
            xy,
            "prior_only",
            "terminal_visible_center_prior",
            diameter + SPEED * (times[i] - knots[0][0]),
            support,
        )
        state["group_evidence_ids"] = ids
        state.pop("velocity_bridge_index", None)
        state.pop("motion_model", None)
    return dict(
        player_uid=root["player_uid"],
        first_ms=times[start],
        last_ms=times[end],
        named_ms=knots[0][0],
        center_samples=len(knots) - 1,
    )


def _prior(p):
    return (
        p.get("method") == "one_sided_visual_prior"
        and p.get("position") is not None
        and p.get("identity_status") == "ambiguous"
        and p.get("position_source") == "prior_only"
        and not p.get("observation_ids")
    )


def apply(routes, bundle, source, centers, surface=None):
    rect = (source.get("registration") or {}).get("rect")
    diameter_px = source.get("avatar_diameter_px")
    if not rect or not diameter_px:
        return []
    diameter = 100 * diameter_px / max(rect[2:])
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    source_frames = {f["video_ms"]: f for f in bundle["frames"]}
    samples = {}
    roots = {}
    teams = {p["player_uid"]: p.get("team_uid") for p in bundle["roster"]}
    colors = centers.get("team_colors", {})
    for f in centers.get("frames", ()):
        t = f["video_ms"]
        raw = source_frames.get(t)
        if not raw or not valid(raw):
            continue
        owners = {}
        for p in raw["players"]:
            if named_root(p):
                roots.setdefault(p["player_uid"], {})[t] = p
                for key in p["observation_ids"]:
                    owners.setdefault(key, set()).add(p["player_uid"])
        samples[t] = (f["detections"], owners, colors)
    sample_times = sorted(samples)
    results = []
    for uid, named in roots.items():
        team = teams.get(uid)
        if not team:
            continue
        states = [
            next(p for p in f["players"] if p["player_uid"] == uid) for f in frames
        ]
        named_times = sorted(named)
        for i in range(1, len(states)):
            if (
                states[i].get("method") != "named_opponent_killfeed"
                or states[i].get("life_state") != "dead"
                or not _prior(states[i - 1])
            ):
                continue
            start = i - 1
            while start and _prior(states[start - 1]):
                start -= 1
            if (
                not start
                or states[start - 1].get("position") is None
                or times[i] - times[start] < 800
            ):
                continue
            j = bisect_left(named_times, times[start]) - 1
            if j < 0 or times[start] - named_times[j] > 1800:
                continue
            t0 = named_times[j]
            root = named[t0]
            begin = bisect_left(times, t0)
            if any(
                not valid(f) or not valid(source_frames.get(f["video_ms"], {}))
                for f in frames[begin:i]
            ):
                continue
            span = states[begin:i]
            if (
                len({p["life_segment_id"] for p in span if p.get("life_segment_id")})
                > 1
                or any(
                    p.get("life_state") == "dead"
                    or (p.get("provenance") or {}).get("human_confirmed")
                    for p in span
                )
                or any(
                    p.get("break_before") or p.get("verified_displacement")
                    for p in span[1:]
                )
            ):
                continue
            knots = _follow(
                samples,
                sample_times,
                t0,
                root["position"],
                times[i],
                uid,
                team,
                diameter,
                surface,
            )
            if knots:
                knots.insert(0, (t0, root["position"], root["observation_ids"]))
                change = _apply_span(
                    states, times, start, i - 1, root, knots, diameter, surface
                )
                if change:
                    results.append(change)
    return results
