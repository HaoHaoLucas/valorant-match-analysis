"""Recheck ambiguous priors against a connected sequence of team-colored minimap detections."""

from bisect import bisect_left, bisect_right
from itertools import groupby
import math

from .trajectory_route_appearance import valid
from .trajectory_route_visible_gaps import _spans, _team_samples, _trace_team_centers
from .trajectory_routes import SPEED, _estimate


def _eligible(state, include_shared=False):
    if (
        state.get("method")
        in (
            "team_cluster_visual_prior",
            "death_marker_bridge",
            "backward_team_cluster",
            "continuous_minimap_cut",
        )
        or state.get("position") is None
        or state.get("identity_status") != "ambiguous"
        or state.get("observation_ids")
        or (state.get("provenance") or {}).get("human_confirmed")
    ):
        return False
    source = state.get("position_source")
    return (
        source in ("prior_only", "extrapolated")
        or include_shared
        and source in ("tracked", "interpolated", "group_shared")
    )


def _visual_endpoint(p):
    return p.get("position") is not None and p.get("position_source") in ("tracked", "observed")


def _named_support(states, times, anchor, step, start, stop):
    i = anchor
    while start <= i < stop and abs(times[i] - times[anchor]) <= 2000:
        p = states[i]
        if p.get("position") is None or p.get("position_source") in ("prior_only", "extrapolated"):
            break
        if p.get("position_source") == "observed" and p.get("identity_status") == "assigned":
            return i
        i += step
    return None


def _candidate_path(states, times, anchors, readings, start, end, team, diameter, surface):
    paths = []
    for anchor in anchors:
        forward = anchor < start
        knots = _trace_team_centers(
            states, times, anchor, readings if forward else reversed(readings), team, diameter, surface
        )
        if len(knots) < 4:
            return
        # Compare interior traces only where both have evidence. At the clip
        # opening, allow a single detector interval before the first center.
        other = anchors[-1] if forward else anchors[0]
        k, pos, _ = knots[-1]
        if other != anchor:
            if abs(times[other] - times[k]) <= 850 and math.dist(
                pos, states[other]["position"]
            ) <= SPEED * abs(times[other] - times[k]):
                knots.append((other, states[other]["position"], None))
        elif times[k] - times[start] <= 225:
            if k != start:
                knots.append((start, pos, None))
        else:
            return
        knots.sort(key=lambda item: item[0])
        path = {}
        for (a, pa, ida), (b, pb, idb) in zip(knots, knots[1:]):
            ids = [d for d in (ida, idb) if d]
            for i in range(max(a, start), min(b, end) + 1):
                weight = (times[i] - times[a]) / (times[b] - times[a])
                path[i] = ([(1 - weight) * x + weight * y for x, y in zip(pa, pb)], ids)
        paths.append(path)
    proposal = []
    for i in range(start, end + 1):
        if not all(i in path for path in paths):
            proposal.append((states[i]["position"], []))
            continue
        xy, ids = paths[0][i]
        if len(paths) == 2:
            other, extra = paths[1][i]
            if math.dist(xy, other) > diameter:
                proposal.append((states[i]["position"], []))
                continue
            xy = [(x + y) / 2 for x, y in zip(xy, other)]
            ids = list(dict.fromkeys(ids + extra))
        if surface and surface.distance_at(xy) > 1.0:
            return
        proposal.append((xy, ids))
    return proposal


def _rejoin(states, times, start, proposal, lo, hi):
    """Keep existing positions near the endpoints and rejoin within the motion envelope."""
    updates = list(proposal)
    for edge, direction in ((lo - 1, 1), (hi + 1, -1)):
        if not 0 <= edge < len(updates):
            continue
        fixed = states[start + edge]["position"]
        j = edge + direction
        while lo <= j <= hi and math.dist(fixed, updates[j][0]) > SPEED * abs(
            times[start + j] - times[start + edge]
        ):
            j += direction
        if not lo <= j <= hi:
            return []
        point, ids = updates[j]
        for k in range(edge + direction, j, direction):
            w = (times[start + k] - times[start + edge]) / (times[start + j] - times[start + edge])
            updates[k] = ([(1 - w) * x + w * y for x, y in zip(fixed, point)], ids)
    return [(start + j, *updates[j]) for j in range(lo, hi + 1)]


def _recheck(states, times, lo, hi, first, last, samples, indices, team, diameter, surface):
    anchors = [
        i for i in (first - 1, last + 1) if lo <= i < hi and states[i].get("position") is not None
    ]
    # A missing sample inside a valid life segment can start a new backward
    # trace. Never carry the trace across that sample or a cut/death boundary.
    opening = first == 0 or (first > lo and states[first - 1].get("position") is None)
    if (
        not anchors
        or (len(anchors) == 1 and (not opening or anchors[0] <= last))
        or not all(_visual_endpoint(states[a]) for a in anchors)
    ):
        return
    named = [_named_support(states, times, a, -1 if a < first else 1, lo, hi) for a in anchors]
    named = [n for n in named if n is not None]
    if not named:
        return
    readings = samples[bisect_left(indices, first) : bisect_right(indices, last)]
    proposal = _candidate_path(states, times, anchors, readings, first, last, team, diameter, surface)
    if not proposal:
        return
    # A few pixels of jitter should never displace a usable existing estimate.
    support = [
        dict(video_ms=times[n], source="observed", observation_ids=states[n].get("observation_ids", []))
        for n in named
    ]
    delta = [
        math.dist(xy, states[first + j]["position"]) if ids else 0.0
        for j, (xy, ids) in enumerate(proposal)
    ]
    updates = []
    for separated, group in groupby(range(len(delta)), key=lambda j: delta[j] > diameter):
        if not separated:
            continue
        block = list(group)
        lo_idx, hi_idx = block[0], block[-1]
        ks = indices[bisect_left(indices, first + lo_idx) : bisect_right(indices, first + hi_idx)]
        if any(
            large and sum(1 for _ in run) >= 3
            for large, run in groupby(ks, key=lambda k: delta[k - first] > 2 * diameter)
        ):
            updates.extend(_rejoin(states, times, first, proposal, lo_idx, hi_idx))
    if surface and any(surface.distance_at(xy) > 1.0 for _, xy, _ in updates):
        return
    for i, xy, ids in updates:
        p = states[i]
        radius = diameter + SPEED * min(abs(times[i] - times[n]) for n in named)
        _estimate(p, xy, "prior_only", "team_cluster_visual_prior", radius, support)
        p["group_evidence_ids"] = ids
        p["identity_candidates"] = []


def apply(routes, source, centers, surface=None):
    frames = routes["frames"]
    rect = (source.get("registration") or {}).get("rect")
    if not rect or not source.get("avatar_diameter_px") or not centers.get("frames"):
        return
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    times = [f["video_ms"] for f in frames]
    samples = _team_samples(routes, centers, {t: i for i, t in enumerate(times)})
    indices = [k for k, _ in samples]
    allowed = [valid(f) for f in frames]
    states = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for p in f["players"]:
            states[p["player_uid"]].append(p)
    for p in routes["roster"]:
        seq = states[p["player_uid"]]
        for lo, hi in _spans(frames, seq, times, allowed):
            for include_shared in (False, True):
                for weak, group in groupby(
                    range(lo, hi), key=lambda i: _eligible(seq[i], include_shared)
                ):
                    if not weak:
                        continue
                    ids = list(group)
                    first, last = ids[0], ids[-1]
                    if not 800 <= times[last] - times[first] <= 30000:
                        continue
                    if include_shared and (
                        first == lo
                        or last + 1 == hi
                        or not any(
                            seq[i].get("position_source") == "group_shared"
                            or seq[i].get("method") == "crowded_teammate_position_prior"
                            for i in ids
                        )
                    ):
                        continue
                    _recheck(
                        seq,
                        times,
                        lo,
                        hi,
                        first,
                        last,
                        samples,
                        indices,
                        p["team_uid"],
                        diameter,
                        surface,
                    )
