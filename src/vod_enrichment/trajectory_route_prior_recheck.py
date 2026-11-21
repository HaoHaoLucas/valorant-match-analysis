"""Recheck ambiguous priors against a connected sequence of team-colored minimap detections."""

from bisect import bisect_left, bisect_right
from functools import cache
from itertools import groupby
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_visible_gaps import _spans, _team_samples, _trace_team_centers, _visible_cuts
from .trajectory_routes import SPEED, _estimate


def _eligible(state, include_shared=False):
    if (
        state.get("method")
        in (
            "team_cluster_visual_prior",
            "crowd_opening_prior",
            "crowd_consensus_prior",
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


def _candidate_path(
    states,
    times,
    anchors,
    readings,
    start,
    end,
    team,
    diameter,
    surface,
    *,
    through=False,
    same_centers=False,
):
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
            elif through:
                return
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
            if math.dist(xy, other) > diameter or (same_centers and set(ids) != set(extra)):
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
    _apply_proposal(states, times, first, proposal, indices, named, diameter, surface)


def _apply_proposal(
    states,
    times,
    first,
    proposal,
    indices,
    named,
    diameter,
    surface,
    *,
    readings=None,
    method="team_cluster_visual_prior",
    uncolored=(),
):
    # A few pixels of jitter should never displace a usable existing estimate.
    support = [
        dict(video_ms=times[n], source="observed", observation_ids=states[n].get("observation_ids", []))
        for n in named
    ]
    delta = [
        math.dist(xy, states[first + j]["position"])
        if ids and (readings is None or _eligible(states[first + j]))
        else 0.0
        for j, (xy, ids) in enumerate(proposal)
    ]
    # For crowd repairs, consecutive detector samples must actually contain one
    # of the supporting centers. Interpolated frames cannot cast extra votes.
    votes = (
        {k for k, row in readings if set(proposal[k - first][1]).intersection(did for _, _, did in row)}
        if readings is not None
        else None
    )
    threshold = diameter if method == "crowd_consensus_prior" else 2 * diameter
    updates = []
    for separated, group in groupby(range(len(delta)), key=lambda j: delta[j] > diameter):
        if not separated:
            continue
        block = list(group)
        lo_idx, hi_idx = block[0], block[-1]
        ks = indices[bisect_left(indices, first + lo_idx) : bisect_right(indices, first + hi_idx)]
        if any(
            large and sum(1 for _ in run) >= 3
            for large, run in groupby(
                ks, key=lambda k: delta[k - first] > threshold and (votes is None or k in votes)
            )
        ):
            updates.extend(_rejoin(states, times, first, proposal, lo_idx, hi_idx))
    if surface and any(surface.distance_at(xy) > 1.0 for _, xy, _ in updates):
        return
    for i, xy, ids in updates:
        p = states[i]
        radius = diameter + SPEED * min(abs(times[i] - times[n]) for n in named)
        _estimate(p, xy, "prior_only", method, radius, support)
        p["group_evidence_ids"] = ids
        if readings is None:
            p["identity_candidates"] = []
        elif uncolored:
            p["uncolored_evidence_ids"] = [did for did in ids if did in uncolored]


def _crowd_consensus(states, times, first, last, samples, indices, team, diameter, surface):
    anchors = [first - 1, last + 1]
    if (
        times[anchors[1]] - times[anchors[0]] > 12000
        or not all(named_root(states[k]) for k in anchors)
        or any(states[k].get("break_before") for k in range(first, last + 2))
        or not any(
            _eligible(p) and len(p.get("identity_candidates") or []) > 1
            for p in states[first : last + 1]
        )
    ):
        return
    readings = samples[bisect_left(indices, first) : bisect_right(indices, last)]
    proposal = _candidate_path(
        states,
        times,
        anchors,
        readings,
        first,
        last,
        team,
        diameter,
        surface,
        through=True,
        same_centers=True,
    )
    if proposal:
        _apply_proposal(
            states,
            times,
            first,
            proposal,
            indices,
            anchors,
            diameter,
            surface,
            readings=readings,
            method="crowd_consensus_prior",
        )


def _near_team(samples, times, j, step, xy, team, diameter):
    k = samples[j][0]
    # A nearby center in the same frame alone cannot bracket a color dropout.
    for n in range(j + step, len(samples) if step > 0 else -1, step):
        other, readings = samples[n]
        dt = abs(times[other] - times[k])
        if dt > 1050:
            break
        limit = min(1.5 * diameter, 0.6 * diameter + SPEED * dt)
        if any(t == team and math.dist(pos, xy) <= limit for t, pos, _ in readings):
            return True
    return False


def _cut_readings(frames, rows, samples, team, diameter, times):
    """Retain uncolored centers only near team evidence on both sides of a short dropout."""
    result = []
    uncolored = set()
    for j, (k, detections) in enumerate(samples):
        if j in (0, len(samples) - 1):
            result.append((k, detections))
            continue
        claimed = {did for p in frames[k]["players"] for did in p.get("observation_ids") or []}
        neutral = [
            d for d in rows[times[k]]["detections"] if not d.get("color") and d["id"] not in claimed
        ]
        extras = []
        for d in neutral:
            xy = d["position"]
            if any(t != team and math.dist(xy, pos) <= diameter for t, pos, _ in detections):
                continue

            if all(_near_team(samples, times, j, step, xy, team, diameter) for step in (-1, 1)):
                extras.append((team, xy, d["id"]))
                uncolored.add(d["id"])
        result.append((k, detections + extras))
    return result[1:-1], uncolored


def _precut_anchor(frames, states, times, start, end, diameter, cuts):
    # A spectator cut is usable only when all intervening native frames retain
    # the registered minimap and the same player's visual track spans the cut.
    left = start - 1
    while left >= 0 and frames[left].get("validity", {}).get("cut"):
        left -= 1
    if (
        left < 0
        or left == start - 1
        or states[left].get("position") is None
        or frames[left]["round_uid"] != frames[start]["round_uid"]
        or math.dist(states[left]["position"], states[start]["position"]) <= diameter
        or not all(k in cuts() for k in range(left + 1, start))
    ):
        return
    edge = left
    while (
        left > 0
        and states[left].get("position_source") in ("interpolated", "extrapolated")
        and not states[left].get("break_before")
        and valid(frames[left - 1])
        and frames[left - 1]["round_uid"] == frames[edge]["round_uid"]
        and times[edge] - times[left - 1] <= 125
    ):
        left -= 1
    if not _visual_endpoint(states[left]):
        return
    earliest = left
    while (
        earliest
        and valid(frames[earliest - 1])
        and frames[earliest - 1]["round_uid"] == frames[left]["round_uid"]
        and times[left] - times[earliest - 1] <= 2000
        and not states[earliest].get("break_before")
    ):
        earliest -= 1
    observed = _named_support(states, times, left, -1, earliest, left + 1)
    if observed is None or not states[observed].get("observation_ids"):
        return
    section = states[observed : end + 1]
    if (
        any(
            s.get("verified_displacement") or s.get("camera_gap_estimate") or s["life_state"] == "dead"
            for s in section
        )
        or len({s["life_segment_id"] for s in section if s.get("life_segment_id")}) > 1
    ):
        return
    return left, observed


def _crowded_opening(
    frames, states, times, start, stop, samples, indices, team, diameter, surface, rows, cuts
):
    if start == stop or not _eligible(states[start]):
        return
    end = start
    while end < stop and _eligible(states[end], True):
        if times[end] - times[start] > 12000 or (end != start and states[end].get("break_before")):
            return
        end += 1
    if (
        end == stop
        or times[end] - times[start] < 800
        or not any(
            s.get("group_id") or len(s.get("identity_candidates") or []) > 1 for s in states[start:end]
        )
    ):
        return
    right = states[end]
    if not named_root(right) or right.get("break_before"):
        return
    readings = samples[bisect_left(indices, start) : bisect_left(indices, end)]
    anchors = [end]
    named = [end]
    uncolored = set()
    if start:
        left_anchor = _precut_anchor(frames, states, times, start, end, diameter, cuts)
        if left_anchor is None:
            return
        left, observed = left_anchor
        # Include the two actual endpoints when corroborating uncolored centers.
        pad = [
            (left, [(team, states[left]["position"], None)]),
            *readings,
            (end, [(team, right["position"], None)]),
        ]
        readings, uncolored = _cut_readings(frames, rows, pad, team, diameter, times)
        anchors.insert(0, left)
        named.insert(0, observed)
    proposal = _candidate_path(
        states, times, anchors, readings, start, end - 1, team, diameter, surface, through=True
    )
    if proposal:
        _apply_proposal(
            states,
            times,
            start,
            proposal,
            indices,
            named,
            diameter,
            surface,
            readings=readings,
            method="crowd_opening_prior",
            uncolored=uncolored,
        )


def apply(routes, source, centers, surface=None):
    frames = routes["frames"]
    rect = (source.get("registration") or {}).get("rect")
    if not rect or not source.get("avatar_diameter_px") or not centers.get("frames"):
        return
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    times = [f["video_ms"] for f in frames]
    samples = _team_samples(routes, centers, {t: i for i, t in enumerate(times)})
    indices = [k for k, _ in samples]
    rows = {row["video_ms"]: row for row in centers["frames"]}

    @cache
    def cuts():
        return _visible_cuts(frames, source)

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
                    if include_shared:
                        if first == lo or last + 1 == hi:
                            continue
                        if not any(
                            seq[i].get("position_source") == "group_shared"
                            or seq[i].get("method") == "crowded_teammate_position_prior"
                            for i in ids
                        ):
                            _crowd_consensus(
                                seq,
                                times,
                                first,
                                last,
                                samples,
                                indices,
                                p["team_uid"],
                                diameter,
                                surface,
                            )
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
            _crowded_opening(
                frames,
                seq,
                times,
                lo,
                hi,
                samples,
                indices,
                p["team_uid"],
                diameter,
                surface,
                rows,
                cuts,
            )
