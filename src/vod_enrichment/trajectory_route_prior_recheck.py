"""Recheck ambiguous priors against a connected sequence of team-colored minimap detections."""

from bisect import bisect_left, bisect_right
from functools import cache
from itertools import groupby, pairwise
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
            "compact_team_opening_prior",
            "companion_region_prior",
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
    opening_lead_ms=225,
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
        elif times[k] - times[start] <= opening_lead_ms:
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
    include_shared=False,
    companion_uid=None,
):
    # A few pixels of jitter should never displace a usable existing estimate.
    support = [
        dict(video_ms=times[n], source="observed", observation_ids=states[n].get("observation_ids", []))
        for n in named
    ]
    if companion_uid is not None:
        for endpoint in support:
            endpoint["companion_uid"] = companion_uid
    delta = [
        math.dist(xy, states[first + j]["position"])
        if ids
        and (
            readings is None
            or _eligible(states[first + j], include_shared)
            and (not include_shared or states[first + j]["position_source"] != "tracked")
        )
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
    threshold = (
        diameter
        if method in ("crowd_consensus_prior", "compact_team_opening_prior", "companion_region_prior")
        else 2 * diameter
    )
    updates = []
    # Once the competing path wins repeated detector votes, follow it until it
    # meets the previous track. Rejoining at a full icon width creates a detour.
    join_distance = 0.25 * diameter if include_shared else diameter
    for separated, group in groupby(range(len(delta)), key=lambda j: delta[j] > join_distance):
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
        p.pop("motion_model", None)
        p.pop("velocity_bridge_index", None)
        p["group_evidence_ids"] = ids
        if companion_uid is not None:
            p["identity_candidates"] = sorted({p["player_uid"], companion_uid})
        elif readings is None or include_shared or method == "compact_team_opening_prior":
            p["identity_candidates"] = []
        elif uncolored:
            p["uncolored_evidence_ids"] = [did for did in ids if did in uncolored]


def _crowd_consensus(
    states, times, first, last, samples, indices, team, diameter, surface, *, include_shared=False
):
    anchors = [first - 1, last + 1]
    if (
        times[anchors[1]] - times[anchors[0]] > 12000
        or not all(named_root(states[k]) for k in anchors)
        or any(states[k].get("break_before") for k in range(first, last + 2))
        or not any(
            _eligible(p) and len(p.get("identity_candidates") or []) > 1 for p in states[first : last + 1]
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
            include_shared=include_shared,
        )


def _companion_consensus(seq, times, left, right, teammates, team, diameter, surface):
    """Check whether one named teammate accompanies both sides of an occlusion."""
    agreed = []
    for peer, roots in teammates:
        interior = roots[bisect_right(roots, left) : bisect_left(roots, right)]
        if len(interior) < 3:
            continue
        first, last = interior[0], interior[-1]
        section = peer[left : right + 1]
        if len({s["life_segment_id"] for s in section if s.get("life_segment_id")}) > 1 or any(
            s.get("break_before")
            or s.get("verified_displacement")
            or s.get("life_state") == "dead"
            or s.get("camera_gap_estimate")
            for s in section
        ):
            continue
        if (
            max(times[first] - times[left], times[right] - times[last]) > 250
            or max(
                math.dist(seq[a]["position"], peer[b]["position"]) for a, b in ((left, first), (right, last))
            )
            > 0.85 * diameter
        ):
            continue
        readings = []
        votes = []
        seen = set()
        for i in range(first, last + 1):
            state = peer[i]
            if named_root(state):
                ids = state["observation_ids"]
                if not seen.isdisjoint(ids):
                    continue
                seen.update(ids)
            elif state.get("position_source") == "tracked" and state.get("position") is not None:
                j = bisect_left(interior, i)
                prev, after = interior[j - 1], interior[j]
                if max(times[i] - times[prev], times[after] - times[i]) > 850:
                    continue
                fraction = (times[i] - times[prev]) / (times[after] - times[prev])
                expected = [
                    a + fraction * (b - a) for a, b in zip(peer[prev]["position"], peer[after]["position"])
                ]
                if math.dist(state["position"], expected) > 0.4 * diameter:
                    continue
                ids = peer[prev]["observation_ids"]
            else:
                continue
            # Preserve the observed offset at each end of the shared corridor.
            weight = (times[i] - times[first]) / (times[last] - times[first])
            xy = [
                point + (1 - weight) * (a - c) + weight * (b - d)
                for point, a, b, c, d in zip(
                    state["position"],
                    seq[left]["position"],
                    seq[right]["position"],
                    peer[first]["position"],
                    peer[last]["position"],
                )
            ]
            row = (i, [(team, xy, ids[0])])
            readings.append(row)
            if named_root(state):
                votes.append(row)
        proposal = _candidate_path(
            seq,
            times,
            [left, right],
            readings,
            left + 1,
            right - 1,
            team,
            diameter,
            surface,
            through=True,
            same_centers=True,
        )
        if proposal and all(ids for _, ids in proposal):
            agreed.append((votes, proposal, peer[first]["player_uid"]))
    if len(agreed) == 1:
        readings, proposal, uid = agreed[0]
        _apply_proposal(
            seq,
            times,
            left + 1,
            proposal,
            [i for i, _ in readings],
            [left, right],
            diameter,
            surface,
            readings=readings,
            method="companion_region_prior",
            include_shared=True,
            companion_uid=uid,
        )


def _compact_opening(seq, times, end, samples, indices, team, diameter, surface):
    """Follow the first named player back into a repeatedly visible compact team."""
    if (
        times[end] - times[0] > 6000
        or seq[0].get("method") != "one_sided_visual_prior"
        or any(s.get("break_before") for s in seq[1 : end + 1])
        or any(
            s.get("position") is None or (s.get("provenance") or {}).get("human_confirmed")
            for s in seq[: end + 1]
        )
    ):
        return
    readings = samples[: bisect_left(indices, end)]
    proposal = _candidate_path(
        seq, times, [end], readings, 0, end - 1, team, diameter, surface, opening_lead_ms=450
    )
    if not proposal:
        return
    # A single visible teammate, or several spread across the map, cannot
    # corroborate the player's opening region. Count repeated compact groups.
    compact = []
    for i, detections in readings:
        own = {key: tuple(p) for t, p, key in detections if t == team and key}
        supported = len(set(own.values())) >= 2 and all(math.dist(p, proposal[i][0]) <= diameter for p in own.values())
        compact.append((i, detections if supported else []))
    _apply_proposal(
        seq,
        times,
        0,
        proposal,
        indices,
        [end],
        diameter,
        surface,
        readings=compact,
        method="compact_team_opening_prior",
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
    named = {
        uid: [i for i, s in enumerate(seq) if allowed[i] and named_root(s)] for uid, seq in states.items()
    }
    for p in routes["roster"]:
        teammates = [
            (states[q["player_uid"]], named[q["player_uid"]])
            for q in routes["roster"]
            if q["team_uid"] == p["team_uid"] and q["player_uid"] != p["player_uid"]
        ]
        seq = states[p["player_uid"]]
        for lo, hi in _spans(frames, seq, times, allowed):
            for include_shared in (False, True):
                for weak, group in groupby(range(lo, hi), key=lambda i: _eligible(seq[i], include_shared)):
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
            # Tracked flanks can split a single occlusion into several weak runs.
            # Trace from the named observations on either side of the whole crowd.
            all_roots = named[p["player_uid"]]
            roots = all_roots[bisect_left(all_roots, lo) : bisect_left(all_roots, hi)]
            if lo == 0 and roots and roots[0] > 0:
                _compact_opening(seq, times, roots[0], samples, indices, p["team_uid"], diameter, surface)
            for left, right in pairwise(roots):
                if not 800 <= times[right] - times[left] <= 12000:
                    continue
                interior = seq[left + 1 : right]
                if not any(
                    s.get("group_id") or s.get("method") == "crowded_teammate_position_prior"
                    for s in interior
                ):
                    continue
                if any(
                    s.get("position") is None or (s.get("provenance") or {}).get("human_confirmed")
                    for s in interior
                ):
                    continue
                _crowd_consensus(
                    seq,
                    times,
                    left + 1,
                    right - 1,
                    samples,
                    indices,
                    p["team_uid"],
                    diameter,
                    surface,
                    include_shared=True,
                )
                if (
                    times[right] - times[left] <= 6000
                    and any(s.get("position_source") == "group_shared" for s in interior)
                    and not any(s.get("break_before") for s in seq[left + 1 : right + 1])
                ):
                    _companion_consensus(seq, times, left, right, teammates, p["team_uid"], diameter, surface)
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
