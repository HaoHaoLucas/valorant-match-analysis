"""Bracket long gaps with a continuous path of visible team-coloured icons."""

import math
from bisect import bisect_left, bisect_right
from itertools import pairwise

from .trajectory_route_appearance import valid
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED


def _reachable(layers):
    costs = [{0: (0.0, None)}]
    for (ta, before), (tb, after) in pairwise(layers):
        dt = abs(tb - ta)
        if dt > MAX_SAMPLE_GAP:
            return None
        current = {}
        for j, (xy, _, _) in enumerate(after):
            choices = []
            for k, (cost, _) in costs[-1].items():
                d = math.dist(before[k][0], xy)
                if d <= 1.0 + SPEED * dt:
                    choices.append((cost + d*d / dt, k))
            if choices:
                current[j] = min(choices)
        if not current:
            return None
        costs.append(current)
    return costs


def _same_live_map(left, right, uid):
    duration = right[0] - left[0]
    if duration > MAX_SAMPLE_GAP:
        return False
    witnesses = 0
    for other, a in left[2].items():
        b = right[2][other]
        if other != uid and all(p["position_source"] in ("observed", "tracked")
                                and p["identity_status"] == "assigned" for p in (a, b)):
            witnesses += math.dist(a["position"], b["position"]) <= 2.0 + SPEED * duration
    return witnesses >= 2


def bracket_team_paths(frames, ticks, uid, team, slot, diameter, changes, brackets=None):
    """Only fill supported gaps between independent endpoints in one life."""
    samples = sorted(ticks)
    if brackets is None:
        roots = [i for i in samples if ticks[i][2][uid]["position_source"] in ("observed", "tracked", "group_shared")]
        brackets = ((a, None, b) for a, b in pairwise(roots))
    for a, suspects, b in brackets:
        ta, tb = frames[a]["video_ms"], frames[b]["video_ms"]
        if tb - ta <= 1000:
            continue
        gap = frames[a:b+1]
        states = [f["players"][slot] for f in gap]
        if (any("native_neighbor_ids" in p for p in (states[0], states[-1]))
                or any(p.get("identity_conflict") for p in states)):
            continue
        if suspects is None and not any(p["position_source"] == "prior_only" for p in states):
            continue
        if not any(p["identity_status"] == "assigned" for p in (states[0], states[-1])):
            continue
        if len({p["life_segment_id"] for p in states if p.get("life_segment_id")}) > 1:
            continue
        if any(p["life_state"] == "dead" or p.get("verified_displacement")
               or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
               for p in states[1:]):
            continue
        if any(f.get("validity", {}).get("broadcast_replay") or
               (not valid(f) and not f.get("validity", {}).get("cut")) for f in gap):
            continue
        nodes = [a]
        first, last = states[0], states[-1]
        layers = [(ta, [(first["position"], first["observation_ids"], {uid})])]
        for i in samples[bisect_right(samples, a):bisect_left(samples, b)]:
            t, _, _, boxes, _ = ticks[i]
            if valid(frames[i]) and boxes[team]:
                nodes.append(i)
                layers.append((t, [(d["center_plot"], [d["detection_id"]], owners) for d, owners in boxes[team]
                                   if "pov_uids" not in d or uid in d["pov_uids"]]))
        nodes.append(b)
        layers.append((tb, [(last["position"], last["observation_ids"], {uid})]))
        # A camera cut can keep the live minimap. Require two other identified
        # players to persist on both sides before using it across a cut.
        if any(
            not _same_live_map(ticks[i], ticks[k], uid)
            for i, k in pairwise(nodes)
            if any(f.get("validity", {}).get("cut") for f in frames[i+1:k])
        ):
            continue
        forward = _reachable(layers)
        if not forward:
            continue
        backward = _reachable(layers[::-1])
        if suspects:
            indices = {i: n for n, i in enumerate(nodes)}
            # Every disputed measurement must be contradicted by every complete
            # team path. A genuine cross-team overlap can otherwise look identical.
            def contradicted(i):
                if i not in indices:
                    return False
                n = indices[i]
                reachable = forward[n].keys() & backward[len(nodes)-1-n].keys()
                centers = [layers[n][1][j][0] for j in reachable]
                xy = ticks[i][2][uid]["position"]
                return (bool(centers) and all(math.dist(xy, c) > diameter for c in centers)
                        and all(math.dist(x, y) <= diameter for x in centers for y in centers))

            if not all(contradicted(i) for i in suspects):
                continue
        j = 0
        selected = []
        for n in reversed(range(len(nodes))):
            xy, ids, owners = layers[n][1][j]
            possible = forward[n].keys() & backward[len(nodes)-1-n].keys()
            spread = max(math.dist(xy, layers[n][1][k][0]) for k in possible)
            selected.append((nodes[n], xy, ids, owners, diameter + spread, spread <= diameter))
            j = forward[n][j][1]
        if suspects and not all(step[-1] for step in selected):
            continue
        if any(step[-1] for step in selected[1:-1]):
            # Both endpoints remain original measurements. Missing camera frames
            # stay empty, including any cut between the supporting observations.
            supports = first["observation_ids"] + last["observation_ids"]
            for (i, start, left_ids, left_owners, left_radius, left_unique), (k, xy, ids, owners, radius, unique) in pairwise(reversed(selected)):
                for at in range(i+1, min(b, k+1)):
                    if not valid(frames[at]):
                        continue
                    t = frames[at]["video_ms"]
                    w = (t - frames[i]["video_ms"]) / (frames[k]["video_ms"] - frames[i]["video_ms"])
                    measured = at == k and unique
                    supported = unique and left_unique
                    changes[at, uid] = dict(
                        position=[x + w*(y-x) for x, y in zip(start, xy)],
                        position_source=("group_shared" if owners else "tracked") if measured else ("interpolated" if supported else "prior_only"),
                        identity_status="ambiguous", method="v2_bracketed_team_path",
                        observation_ids=ids if measured else [], support_ids=supports if measured else left_ids + ids,
                        identity_candidates=sorted({uid} | owners | (set() if measured else left_owners)),
                        uncertainty={"radius_percent": max(radius, left_radius)},
                    )
