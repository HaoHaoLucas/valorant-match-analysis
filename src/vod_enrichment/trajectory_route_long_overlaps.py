"""Constrain long, weakly located paths to team centers reachable from both named endpoints."""

from bisect import bisect_left, bisect_right
from itertools import combinations
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_prior_recheck import _rejoin
from .trajectory_routes import SPEED, _estimate


def _continuous_cut(frames, times, index, uid, diameter, *, allow_dropout=False):
    flags = frames[index].get("validity", {})
    cut = (
        flags.get("cut")
        and flags.get("registration_valid") is not False
        and flags.get("layout_valid") is not False
    )
    # A missed registration can leave one frame empty within a continuous shot.
    dropout = (
        allow_dropout
        and flags == {"cut": False, "registration_valid": False, "layout_valid": False}
        and frames[index].get("view_valid") is False
        and not frames[index].get("broadcast_replay")
        and 0 < index < len(frames) - 1
        and times[index + 1] - times[index - 1] <= 50
        and valid(frames[index - 1])
        and valid(frames[index + 1])
    )
    if not (cut or dropout):
        return False
    window = 250 if dropout else 450
    tolerance = (0.25 if dropout else 0.7) * diameter
    t = times[index]

    def sightings(indices):
        seen = {}
        for i in indices:
            if not valid(frames[i]):
                break
            for p in frames[i]["players"]:
                if p["player_uid"] != uid and named_root(p):
                    seen.setdefault(p["player_uid"], p["position"])
        return seen

    left = sightings(range(index - 1, bisect_left(times, t - window) - 1, -1))
    right = sightings(range(index + 1, bisect_right(times, t + window)))
    witnesses = [
        xy
        for key, xy in left.items()
        if key in right and math.dist(xy, right[key]) <= tolerance
    ]
    return any(
        min(math.dist(a, b) for a, b in combinations(group, 2)) > 1.4 * diameter
        for group in combinations(witnesses, 5 if dropout else 3)
    )


def _reachable(layers, ticks, reverse):
    order = reversed(range(len(ticks))) if reverse else range(len(ticks))
    kept = [[] for _ in ticks]
    last = None
    for i in order:
        if last is None:
            kept[i] = layers[i]
        else:
            radius = SPEED * abs(ticks[i] - ticks[last]) + 0.8
            kept[i] = [
                p
                for p in layers[i]
                if any(math.dist(p[0], q[0]) <= radius for q in kept[last])
            ]
        if not kept[i]:
            return
        last = i
    return kept


def _path(layers, ticks, diameter):
    """Pick a continuous detected trajectory close to every surviving hypothesis in its layer."""
    forward = _reachable(layers, ticks, False)
    backward = _reachable(layers, ticks, True)
    if forward is None or backward is None:
        return
    feasible = []
    for a, b in zip(forward, backward):
        ids = {p[1] for p in b}
        feasible.append([p for p in a if p[1] in ids])
    if any(not layer for layer in feasible):
        return
    costs = [0.0]
    parents = []
    widths = []
    for i, nodes in enumerate(feasible):
        width = max(
            (math.dist(a[0], b[0]) for a, b in combinations(nodes, 2)), default=0.0
        )
        widths.append(width)
        if width > 3.5 * diameter:
            return
        if not i:
            continue
        step = SPEED * (ticks[i] - ticks[i - 1]) + 0.8
        next_costs, previous = [], []
        for point, _, _ in nodes:
            # Minimize the worst plausible error at this timestamp; favor shorter steps when tied.
            radius = max(math.dist(point, p[0]) for p in nodes)
            edges = [
                (costs[k] + 0.2 * dist, k)
                for k, (old, _, _) in enumerate(feasible[i - 1])
                if (dist := math.dist(old, point)) <= step
            ]
            if not edges:
                return
            cost, index = min(edges)
            next_costs.append(cost + radius)
            previous.append(index)
        parents.append(previous)
        costs = next_costs
    index = min(range(len(costs)), key=costs.__getitem__)
    indices = [index]
    for previous in reversed(parents):
        index = previous[index]
        indices.append(index)
    selected = [layer[j][0] for layer, j in zip(feasible, reversed(indices))]
    return selected, feasible, widths


def _prior_reset(frames, states, times, i, diameter):
    if valid(frames[i]) or not frames[i].get("validity", {}).get("cut"):
        return False
    a, b = states[i - 1], states[i + 1]
    return (
        times[i + 1] - times[i - 1] <= 100
        and all(
            s.get("position_source") == "prior_only" and s.get("position") is not None
            for s in (a, b)
        )
        and math.dist(a["position"], b["position"]) > 2 * diameter
    )


def _correct(
    frames,
    states,
    times,
    start,
    stop,
    ticks,
    path,
    diameter,
    surface,
    needs_reset=False,
):
    selected, feasible, widths = path
    eligible = [
        s.get("position_source") == "prior_only"
        and not (s.get("provenance") or {}).get("human_confirmed")
        for s in states[start : stop + 1]
    ]
    for j, s in enumerate(states[start : stop + 1]):
        if s.get("position") is None and not valid(frames[start + j]):
            eligible[j] = (
                True  # Keep the invalid frame empty, but carry the physical constraint across it.
            )
    changes = []
    i = 1
    while i < len(eligible) - 1:
        if not eligible[i]:
            i += 1
            continue
        a = i
        while i < len(eligible) - 1 and eligible[i]:
            i += 1
        lo, hi = start + a, start + i - 1
        if times[hi] - times[lo] < 850:
            continue
        touched = [j for j, t in enumerate(ticks) if times[lo] <= t <= times[hi]]
        reset = any(
            _prior_reset(frames, states, times, k, diameter) for k in range(lo, hi + 1)
        )
        if needs_reset and not reset:
            continue
        # A witnessed camera change may reset two opposed priors in consecutive frames.
        # Require sustained disagreement with the visible group on either side.
        if not any(len(feasible[j]) >= 2 for j in touched):
            continue
        uid = states[start]["player_uid"]
        distances = {}
        for j in touched:
            xy = states[bisect_left(times, ticks[j])].get("position")
            if xy is not None:
                distances[j] = min(math.dist(xy, p[0]) for p in feasible[j])

        def witnessed(minimum, required):
            far = [j for j, d in distances.items() if d > minimum]
            count = sum(
                any(owners - {uid} for _, _, owners in feasible[j]) for j in far
            )
            return len(far) >= required and count >= 3 and 2 * count >= len(far)

        if not (
            (not needs_reset and witnessed(1.5 * diameter, 3))
            or (reset and witnessed(diameter, 5))
        ):
            continue
        fixed_left, fixed_right = states[lo - 1]["position"], states[hi + 1]["position"]
        if fixed_left is None or fixed_right is None:
            continue
        proposal = [(fixed_left, [])]
        evidence = {}
        for k in range(lo, hi + 1):
            j = min(len(ticks) - 2, max(0, bisect_right(ticks, times[k]) - 1))
            w = (times[k] - ticks[j]) / (ticks[j + 1] - ticks[j])
            xy = [u + w * (v - u) for u, v in zip(selected[j], selected[j + 1])]
            neighbors = feasible[j] + feasible[j + 1]
            ids = sorted({p[1] for p in neighbors})
            peers = sorted(
                {u for _, _, owners in neighbors for u in owners}
                | {states[k]["player_uid"]}
            )
            evidence[k] = (peers, max(widths[j : j + 2]) + diameter)
            proposal.append((xy, ids))
        proposal.append((fixed_right, []))
        updates = _rejoin(states, times, lo - 1, proposal, 1, len(proposal) - 2)
        if not updates:
            continue
        chain = (
            [(times[lo - 1], fixed_left)]
            + [(times[k], xy) for k, xy, _ in updates]
            + [(times[hi + 1], fixed_right)]
        )
        if any(
            math.dist(x, y) > SPEED * (tb - ta) + 0.001
            for (ta, x), (tb, y) in zip(chain, chain[1:])
        ):
            continue
        if surface and any(surface.distance_at(xy) > 1 for _, xy, _ in updates):
            continue
        support = [
            dict(
                video_ms=times[z],
                source="observed",
                observation_ids=states[z]["observation_ids"],
            )
            for z in (start, stop)
        ]
        count = 0
        for k, xy, ids in updates:
            if not valid(frames[k]):
                continue
            peers, radius = evidence[k]
            radius += math.dist(xy, proposal[k - lo + 1][0])
            st = states[k]
            _estimate(
                st,
                xy,
                "prior_only",
                "overlap_bounded_by_named_centers",
                radius,
                support,
            )
            st.update(identity_candidates=peers, group_evidence_ids=ids)
            st.pop("motion_model", None)
            st.pop("velocity_bridge_index", None)
            count += 1
        changes.append(
            dict(
                first_ms=times[lo],
                last_ms=times[hi],
                located_frames=count,
                named_start_ms=times[start],
                named_end_ms=times[stop],
            )
        )
    return changes


def apply(routes, inputs, source, centers, surface=None):
    geometry = source.get("registration") or {}
    if (
        not geometry.get("rect")
        or not source.get("avatar_diameter_px")
        or not centers.get("frames")
    ):
        return []
    diameter = 100 * source["avatar_diameter_px"] / max(geometry["rect"][2:])
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    roster = {p["player_uid"]: p.get("team_uid") for p in inputs["roster"]}
    raw = {p["player_uid"]: [] for p in inputs["roster"]}
    for i, f in enumerate(inputs["frames"]):
        if valid(f):
            for p in f["players"]:
                if named_root(p):
                    raw[p["player_uid"]].append((i, p))
    samples = {}
    lookup = {t: i for i, t in enumerate(times)}
    for row in centers["frames"]:
        t = row["video_ms"]
        if t not in lookup or not valid(frames[lookup[t]]):
            continue
        owners = {}
        for p in frames[lookup[t]]["players"]:
            if named_root(p):
                for k in p["observation_ids"]:
                    owners.setdefault(k, set()).add(p["player_uid"])
        samples[t] = [
            (
                d["position"],
                d["id"],
                owners.get(d["id"], set()),
                centers["team_colors"].get(d.get("color")),
            )
            for d in row["detections"]
            if d.get("position") is not None and d.get("id")
        ]
    all_ticks = sorted(samples)
    reports = []
    for uid, roots in raw.items():
        if not roster[uid]:
            continue
        states = [
            next(p for p in f["players"] if p["player_uid"] == uid) for f in frames
        ]
        for pre, left, right, post in zip(roots, roots[1:], roots[2:], roots[3:]):
            lo, p = left
            hi, q = right
            if not 4000 <= times[hi] - times[lo] <= 45000:
                continue
            witnesses = [
                (
                    times[b[0]] - times[a[0]],
                    math.dist(a[1]["position"], b[1]["position"]),
                )
                for a, b in ((pre, left), (right, post))
            ]
            strong = sum(
                dt <= 850 and distance <= diameter for dt, distance in witnesses
            )
            if not strong:
                continue
            if strong == 1 and any(
                dt > 850
                and (dt > 12000 or distance > 0.5 * diameter)
                or dt <= 850
                and distance > diameter
                for dt, distance in witnesses
            ):
                continue
            if (
                not named_root(states[lo])
                or not named_root(states[hi])
                or states[lo]["observation_ids"] != p["observation_ids"]
                or states[hi]["observation_ids"] != q["observation_ids"]
            ):
                continue
            span = states[lo : hi + 1]
            if (
                len({s["life_segment_id"] for s in span if s.get("life_segment_id")})
                > 1
                or any(
                    s.get("verified_displacement") or s.get("life_state") == "dead"
                    for s in span
                )
                or any(
                    not valid(frames[k])
                    and not _continuous_cut(frames, times, k, uid, diameter, allow_dropout=True)
                    for k in range(lo, hi + 1)
                )
            ):
                continue
            ticks = [
                times[lo],
                *all_ticks[
                    bisect_right(all_ticks, times[lo]) : bisect_left(
                        all_ticks, times[hi]
                    )
                ],
                times[hi],
            ]
            if len(ticks) < 8 or any(b - a > 450 for a, b in zip(ticks, ticks[1:])):
                continue
            layers = [[(p["position"], p["observation_ids"][0], {uid})]]
            for t in ticks[1:-1]:
                layers.append(
                    [
                        (xy, k, owners)
                        for xy, k, owners, color in samples[t]
                        if color in (None, roster[uid])
                        and all(roster.get(u) == roster[uid] for u in owners)
                    ]
                )
            layers.append([(q["position"], q["observation_ids"][0], {uid})])
            path = _path(layers, ticks, diameter)
            if path:
                reports.extend(
                    dict(player_uid=uid, **r)
                    for r in _correct(
                        frames,
                        states,
                        times,
                        lo,
                        hi,
                        ticks,
                        path,
                        diameter,
                        surface,
                        needs_reset=strong == 1,
                    )
                )
    return reports
