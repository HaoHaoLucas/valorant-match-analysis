"""Keep an occluded player's ambiguous route with a visually converging opponent."""

from bisect import bisect_left, bisect_right
from itertools import combinations, pairwise
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_prior_recheck import _rejoin
from .trajectory_routes import SPEED, _estimate


def _between(readings, lo, hi):
    return readings[
        bisect_left(readings, lo, key=lambda row: row[0]) : bisect_right(
            readings, hi, key=lambda row: row[0]
        )
    ]


def _approach(roots, opponent, diameter):
    t, state = roots[-1]
    gaps = []
    for at, player in _between(roots, t - 2200, t):
        if player.get("life_segment_id") != state.get("life_segment_id"):
            continue
        near = _between(opponent, at - 320, at + 120)
        if near:
            gaps.append(math.dist(player["position"], near[-1][1]["position"]))
    nearby = _between(opponent, t - 650, t + 250)
    if len(gaps) < 3 or not nearby:
        return
    at, peer = min(nearby, key=lambda row: abs(row[0] - t))
    distance = math.dist(state["position"], peer["position"])
    if distance <= 1.6 * diameter and max(gaps[:-1]) - distance >= 0.45 * diameter:
        return at, peer


def _centers(samples, ticks, root, end, diameter, peer, members):
    t, state = root
    points = [state["position"]]
    knots = [(t, points[0], state["observation_ids"])]
    for at in ticks[bisect_right(ticks, t) : bisect_left(ticks, end)]:
        elapsed = at - knots[-1][0]
        if elapsed > 850:
            return []
        detections, owners = samples[at]
        near = [
            d
            for d in detections
            if d.get("id")
            and d.get("position")
            and any(
                math.dist(d["position"], p) <= SPEED * elapsed + 0.2 * diameter
                for p in points
            )
        ]
        if not near:
            continue
        if any(owners.get(d["id"], set()) - members for d in near):
            # A separately named third portrait can enter the neighborhood.
            # Keep following only if the overlapping opponent has an independent
            # reading at this exact sample and does not share that detection.
            near = [d for d in near if not (owners.get(d["id"], set()) - members)]
            if not any(owners.get(d["id"]) == {peer["player_uid"]} for d in near):
                return []
        points = [d["position"] for d in near]
        if any(math.dist(p, peer["position"]) > 1.9 * diameter for p in points) or any(
            math.dist(a, b) > 1.55 * diameter for a, b in combinations(points, 2)
        ):
            return []
        xy = [sum(p[i] for p in points) / len(points) for i in (0, 1)]
        knots.append((at, xy, [d["id"] for d in near]))
    return knots


def _locked(p):
    return (
        p.get("position_source") in ("observed", "tracked", "group_shared")
        or p.get("identity_status") == "assigned"
        or p.get("observation_ids")
    )


def _span_end(states, times, frames, raw, a, death, overlays):
    life = states[a].get("life_segment_id")
    b = a
    while b < death:
        t = times[b]
        p = states[b]
        if p.get("life_state") == "unknown":
            # Occlusion can outlast a spectator camera cut. Require the same
            # life on both sides and the earlier pixel-level overlay proof.
            first = b
            proofs = []
            while b < death and states[b].get("life_state") == "unknown":
                f = frames[b]
                o = raw.get(times[b], {})
                idx = f.get("overlay_continuity_index")
                if (
                    not valid(f)
                    or states[b].get("verified_displacement")
                    or (states[b].get("provenance") or {}).get("human_confirmed")
                ):
                    return first
                if not valid(o):
                    if (
                        not f.get("validity", {}).get("source_picture_cut")
                        or not isinstance(idx, int)
                        or not 0 <= idx < len(overlays)
                        or times[b] not in overlays[idx].get("support_pts", [])
                    ):
                        return first
                    proofs.append(times[b])
                b += 1
            if (
                not proofs
                or times[b] - times[first] > 1500
                or b >= death
                or states[b].get("life_state") != "alive"
                or states[b].get("life_segment_id") != life
            ):
                return first
            continue
        if (
            not valid(frames[b])
            or not valid(raw.get(t, {}))
            or p.get("life_state") != "alive"
            or p.get("life_segment_id") != life
            or p.get("verified_displacement")
            or (p.get("provenance") or {}).get("human_confirmed")
            or b > a
            and p.get("break_before")
        ):
            break
        b += 1
    return b


def _replace(states, times, a, b, knots, peer_root, diameter, members, surface):
    ticks = [row[0] for row in knots]
    last_fixed = max((i for i in range(a, b) if _locked(states[i])), default=a)
    if last_fixed + 1 >= b or states[last_fixed].get("position") is None:
        return
    updates = []
    changed_samples = 0
    for i in range(a, b):
        t = times[i]
        j = bisect_right(ticks, t) - 1
        start, xy, ids = knots[j]
        stop, target, right_ids = knots[min(j + 1, len(knots) - 1)]
        weight = (t - start) / (stop - start) if stop > start else 0.0
        center = [x + weight * (y - x) for x, y in zip(xy, target)]
        p = states[i]
        if i <= last_fixed:
            if _locked(p) and (
                not p.get("position") or math.dist(p["position"], center) > diameter
            ):
                return
            continue
        if surface and surface.distance_at(center) > 1:
            return
        exact = t == start
        changed_samples += bool(
            exact and p.get("position") and math.dist(center, p["position"]) > diameter
        )
        evidence = ids if exact else sorted(set(ids + right_ids))
        updates.append((i, center, evidence, exact))
    if changed_samples < 3:
        return
    proposal = [(states[last_fixed]["position"], [])] + [
        (xy, ids) for _, xy, ids, _ in updates
    ]
    joined = _rejoin(states, times, last_fixed, proposal, 1, len(updates))
    if (
        not joined
        or surface
        and any(surface.distance_at(xy) > 1 for _, xy, _ in joined)
    ):
        return
    updates = [
        (i, point, ids, exact and math.dist(point, original) < 1e-6)
        for (i, point, ids), (_, original, _, exact) in zip(joined, updates)
    ]
    proposed = {i: xy for i, xy, _, _ in updates}
    # A missing frame, cut or life boundary separates tracks. Every connected join
    # that the replacement touches must remain reachable at the native frame rate.
    for i, j in pairwise(range(last_fixed, min(len(states), b + 1))):
        if i not in proposed and j not in proposed or states[j].get("break_before"):
            continue
        u = proposed.get(i, states[i].get("position"))
        v = proposed.get(j, states[j].get("position"))
        if u and v and math.dist(u, v) > SPEED * (times[j] - times[i]) + 0.001:
            return
    support = [
        dict(video_ms=t, source="observed", observation_ids=ids)
        for t, ids in [
            (ticks[0], knots[0][2]),
            (peer_root[0], peer_root[1]["observation_ids"]),
        ]
    ]
    for i, xy, ids, exact in updates:
        p = states[i]
        source = "group_shared" if exact else "interpolated"
        if times[i] > ticks[-1]:
            source = "prior_only"
        _estimate(
            p,
            xy,
            source,
            "opposing_portrait_overlap",
            diameter + SPEED * (times[i] - ticks[0]),
            support,
        )
        p.update(
            group_id="opposing-overlap:" + knots[0][2][0],
            group_evidence_ids=ids,
            identity_candidates=sorted(members),
        )
        if exact and len(ids) == 1:
            p["shared_observation_id"] = ids[0]
        p.pop("motion_model", None)
        p.pop("velocity_bridge_index", None)
    return len(updates)


def apply(routes, bundle, source, centers, surface=None):
    rect = (source.get("registration") or {}).get("rect")
    if not rect or not source.get("avatar_diameter_px"):
        return []
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    teams = {p["player_uid"]: p.get("team_uid") for p in bundle["roster"]}
    roots = {uid: [] for uid in teams}
    raw = {f["video_ms"]: f for f in bundle["frames"]}
    samples = {}
    for frame in centers.get("frames", ()):
        t = frame["video_ms"]
        if not valid(raw.get(t, {})):
            continue
        owners = {}
        for p in raw[t]["players"]:
            if named_root(p):
                roots[p["player_uid"]].append((t, p))
                for key in p["observation_ids"]:
                    owners.setdefault(key, set()).add(p["player_uid"])
        samples[t] = frame["detections"], owners
    ticks = sorted(samples)
    for named in roots.values():
        named.sort(key=lambda row: row[0])
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    states_by_uid = {uid: [] for uid in teams}
    for frame in frames:
        for p in frame["players"]:
            states_by_uid[p["player_uid"]].append(p)
    reports = []
    for uid, named in roots.items():
        if len(named) < 3 or not teams[uid]:
            continue
        states = states_by_uid[uid]
        for death in range(1, len(frames)):
            if (
                states[death].get("method") != "named_opponent_killfeed"
                or states[death].get("life_state") != "dead"
                or states[death - 1].get("life_state") == "dead"
            ):
                continue
            recent = _between(named, times[death] - 14000, times[death])
            if len(recent) < 3 or times[death] - recent[-1][0] < 1600:
                continue
            t, root = recent[-1]
            a = bisect_left(times, t)
            b = _span_end(
                states,
                times,
                frames,
                raw,
                a,
                death,
                routes.get("overlay_continuity", []),
            )
            if b <= a or times[b] - t < 2500:
                continue
            hits = []
            for peer, readings in roots.items():
                if not teams[peer] or teams[peer] == teams[uid]:
                    continue
                if any(
                    p.get("life_state") == "dead" or p.get("verified_displacement")
                    for p in states_by_uid[peer][a:b]
                ):
                    continue
                peer_root = _approach(recent, readings, diameter)
                if not peer_root:
                    continue
                members = {uid, peer}
                knots = _centers(
                    samples, ticks, (t, root), times[b], diameter, peer_root[1], members
                )
                if len(knots) < 8 or times[b] - knots[-1][0] > 300:
                    continue
                # Later sightings can corroborate who occupied the site. The
                # actual geometry is always confined to the intact prefix.
                later = [
                    at
                    for at, p in _between(
                        readings, (t + times[death]) / 2, times[death] - 1e-6
                    )
                    if math.dist(p["position"], peer_root[1]["position"])
                    <= 1.6 * diameter
                ]
                inside = [
                    at
                    for at, p in _between(readings, t + 300, times[b] - 1e-6)
                    if math.dist(p["position"], peer_root[1]["position"]) <= diameter
                ]
                if len(inside) >= 2 and len(later) >= 2 and later[-1] - later[0] >= 150:
                    hits.append((peer, peer_root, knots))
            if len(hits) == 1:
                peer, peer_root, knots = hits[0]
                count = _replace(
                    states,
                    times,
                    a,
                    b,
                    knots,
                    peer_root,
                    diameter,
                    {uid, peer},
                    surface,
                )
                if count:
                    reports.append(
                        dict(
                            player_uid=uid,
                            opponent_uid=peer,
                            first_ms=t,
                            last_ms=times[b - 1],
                            samples=len(knots) - 1,
                            positions=count,
                        )
                    )
    return reports
