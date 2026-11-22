"""Follow the first named portrait back to a visible stack of teammates at the round opening."""

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import combinations
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_prior_recheck import _rejoin
from .trajectory_routes import SPEED, _estimate


def _trace(samples, times, start, end, position, team, diameter):
    """Retain all reachable centers. The position is usable only where those paths converge."""
    keys = sorted(samples)
    reachable = [position]
    later = times[end]
    records = []
    for t in reversed(keys[bisect_left(keys, times[start]) : bisect_left(keys, later)]):
        elapsed = later - t
        if elapsed > 470:
            break
        nodes = [
            (xy, key, owner)
            for xy, key, owner, bound_team, color_team in samples[t]
            if bound_team in (None, team)
            and color_team in (None, team)
            and any(
                math.dist(xy, p) <= SPEED * elapsed + 0.2 * diameter for p in reachable
            )
        ]
        if not nodes:
            continue
        reachable = [xy for xy, _, _ in nodes]
        later = t
        spread = max(
            (math.dist(a, b) for a, b in combinations(reachable, 2)), default=0.0
        )
        center = [sum(point[i] for point in reachable) / len(nodes) for i in (0, 1)]
        records.append(
            (
                t,
                center,
                spread,
                [key for _, key, _ in nodes],
                {owner for _, _, owner in nodes if owner},
            )
        )
    return list(reversed(records))


def _restore(states, times, start, stop, root, endpoint, rows, diameter, surface):
    if not rows or rows[0][0] - times[start] > 250:
        return
    region = []
    companions = Counter()
    uid = states[root]["player_uid"]
    for t, xy, spread, ids, owners in rows:
        if spread > diameter or region and t - region[-1][0] > 450:
            break
        region.append((t, xy, ids))
        if (
            t <= times[start] + 1600
            and spread <= 0.8 * diameter
            and math.dist(states[bisect_left(times, t)]["position"], xy) > diameter
        ):
            companions.update(owners - {uid})
        if t >= times[stop]:
            break
    if len(region) < 5 or not companions:
        return
    companion, votes = companions.most_common(1)[0]
    if votes < 3:
        return
    end = min(stop, bisect_right(times, region[-1][0]) - 1)
    if times[end] - times[start] < 800:
        return
    ticks = [t for t, _, _ in region]
    proposal = []
    for i in range(start, end):
        lo = max(0, bisect_right(ticks, times[i]) - 1)
        hi = min(lo + 1, len(region) - 1)
        a, x, ids = region[lo]
        b, y, other = region[hi]
        w = max(0, min(1, (times[i] - a) / (b - a))) if b > a else 0
        proposal.append(
            ([u + (v - u) * w for u, v in zip(x, y)], sorted(set(ids + other)))
        )
    proposal.append((states[end]["position"], []))
    updates = _rejoin(states, times, start, proposal, 0, len(proposal) - 2)
    if (
        not updates
        or surface
        and any(surface.distance_at(xy) > 1 for _, xy, _ in updates)
    ):
        return
    if any(
        math.dist(x[1], y[1]) > SPEED * (times[y[0]] - times[x[0]]) + 0.001
        for x, y in zip(updates, updates[1:])
    ):
        return
    support = [
        dict(
            video_ms=times[root],
            source="observed",
            observation_ids=endpoint["observation_ids"],
            companion_uid=companion,
        )
    ]
    for i, xy, ids in updates:
        p = states[i]
        candidates = sorted(set(p.get("identity_candidates") or ()) | {uid, companion})
        _estimate(
            p,
            xy,
            "prior_only",
            "visible_opening_teammate_group",
            diameter + SPEED * (times[root] - times[i]),
            support,
        )
        p.update(identity_candidates=candidates, group_evidence_ids=ids)
        p.pop("motion_model", None)
        p.pop("velocity_bridge_index", None)
    return dict(
        player_uid=uid,
        companion_uid=companion,
        start_ms=times[start],
        end_ms=times[updates[-1][0]],
        frames=len(updates),
    )


def apply(routes, inputs, source, centers, surface=None):
    frames = routes["frames"]
    geometry = source.get("registration") or {}
    if (
        not geometry.get("rect")
        or not source.get("avatar_diameter_px")
        or not centers.get("frames")
    ):
        return []
    start = next((i for i, f in enumerate(frames) if valid(f)), None)
    if start is None:
        return []
    times = [f["video_ms"] for f in frames]
    diameter = 100 * source["avatar_diameter_px"] / max(geometry["rect"][2:])
    roster = {p["player_uid"]: p.get("team_uid") for p in inputs["roster"]}
    # Only the opening section can contribute a measured endpoint to this repair.
    limit = bisect_right(times, times[start] + 16500)
    measured = {f["video_ms"]: f for f in inputs["frames"][start:limit]}
    samples = {}
    for row in centers["frames"]:
        t = row["video_ms"]
        if t not in measured:
            continue
        owners = {}
        for player in measured[t]["players"]:
            if named_root(player):
                uid = player["player_uid"]
                for key in player["observation_ids"]:
                    # A center claimed by two players cannot identify the companion.
                    if key not in owners:
                        owners[key] = uid
                    elif owners[key] != uid:
                        owners[key] = None
        samples[t] = [
            (
                d["position"],
                d["id"],
                owners.get(d["id"]),
                roster.get(owners.get(d["id"])),
                centers.get("team_colors", {}).get(d.get("color")),
            )
            for d in row["detections"]
            if d.get("id") and d.get("position")
        ]
    if not samples:
        return []
    reports = []
    for uid, team in roster.items():
        if not team:
            continue
        states = [
            next(p for p in f["players"] if p["player_uid"] == uid)
            for f in frames[:limit]
        ]
        root = next(
            (
                i
                for i in range(start, limit)
                if any(
                    p["player_uid"] == uid and named_root(p)
                    for p in inputs["frames"][i]["players"]
                )
            ),
            None,
        )
        if root is None or times[root] - times[start] < 800:
            continue
        if (
            len(
                {
                    s["life_segment_id"]
                    for s in states[start : root + 1]
                    if s.get("life_segment_id")
                }
            )
            > 1
        ):
            continue
        if any(
            not valid(frames[i])
            or not valid(inputs["frames"][i])
            or states[i].get("position") is None
            or states[i].get("life_state") == "dead"
            or (states[i].get("provenance") or {}).get("human_confirmed")
            or i > start
            and (
                states[i].get("break_before") or states[i].get("verified_displacement")
            )
            for i in range(start, root + 1)
        ):
            continue
        stop = start
        while (
            stop < root
            and states[stop].get("method") == "one_sided_visual_prior"
            and states[stop].get("position_source") == "prior_only"
        ):
            stop += 1
        if stop <= start + 1:
            continue
        endpoint = next(
            p for p in inputs["frames"][root]["players"] if p["player_uid"] == uid
        )
        rows = _trace(samples, times, start, root, endpoint["position"], team, diameter)
        report = _restore(
            states, times, start, stop, root, endpoint, rows, diameter, surface
        )
        if report:
            reports.append(report)
    return reports
