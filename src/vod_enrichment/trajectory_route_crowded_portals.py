"""Constrain unresolved Bind group crossings to the observed approach and exit."""

from bisect import bisect_left
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_displacements import BIND_OVERVIEW, BIND_PORTALS
from .trajectory_routes import _estimate


def _gate_path(readings, times, first, last, start, entry, color):
    # Centers in a stack can belong to any teammate. Keep a continuous branch
    # supported by the video, carrying that ambiguity through to the output.
    path = [(times[first], start, None)]
    color_hits = 0
    for row in readings:
        t = row["video_ms"]
        if not times[first] < t < times[last]:
            continue
        prev_t, prev, _ = path[-1]
        if t - prev_t > 460:
            return None
        candidates = [
            d
            for d in row["detections"]
            if d.get("color") in (None, color)
            and math.dist(d["position"], entry) < 9
            and math.dist(d["position"], prev) <= 0.013 * (t - prev_t) + 0.65
        ]
        if candidates:
            hit = min(
                candidates,
                key=lambda d: (
                    math.dist(d["position"], prev) + 0.4 * math.dist(d["position"], entry)
                ),
            )
            path.append((t, hit["position"], hit["id"]))
            color_hits += hit.get("color") == color
    if (
        len(path) < 5
        or color_hits < 2
        or times[last] - path[-1][0] > 350
        or max(math.dist(p, entry) for _, p, _ in path[-2:]) > 3
    ):
        return None
    path.append((times[last], path[-1][1], None))
    return path


def _arrival(sequence, states, times, last, exit_xy):
    uid = states[last]["player_uid"]
    hits = [(last, states[last]["position"], states[last]["observation_ids"])]
    peak = 0.0
    for i, sites in reversed(sequence):
        if i >= last:
            continue
        if times[hits[-1][0]] - times[i] > 95:
            break
        hit = sites[1].get(uid)
        if (
            not hit
            or uid in sites[0]
            or hit["score"] < 0.72
            or hit["margin"] < 0.15
            or len(set(hit["observation_ids"])) < 2
            or math.dist(hit["position"], exit_xy) > 5
            or math.dist(hit["position"], hits[-1][1]) > 1.5
        ):
            break
        hits.append((i, hit["position"], hit["observation_ids"]))
        peak = max(peak, hit["score"])
    if len(hits) >= 4 and times[last] - times[hits[-1][0]] >= 90 and peak >= 0.80:
        return list(reversed(hits))
    return []


def _apply_peer(frames, times, states, fixes, peer, entry, exit_xy, readings, color, sequence):
    t = peer["video_ms"]
    earlier = [i for i in fixes if t - 8000 <= times[i] <= t]
    later = [i for i in fixes if t < times[i] <= t + 3200]
    if len(earlier) < 2 or len(later) < 2:
        return None
    first, last = earlier[-1], later[0]
    if (
        math.dist(states[first]["position"], entry) > 9
        or math.dist(states[last]["position"], exit_xy) > 5
        or not any(
            85 <= times[first] - times[i] <= 1600
            and math.dist(states[i]["position"], states[first]["position"]) < 5
            for i in earlier[:-1]
        )
        or not any(
            85 <= times[i] - times[last] <= 1600
            and math.dist(states[i]["position"], states[last]["position"]) < 5
            for i in later[1:]
        )
    ):
        return None
    window = states[first : last + 1]
    if (
        any(not valid(f) for f in frames[first : last + 1])
        or any(b - a > 100 for a, b in zip(times[first:last], times[first + 1 : last + 1]))
        or any(
            p.get("life_state") == "dead"
            or p.get("verified_displacement")
            or p.get("break_before")
            and p.get("navigation") != "disconnected"
            or (p.get("provenance") or {}).get("human_confirmed")
            for p in window
        )
        or len({p.get("life_segment_id") for p in window}) != 1
        or not any(
            p.get("navigation") == "disconnected"
            and p.get("position") is not None
            and min(math.dist(p["position"], site) for site in (entry, exit_xy)) > 10
            for p in window
        )
    ):
        return None
    for i in range(first + 1, last):
        p = states[i]
        if p.get("position_source") == "tracked":
            if (
                p.get("position") is None
                or math.dist(p["position"], entry) > 9
                or times[i] >= t
                or times[i] - times[earlier[-1]] > 3000
            ):
                return None
            first = i
        elif (
            p.get("observation_ids")
            or p.get("shared_observation_id")
            or p.get("position_source") not in (None, "prior_only", "extrapolated", "interpolated")
        ):
            return None
    if not 400 <= times[last] - times[first] <= 8000:
        return None
    arrival = _arrival(sequence, states, times, last, exit_xy)
    if not arrival or times[arrival[0][0]] < t or arrival[0][0] <= first:
        return None
    switch, exit_pos, _ = arrival[0]
    path = _gate_path(readings, times, first, switch, states[first]["position"], entry, color)
    if not path:
        return None
    for (a, x, ida), (b, y, idb) in zip(path, path[1:]):
        for i in range(max(first + 1, bisect_left(times, a)), min(switch, bisect_left(times, b))):
            w = (times[i] - a) / (b - a)
            xy = [u + (v - u) * w for u, v in zip(x, y)]
            support = [
                dict(source="visible_portal_approach", video_ms=ts, detection_id=oid)
                for ts, oid in ((a, ida), (b, idb))
                if oid
            ]
            support.append(
                dict(
                    source="bounded_portal_crossing",
                    earliest_ms=times[first],
                    latest_ms=times[switch],
                    alternative_exit=exit_pos,
                    peer_event=peer["evidence_id"],
                )
            )
            _estimate(
                states[i],
                xy,
                "prior_only",
                "crowded_portal_approach",
                math.dist(xy, exit_pos) + 2,
                support,
            )
            states[i].pop("navigation", None)
            states[i].pop("break_before", None)
    for (a, x, ids), (b, y, other_ids) in zip(arrival, arrival[1:]):
        support = [
            dict(source="exit_portrait_exemplars", video_ms=times[k], observation_ids=donors)
            for k, donors in ((a, ids), (b, other_ids))
        ]
        for i in range(a, b):
            w = (times[i] - times[a]) / (times[b] - times[a])
            xy = [u + (v - u) * w for u, v in zip(x, y)]
            _estimate(
                states[i],
                xy,
                "tracked" if i == a else "interpolated",
                "crowded_portal_arrival",
                1.8,
                support,
            )
            states[i].pop("navigation", None)
            states[i].pop("break_before", None)
    # The avatar is visible at the exit here. The exact crossing remains bounded.
    states[switch]["break_before"] = True
    return dict(
        player_uid=states[first]["player_uid"],
        peer_event=peer["evidence_id"],
        earliest_ms=times[first],
        latest_ms=times[switch],
        frames=last - first - 1,
    )


def apply(routes, source, centers, portal_readings):
    if (
        source.get("registration", {}).get("overview_sha256") != BIND_OVERVIEW
        or not centers
        or not portal_readings
    ):
        return []
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    gates = {name: (a, b) for name, a, b in BIND_PORTALS}
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    colors = {team: color for color, team in centers.get("team_colors", {}).items()}
    events = {}
    for frame in frames:
        for p in frame["players"]:
            move = p.get("verified_displacement") or {}
            if (
                move.get("verified")
                and move.get("native_evidence")
                and move.get("kind") == "map_teleporter"
                and move.get("overview_sha256") == BIND_OVERVIEW
                and move.get("portal") in gates
            ):
                events[move["evidence_id"]] = move
    reports = []
    for uid, team in teams.items():
        peers = [
            ev
            for ev in events.values()
            if ev["player_uid"] != uid and teams.get(ev["player_uid"]) == team
        ]
        if not peers or team not in colors:
            continue
        states = [next(p for p in f["players"] if p["player_uid"] == uid) for f in frames]
        fixes = [i for i, p in enumerate(states) if named_root(p)]
        for peer in peers:
            report = _apply_peer(
                frames,
                times,
                states,
                fixes,
                peer,
                *gates[peer["portal"]],
                centers["frames"],
                colors[team],
                portal_readings.get(peer["portal"], ()),
            )
            if report:
                reports.append(report)
    return reports
