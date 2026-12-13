"""Replace implausible short out-and-back assignments between sustained observations."""

from itertools import pairwise
import math
from src.vod_enrichment.trajectory_route_appearance import valid
from src.vod_enrichment.trajectory_v2 import MAX_SAMPLE_GAP, SPEED, movement_boundaries
from src.vod_enrichment.trajectory_route_surface import registered_artwork

ELIGIBLE = {
    "v2_track_assignment",
    "v2_last_or_next_location",
    "v2_visible_team_group",
    "v2_bracket",
    "unsupported_identity_prior",
    "expired_observer_prior",
    "vacated_prior_site",
    "occluded_peer_prediction",
}


def runs(states, times):
    groups = []
    for i, p in enumerate(states):
        if (
            p.get("method") != "v2_track_assignment"
            or p.get("position_source") not in ("observed", "tracked")
            or not p.get("position")
            or len(p.get("observation_ids", ())) != 1
        ):
            continue
        if groups:
            j = groups[-1][-1]
            dt = times[i] - times[j]
            if (
                dt <= MAX_SAMPLE_GAP
                and math.dist(p["position"], states[j]["position"]) <= 1 + SPEED * dt
            ):
                groups[-1].append(i)
                continue
        groups.append([i])
    return groups


def bracket_candidates(states, times):
    groups = runs(states, times)
    strong = [
        k
        for k, g in enumerate(groups)
        if times[g[-1]] - times[g[0]] >= 1500
        and sum(
            states[i]["position_source"] == "observed"
            and states[i]["identity_status"] == "assigned"
            for i in g
        )
        >= 4
    ]
    for left, right in pairwise(strong):
        if right == left + 1:
            continue
        a, b = groups[left][-1], groups[right][0]
        if not 500 <= times[b] - times[a] <= 10000:
            continue
        start, end = states[a]["position"], states[b]["position"]
        if math.dist(start, end) > min(14, SPEED * (times[b] - times[a])):
            continue
        middle = groups[left + 1 : right]
        if any(times[g[-1]] - times[g[0]] > 1500 for g in middle):
            continue
        # Measure the excess distance and the travel needed at either flank.
        away = []
        for g in middle:
            pts = [states[i]["position"] for i in g]
            if max(min(math.dist(p, start), math.dist(p, end)) for p in pts) >= 10:
                away.append(g)
        if not away:
            continue
        first, last = away[0][0], away[-1][-1]
        # Keep consistent observations near the flanks, including short
        # runs that do not qualify as independent anchors on their own.
        for g in middle:
            if g[-1] < first and math.dist(start, states[g[-1]]["position"]) <= 6:
                a = g[-1]
            if g[0] > last and math.dist(end, states[g[0]]["position"]) <= 6:
                b = g[0]
                break
        start, end = states[a]["position"], states[b]["position"]
        if math.dist(start, end) > min(14, SPEED * (times[b] - times[a])):
            continue
        outward = math.dist(start, states[first]["position"])
        inward = math.dist(end, states[last]["position"])
        rate = max(
            outward / (times[first] - times[a]), inward / (times[b] - times[last])
        )
        if rate < 0.012:
            continue
        if any(
            sum(states[i]["position_source"] == "observed" for i in g) > 6 for g in away
        ):
            continue
        yield a, b, rate


def route_points(times, a, b, start, end, surface):
    dt = times[b] - times[a]
    path = surface.bridge(start, end, dt, SPEED) if surface else None
    result = []
    if path is not None:
        import numpy as np

        points, arc = path
        for t in times[a + 1 : b]:
            result.append(
                [
                    float(np.interp((t - times[a]) / dt * arc[-1], arc, col))
                    for col in points.T
                ]
            )
    else:
        for t in times[a + 1 : b]:
            w = (t - times[a]) / dt
            result.append([x + w * (y - x) for x, y in zip(start, end)])
    if surface and any(surface.distance_at(p) > 1.5 for p in result):
        return []
    return result


def repair_excursions(raw, route, source, *, propose=bracket_candidates):
    if raw.get("minimap_team_uid") is not None:
        return []
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    if not times or any(t >= u for t, u in pairwise(times)):
        raise ValueError("Invalid time grid")
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    roster = [p["player_uid"] for p in frames[0]["players"]]
    if (
        len(roster) != len(teams)
        or set(roster) != set(teams)
        or raw["roster"] != route["roster"]
        or raw["coordinate_space"] != "plot_percent"
        or len(raw["frames"]) != len(frames)
        or any(
            f["round_uid"] != frames[0]["round_uid"]
            or f["round_uid"] != o["round_uid"]
            or f["video_ms"] != o["video_ms"]
            or [p["player_uid"] for p in f["players"]] != roster
            for f, o in zip(frames, raw["frames"])
        )
    ):
        raise ValueError("Mismatched observer grid")
    barriers = list(
        movement_boundaries(raw, times, {t: i for i, t in enumerate(times)}, teams)
    )
    cuts = [
        o["video_ms"]
        for o in raw["observations"]
        if not o.get("view_valid") or o.get("cut")
    ]
    audit = []
    surface = None
    for slot, p0 in enumerate(frames[0]["players"]):
        uid = p0["player_uid"]
        states = [f["players"][slot] for f in frames]
        for a, b, rate in propose(states, times):
            ta, tb = times[a], times[b]
            rec = dict(
                kind="excursion",
                uid=uid,
                start=ta,
                end=tb,
                rate=rate,
                status="boundary",
            )
            audit.append(rec)
            if (
                any(u == uid and ta < t <= tb for u, t in barriers)
                or any(ta <= t <= tb for t in cuts)
                or any(
                    times[i] - times[i - 1] > MAX_SAMPLE_GAP
                    for i in range(a + 1, b + 1)
                )
                or len(
                    {
                        p.get("life_segment_id")
                        for p in states[a : b + 1]
                        if p.get("life_segment_id") is not None
                    }
                )
                > 1
                or any(
                    not valid(frames[i])
                    or not valid(raw["frames"][i])
                    or states[i]["life_state"] != "alive"
                    or states[i].get("method") not in ELIGIBLE
                    or states[i].get("identity_conflict")
                    or states[i].get("position_region")
                    or states[i].get("camera_gap_estimate")
                    or states[i].get("verified_life_return")
                    or states[i].get("verified_displacement")
                    or states[i].get("boundary_reason")
                    not in (None, "unsupported_prior_reacquisition")
                    for i in range(a, b + 1)
                )
            ):
                continue
            if surface is None:
                surface = registered_artwork(source)
            if not surface:
                rec.update(status="no_map")
                continue
            seq = route_points(
                times, a, b, states[a]["position"], states[b]["position"], surface
            )
            if not seq:
                rec.update(status="blocked")
                continue
            ids = [states[i]["observation_ids"][0] for i in (a, b)]
            rec.update(status="applied", support_count=2, replaced_direct=0)
            for i, xy in enumerate(seq, a + 1):
                p = states[i]
                rec["replaced_direct"] += int(
                    p["position_source"] in ("observed", "tracked")
                )
                for k in (
                    "identity_support_ids",
                    "rejected_prior_id",
                    "boundary_reason",
                    "predicted_peer_uid",
                    "offset_source",
                    "occlusion_anchors",
                    "motion_model",
                ):
                    p.pop(k, None)
                p.update(
                    position=xy,
                    method="bounded_excursion_bridge",
                    position_source="interpolated",
                    identity_status="ambiguous",
                    observation_ids=[],
                    support_ids=ids,
                    identity_candidates=[uid],
                    uncertainty={
                        "radius_percent": min(
                            142.0, 2.0 + SPEED * min(times[i] - ta, tb - times[i])
                        )
                    },
                    break_before=False,
                )
    return audit
