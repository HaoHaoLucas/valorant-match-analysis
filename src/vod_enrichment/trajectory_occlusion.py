"""Estimate a hidden player's position along independently observed companion paths."""

from bisect import bisect_left
from itertools import groupby
import math

import numpy as np

from .trajectory_route_appearance import named_root, valid
from .trajectory_v2 import ANCHOR_WINDOW, MAX_SAMPLE_GAP, SPEED, detection_eligibility
from .trajectory_v2_vacated import checked_core_radius
from .trajectory_visual_trials import transform


WITHDRAWN = {"vacated_prior_site", "unsupported_identity_prior"}
HOLDS = WITHDRAWN | {"v2_last_or_next_location"}
SHARED = {"v2_visible_team_group", "v2_bracketed_team_path"}


def _live(frame, state):
    return (
        valid(frame)
        and state.get("life_state") == "alive"
        and not state.get("verified_displacement")
        and not state.get("boundary_reason")
        and not state.get("identity_conflict")
        and not state.get("position_candidates")
        and not state.get("native_neighbor_ids")
    )


def _eligible(p):
    return (
        p.get("method") in HOLDS
        and p.get("position_source") in (None, "prior_only")
        and not p.get("observation_ids")
    ) or (
        p.get("method") in SHARED
        and p.get("identity_status") == "ambiguous"
        and len(p.get("identity_candidates", ())) == 2
        and p.get("position_source") in ("interpolated", "group_shared")
    )


def _blocks(frames, states):
    block = 0
    last_life = None
    for i, (frame, state) in enumerate(zip(frames, states)):
        if not _live(frame, state):
            block += 1
            last_life = None
            continue
        life = state.get("life_segment_id")
        if i:
            previous = frames[i - 1]
            # The preceding withdrawal pass flags both the empty interval and
            # the first resumed hold. Neither is an observed displacement.
            resumed_hold = (
                states[i - 1].get("method") in WITHDRAWN
                and state.get("method") == "v2_last_or_next_location"
            )
            boundary = (
                state.get("break_before") and state.get("method") not in WITHDRAWN and not resumed_hold
            )
            if (
                boundary
                or frame["round_uid"] != previous["round_uid"]
                or not 0 < frame["video_ms"] - previous["video_ms"] <= MAX_SAMPLE_GAP
                or (life and last_life and life != last_life)
            ):
                block += 1
        yield block, i
        if life:
            last_life = life


def _end(frames, states, edge, step, lo, hi, carrier_witness):
    if not lo <= edge <= hi:
        return None
    p = states[edge]
    if p["position_source"] not in ("observed", "tracked") or not p.get("observation_ids"):
        return None
    if carrier_witness and p["position_source"] == "tracked" and p["identity_status"] == "assigned":
        # The named carrier region independently corroborates this identity.
        return edge, edge
    # A weak edge must connect continuously to an independent named observation.
    i = edge
    while lo <= i <= hi and abs(frames[i]["video_ms"] - frames[edge]["video_ms"]) <= ANCHOR_WINDOW:
        if named_root(states[i]):
            return edge, i
        j = i + step
        if not lo <= j <= hi:
            break
        a, b = states[i], states[j]
        dt = abs(frames[j]["video_ms"] - frames[i]["video_ms"])
        if (
            states[max(i, j)].get("break_before")
            or a["position"] is None
            or b["position"] is None
            or b["position_source"] not in ("observed", "tracked", "interpolated")
            or (b["position_source"] == "interpolated" and b.get("method") != "v2_bracket")
            or math.dist(a["position"], b["position"]) > 1 + SPEED * dt
        ):
            break
        i = j
    return None


def _peer_path(frames, states, peer, first, last, ends, diameter):
    """Require a regularly named companion and reachable joins at every available end."""
    anchors = [i for end in ends for i in end]
    lo, hi = min(first, *anchors), max(last, *anchors)
    named = []
    last_life = None
    for i in range(lo, hi + 1):
        p = peer[i]
        life = p.get("life_segment_id")
        if life and last_life and life != last_life:
            return None
        last_life = life or last_life
        if (
            not _live(frames[i], p)
            or p["position_source"] not in ("observed", "tracked", "interpolated")
            or (p["position_source"] == "interpolated" and p.get("method") != "v2_bracket")
        ):
            return None
        if i > lo and (
            p.get("break_before")
            or math.dist(p["position"], peer[i - 1]["position"])
            > 1 + SPEED * (frames[i]["video_ms"] - frames[i - 1]["video_ms"])
        ):
            return None
        if named_root(p):
            named.append(frames[i]["video_ms"])
    times = [frames[lo]["video_ms"], *named, frames[hi]["video_ms"]]
    if len(named) < 2 or any(b - a > ANCHOR_WINDOW for a, b in zip(times, times[1:])):
        return None
    distances = [math.dist(states[i]["position"], peer[i]["position"]) for i in anchors]
    regions = [
        states[i]["position_region"] for i in range(first, last + 1) if states[i].get("position_region")
    ]
    for i in range(first, last + 1):
        region = states[i].get("position_region")
        if (
            region
            and math.dist(peer[i]["position"], region["center"])
            > region["radius_percent"] + 0.5 * diameter
        ):
            return None
        shared = states[i].get("identity_candidates", ())
        if states[i].get("method") in SHARED and (
            peer[i]["player_uid"] not in shared
            or states[i]["position"] is None
            or math.dist(peer[i]["position"], states[i]["position"]) > 0.5 * diameter
        ):
            return None
    if regions and not any(
        region["nearby_teammate"]["player_uid"] == peer[first]["player_uid"] for region in regions
    ):
        return None
    # Check the free end as well: a confirmation near the opposite end alone
    # gives no evidence for following that player arbitrarily far back or forward.
    if len(ends) == 1:
        free = first if ends[0][0] > last else last
        witnesses = [
            frames[i]["video_ms"]
            for i in range(first, last + 1)
            if states[i].get("position_region") or states[i].get("method") in SHARED
        ]
        if not witnesses or min(abs(t - frames[free]["video_ms"]) for t in witnesses) > ANCHOR_WINDOW:
            return None
    if len(ends) == 1 and not (
        len(regions) >= 2 or any(states[i].get("method") in SHARED for i in range(first, last + 1))
    ):
        return None
    if max(distances) > 1.5 * diameter:
        return None
    return sum(distances) / len(distances)


def _offsets(frames, states, peer, ends, first, last, diameter, observations, uid, teams):
    # Knots from enter/exit relative positions. When two centers remain visible,
    # use unambiguous consecutive native portrait readings as additional knots.
    knots = {
        frames[i]["video_ms"]: (
            np.subtract(states[i]["position"], peer[i]["position"]),
            states[i]["observation_ids"][0],
            False,
        )
        for i, _ in ends
    }
    previous = None
    for i in range(first, last + 1):
        t = frames[i]["video_ms"]
        if t not in observations:
            continue
        o = observations[t]
        if not o["view_valid"] or o.get("cut"):
            previous = None
            continue
        owners = {
            did
            for state in frames[i]["players"]
            if state["player_uid"] != uid
            for did in state.get("observation_ids", ())
        }
        pov = detection_eligibility(o, teams)
        detections = []
        for d in o["detections"]:
            scores = d.get("visual_identity_scores", {})
            if (
                d.get("visual_team_uid") != teams[uid]
                or d.get("detector_score") is None
                or d.get("mirror_candidate")
                or uid not in pov.get(d["detection_id"], teams)
                or d.get("shared_uids")
                or scores.get(uid, 0) < 0.9
                or any(v > scores[uid] - 0.2 for k, v in scores.items() if k != uid)
            ):
                continue
            delta = np.subtract(d["center_plot"], peer[i]["position"])
            if np.linalg.norm(delta) > 1.5 * diameter:
                return None
            # Tentative ownership cannot explain away strong evidence elsewhere.
            # A claimed box can contradict a path, but cannot locate a second center.
            if d["detection_id"] in owners:
                continue
            if (
                peer[i].get("observation_ids")
                and peer[i]["position_source"] in ("observed", "tracked")
                and 0.1 * diameter <= np.linalg.norm(delta)
            ):
                detections.append((delta, d["detection_id"], True))
        if len(detections) != 1:
            previous = None
            continue
        point = detections[0]
        if previous is not None:
            pt, pv, xy = previous
            if t - pt <= MAX_SAMPLE_GAP and math.dist(
                xy, np.add(peer[i]["position"], point[0])
            ) <= 1 + SPEED * (t - pt):
                knots.update({pt: pv, t: point})
        previous = (t, point, np.add(peer[i]["position"], point[0]))
    return knots


def _predict(frames, states, peer, first, last, ends, diameter, knots, surface):
    samples = sorted(knots)
    predictions = []
    for i in range(first, last + 1):
        t = frames[i]["video_ms"]
        j = bisect_left(samples, t)
        a, b = samples[max(j - 1, 0)], samples[min(j, len(samples) - 1)]
        w = (t - a) / (b - a) if b != a else 0.0
        va, vb = knots[a][0], knots[b][0]
        delta = (1 - w) * va + w * vb
        nearest = a if abs(t - a) < abs(t - b) else b
        norm = np.linalg.norm(delta)
        floor = 0.05 * diameter
        direction = "native_centers" if t in knots and knots[t][2] else "relative_motion"
        if norm < floor:
            guide = va if np.linalg.norm(va) >= np.linalg.norm(vb) else vb
            guide_norm = np.linalg.norm(guide)
            if guide_norm < 1e-6:
                # A small display separation has no evidential bearing in this case.
                lateral = np.array([1.0, 0.0])
                direction = "display_separation"
            else:
                lateral = np.array([-guide[1], guide[0]]) / guide_norm
            if np.dot(lateral, delta) < 0:
                lateral = -lateral
            delta = delta + lateral * (floor - norm)
            norm = np.linalg.norm(delta)
        # Close to a measured endpoint, retain its full separation. Away from
        # measurements predict only a small fraction of an icon's diameter.
        blend = max(0.0, 1 - abs(t - nearest) / ANCHOR_WINDOW)
        length = (1 - blend) * min(norm, 0.2 * diameter) + blend * norm
        xy = (peer[i]["position"] + delta * (length / norm)).tolist()
        predictions.append(
            (
                i,
                xy,
                [knots[s][1] for s in dict.fromkeys((a, b))],
                direction,
            )
        )
    # Project only estimates outside a carrier's independently measured disk. Between
    # samples blend the correction in time so the overlay does not flicker at HUD cadence.
    corrections = {t: np.zeros(2) for t in samples}
    for i, xy, _, direction in predictions:
        region = states[i].get("position_region")
        if region:
            t = frames[i]["video_ms"]
            distance = math.dist(xy, region["center"])
            excess = max(0.0, distance - region["radius_percent"])
            if excess and direction == "native_centers":
                return None
            corrections[t] = np.subtract(region["center"], xy) * (excess / max(distance, 1e-8))
    times = sorted(corrections)
    for i, xy, _, _ in predictions:
        t = frames[i]["video_ms"]
        j = bisect_left(times, t)
        a, b = times[max(0, j - 1)], times[min(j, len(times) - 1)]
        w = (t - a) / (b - a) if a != b else 0.0
        xy[:] = np.add(xy, (1 - w) * corrections[a] + w * corrections[b]).tolist()
        if not all(0 <= x <= 100 for x in xy) or (
            surface is not None
            and surface.distance_at(xy) > max(0.75, surface.distance_at(peer[i]["position"]))
        ):
            return None
    joined = [(i, xy) for i, xy, *_ in predictions] + [(i, states[i]["position"]) for i, _ in ends]
    joined.sort()
    if any(
        math.dist(x, y) > 1 + SPEED * (frames[j]["video_ms"] - frames[i]["video_ms"])
        for (i, x), (j, y) in zip(joined, joined[1:])
    ):
        return None
    return predictions


def _avoids_empty_sites(path, states, sites, registration, radius):
    for i, xy, _, _ in path:
        if states[i].get("method") != "vacated_prior_site":
            continue
        site = sites.get(states[i].get("rejected_prior_id"))
        if site is None:
            return False
        pixel = transform(xy, registration, inverse=True)
        if all(abs(round(a) - round(b)) <= radius for a, b in zip(pixel, site)):
            return False
    return True


def predict_occluded_positions(routes, raw, source, surface=None):
    frames = routes["frames"]
    if (
        raw.get("minimap_team_uid")
        or source.get("minimap_team_uid")
        or not frames
        or not raw.get("observations")
        or not source.get("avatar_diameter_px")
    ):
        return 0
    reg = source["registration"]
    x, y = (v / 2 for v in reg["rect"][2:])
    size = source["avatar_diameter_px"]
    origin = transform((x, y), reg)
    diameter = max(math.dist(origin, transform(point, reg)) for point in ((x + size, y), (x, y + size)))
    observations = {o["video_ms"]: o for o in raw["observations"]}
    rejected = {
        p["rejected_prior_id"] for f in frames for p in f["players"] if p.get("rejected_prior_id")
    }
    empty_sites = {
        d["detection_id"]: d.get("center_px")
        for o in observations.values()
        for d in o["detections"]
        if d["detection_id"] in rejected
    }
    core_radius = checked_core_radius(size)
    teams = {p["player_uid"]: p["team_uid"] for p in raw["roster"]}
    columns = {uid: [] for uid in teams}
    for frame in frames:
        for player in frame["players"]:
            columns[player["player_uid"]].append(player)
    updates = []
    for uid, states in columns.items():
        for _, block in groupby(_blocks(frames, states), key=lambda item: item[0]):
            indices = [i for _, i in block]
            for allowed, run in groupby(indices, key=lambda i: _eligible(states[i])):
                if not allowed:
                    continue
                gap = list(run)
                first, last = gap[0], gap[-1]
                if frames[last]["video_ms"] - frames[first]["video_ms"] <= MAX_SAMPLE_GAP:
                    continue
                regions = [states[i]["position_region"] for i in gap if states[i].get("position_region")]
                carrier_witness = (
                    len(regions) >= 2
                    and regions[-1]["video_ms"] - regions[0]["video_ms"] >= MAX_SAMPLE_GAP
                )
                ends = [
                    e
                    for e in (
                        _end(frames, states, first - 1, -1, indices[0], indices[-1], carrier_witness),
                        _end(frames, states, last + 1, 1, indices[0], indices[-1], carrier_witness),
                    )
                    if e
                ]
                if not ends or len(ends) < (first > indices[0]) + (last < indices[-1]):
                    continue
                shared = {
                    u
                    for i in gap
                    for u in states[i].get("identity_candidates", ())
                    if states[i].get("method") in SHARED and u != uid
                }
                if not shared and not any(
                    states[i].get("method") in ("vacated_prior_site", "unsupported_identity_prior")
                    for i in gap
                ):
                    continue
                choices = []
                for other, path in columns.items():
                    if other == uid or teams[other] != teams[uid] or (shared and other not in shared):
                        continue
                    cost = _peer_path(frames, states, path, first, last, ends, diameter)
                    if cost is not None:
                        choices.append((cost, other))
                choices.sort()
                if not choices or (len(choices) > 1 and choices[1][0] - choices[0][0] < 0.25 * diameter):
                    continue
                other = choices[0][1]
                peer = columns[other]
                knots = _offsets(
                    frames,
                    states,
                    peer,
                    ends,
                    first,
                    last,
                    diameter,
                    observations,
                    uid,
                    teams,
                )
                if not knots:
                    continue
                path = _predict(frames, states, peer, first, last, ends, diameter, knots, surface)
                if path and _avoids_empty_sites(path, states, empty_sites, reg, core_radius):
                    updates.append((uid, other, path, ends))
    count = 0
    for uid, other, path, ends in updates:
        strong_ids = [did for _, anchor in ends for did in columns[uid][anchor]["observation_ids"]]
        for i, xy, support, direction in path:
            p = columns[uid][i]
            peer_state = columns[other][i]
            support = list(
                dict.fromkeys(
                    strong_ids
                    + support
                    + peer_state.get("observation_ids", [])
                    + peer_state.get("support_ids", [])
                    + p.get("position_region", {}).get("evidence_ids", [])
                )
            )
            radius = diameter * 1.5 + SPEED * min(
                abs(frames[i]["video_ms"] - frames[a]["video_ms"]) for a, _ in ends
            )
            if region := p.get("position_region"):
                radius = min(radius, region["radius_percent"] + math.dist(xy, region["center"]))
            p.update(
                position=xy,
                position_source="interpolated" if len(ends) == 2 else "extrapolated",
                identity_status="ambiguous",
                observation_ids=[],
                support_ids=support,
                method="occluded_peer_prediction",
                identity_candidates=[uid, other],
                predicted_peer_uid=other,
                offset_source=direction,
                occlusion_anchors="bracketed" if len(ends) == 2 else "one_sided",
                uncertainty={"radius_percent": min(142.0, radius)},
                break_before=i == path[0][0] and not any(edge < i for edge, _ in ends),
            )
            count += 1
    return count
