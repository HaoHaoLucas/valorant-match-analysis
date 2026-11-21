"""Recover positions across a camera cut when the registered minimap stays on screen."""

import bisect
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_routes import MAX_NATIVE_GAP, SPEED, _estimate


def _matching_outline(before, middle, after):
    # Use edges common to both known minimap frames. Background objects often
    # change at a spectator cut while the registered map outline stays fixed.
    common = before & after
    covered = common & cv2.dilate(middle, np.ones((3, 3), np.uint8))
    matches = 0
    h, w = common.shape
    for row in range(3):
        for col in range(3):
            tile = np.s_[row * h // 3 : (row + 1) * h // 3, col * w // 3 : (col + 1) * w // 3]
            count = cv2.countNonZero(common[tile])
            strongest = max(cv2.countNonZero(before[tile]), cv2.countNonZero(after[tile]))
            if count >= max(25, 0.22 * strongest) and cv2.countNonZero(covered[tile]) >= 0.8 * count:
                matches += 1
    return matches >= 5


def _visible_cuts(frames, source):
    spans = []
    i = 1
    while i < len(frames) - 1:
        first = i
        while i < len(frames) and frames[i].get("validity", {}).get("cut"):
            i += 1
        if i == first:
            i += 1
            continue
        if (
            i == len(frames)
            or not visual.valid(frames[first - 1])
            or not visual.valid(frames[i])
            or frames[i]["round_uid"] != frames[first - 1]["round_uid"]
            or frames[i]["video_ms"] - frames[first - 1]["video_ms"] > MAX_NATIVE_GAP
            or any(
                f["validity"].get(k) is not True
                for f in frames[first:i]
                for k in ("layout_valid", "registration_valid")
            )
        ):
            continue
        spans.append((first - 1, i))
    if not spans or not source.get("media_path") or not (source.get("registration") or {}).get("rect"):
        return set()
    wanted = {frames[k]["video_ms"] for a, b in spans for k in range(a, b + 1)}
    edges = {
        t: cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 55, 130)
        for t, roi in visual._crops_at(source["media_path"], source["registration"]["rect"], wanted)
    }
    verified = set()
    for a, b in spans:
        crops = [edges[frames[k]["video_ms"]] for k in range(a, b + 1)]
        if all(_matching_outline(crops[0], e, crops[-1]) for e in crops[1:-1]):
            verified.update(range(a + 1, b))
    return verified


def _weak(p):
    return (
        p.get("position") is None
        or p.get("position_source") in ("prior_only", "extrapolated")
        and p.get("identity_status") != "assigned"
    )


def _short_gap(states, times, start, end, left, right, surface):
    # Keep all existing coordinates. With just one endpoint, hold the last
    # estimate and grow its uncertainty instead of extending its velocity.
    if left is None and right is None:
        return
    anchors = [i for i in (left, right) if i is not None]
    if len(anchors) == 1:
        endpoint = states[anchors[0]]
        if _weak(endpoint) and not any(
            abs(times[anchors[0]] - e["video_ms"]) <= 3000
            for e in endpoint.get("support", [])
            if "video_ms" in e
        ):
            return
    if any(states[k].get("camera_gap_estimate") for k in anchors):
        return
    if (
        times[anchors[-1]] - times[anchors[0]] > 3000
        or max(min(abs(times[k] - times[a]) for a in anchors) for k in (start, end)) > 3000
    ):
        return
    if len(anchors) == 2 and math.dist(states[left]["position"], states[right]["position"]) > SPEED * (
        times[right] - times[left]
    ):
        return
    if surface and len(anchors) == 2:
        left_xy, right_xy = (states[i]["position"] for i in anchors)
        tolerance = max(1.0, surface.distance_at(left_xy), surface.distance_at(right_xy))
        steps = math.ceil(math.dist(left_xy, right_xy))
        if any(
            surface.distance_at([(1 - w) * x + w * y for x, y in zip(left_xy, right_xy)]) > tolerance
            for w in np.linspace(0.0, 1.0, steps + 1)
        ):
            return
    support = [dict(video_ms=times[a], source=states[a]["position_source"]) for a in anchors]
    for k in range(start, end + 1):
        a = min(anchors, key=lambda i: abs(times[i] - times[k]))
        xy = states[a]["position"]
        if len(anchors) == 2:
            t = (times[k] - times[left]) / (times[right] - times[left])
            xy = [
                (1 - t) * x + t * y for x, y in zip(states[left]["position"], states[right]["position"])
            ]
        radius = max(1.5, (states[a].get("uncertainty") or {}).get("radius_percent") or 0) + SPEED * abs(
            times[k] - times[a]
        )
        _estimate(
            states[k],
            xy,
            "interpolated" if len(anchors) == 2 else "prior_only",
            "continuous_minimap_cut",
            radius,
            support,
        )


def _trace_team_centers(states, times, anchor, samples, team, diameter, surface):
    """Follow one spatially connected team cluster, stopping at an ambiguous fork."""
    knots = [(anchor, states[anchor]["position"], None)]
    for k, detections in samples:
        last, xy, _ = knots[-1]
        dt = abs(times[last] - times[k])
        if dt > 850:
            break
        candidates = sorted((math.dist(xy, p), did, p) for t, p, did in detections if t == team)
        if not candidates:
            continue
        dist, did, pos = candidates[0]
        if dist > min(SPEED * dt, 1.25 * diameter):
            continue
        if (
            len(candidates) > 1
            and candidates[1][0] - dist < 0.25 * diameter
            and math.dist(pos, candidates[1][2]) > diameter
        ):
            break
        if surface and surface.distance_at(pos) > 1.0:
            continue
        knots.append((k, pos, did))
    return knots


def _opening(states, times, start, end, limit, samples, team, diameter, surface):
    anchor = end + 1
    while anchor <= limit and _weak(states[anchor]):
        anchor += 1
    if anchor > limit or times[anchor] - times[start] > 30000:
        return
    # Require a named visual observation nearby to establish which player
    # emerges from the group. A positional prior cannot identify the subject.
    named = next(
        (
            k
            for k in range(anchor, min(limit + 1, bisect.bisect_right(times, times[anchor] + 500)))
            if states[k].get("position_source") == "observed"
            and states[k].get("identity_status") == "assigned"
        ),
        None,
    )
    if named is None or math.dist(states[anchor]["position"], states[named]["position"]) > diameter:
        return
    knots = _trace_team_centers(states, times, anchor,
                                ((k, ds) for k, ds in reversed(samples) if start <= k < anchor),
                                team, diameter, surface)
    # No change to existing estimates unless the track reaches the missing span.
    if knots[-1][0] > end or len(knots) < 3:
        return
    updates = []
    for (b, pb, idb), (a, pa, ida) in zip(knots, knots[1:]):
        segment = []
        ids = [v for v in (ida, idb) if v]
        for k in range(a, b):
            w = (times[k] - times[a]) / (times[b] - times[a])
            xy = [(1 - w) * x + w * y for x, y in zip(pa, pb)]
            if surface and surface.distance_at(xy) > 1.0:
                break
            segment.append((k, xy, ids, a, b))
        if len(segment) != b - a:
            break
        updates.extend(segment)
    if not any(k <= end for k, *_ in updates):
        return
    for k, xy, ids, a, b in updates:
        _estimate(
            states[k],
            xy,
            "prior_only",
            "backward_team_cluster",
            diameter + SPEED * (times[named] - times[k]),
            [
                dict(video_ms=times[named], source="observed"),
                dict(
                    video_ms=times[a],
                    end_ms=times[b],
                    source="team_centers",
                    detection_ids=ids,
                ),
            ],
        )
        states[k]["group_evidence_ids"] = ids


def _team_samples(routes, centers, index):
    frames = routes["frames"]
    colors = centers.get("team_colors", {})
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    samples = []
    for row in centers.get("frames", []):
        k = index.get(row["video_ms"])
        if k is None:
            continue
        owners = {
            did: teams[p["player_uid"]]
            for p in frames[k]["players"]
            if p.get("position_source") == "observed" and p.get("identity_status") == "assigned"
            for did in p.get("observation_ids", [])
        }
        detections = []
        for d in row["detections"]:
            color_team = colors.get(d.get("color"))
            owner = owners.get(d["id"])
            if (owner or color_team) and (not owner or not color_team or owner == color_team):
                detections.append((owner or color_team, d["position"], d["id"]))
        samples.append((k, detections))
    samples.sort(key=lambda item: item[0])
    return samples


def _spans(frames, states, times, allowed):
    start = 0
    segment = None
    for i, (frame, state) in enumerate(zip(frames, states)):
        if not allowed[i] or state["life_state"] == "dead" or state.get("camera_gap_estimate"):
            yield start, i
            start = i + 1
            segment = None
            continue
        life = state.get("life_segment_id")
        if i > start and (
            times[i] - times[i - 1] > MAX_NATIVE_GAP
            or frame["round_uid"] != frames[i - 1]["round_uid"]
            or state.get("verified_displacement")
            or life
            and segment
            and life != segment
        ):
            yield start, i
            start = i
            segment = None
        segment = life or segment
    yield start, len(states)


def _repair_span(states, times, left, stop, cuts, samples, team, diameter, surface):
    k = left
    while k < stop:
        if states[k].get("position") is not None:
            k += 1
            continue
        start = k
        while k < stop and states[k].get("position") is None:
            k += 1
        end = k - 1
        if not any(start - 1 <= c <= end + 1 for c in cuts):
            continue
        if times[end] - times[start] <= 3000:
            _short_gap(
                states,
                times,
                start,
                end,
                start - 1 if start > left else None,
                k if k < stop else None,
                surface,
            )
        elif start == left and diameter and k < stop:
            _opening(states, times, start, end, stop - 1, samples, team, diameter, surface)
    for i in range(left, stop):
        state = states[i]
        if state.get("method") in ("backward_team_cluster", "continuous_minimap_cut"):
            state["break_before"] = (
                i == left
                or states[i - 1].get("position") is None
                or math.dist(states[i - 1]["position"], state["position"])
                > SPEED * (times[i] - times[i - 1]) + 1e-7
            )


def apply(routes, source, centers, surface=None):
    frames = routes["frames"]
    if not any(
        f.get("validity", {}).get("cut")
        and any(
            p.get("position") is None and p["life_state"] != "dead" and not p.get("camera_gap_estimate")
            for p in f["players"]
        )
        for f in frames
    ):
        return
    cuts = _visible_cuts(frames, source)
    if not cuts:
        return
    times = [f["video_ms"] for f in frames]
    samples = _team_samples(routes, centers, {t: i for i, t in enumerate(times)})
    rect = source["registration"]["rect"]
    diameter = 100 * (source.get("avatar_diameter_px") or 0) / max(rect[2:])
    allowed = [i in cuts or visual.valid(f) for i, f in enumerate(frames)]
    states_by_uid = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for p in f["players"]:
            states_by_uid[p["player_uid"]].append(p)
    for member in routes["roster"]:
        states = states_by_uid[member["player_uid"]]
        for left, stop in _spans(frames, states, times, allowed):
            if any(left <= c < stop for c in cuts):
                _repair_span(
                    states,
                    times,
                    left,
                    stop,
                    cuts,
                    samples,
                    member["team_uid"],
                    diameter,
                    surface,
                )
