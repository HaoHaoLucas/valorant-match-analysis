"""Find exposed teammate-coloured circular arcs beyond the union of detected icons."""

from __future__ import annotations

from collections import defaultdict
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse
from .trajectory_routes import MAX_NATIVE_GAP, SPEED, _estimate

# Angular bins refer to native minimap pixels, clockwise from the positive x axis.
ANGLES = np.arange(32) * (2 * np.pi / 32)
UNIT = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def _longest_arc(mask):
    run = np.zeros(len(mask), dtype=int)
    best = run.copy()
    for col in np.tile(mask, (1, 2)).T:
        run = (run + 1) * col
        best = np.maximum(best, run)
    return np.minimum(best, mask.shape[1])


def _team_signal(roi, color):
    b, g, r = cv2.split(roi.astype(np.float32))
    if color == "red":
        return r - np.maximum(g, b)
    return np.minimum(b, g) - r


def _fit(signal, origins, occupied, radius):
    """Compare equal-radius discs on the visible, previously unexplained perimeter."""
    h, w = signal.shape
    step = int(math.ceil(2 * radius))
    yy, xx = np.mgrid[-step : step + 1, -step : step + 1]
    offsets = np.column_stack((xx.ravel(), yy.ravel()))
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= 1.95 * radius]
    candidates = np.unique((origins.round().astype(int)[:, None] + offsets).reshape(-1, 2), axis=0)
    pad = math.ceil(radius + 4)
    candidates = candidates[((candidates >= pad) & (candidates < [w - pad, h - pad])).all(axis=1)]
    if not len(candidates):
        return []
    distances = np.linalg.norm(candidates[:, None] - occupied, axis=2)
    candidates = candidates[distances.min(axis=1) >= 1.0 * radius]
    if not len(candidates):
        return []
    fits = []
    for rad in (radius - 1, radius, radius + 1):
        xy = candidates[:, None, :] + np.rint(rad * UNIT).astype(int)
        exposed = np.ones(xy.shape[:2], dtype=bool)
        for center in occupied:
            exposed &= np.sum((xy - center) ** 2, axis=2) > (radius + 1.25) ** 2

        def sample(delta):
            points = candidates[:, None, :] + np.rint((rad + delta) * UNIT).astype(int)
            return signal[points[..., 1], points[..., 0]]

        rim = np.maximum(sample(-1), sample(0))
        outer = np.maximum(sample(1.8), sample(2.8))
        votes = exposed & (rim >= 24) & (rim - outer >= 16)
        # Bridge one antialiased rim pixel, never a sector behind a known icon.
        linked = votes | (exposed & np.roll(votes, 1, axis=1) & np.roll(votes, -1, axis=1))
        span = _longest_arc(linked)
        count = votes.sum(axis=1)
        # Only part of a circle is expected; straight lines and arrow corners
        # rarely explain a continuous curved rim with the right outward contrast.
        ok = np.flatnonzero((span >= 13) & (count >= 15) & (count >= 0.55 * exposed.sum(axis=1)))
        for j in ok:
            score = min(span[j], 21) + count[j] + min(4.0, (rim[j] - outer[j])[votes[j]].mean() / 24)
            fits.append(
                (float(score), tuple(map(int, candidates[j])), rad, np.flatnonzero(votes[j]).tolist())
            )
    selected = []
    for fit in sorted(fits, key=lambda f: (-f[0], abs(f[2] - radius), f[1])):
        if any(math.dist(fit[1], old[1]) < 1.6 * radius for old in selected):
            continue
        selected.append(fit)
    return selected


def propose(roi, detections, color, origins, diameter):
    """Return additional anonymous centers. Detector IDs and measured sectors support each fit."""
    if not origins or not detections or diameter < 8:
        return []
    radius = diameter / 2
    # Score local crops; the occupied mask includes opposing and uncoloured detections.
    findings = []
    for root in origins:
        cx, cy = root["center_px"]
        margin = math.ceil(3.5 * radius + 4)
        x, y = max(0, int(cx) - margin), max(0, int(cy) - margin)
        crop = roi[y : int(cy) + margin + 1, x : int(cx) + margin + 1]
        nearby = [d for d in detections if math.dist((cx, cy), d["center_px"]) <= 4.5 * radius]
        coords = np.array([d["center_px"] for d in nearby]) - [x, y]
        for score, point, rad, bins in _fit(
            _team_signal(crop, color), np.array([[cx - x, cy - y]]), coords, radius
        ):
            point = [point[0] + x, point[1] + y]
            touching = [d["id"] for d in nearby if math.dist(point, d["center_px"]) < radius + rad]
            if touching:
                findings.append(
                    dict(
                        center_px=point,
                        radius_px=rad,
                        arc_bins=bins,
                        color=color,
                        touching_detections=sorted(touching),
                        angular_bin_count=len(ANGLES),
                        score=round(score, 3),
                    )
                )
    kept = []
    for hit in sorted(findings, key=lambda h: -h["score"]):
        if all(math.dist(hit["center_px"], other["center_px"]) >= 1.6 * radius for other in kept):
            kept.append(hit)
    return kept


def _editable(p):
    return (
        p["life_state"] != "dead"
        and not p.get("verified_displacement")
        and not p.get("camera_gap_estimate")
        and not (p.get("provenance") or {}).get("human_confirmed")
        and p.get("position_source") in (None, "prior_only", "extrapolated", "group_shared", "interpolated")
    )


def _intervals(frames, seq):
    """Editable spans bounded by individual observations in the same uninterrupted life."""
    left = None
    for i, (frame, state) in enumerate(zip(frames, seq)):
        if (
            not visual.valid(frame)
            or state.get("break_before")
            or i
            and (
                frame["round_uid"] != frames[i - 1]["round_uid"]
                or frame["video_ms"] - frames[i - 1]["video_ms"] > MAX_NATIVE_GAP
                or seq[i - 1].get("life_segment_id") != state.get("life_segment_id")
            )
        ):
            left = None
        if not visual.valid(frame):
            continue
        if visual.named_root(state):
            if left is not None and i > left + 1:
                yield left, i
            left = i
        elif not _editable(state):
            left = None


def _unbranched(previous, current, limit):
    """Link only one-to-one neighbours; ambiguous crossings start fresh tracklets."""
    pairs = [
        (a, b)
        for a in previous
        for b in current
        if a["color"] == b["color"] and math.dist(a["center_px"], b["center_px"]) <= limit
    ]
    links = {}
    for a, b in pairs:
        if sum(x is a for x, _ in pairs) == 1 and sum(y is b for _, y in pairs) == 1:
            links[b["id"]] = a["track"]
    return links


def _scan(routes, source, centers, surface, tracks, brackets):
    frames = routes["frames"]
    times = {f["video_ms"]: i for i, f in enumerate(frames)}
    reg = source["registration"]
    rect = reg["rect"]
    inverse = _inverse(reg["homography"])
    diameter = source["avatar_diameter_px"]
    teams = {p["player_uid"]: p.get("team_uid") for p in routes["roster"]}
    colors = {team: col for col, team in centers["team_colors"].items() if col in ("red", "teal")}
    jobs = {}
    for row in centers["frames"]:
        t = row["video_ms"]
        if t not in times or not visual.valid(frames[times[t]]):
            continue
        i = times[t]
        roots = defaultdict(list)
        predictions = defaultdict(dict)
        for uid, seq in tracks.items():
            color = colors.get(teams[uid])
            if color is None or not _editable(seq[i]):
                continue
            pos = seq[i].get("position")
            if pos is None:
                span = brackets[uid].get(i)
                if not span:
                    continue
                a, b = span
                phase = (t - frames[a]["video_ms"]) / (frames[b]["video_ms"] - frames[a]["video_ms"])
                pos = [(1 - phase) * x + phase * y for x, y in zip(seq[a]["position"], seq[b]["position"])]
            x, y = visual.project(inverse, pos)
            predictions[color][uid] = (x - rect[0], y - rect[1])
        for color, people in predictions.items():
            roots[color] = [
                d
                for d in row["detections"]
                if d["color"] in (None, color)
                and any(math.dist(d["center_px"], p) <= diameter * 1.6 for p in people.values())
            ]
        if any(roots.values()):
            jobs[t] = (row["detections"], roots, predictions)
    prior, groups = [], []
    last_index = None
    for t, roi in visual._crops_at(source["media_path"], rect, jobs):
        i = times[t]
        ds, roots, predictions = jobs[t]
        hits = []
        for color, origins in roots.items():
            for hit in propose(roi, ds, color, origins, diameter):
                px, py = hit["center_px"]
                pos = list(visual.project(reg["homography"], (px + rect[0], py + rect[1])))
                if not all(0 <= x <= 100 for x in pos) or surface and surface.distance_at(pos) > 0.75:
                    continue
                owners = sorted(
                    uid
                    for uid, p in predictions[color].items()
                    if math.dist(p, hit["center_px"]) <= 1.35 * diameter
                )
                if not owners:
                    continue
                # A strong visual track can already occupy this spot even when the
                # detector omitted its box. It is not a new, unexplained center.
                occupied = [
                    p
                    for p in frames[i]["players"]
                    if p.get("position") is not None
                    and p.get("position_source") in ("observed", "tracked")
                    and p.get("identity_status") == "assigned"
                ]
                if any(
                    math.dist(visual.project(inverse, p["position"]), (px + rect[0], py + rect[1]))
                    < 0.38 * diameter
                    for p in occupied
                ):
                    continue
                hit.update(
                    id=f"arc:{frames[i]['round_uid']}:{i}:{color}:{px}:{py}",
                    frame_index=i,
                    video_ms=t,
                    position=pos,
                    candidate_uids=owners,
                )
                hits.append(hit)
        consecutive = (
            last_index is not None
            and t - frames[last_index]["video_ms"] <= MAX_NATIVE_GAP
            and all(
                visual.valid(f) and f["round_uid"] == frames[i]["round_uid"]
                for f in frames[last_index : i + 1]
            )
        )
        links = _unbranched(prior, hits, 0.85 * diameter) if consecutive else {}
        for hit in hits:
            if hit["id"] not in links:
                groups.append([])
            group = links.get(hit["id"], len(groups) - 1)
            hit["track"] = group
            groups[group].append(hit)
        prior, last_index = hits, i
    return [
        group for group in groups if len(group) >= 2 and group[-1]["video_ms"] - group[0]["video_ms"] >= 100
    ]


def apply(routes, source, centers, surface=None):
    """Publish contour hypotheses and refine only uniquely bracketed paths."""
    reg = source.get("registration") or {}
    if (
        not centers.get("frames")
        or not centers.get("team_colors")
        or not source.get("avatar_diameter_px")
        or not reg.get("rect")
        or not reg.get("homography")
        or not source.get("media_path")
    ):
        return []
    from .trajectory_route_overlap import _apply as connect

    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    tracks = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for p in f["players"]:
            tracks[p["player_uid"]].append(p)
    brackets = {
        uid: {
            i: (a, b)
            for a, b in _intervals(frames, seq)
            if times[b] - times[a] <= 3000
            for i in range(a + 1, b)
        }
        for uid, seq in tracks.items()
    }
    groups = _scan(routes, source, centers, surface, tracks, brackets)
    inverse = _inverse(reg["homography"])
    diameter = source["avatar_diameter_px"]
    claims = defaultdict(list)
    for group in groups:
        first, last = group[0], group[-1]
        i, j = first["frame_index"], last["frame_index"]
        possible = set.intersection(*(set(h["candidate_uids"]) for h in group))
        viable = []
        for uid in sorted(possible):
            span = brackets[uid].get(i)
            if not span or span != brackets[uid].get(j):
                continue
            a, b = span
            if max(times[i] - times[a], times[b] - times[j]) > 450:
                continue
            seq = tracks[uid]
            if all(
                math.dist(
                    visual.project(inverse, seq[n]["position"]),
                    (h["center_px"][0] + reg["rect"][0], h["center_px"][1] + reg["rect"][1]),
                )
                <= 0.65 * diameter
                for n, h in ((a, first), (b, last))
            ):
                viable.append((uid, a, b))
        if len(viable) == 1 and len(possible) == 1:
            claims[viable[0]].append(group)
    for (uid, a, b), groups_for_span in claims.items():
        if len(groups_for_span) != 1:
            continue
        group = groups_for_span[0]
        seq = tracks[uid]
        knots = {h["frame_index"]: (h["position"], [h["id"]]) for h in group}

        # The named endpoints provide an independent motion check. Keep a
        # reliable existing bridge; the rim alone can be a few pixels off.
        def expected(i):
            w = (times[i] - times[a]) / (times[b] - times[a])
            return [(1 - w) * x + w * y for x, y in zip(seq[a]["position"], seq[b]["position"])]

        def pixel_error(i, pos):
            return math.dist(visual.project(inverse, expected(i)), visual.project(inverse, pos))

        if any(pixel_error(i, xy) > 0.32 * diameter for i, (xy, _) in knots.items()):
            continue
        existing = [i for i in range(a + 1, b) if seq[i].get("position") is not None]
        if existing:
            if any(
                seq[i].get("position_source") not in ("group_shared", "prior_only", "extrapolated")
                or seq[i].get("identity_status") == "assigned"
                for i in existing
            ):
                continue
            if any(
                pixel_error(i, seq[i]["position"]) < pixel_error(i, xy) + 0.22 * diameter
                for i, (xy, _) in knots.items()
                if seq[i].get("position") is not None
            ):
                continue
        # This connector normally expects an incumbent at every frame. For
        # missing positions, validate the whole new path against the map directly.
        updates = connect(times, seq, knots, a, b, SPEED, None)
        measured = {i for i, point, _ in updates if i in knots and math.dist(point, knots[i][0]) < 1e-6}
        if measured != set(knots) or len(updates) != b - a - 1:
            continue
        if surface:
            path = [seq[a]["position"], *(xy for _, xy, _ in updates), seq[b]["position"]]
            if any(
                surface.distance_at(p) > 0.75
                for x, y in zip(path, path[1:])
                for p in np.linspace(x, y, 1 + max(1, math.ceil(2 * math.dist(x, y))))
            ):
                continue
        anchors = [dict(video_ms=times[n], observation_ids=seq[n]["observation_ids"]) for n in (a, b)]
        for i, point, ids in updates:
            _estimate(
                seq[i],
                point,
                "tracked" if i in measured else "interpolated",
                "overlap_arc_path",
                100 * diameter / max(reg["rect"][2:]),
                anchors + [dict(arc_ids=ids)],
            )
            seq[i]["identity_candidates"] = [uid]
            seq[i].pop("velocity_bridge_index", None)
            seq[i].pop("motion_model", None)
        for h in group:
            h["route_uid"] = uid
    return [hit for group in groups for hit in group]
