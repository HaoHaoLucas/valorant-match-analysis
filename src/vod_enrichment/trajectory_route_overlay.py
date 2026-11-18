"""Recover a registered minimap through brief cuts in the underlying broadcast picture."""

from __future__ import annotations

from itertools import groupby
import math

import cv2
import numpy as np

from . import smoke_layout
from . import trajectory_route_appearance as appearance
from .trajectory_reconstruction import map_image
from .trajectory_reconstruction_review import _inverse
from .trajectory_route_roster import _color
from .trajectory_routes import SPEED


def _cut_candidate(frame):
    flags = frame.get("validity", {})
    return (
        frame.get("view_valid") is False
        and flags.get("cut") is True
        and flags.get("layout_valid") is True
        and flags.get("registration_valid") is True
        and not flags.get("evidence_ids")
        and not flags.get("human_confirmed")
    )


def _windows(frames):
    for possible, indices in groupby(range(len(frames)), key=lambda i: _cut_candidate(frames[i])):
        if not possible:
            continue
        group = list(indices)
        lo, hi = group[0] - 1, group[-1] + 1
        if lo < 0 or hi >= len(frames) or not all(appearance.valid(frames[i]) for i in (lo, hi)):
            continue
        window = frames[lo : hi + 1]
        if (
            all(f["round_uid"] == window[0]["round_uid"] for f in window)
            and 0 < window[-1]["video_ms"] - window[0]["video_ms"] <= 240
        ):
            yield lo, hi


def _portrait(images, centers, diameter):
    """Read the same colored portrait texture from both boundary images at each interior PTS."""
    radius = max(2, round(0.32 * diameter))
    search = max(1, round(0.28 * diameter))
    results, colors, scores = [], [], []
    for side in (0, -1):
        cx, cy = np.rint(centers[side]).astype(int)
        template = appearance._patch(images[side], cx, cy, radius)
        label = _color(images[side], cx, cy, round(diameter / 2))
        if label not in ("teal", "red") or template is None or template.std(axis=(0, 1)).mean() < 18:
            return None
        colors.append(label)
        found = []
        for image, (x, y) in zip(images[1:-1], centers[1:-1]):
            xi, yi = int(round(x)), int(round(y))
            area = appearance._patch(image, xi, yi, radius + search)
            if area is None:
                return None
            response = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(response)
            if score < 0.80:
                return None
            scores.append(score)
            found.append([xi + dx - search, yi + dy - search])
        results.append(found)
    if colors[0] != colors[1] or any(math.dist(a, b) > 2.25 for a, b in zip(*results)):
        return None
    return dict(color=colors[0], score=min(scores), centers=np.mean(results, axis=0).tolist())


def _stable_portraits(images, positions, diameter):
    """An icon present at both boundaries must persist throughout the proposed join."""
    radius = max(2, round(0.32 * diameter))
    search = max(1, round(0.35 * diameter))
    checked, evidence = [], []
    for point in positions:
        x, y = np.rint(point).astype(int)
        if any(math.dist((x, y), p) < 0.7 * diameter for p in checked):
            continue
        areas = [appearance._patch(im, x, y, radius + search) for im in images]
        if any(area is None for area in areas):
            continue
        for side, opposite in ((0, -1), (-1, 0)):
            patch = appearance._patch(images[side], x, y, radius)
            if patch.std(axis=(0, 1)).mean() < 18 or _color(images[side], x, y, round(diameter / 2)) not in (
                "teal",
                "red",
            ):
                continue

            def best(area):
                return float(cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))[1])

            agreement = best(areas[opposite])
            if agreement < 0.84:
                continue
            minimum = min(best(area) for area in areas[1:-1])
            if minimum < 0.70:
                return None
            evidence.append(dict(center_px=[int(x), int(y)], boundary_score=agreement, minimum_score=minimum))
            checked.append((x, y))
            break
    return evidence


def _separated(readings, diameter):
    # A single overlapping cluster cannot certify that the whole game view stayed put.
    kept = {}
    for uid, item in sorted(readings.items(), key=lambda kv: -kv[1]["score"]):
        if all(
            min(math.dist(a, b) for a, b in zip(item["centers"], other["centers"])) >= 1.5 * diameter
            for other in kept.values()
        ):
            kept[uid] = item
    return kept


def _bracket(states, times):
    left, right = states[0], states[-1]
    if any(p["life_state"] == "dead" or p.get("verified_displacement") for p in states):
        return None
    if len({p["life_segment_id"] for p in states if p.get("life_segment_id")}) > 1:
        return None
    if left.get("position") is None or right.get("position") is None:
        return None
    if any(p.get("position") is not None for p in states[1:-1]):
        return None
    a, b = left["position"], right["position"]
    duration = times[-1] - times[0]
    if math.dist(a, b) > SPEED * duration + 1e-8:
        return None
    return [[x + (y - x) * (t - times[0]) / duration for x, y in zip(a, b)] for t in times]


def _feasible(points, times, surface):
    return (
        all(all(0 <= v <= 100 for v in p) for p in points)
        and all(
            math.dist(a, b) <= SPEED * (v - u) + 1.0e-7
            for a, b, u, v in zip(points, points[1:], times, times[1:])
        )
        and (
            surface is None
            or all(
                surface.distance_at(p)
                <= max(
                    0.75,
                    surface.distance_at(points[0]),
                    surface.distance_at(points[-1]),
                )
                for p in points[1:-1]
            )
        )
    )


def resolve(frames, images, registration, diameter, reference, surface):
    """Return source evidence and per-player estimates for one bounded camera transition."""
    checks = [smoke_layout.check(im, reference) for im in images]
    if not all(c["coordinate_transform_valid"] for c in checks):
        return None
    times = [f["video_ms"] for f in frames]
    matrix = registration["homography"]
    inverse = _inverse(matrix)
    origin = np.array(registration["rect"][:2])
    players = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    brackets, readings = {}, {}
    for uid in players[0]:
        path = _bracket([row[uid] for row in players], times)
        if not path:
            continue
        brackets[uid] = path
        centers = [np.array(appearance.project(inverse, p)) - origin for p in path]
        match = _portrait(images, centers, diameter)
        if match:
            readings[uid] = match
    independent = _separated(readings, diameter)
    if len(independent) < 3:
        return None
    endpoints = [
        np.array(appearance.project(inverse, p["position"])) - origin
        for row in (players[0], players[-1])
        for p in row.values()
        if p.get("position") is not None and p["life_state"] != "dead"
    ]
    stable = _stable_portraits(images, endpoints, diameter)
    if stable is None:
        return None
    estimates = {}
    for uid, points in brackets.items():
        tracked = False
        if uid in independent:
            optical = [
                points[0],
                *[list(appearance.project(matrix, origin + p)) for p in independent[uid]["centers"]],
                points[-1],
            ]
            if _feasible(optical, times, surface):
                points, tracked = optical, True
        if _feasible(points, times, surface):
            estimates[uid] = (points[1:-1], tracked)
    if not estimates:
        return None
    evidence = dict(
        support_pts=times,
        outline_scores=[c["score"] for c in checks],
        portraits=independent,
        stable_portraits=stable,
    )
    return evidence, estimates


def apply(routes, bundle, source, surface):
    frames = routes["frames"]
    windows = list(_windows(bundle["frames"]))
    if not windows:
        return
    overview = map_image(source)
    if overview is None:
        return
    registration = source["registration"]
    reference = smoke_layout.template(overview.stem, registration, overview.parents[3])
    for lo, hi in windows:
        window = frames[lo : hi + 1]
        if any(f.get("overlay_continuity_index") is not None for f in window):
            continue
        times = [f["video_ms"] for f in window]
        images = [im for _, im in appearance._crops_at(source["media_path"], registration["rect"], times)]
        result = resolve(
            window,
            images,
            registration,
            source["avatar_diameter_px"],
            reference,
            surface,
        )
        if result is None:
            continue
        evidence, estimates = result
        records = routes.setdefault("overlay_continuity", [])
        index = len(records)
        records.append(evidence)
        ends = [{p["player_uid"]: p for p in f["players"]} for f in (window[0], window[-1])]
        for j, f in enumerate(window[1:-1]):
            f["overlay_continuity_index"] = index
            f["view_valid"] = True
            f["validity"] = dict(f["validity"], cut=False, source_picture_cut=True)
            for p in f["players"]:
                uid = p["player_uid"]
                if uid not in estimates:
                    continue
                (points, tracked) = estimates[uid]
                edges = [e[uid] for e in ends]
                candidates = sorted({u for e in edges for u in e.get("identity_candidates") or ()} | {uid})
                named = all(
                    e["identity_status"] == "assigned" and e["position_source"] in ("observed", "tracked")
                    for e in edges
                )
                source_kind = "tracked" if tracked and named else "interpolated" if named else "prior_only"
                method = "continuous_overlay_portrait" if tracked else "continuous_overlay_bridge"
                radius = max((e.get("uncertainty") or {}).get("radius_percent") or 0.0 for e in edges)
                uncertainty = min(
                    100.0,
                    max(0.5, radius) + SPEED * min(times[j + 1] - times[0], times[-1] - times[j + 1]),
                )
                p.update(
                    position=points[j],
                    position_source=source_kind,
                    method=method,
                    identity_status="assigned" if named else "ambiguous",
                    identity_candidates=[] if named else candidates,
                    uncertainty=dict(
                        radius_percent=uncertainty,
                        full_map=uncertainty >= 100.0,
                        basis=method,
                        confidence=None,
                        calibration_id=None,
                    ),
                    conditional_alive=p["life_state"] != "alive",
                    break_before=False,
                    support=[dict(video_ms=e["video_ms"], method=method) for e in (window[0], window[-1])],
                )
                ends[1][uid]["break_before"] = False
