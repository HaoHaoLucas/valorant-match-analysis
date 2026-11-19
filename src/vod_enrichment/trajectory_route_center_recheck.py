"""Test candidate centering on isolated native pixels and retain its evidence separately."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse
from .trajectory_route_native_motion import _eligible, player_timelines
from .trajectory_routes import SPEED, _estimate
from .trajectory_stage1_video import _detect, _load_detector


def isolate(roi, center, diameter, margin, detect):
    side = math.ceil(diameter * margin)
    x, y = (math.floor(v - side / 2 + 0.5) for v in center)
    h, w = roi.shape[:2]
    if x < 0 or y < 0 or x + side > w or y + side > h:
        return {"geometry": "clipped"}
    canvas = np.full_like(roi, [112, 117, 117])
    canvas[y : y + side, x : x + side] = roi[y : y + side, x : x + side]
    peaks = []
    for detection in detect(canvas):
        left, top, right, bottom = detection["box"]
        point = [(left + right) / 2, (top + bottom) / 2]
        if x <= point[0] < x + side and y <= point[1] < y + side:
            peaks.append((point, detection["score"]))
    if len(peaks) != 1:
        return {"geometry": "multiple_centers" if peaks else "no_center"}
    point, score = peaks[0]
    delta = math.dist(point, center)
    return dict(
        geometry="confirmed" if delta <= diameter / 4 else "off_center",
        recheck_px=point,
        detector_score=score,
        delta_px=delta,
    )


def _barrier(frame, p):
    return (
        not _eligible(frame, p)
        or p.get("camera_gap_estimate")
        or p.get("break_before")
        or p.get("verified_displacement")
    )


def _witnesses(frames, requested):
    """Index original, identified observations on each continuous life segment."""
    result = defaultdict(dict)
    for uid, states in player_timelines(frames).items():
        start = 0
        roots = []
        for i in range(len(frames) + 1):
            boundary = i == len(frames) or _barrier(frames[i], states[i])
            cut = (
                i > 0
                and i < len(frames)
                and (
                    frames[i]["round_uid"] != frames[i - 1]["round_uid"]
                    or frames[i]["video_ms"] - frames[i - 1]["video_ms"] > 300
                    or states[i].get("life_segment_id")
                    != states[i - 1].get("life_segment_id")
                )
            )
            if boundary or cut:
                for j in range(start, i):
                    if j not in requested:
                        continue
                    left, right = bisect_left(roots, j) - 1, bisect_right(roots, j)
                    if left < 0 or right >= len(roots):
                        continue
                    a, b = roots[left], roots[right]
                    t = frames[j]["video_ms"]
                    ta, tb = frames[a]["video_ms"], frames[b]["video_ms"]
                    if max(t - ta, tb - t) > 650:
                        continue
                    pa, pb = states[a], states[b]
                    if pa["observation_ids"] == pb["observation_ids"]:
                        continue
                    weight = (t - ta) / (tb - ta)
                    xy = [
                        x + (y - x) * weight
                        for x, y in zip(pa["position"], pb["position"])
                    ]
                    supports = [
                        dict(
                            video_ms=ts,
                            observation_ids=p["observation_ids"],
                            position=p["position"],
                        )
                        for ts, p in [(ta, pa), (tb, pb)]
                    ]
                    result[j][uid] = (xy, supports)
                start = i + int(bool(boundary))
                roots = []
            if (
                not boundary
                and visual.named_root(states[i])
                and len(states[i]["observation_ids"]) == 1
                and states[i].get("method") != "native_center_two_named_neighbors"
            ):
                roots.append(i)
    return result


def _owners(players):
    owned = defaultdict(set)
    for p in players:
        ids = list(p.get("observation_ids") or []) + list(
            p.get("group_evidence_ids") or []
        )
        if p.get("shared_observation_id"):
            ids.append(p["shared_observation_id"])
        for det in ids:
            owned[det].add(p["player_uid"])
    return owned


def _plan(frames, observations, diameter):
    index = {f["video_ms"]: i for i, f in enumerate(frames)}
    planned = defaultdict(dict)
    for obs in observations:
        t = obs["video_ms"]
        i = index.get(t)
        if (
            i is None
            or frames[i]["round_uid"] != obs["round_uid"]
            or not obs.get("view_valid")
            or not visual.valid(frames[i])
        ):
            continue
        for d in obs["detections"]:
            det = d["detection_id"]
            if det in planned[t] and d != planned[t][det]:
                raise ValueError(
                    "Conflicting measurements for the same native detection"
                )
            planned[t][det] = d
    output = {}
    for t, detections in planned.items():
        items = list(detections.values())
        i = index[t]
        owners = _owners(frames[i]["players"])
        free = [d["center_px"] for d in items if d["detection_id"] not in owners]
        selected = [
            d
            for d in items
            if any(math.dist(d["center_px"], p) <= diameter * 0.85 for p in free)
        ]
        if selected:
            output[t] = (i, selected, owners)
    return output


def refine(routes, source, observations, surface, manifest):
    reg = source.get("registration") or {}
    if not (
        reg.get("rect")
        and reg.get("homography")
        and source.get("avatar_diameter_px", 0) > 0
        and source.get("crop_margin", 0) > 0
    ):
        raise ValueError(
            "Center recheck requires native registration and measured avatar crop geometry"
        )
    manifest = Path(manifest)
    spec = json.loads(manifest.read_bytes())
    detector = spec["detector"]
    model = _load_detector({**detector, "weights": manifest.parent / detector["weights"]})

    def detect(image):
        return _detect(model, image, spec.get("device", "cpu"))

    frames = routes["frames"]
    rect = reg["rect"]
    inverse = _inverse(reg["homography"])
    diameter = source["avatar_diameter_px"]

    def pixels(xy):
        x, y = visual.project(inverse, xy)
        return x - rect[0], y - rect[1]

    plan = _plan(frames, observations, diameter)
    witnesses = _witnesses(frames, {item[0] for item in plan.values()})
    rows = []
    decisions = []
    seen = set()
    for t, roi in visual._crops_at(source["media_path"], rect, plan):
        seen.add(t)
        i, items, owned = plan[t]
        frame = frames[i]
        states = {p["player_uid"]: p for p in frame["players"]}
        inspected = {}
        for d in items:
            det = d["detection_id"]
            record = dict(
                video_ms=t,
                detection_id=det,
                center_px=d["center_px"],
                position=d["center_plot"],
                existing_owners=sorted(owned.get(det, ())),
                **isolate(roi, d["center_px"], diameter, source["crop_margin"], detect),
            )
            rows.append(record)
            inspected[det] = record
        options = defaultdict(list)
        for entry in inspected.values():
            if entry["geometry"] != "confirmed" or entry["existing_owners"]:
                continue
            xy, px = entry["position"], entry["center_px"]
            if not all(0 <= v <= 100 for v in xy) or (
                surface and surface.distance_at(xy) > 1.5
            ):
                continue
            nearby = {
                uid
                for uid, p in states.items()
                if p.get("position") is not None
                and (
                    p["position_source"] in ("observed", "tracked")
                    or p.get("group_id")
                    or p.get("shared_observation_id")
                    or p.get("provenance", {}).get("human_confirmed")
                )
                and math.dist(px, pixels(p["position"])) <= diameter * 0.5
            }
            plausible = [
                (uid, support)
                for uid, (predicted, support) in witnesses.get(i, {}).items()
                if math.dist(px, pixels(predicted)) <= diameter * 0.35
                and all(
                    math.dist(xy, s["position"]) <= SPEED * abs(t - s["video_ms"])
                    for s in support
                )
            ]
            if len(plausible) != 1:
                continue
            uid, support = plausible[0]
            p = states[uid]
            if nearby - {uid} or _barrier(frame, p):
                continue
            if p["position_source"] == "observed":
                old = p.get("observation_ids") or []
                if len(old) != 1 or inspected.get(old[0], {}).get("geometry") not in (
                    "no_center",
                    "off_center",
                ):
                    continue
            options[uid].append((entry, support))
        for uid, choices in options.items():
            if len(choices) == 1:
                entry, support = choices[0]
                decisions.append((i, uid, entry, support))
    # Only improve the sampled instant if it connects to both neighboring route frames.
    timelines = player_timelines(frames)
    for i, uid, entry, support in decisions:
        t, xy = entry["video_ms"], entry["position"]
        neighbors = [
            (frames[k]["video_ms"], timelines[uid][k].get("position"))
            for k in (i - 1, i + 1)
        ]
        if any(
            pos is None or math.dist(pos, xy) > SPEED * abs(t - ts)
            for ts, pos in neighbors
        ):
            continue
        p = timelines[uid][i]
        entry["assigned_uid"] = uid
        entry["previous_source"] = p["position_source"]
        entry["previous_detection_ids"] = p.get("observation_ids", [])
        evidence = [
            dict(
                video_ms=t,
                observation_ids=[entry["detection_id"]],
                source="isolated_center",
            ),
            *[dict(s, source="named_neighbor") for s in support],
        ]
        _estimate(
            p,
            xy,
            "observed",
            "native_center_two_named_neighbors",
            1.0,
            evidence,
            assigned=True,
        )
        p.pop("motion_model", None)
        p["observation_ids"] = [entry["detection_id"]]
    return dict(
        detector_sha256=spec["detector"]["model_sha256"],
        rows=rows,
        missing_video_ms=sorted(set(plan) - seen),
        counts=dict(Counter(r["geometry"] for r in rows)),
        assigned=sum("assigned_uid" in r for r in rows),
    )
