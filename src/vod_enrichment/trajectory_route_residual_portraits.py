"""Recover missing portrait identities from repeated whole-roster exclusions in native video."""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from . import trajectory_route_appearance as visual


def _seeds(frame, detections, missing_gallery, diameter):
    """One isolated detection remains after accounting for every other living player."""
    living = [p for p in frame["players"] if p["life_state"] != "dead"]
    if len(detections) != len(living) or len(living) < 3:
        return None
    unknown = [p for p in living if not visual.named_root(p)]
    if len(unknown) != 1 or unknown[0]["player_uid"] not in missing_gallery:
        return None
    ids = {d["id"] for d in detections}
    used = []
    for p in living:
        if p is unknown[0]:
            continue
        owned = ids.intersection(p["observation_ids"])
        if len(owned) != 1:
            return None
        used.extend(owned)
    if len(set(used)) != len(used):
        return None
    sole = next(d for d in detections if d["id"] not in used)
    if any(
        math.dist(sole["center_px"], d["center_px"]) <= diameter
        for d in detections
        if d is not sole
    ):
        return None
    return unknown[0]["player_uid"], sole


def _vectors(patch, radius):
    core = max(2, round(radius * 0.56))
    pad = min(2, radius - core)
    features = []
    for y in range(-pad, pad + 1):
        for x in range(-pad, pad + 1):
            crop = patch[
                radius - core + y : radius + core + y + 1,
                radius - core + x : radius + core + x + 1,
            ]
            v = crop.flatten().astype(np.float32)
            v -= v.mean()
            features.append(v / max(1.0, np.linalg.norm(v)))
    return np.stack(features)


def _galleries(samples, diameter):
    banks = {}
    for uid, rows in samples.items():
        if len(rows) < 3:
            continue
        shifted = np.stack([r[2] for r in rows])
        vectors = shifted[:, shifted.shape[1] // 2]
        scores = (shifted @ vectors.T).max(axis=1)
        agreement = np.minimum(scores, scores.T)
        support = []
        for i in range(len(rows)):
            cluster = [j for j in range(len(rows)) if agreement[i, j] >= 0.75]
            if len(cluster) < 3:
                continue
            if any(
                math.dist(rows[j][1]["center_px"], rows[k][1]["center_px"])
                >= 0.35 * diameter
                for h, j in enumerate(cluster)
                for k in cluster[:h]
            ):
                support.append(i)
        if len(support) >= 3:
            banks[uid] = ([rows[j] for j in support], vectors[support])
    return banks


def search(bundle, source, centers, evidence):
    absent = {p["player_uid"] for p in bundle["roster"]} - {
        e["uid"] for e in evidence["exemplars"]
    }
    if not absent or not centers["frames"]:
        return []
    diameter = source["avatar_diameter_px"]
    radius = round(diameter / 2)
    if radius < 4:
        return []
    frames = {f["video_ms"]: f for f in bundle["frames"] if visual.valid(f)}
    detected = {
        f["video_ms"]: f["detections"]
        for f in centers["frames"]
        if f["video_ms"] in frames
    }
    candidates = defaultdict(list)
    for t, ds in detected.items():
        pair = _seeds(frames[t], ds, absent, diameter)
        if pair:
            uid, det = pair
            if not candidates[uid] or t - candidates[uid][-1][0] >= 350:
                candidates[uid].append((t, det))
    chosen = {}
    for uid, readings in candidates.items():
        if len(readings) >= 3:
            for j in np.linspace(
                0, len(readings) - 1, min(36, len(readings)), dtype=int
            ):
                t, det = readings[j]
                chosen[t] = uid, det
    if not chosen:
        return []
    media, rect = source["media_path"], source["registration"]["rect"]
    samples = defaultdict(list)
    for t, roi in visual._crops_at(media, rect, chosen):
        uid, det = chosen[t]
        patch = visual._patch(roi, *map(round, det["center_px"]), radius)
        if patch is not None:
            samples[uid].append((t, det, _vectors(patch, radius)))
    banks = _galleries(samples, diameter)
    if not banks:
        return []
    matches = []
    native_times = sorted(detected)
    cadence_ms = float(np.median(np.diff(native_times)))
    named_support = defaultdict(list)
    for t, roi in visual._crops_at(media, rect, detected):
        owners = {
            o for p in frames[t]["players"] for o in (p.get("observation_ids") or ())
        }
        ds, features = [], []
        for d in detected[t]:
            patch = visual._patch(roi, *map(round, d["center_px"]), radius)
            if patch is not None:
                ds.append(d)
                features.append(_vectors(patch, radius))
        if not features:
            continue
        matrix = np.stack(features)
        proposed = defaultdict(list)
        for uid, (rows, vectors) in banks.items():
            state = next(p for p in frames[t]["players"] if p["player_uid"] == uid)
            if state["life_state"] == "dead":
                continue
            scores = (matrix @ vectors.T).max(axis=1)
            second = np.partition(scores, -2, axis=1)[:, -2]
            order = np.argsort(second)
            j = order[-1]
            if second[j] < 0.78 or (
                len(order) > 1 and second[j] - second[order[-2]] < 0.15
            ):
                continue
            if visual.named_root(state):
                key = ds[j]["id"]
                if key in state["observation_ids"] and not any(
                    key in (other.get("observation_ids") or ())
                    for other in frames[t]["players"]
                    if other is not state
                ):
                    named_support[uid].append(key)
                continue
            if ds[j]["id"] in owners:
                continue
            support = np.argsort(scores[j])[-2:][::-1]
            proposed[j].append(
                dict(
                    player_uid=uid,
                    video_ms=t,
                    position=ds[j]["position"],
                    detection_id=ds[j]["id"],
                    detector_cadence_ms=cadence_ms,
                    seed_ids=[rows[k][1]["id"] for k in support],
                    similarity=round(float(second[j]), 5),
                )
            )
        matches.extend(items[0] for items in proposed.values() if len(items) == 1)
    # A roster subtraction can consistently select the wrong texture. Require
    # agreement with a separate, directly named detection before using the bank.
    return [
        dict(m, named_confirmation=named_support[m["player_uid"]][0])
        for m in matches
        if named_support[m["player_uid"]]
    ]
