"""Use repeated named native portraits to associate measured minimap centers."""

from collections import defaultdict
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class Sample:
    time: float
    detection: str
    center: tuple
    feature: np.ndarray


def feature(image, center, diameter):
    """Sample the face and inner team rim around the detector's subpixel center."""
    cx, cy = center
    radius = diameter * 0.45
    if not (
        radius <= cx < image.shape[1] - radius
        and radius <= cy < image.shape[0] - radius
    ):
        return None
    side = max(7, 2 * round(radius) + 1)
    patch = cv2.getRectSubPix(image, (side, side), (float(cx), float(cy)))
    patch = cv2.resize(patch, (15, 15), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.ogrid[-7:8, -7:8]
    pixels = patch[xx * xx + yy * yy <= 49].astype(np.float32)
    if pixels.mean(axis=1).std() < 7:
        return None
    pixels -= pixels.mean()
    vector = pixels.ravel()
    return vector / max(np.linalg.norm(vector), 1e-6)


class Gallery:
    """Compare against two distinct, time-separated readings of the same player."""

    def __init__(self, samples):
        self.groups = {}
        for uid, records in samples.items():
            ordered = sorted(records, key=lambda row: row.time)
            spaced = []
            for item in ordered:
                if not spaced or item.time - spaced[-1].time >= 500:
                    spaced.append(item)
            if len(spaced) < 2:
                continue
            indices = np.linspace(0, len(spaced) - 1, min(80, len(spaced)), dtype=int)
            chosen = [spaced[i] for i in indices]
            self.groups[uid] = (chosen, np.stack([row.feature for row in chosen]))

    def classify(self, candidates, time):
        """Reject weak matches and competition at either end of the assignment."""
        if not candidates or not self.groups:
            return {}
        descriptors = np.stack([row.feature for row in candidates])
        scores = defaultdict(list)
        for uid, (rows, matrix) in self.groups.items():
            # A seed cannot vote for itself or for a nearly identical, adjacent video frame.
            eligible = [i for i, row in enumerate(rows) if abs(row.time - time) >= 850]
            if len(eligible) < 2:
                continue
            similarity = descriptors @ matrix[eligible].T
            for index, values in enumerate(similarity):
                top = np.argsort(values)[-2:]
                score = float(values[top[0]])
                evidence = [rows[eligible[j]].detection for j in top]
                scores[index].append((score, uid, evidence))

        choices = {}
        for i, values in scores.items():
            values.sort(reverse=True)
            best, uid, ids = values[0]
            if len(values) < 2 or best < 0.84 or best - values[1][0] < 0.075:
                continue
            rival = max(
                (
                    score
                    for j, others in scores.items()
                    if j != i
                    for score, owner, _ in others
                    if owner == uid
                ),
                default=-1.0,
            )
            if best - rival < 0.07:
                continue
            row = candidates[i]
            choices[uid] = dict(
                detection_id=row.detection,
                center_px=list(row.center),
                similarity=best,
                identity_margin=best - values[1][0],
                witness_ids=ids,
            )
        return choices


def isolated(detection, detections, diameter):
    return detection.get("detector_score", 0) >= 0.60 and all(
        other["detection_id"] == detection["detection_id"]
        or math.dist(other["center_px"], detection["center_px"]) >= diameter * 0.8
        for other in detections
    )


def samples_at(image, detections, diameter, time):
    result = []
    for row in detections:
        desc = feature(image, row["center_px"], diameter)
        if desc is not None:
            result.append(
                Sample(time, row["detection_id"], tuple(row["center_px"]), desc)
            )
    return result


def recover(
    bundle,
    source,
    observations,
    *,
    portrait_manifest=None,
    centers=None,
    classifications=None,
):
    from . import trajectory_route_appearance as visual

    diameter = source["avatar_diameter_px"]
    frames = {f["video_ms"]: f for f in bundle["frames"] if visual.valid(f)}
    seen = defaultdict(dict)
    conflicts = set()
    for obs in observations:
        time = obs["video_ms"]
        if (
            not obs.get("view_valid")
            or time not in frames
            or obs["round_uid"] != frames[time]["round_uid"]
        ):
            continue
        for det in obs.get("detections", []):
            key = det.get("detection_id")
            if not key or (time, key) in conflicts:
                continue
            if any(
                not det.get(field)
                or len(det[field]) != 2
                or not all(math.isfinite(v) for v in det[field])
                for field in ("center_px", "center_plot")
            ):
                continue
            old = seen[time].setdefault(key, det)
            if (
                old["center_px"] != det["center_px"]
                or old["center_plot"] != det["center_plot"]
            ):
                del seen[time][key]
                conflicts.add((time, key))
    roots = defaultdict(list)
    descriptors = {}
    for t, image in visual._crops_at(
        source["media_path"], source["registration"]["rect"], seen
    ):
        by_id = seen[t]
        ds = list(by_id.values())
        owners = defaultdict(list)
        for p in frames[t]["players"]:
            if visual.named_root(p) and len(p["observation_ids"]) == 1:
                owners[p["observation_ids"][0]].append(p["player_uid"])
        descriptors[t] = samples_at(image, ds, diameter, t)
        for sample in descriptors[t]:
            names = owners.get(sample.detection, [])
            if len(names) == 1 and isolated(by_id[sample.detection], ds, diameter):
                roots[names[0]].append(sample)

    seed_support = {}
    if portrait_manifest is not None:
        from . import trajectory_route_portrait_sequences as sequences
        from .trajectory_route_roster import read_centers

        # Players who seldom get a name from the upstream classifier can lack
        # representative portraits. Seed them from multi-frame semantic
        # sequences, then apply the same independent pixel test to their centers.
        frequent = [
            {"uid": uid}
            for uid, samples in roots.items()
            if len(samples) >= max(3, len(seen) * 0.25)
        ]
        if centers is None:
            centers = read_centers(bundle, source, observations)
        proposals = sequences.search(
            bundle,
            source,
            centers,
            {"exemplars": frequent},
            portrait_manifest,
            classifications,
        )
        proposed = {
            (q["video_ms"], q["detection_id"]): q["player_uid"] for q in proposals
        }
        seed_support = {q["detection_id"]: q["sequence_support"] for q in proposals}
        for t, samples in descriptors.items():
            for sample in samples:
                uid = proposed.get((t, sample.detection))
                if uid:
                    roots[uid].append(sample)

    gallery = Gallery(roots)
    recovered = {}
    for t, samples in descriptors.items():
        states = {p["player_uid"]: p for p in frames[t]["players"]}
        claimed = {i for p in states.values() for i in p.get("observation_ids", [])}
        ds = seen[t]
        for uid, match in gallery.classify(samples, t).items():
            state = states[uid]
            det = ds[match["detection_id"]]
            if (
                det["detection_id"] in claimed
                or state.get("position_source") in ("observed", "group_shared")
                or state.get("group_id")
                or state.get("shared_observation_id")
                or state.get("observation_ids")
                or state["life_state"] == "dead"
                or state.get("provenance", {}).get("human_confirmed")
                or det.get("detector_score", 0) < 0.55
            ):
                continue
            xy = det.get("center_plot")
            if xy and all(math.isfinite(v) and 0 <= v <= 100 for v in xy):
                recovered[t, uid] = dict(
                    match,
                    position=xy,
                    video_ms=t,
                    player_uid=uid,
                    sequence_witnesses={
                        key: seed_support[key]
                        for key in match["witness_ids"]
                        if key in seed_support
                    },
                )
    return recovered
