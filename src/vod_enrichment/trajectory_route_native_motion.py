"""Read native motion between measured centers using both endpoint portraits."""

from collections import defaultdict
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse
from .trajectory_routes import NATIVE_SUPPORT_GAP, SPEED


def _patch(roi, xy, radius):
    x, y = xy
    if not (
        radius <= x < roi.shape[1] - radius and radius <= y < roi.shape[0] - radius
    ):
        return None
    return cv2.getRectSubPix(
        roi, (2 * radius + 1, 2 * radius + 1), (float(x), float(y))
    )


def _peak(roi, center, templates, search_radius):
    """Use two agreeing response surfaces; a second spatial peak means abstention."""
    h = templates[0].shape[0] // 2
    cx, cy = (round(v) for v in center)
    x, y = cx - search_radius - h, cy - search_radius - h
    n = 2 * (search_radius + h) + 1
    if x < 0 or y < 0 or x + n > roi.shape[1] or y + n > roi.shape[0]:
        return None
    tile = roi[y : y + n, x : x + n]
    responses = [
        cv2.matchTemplate(tile, ref, cv2.TM_CCOEFF_NORMED) for ref in templates
    ]
    maxima = [cv2.minMaxLoc(response)[3] for response in responses]
    if math.dist(*maxima) > 2:
        return None
    score = np.minimum(*responses)
    _, best, _, (i, j) = cv2.minMaxLoc(score)
    if best < 0.84 or i in (0, score.shape[1] - 1) or j in (0, score.shape[0] - 1):
        return None
    rivals = score.copy()
    rivals[max(j - 3, 0) : j + 4, max(i - 3, 0) : i + 4] = -1
    if best - float(rivals.max()) < 0.09:
        return None

    def refine(a, b, c):
        denominator = 2 * (2 * b - a - c)
        return (
            float(np.clip((c - a) / denominator, -0.5, 0.5))
            if denominator > 1e-6
            else 0.0
        )

    dx = refine(score[j, i - 1], score[j, i], score[j, i + 1])
    dy = refine(score[j - 1, i], score[j, i], score[j + 1, i])
    return (x + h + i + dx, y + h + j + dy), best


def _eligible(frame, state):
    return (
        visual.valid(frame)
        and state["life_state"] != "dead"
        and state.get("position_source") not in ("group_shared", "shared_position")
        and not state.get("group_id")
        and not state.get("shared_observation_id")
        and not state.get("provenance", {}).get("human_confirmed")
    )


def distinct_centers(routes, source, measurements):
    """Abstain when two identities use effectively the same visible center."""
    reg = source["registration"]
    inverse = _inverse(reg["homography"])
    threshold = 0.35 * source["avatar_diameter_px"]
    result = {}
    candidate_times = {t for t, _ in measurements}
    for frame in routes["frames"]:
        t = frame["video_ms"]
        if t not in candidate_times:
            continue
        centers = []
        candidates = []
        for p in frame["players"]:
            uid = p["player_uid"]
            row = measurements.get((t, uid))
            if row is not None:
                candidates.append((uid, row))
                centers.append((uid, row["center_px"]))
            if (
                p["position_source"] in ("observed", "tracked")
                and p.get("position")
                and p["identity_status"] == "assigned"
            ):
                x, y = visual.project(inverse, p["position"])
                centers.append((uid, (x - reg["rect"][0], y - reg["rect"][1])))
        for uid, row in candidates:
            if all(
                other == uid or math.dist(row["center_px"], xy) >= threshold
                for other, xy in centers
            ):
                result[t, uid] = row
    return result


def player_timelines(frames):
    timelines = defaultdict(list)
    for frame in frames:
        for state in frame["players"]:
            timelines[state["player_uid"]].append(state)
    return timelines


def read_motion(routes, source, extra):
    frames = routes["frames"]
    reg = source["registration"]
    rect = reg["rect"]
    inverse = _inverse(reg["homography"])
    dia = source["avatar_diameter_px"]
    radius = max(4, round(dia * 0.32))
    by_time = defaultdict(dict)
    planned = defaultdict(list)
    for uid, states in player_timelines(frames).items():
        previous = None
        for i, (f, p) in enumerate(zip(frames, states, strict=True)):
            t = f["video_ms"]
            if (
                not _eligible(f, p)
                or p.get("break_before")
                or i
                and (
                    frames[i - 1]["round_uid"] != f["round_uid"]
                    or t - frames[i - 1]["video_ms"] > 300
                    or states[i - 1].get("life_segment_id") != p.get("life_segment_id")
                )
            ):
                previous = None
            if not _eligible(f, p):
                continue
            row = extra.get((t, uid))
            if visual.named_root(p) and len(p["observation_ids"]) == 1:
                pos = p["position"]
                x, y = visual.project(inverse, pos)
                row = dict(
                    center_px=[x - rect[0], y - rect[1]],
                    position=pos,
                    detection_id=p["observation_ids"][0],
                )
            if row is None:
                continue
            key = t, uid
            by_time[t][uid] = row["center_px"]
            if previous is not None:
                k, earlier, left = previous
                duration = t - earlier[0]
                if (
                    k + 1 < i
                    and 0 < duration <= NATIVE_SUPPORT_GAP
                    and math.dist(left["position"], row["position"]) <= SPEED * duration
                ):
                    for m in range(k + 1, i):
                        mt = frames[m]["video_ms"]
                        alpha = (mt - earlier[0]) / duration
                        center = tuple(
                            (1 - alpha) * a + alpha * b
                            for a, b in zip(left["center_px"], row["center_px"])
                        )
                        planned[mt].append(
                            (
                                uid,
                                center,
                                earlier,
                                key,
                                left["detection_id"],
                                row["detection_id"],
                            )
                        )
            previous = i, key, row
    needed = {
        end
        for slots in planned.values()
        for _, _, a, b, _, _ in slots
        for end in (a, b)
    }
    if not needed:
        return {}
    patches = {}
    for t, roi in visual._crops_at(source["media_path"], rect, {t for t, _ in needed}):
        for uid, center in by_time[t].items():
            if (t, uid) in needed:
                patch = _patch(roi, center, radius)
                if patch is not None and patch.mean(axis=2).std() >= 9:
                    patches[t, uid] = patch
    result = {}
    for t, roi in visual._crops_at(source["media_path"], rect, planned):
        reads = []
        for uid, center, a, b, did1, did2 in planned[t]:
            if a not in patches or b not in patches:
                continue
            peak = _peak(
                roi, center, (patches[a], patches[b]), max(5, round(dia * 0.50))
            )
            if peak:
                xy, score = peak
                reads.append((uid, xy, score, did1, did2))
        for uid, xy, score, did1, did2 in reads:
            if any(
                other != uid and math.dist(xy, c) < dia * 0.70 for other, c, *_ in reads
            ):
                continue
            pos = visual.project(reg["homography"], (rect[0] + xy[0], rect[1] + xy[1]))
            if all(0 <= v <= 100 for v in pos):
                result[t, uid] = dict(
                    position=list(pos),
                    center_px=list(xy),
                    video_ms=t,
                    player_uid=uid,
                    similarity=score,
                    witness_ids=[did1, did2],
                )
    return result
