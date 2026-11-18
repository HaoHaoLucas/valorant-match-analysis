"""Place new native measurements without erasing existing route coverage."""

from bisect import bisect_left
from collections import Counter
import math

import numpy as np

from .trajectory_route_native_motion import _eligible, player_timelines
from .trajectory_routes import SPEED, _estimate


def _segment(frames, states):
    last = None
    for i, (f, p) in enumerate(zip(frames, states)):
        valid = _eligible(f, p) and p.get("position") is not None
        cut = i and (
            p.get("break_before")
            or f["round_uid"] != frames[i - 1]["round_uid"]
            or p.get("life_segment_id") != states[i - 1].get("life_segment_id")
            or not 0 < f["video_ms"] - frames[i - 1]["video_ms"] <= 300
        )
        if last is not None and (cut or not valid):
            yield last, i - 1
            last = None
        if valid and last is None:
            last = i
    if last is not None:
        yield last, len(frames) - 1


def _bridge(times, original, a, b, x, y):
    """Stay as close as feasible to the old curve with exact new endpoints."""
    frac = ((times[a : b + 1] - times[a]) / (times[b] - times[a]))[:, None]
    line = x * (1 - frac) + y * frac
    curve = (
        original[a : b + 1] + (x - original[a]) * (1 - frac) + (y - original[b]) * frac
    )
    speed = SPEED * np.diff(times[a : b + 1]) + 1.0e-8

    def possible(path):
        return np.all(np.linalg.norm(np.diff(path, axis=0), axis=1) <= speed)

    if possible(curve):
        return curve
    if not possible(line):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if possible(line + mid * (curve - line)):
            lo = mid
        else:
            hi = mid
    return line + lo * (curve - line)


def _store(p, xy, row, supports, assigned):
    if row is None:
        _estimate(
            p,
            xy,
            "interpolated",
            "native_measurement_bridge",
            1.5,
            supports,
            assigned=assigned,
        )
        return
    direct = row.get("detection_id")
    method = "native_portrait_detection" if direct else "two_endpoint_pixel_match"
    _estimate(
        p,
        xy,
        "observed" if direct else "tracked",
        method,
        1.0,
        [
            dict(
                video_ms=row["video_ms"],
                source=method,
                observation_ids=row["witness_ids"],
                similarity=row["similarity"],
            )
        ],
        assigned=True,
    )
    p["observation_ids"] = [direct] if direct else []


def _neighbor(frames, states, times, i, step):
    j = i + step
    while 0 <= j < len(states) and 0 < abs(times[j] - times[i]) <= 650:
        if (
            not _eligible(frames[j], states[j])
            or states[max(j, j - step)].get("break_before")
            or frames[j]["round_uid"] != frames[i]["round_uid"]
            or abs(times[j] - times[j - step]) > 300
            or states[j].get("life_segment_id") != states[i].get("life_segment_id")
        ):
            return None
        if states[j].get("position") is not None:
            return j
        j += step
    return None


def _fill_visible_gaps(frames, states, direct, motion, surface, counts):
    """Add only measured cells, bracketed by a reachable path in the same life."""
    times = [f["video_ms"] for f in frames]
    uid = states[0]["player_uid"]
    for i in range(1, len(states) - 1):
        p = states[i]
        if (
            p.get("position") is not None
            or p.get("camera_gap_estimate")
            or not _eligible(frames[i], p)
        ):
            continue
        row = direct.get((times[i], uid)) or motion.get((times[i], uid))
        if not row or (surface and surface.distance_at(row["position"]) > 1.5):
            continue
        neighbors = [_neighbor(frames, states, times, i, step) for step in (-1, 1)]
        if all(
            j is not None
            and math.dist(states[j]["position"], row["position"])
            <= SPEED * abs(times[j] - times[i])
            for j in neighbors
        ):
            _store(p, row["position"], row, [], True)
            counts[p["method"]] += 1


def apply(routes, direct, motion, surface=None):
    frames = routes["frames"]
    times = np.array([f["video_ms"] for f in frames])
    counts = Counter()
    for uid, states in player_timelines(frames).items():
        original = np.array(
            [
                p["position"] if p.get("position") is not None else (np.nan, np.nan)
                for p in states
            ],
            dtype=float,
        )
        for start, end in _segment(frames, states):
            candidates = {}
            fixed = {start, end}
            for i in range(start, end + 1):
                p = states[i]
                if p["position_source"] == "observed" or p.get("verified_displacement"):
                    fixed.add(i)
                    continue
                row = direct.get((times[i], uid)) or motion.get((times[i], uid))
                if row and math.dist(row["position"], original[i]) <= 2.5:
                    if surface is None or surface.distance_at(row["position"]) <= 1.5:
                        candidates[i] = row
            if not candidates:
                continue
            # Leave long intervals without pixel evidence unchanged.
            prev = start
            guards = sorted(fixed | candidates.keys())
            for curr in guards:
                if curr > prev and times[curr] - times[prev] > 500:
                    fixed.add(min(curr, bisect_left(times, times[prev] + 200)))
                    fixed.add(max(prev, bisect_left(times, times[curr] - 200)))
                prev = curr
            fixed = sorted(fixed)
            for left, right in zip(fixed, fixed[1:]):
                if times[right] - times[left] <= 0:
                    continue
                selected = [(left, original[left], None)]
                for i in range(left + 1, right):
                    row = candidates.get(i)
                    if not row:
                        continue
                    x = np.array(row["position"])
                    k, y, _ = selected[-1]
                    if math.dist(x, y) <= SPEED * (times[i] - times[k]) and math.dist(
                        x, original[right]
                    ) <= SPEED * (times[right] - times[i]):
                        selected.append((i, x, row))
                if len(selected) == 1:
                    continue
                selected.append((right, original[right], None))
                parts = []
                for (a, x, ra), (b, y, rb) in zip(selected, selected[1:]):
                    path = _bridge(times, original, a, b, x, y)
                    if (
                        path is None
                        or np.any((path < 0) | (path > 100))
                        or (
                            surface is not None
                            and any(
                                surface.distance_at(point)
                                > max(1.5, surface.distance_at(original[i]))
                                for i, point in enumerate(path, a)
                                if not np.allclose(point, original[i])
                            )
                        )
                    ):
                        break
                    parts.append((a, b, path, ra, rb))
                if len(parts) != len(selected) - 1:
                    continue
                for a, b, path, ra, rb in parts:
                    supports = [
                        dict(
                            video_ms=float(times[k]),
                            source=states[k]["position_source"]
                            if r is None
                            else "native_portrait_detection"
                            if r.get("detection_id")
                            else "two_endpoint_pixel_match",
                            observation_ids=r["witness_ids"]
                            if r
                            else states[k].get("observation_ids", []),
                        )
                        for k, r in ((a, ra), (b, rb))
                    ]
                    for i in range(a + 1, b + 1):
                        row = rb if i == b else None
                        if i == right or (
                            row is None
                            and np.allclose(path[i - a], original[i], atol=1e-7, rtol=0)
                        ):
                            continue
                        _store(
                            states[i],
                            path[i - a].tolist(),
                            row,
                            supports,
                            states[i]["identity_status"] == "assigned",
                        )
                        counts[states[i]["method"]] += 1
        _fill_visible_gaps(frames, states, direct, motion, surface, counts)
    return dict(counts)


def refine(
    routes,
    bundle,
    source,
    observations,
    centers,
    surface,
    camera_models,
    classifications=None,
):
    from . import trajectory_route_native_motion as pixels
    from . import trajectory_route_native_observations as portraits

    proposed = portraits.recover(
        bundle,
        source,
        observations,
        portrait_manifest=camera_models,
        centers=centers,
        classifications=classifications,
    )
    direct = pixels.distinct_centers(routes, source, proposed)
    motion = pixels.distinct_centers(
        routes, source, pixels.read_motion(routes, source, direct)
    )
    counts = apply(routes, direct, motion, surface)
    return dict(
        proposed_centers=len(proposed),
        distinct_centers=len(direct),
        native_motion_measurements=len(motion),
        applied=counts,
        centers=list(direct.values()),
    )
