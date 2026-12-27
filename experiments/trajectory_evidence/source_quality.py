"""Paired source diagnostics for frozen minimap detections.

Each JSONL row contains one real RIB snapshot time, all known centers at that
time, and two or more corresponding native video frames. The producer verifies
the decoded PTS grids and same-scene alignment before writing the file. Keep
unscored neighbors in the assignment to avoid crediting their detections to
the remaining players. No interpolation, route positions, or identity scores
are used in the geometric assignment.

Agreement with a geometrically matched agent is a proxy. In particular, an
occluded player need not be the visible subject of a nearby detection. Only
independently reviewed, readable crops enter the separate visual metric.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vod_enrichment.agent_names import agent_key


def _number(value, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (positive and value <= 0)):
        raise ValueError("Expected a finite measurement in the declared units")
    return float(value)


def _point(row):
    x, y = row["center_plot"]
    return _number(x), _number(y)


def _unique(items, field):
    keys = [item[field] for item in items]
    if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
        raise ValueError(f"Expected unique nonempty {field} values")


def match_centers(references, detections, radius):
    """Maximize distinct matches, then minimize total distance, in plot units."""
    limit = _number(radius, positive=True)
    _unique(references, "player_id")
    _unique(detections, "detection_id")
    centers = [_point(d) for d in detections]
    targets = [_point(r) for r in references]
    if not centers or not targets:
        return {}
    distances = np.array([[math.dist(r, d) for d in centers] for r in targets])
    allowed = distances <= limit
    # Losing a feasible pair costs more than any improvement on all other edges.
    cost = np.where(allowed, distances / limit, min(distances.shape) + 1)
    rows, cols = linear_sum_assignment(cost)
    return {int(i): (detections[j], float(distances[i, j]))
            for i, j in zip(rows, cols) if allowed[i, j]}


def _order(detection):
    scores = detection["agent_probabilities"]
    if not scores or any(not 0 <= _number(score) <= 1 for score in scores.values()):
        raise ValueError("Expected the original agent probabilities")
    if not math.isclose(sum(scores.values()), 1., abs_tol=1e-4):
        raise ValueError("Expected all agent classes including background")
    return [agent_key(name.casefold()) for name in sorted(scores, key=scores.get, reverse=True)]


def _limit(frame, radius):
    if radius != "diameter/3":
        return _number(radius, positive=True)
    # This conversion is valid only for a uniform, axis-aligned plot projection.
    scale = _number(frame["pixels_per_plot_unit"], positive=True)
    return _number(frame["diameter_px"], positive=True) / (3 * scale)


def measure(rows, *, radius=2., isolation=4., reviews=None):
    """Return paired player rows and a separate detection-level review audit.

    A row carries series_id, round_id, rib_ms, references and arms. Each arm
    includes video_ms, target_ms, max_delta_ms and detections. The tolerance is
    the source-specific native half-frame interval including rounding error.
    Reviews are keyed by (arm, detection_id) and use a null agent for an
    independently judged unreadable crop. Unreviewed detections have no key.
    """
    _number(isolation, positive=True)
    reviews = {} if reviews is None else reviews
    seen, reviewed, frames, native, points = set(), [], set(), set(), []
    names = None
    for row in rows:
        refs, arms = row["references"], row["arms"]
        key = row["series_id"], row["round_id"], _number(row["rib_ms"])
        if key in frames or not refs or not all(isinstance(v, str) and v for v in key[:2]):
            raise ValueError("Duplicate or invalid reference frame")
        frames.add(key)
        if names is None:
            names = set(arms)
        if len(arms) < 2 or set(arms) != names:
            raise ValueError("Require the same paired sources for every frame")
        assigned = {}
        for name, frame in arms.items():
            pts = _number(frame["video_ms"])
            frame_key = (*key[:2], name, pts)
            if frame_key in native:
                raise ValueError("Repeated native PTS in the same round and source")
            native.add(frame_key)
            if abs(pts - _number(frame["target_ms"])) > _number(
                    frame["max_delta_ms"], positive=True):
                raise ValueError("Frame outside the native PTS tolerance")
            detections = frame["detections"]
            assigned[name] = match_centers(refs, detections, _limit(frame, radius))
            for det in detections:
                did = name, det["detection_id"]
                if did in seen:
                    raise ValueError("Detection reused across frames")
                seen.add(did)
                order = _order(det)
                if did in reviews:
                    agent = reviews[did]
                    if agent is not None and (not isinstance(agent, str) or not agent.strip()):
                        raise ValueError("Expected a reviewed agent name or null")
                    reviewed.append(dict(arm=name, detection_id=did[1], readable=agent is not None,
                                         correct=None if agent is None else order[0] == agent_key(agent.casefold())))
        for i, ref in enumerate(refs):
            if type(ref.get("scored", True)) is not bool:
                raise ValueError("scored must be boolean")
            if not ref.get("scored", True):
                continue
            other_distance = min((math.dist(_point(ref), _point(r)) for j, r in enumerate(refs) if i != j),
                                 default=math.inf)
            point = dict(series_id=key[0], round_id=key[1], rib_ms=key[2], player_id=ref["player_id"],
                         isolated=other_distance >= isolation, arms={})
            for name, pairs in assigned.items():
                det, distance = pairs.get(i, (None, None))
                order = [] if det is None else _order(det)
                agent = agent_key(ref["agent"].casefold())
                point["arms"][name] = dict(
                    matched=det is not None, distance=distance,
                    detection_id=None if det is None else det["detection_id"],
                    top1=agent in order[:1], top3=agent in order[:3],
                )
            points.append(point)
    if not points or set(reviews) - seen:
        raise ValueError("Empty comparison or review outside the frozen frames")
    return points, reviewed


def _paired(points, first, second, metric):
    counts = defaultdict(lambda: [0, 0])
    wins = losses = 0
    by_series = len({p["series_id"] for p in points}) > 1
    for p in points:
        unit = p["series_id"] if by_series else p["round_id"]
        delta = int(p["arms"][first][metric]) - int(p["arms"][second][metric])
        counts[unit][0] += delta
        counts[unit][1] += 1
        wins += delta > 0
        losses += delta < 0
    interval = None
    if len(counts) >= 2:
        data = np.array([counts[k] for k in sorted(counts)])
        bootstrap = np.random.default_rng(0).integers(len(data), size=(4000, len(data)))
        totals = data[bootstrap].sum(axis=1)
        interval = np.percentile(100 * totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist()
    return dict(n=len(points), first_only=wins, second_only=losses,
                delta_pp=100 * (wins - losses) / len(points) if points else None,
                cluster="series" if by_series else "round", clusters=len(counts),
                bootstrap_95_pp=interval)


def compare(points, first, second):
    """Measure paired gains. Conditional agent scores use a common denominator."""
    if first == second or not points:
        raise ValueError("Specify two different sources with common observations")
    matched = [p for p in points if all(p["arms"][name]["matched"] for name in (first, second))]
    isolated = [p for p in matched if p["isolated"]]
    counts = {}
    for name in first, second:
        hits = [p["arms"][name] for p in points if p["arms"][name]["matched"]]
        distances = [hit["distance"] for hit in hits]
        counts[name] = dict(
            snapshots=len(points), centers=len(hits), joint_top1=sum(hit["top1"] for hit in hits),
            common_top1=sum(p["arms"][name]["top1"] for p in matched),
            common_top3=sum(p["arms"][name]["top3"] for p in matched),
            isolated_common_top1=sum(p["arms"][name]["top1"] for p in isolated),
            distance_p50_p90=np.percentile(distances, [50, 90]).tolist() if hits else None,
        )
    return dict(sources=counts, centers=_paired(points, first, second, "matched"),
                joint_agent_proxy=_paired(points, first, second, "top1"),
                matched_agent_proxy=_paired(matched, first, second, "top1"),
                isolated_agent_proxy=_paired(isolated, first, second, "top1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Paired JSONL reference/observation records")
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--radius", default="2", help="Plot units or diameter/3")
    parser.add_argument("--reviews", type=Path, help="JSONL with arm, detection_id and agent or null")
    args = parser.parse_args()
    limit = args.radius if args.radius == "diameter/3" else float(args.radius)
    reviews = {}
    if args.reviews:
        with args.reviews.open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                key = row["arm"], row["detection_id"]
                if key in reviews:
                    raise ValueError("Duplicate visual review")
                reviews[key] = row["agent"]
    with args.frames.open(encoding="utf8") as stream:
        points, reviewed = measure(map(json.loads, stream), radius=limit, reviews=reviews)
    result = compare(points, args.first, args.second)
    if reviews:
        result["visual_review"] = {}
        for name in (args.first, args.second):
            values = [r for r in reviewed if r["arm"] == name]
            result["visual_review"][name] = dict(
                reviewed=len(values), readable=sum(r["readable"] for r in values),
                correct=sum(r["correct"] is True for r in values),
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
