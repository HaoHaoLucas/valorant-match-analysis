"""Offline attribution of minimap center losses on the same decoded frame.

The detector trace is computed without any reference input. The geometric
score accepts raw snapshot coordinates only as a separate evaluation step.
Neither proposal support nor a geometric assignment establishes visibility.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Head:
    """One-class detection rows in model and native ROI space, before NMS."""

    xyxy: np.ndarray
    native_xyxy: np.ndarray
    centers: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class Suppression:
    """Indices into Head. Rows below the threshold are absent from eligible."""

    eligible: np.ndarray
    kept: np.ndarray
    suppressed_by: dict[int, tuple[int, float]]
    capped: np.ndarray


@dataclass(frozen=True)
class CenterScore:
    """Geometric matches. All indices refer to the supplied point arrays."""

    matched: dict[int, int]
    errors: dict[int, float]
    nearby: tuple[tuple[int, ...], ...]
    strict: tuple[tuple[int, ...], ...]


def _shape(shape):
    if len(shape) != 2 or any(
        not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v <= 0 for v in shape
    ):
        raise ValueError("Expected positive integer image height and width")
    return tuple(map(int, shape))


def decode_head(xywh_scores, *, input_hw, roi_hw):
    """Decode a native-evidence [5, anchors] tensor without mutating its storage.

    Clipping changes the center of boxes at an image edge. Production applies
    NMS in model coordinates and computes centers *after* inverse letterboxing
    and clipping. Keep both forms to make that ordering explicit.
    """
    ih, iw = _shape(input_hw)
    rh, rw = _shape(roi_hw)
    head = np.asarray(xywh_scores, dtype=np.float32)
    if head.ndim != 2 or head.shape[0] != 5 or not np.isfinite(head).all():
        raise ValueError("Expected finite single-class xywh and score channels")
    xy, wh, scores = head[:2].T, head[2:4].T, head[4].copy()
    if (wh <= 0).any() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid model extent or score")
    xyxy = np.column_stack((xy - wh / 2, xy + wh / 2))
    gain = min(ih / rh, iw / rw)
    px = round((iw - rw * gain) / 2 - 0.1)
    py = round((ih - rh * gain) / 2 - 0.1)
    native = (xyxy - np.array([px, py, px, py], dtype=np.float32)) / gain
    np.clip(native, 0, [rw, rh, rw, rh], out=native)
    centers = native[:, :2] * 0.5 + native[:, 2:] * 0.5
    if not np.isfinite(xyxy).all() or not np.isfinite(centers).all():
        raise ValueError("Non-finite model coordinates")
    return Head(xyxy, native, centers, scores)


def suppress(head, *, confidence, iou, max_det):
    """Replay the class-agnostic gate and record the first actual suppressor."""
    if (not 0 <= confidence <= 1 or not 0 <= iou <= 1
            or type(max_det) is not int or max_det <= 0):
        raise ValueError("Invalid detection policy")
    eligible = np.flatnonzero(head.scores > confidence)
    if len(eligible) > 30000:
        raise ValueError("Head exceeds the supported pre-NMS candidate limit")
    indices = eligible[np.argsort(-head.scores[eligible], kind="stable")]
    boxes = head.xyxy
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    if (area[eligible] <= 0).any() or not np.isfinite(area[eligible]).all():
        raise ValueError("Degenerate detection box")
    survivors, removed = [], {}
    while len(indices):
        top = int(indices[0])
        survivors.append(top)
        other = indices[1:]
        left = np.maximum(boxes[top, :2], boxes[other, :2])
        right = np.minimum(boxes[top, 2:], boxes[other, 2:])
        intersection = np.prod(np.maximum(0, right - left), axis=1)
        overlap = intersection / (area[top] + area[other] - intersection)
        gone = overlap > iou
        for idx, ratio in zip(other[gone], overlap[gone], strict=True):
            removed[int(idx)] = (top, float(ratio))
        indices = other[~gone]
    keep = np.asarray(survivors, dtype=int)
    return Suppression(eligible, keep[:max_det], removed, keep[max_det:])


def check_recorded(head, trace, post_nms):
    """Require the proposed trace to reproduce the actual retained boxes in order.

    A score tie can resolve differently across devices. Such a discrepancy
    must be reviewed separately before attributing any losses to this trace.
    """
    post = np.asarray(post_nms, dtype=np.float64)
    if post.shape == (0,):
        post = post.reshape(0, 6)
    if (post.shape != (len(trace.kept), 6) or not np.isfinite(post).all()
            or (post[:, 5] != 0).any()
            or not np.allclose(post[:, 4], head.scores[trace.kept], atol=1e-6, rtol=0)
            or not np.allclose(post[:, :4], head.native_xyxy[trace.kept], atol=1e-4, rtol=0)):
        raise ValueError("NMS trace does not reproduce the recorded single-class detections")


def _points(points):
    data = np.asarray(points, dtype=np.float64)
    if data.shape == (0,):
        data = data.reshape(0, 2)
    if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all():
        raise ValueError("Expected finite 2D points")
    return data


def score_centers(references, detections, *, radius):
    """Maximize matched references, then minimize total native-pixel distance.

    Strict support is a second diagnostic. An equidistant proposal is
    available to the assignment but does not independently support either
    neighbor. Both measures use all references, including opposite teams.
    """
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite match radius")
    refs, centers = _points(references), _points(detections)
    d = cdist(refs, centers)
    valid = d <= radius
    penalty = (min(d.shape) + 1) * radius
    rows, cols = linear_sum_assignment(np.where(valid, d, penalty))
    matched = {int(i): int(j) for i, j in zip(rows, cols, strict=True) if valid[i, j]}
    errors = {i: float(d[i, j]) for i, j in matched.items()}
    best = d == d.min(axis=0, initial=np.inf)
    independent = valid & best & (best.sum(axis=0) == 1)

    def candidates(mask):
        return tuple(tuple(map(int, np.flatnonzero(row))) for row in mask)

    return CenterScore(matched, errors, candidates(valid), candidates(independent))


def overlap_groups(references, *, diameter):
    """Disjoint connected components, including singletons and transitive stacks."""
    if not isfinite(diameter) or diameter <= 0:
        raise ValueError("Expected a positive finite icon diameter")
    points = _points(references)
    neighbors = cdist(points, points) < diameter
    remaining = set(range(len(points)))
    groups = []
    while remaining:
        members = [min(remaining)]
        remaining.remove(members[0])
        for index in members:
            added = sorted(remaining.intersection(np.flatnonzero(neighbors[index]).tolist()))
            remaining.difference_update(added)
            members.extend(added)
        groups.append(tuple(sorted(members)))
    return tuple(groups)


def separated_group(group, strict, detections, *, spacing):
    """Find simultaneous, spatially distinct strict support for a whole group.

    Dense YOLO heads often place several anchors on one portrait. Requiring
    assignment to different anchor indices alone overstates separability.
    Return a witness or None. Each strict list comes from score_centers on
    the full frame, so a center cannot simultaneously support two players.
    """
    if not isfinite(spacing) or spacing <= 0 or not group or len(set(group)) != len(group):
        raise ValueError("Expected a nonempty group and positive spacing")
    centers = _points(detections)
    if any(i < 0 or i >= len(strict) for i in group):
        raise ValueError("Invalid reference index")
    if any(j < 0 or j >= len(centers) for i in group for j in strict[i]):
        raise ValueError("Invalid detection index")
    order = sorted(group, key=lambda i: len(strict[i]))
    witness = {}

    def search(k):
        if k == len(order):
            return True
        i = order[k]
        for j in strict[i]:
            if all(np.sum((centers[j] - centers[other]) ** 2) >= spacing**2
                   for other in witness.values()):
                witness[i] = j
                if search(k + 1):
                    return True
                del witness[i]
        return False

    return witness if search(0) else None
