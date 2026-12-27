"""Measure alignment to a frozen map outline without fitting to player positions."""

import cv2
import numpy as np


def _peak_delta(a, b, c):
    curvature = a - 2 * b + c
    return 0.5 * (a - c) / curvature if curvature < 0 else 0.0


def _displacement(pixels, mask, radius):
    # Only the interior of this tile is searched. No wraparound pixels from
    # the opposite edge are allowed to contribute to the measured shift.
    template = mask[radius:-radius, radius:-radius]
    if template.std() < 1e-6:
        return dict(reason="no_outline")
    scores = cv2.matchTemplate(pixels, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    other = scores.copy()
    other[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = -1
    gap = score - float(other.max())
    quality = dict(score=score, gap=gap)
    if x in (0, 2 * radius) or y in (0, 2 * radius):
        return dict(reason="search_boundary", **quality)
    if score < 0.18 or gap < 0.055:
        return dict(reason="weak_match", **quality)
    dx = x - radius + _peak_delta(*map(float, scores[y, x - 1 : x + 2]))
    dy = y - radius + _peak_delta(*map(float, scores[y - 1 : y + 2, x]))
    return dict(reason=None, dx_px=dx, dy_px=dy, **quality)


def outline_displacements(image, mask, *, radius=8):
    """Measure native image translation relative to the projected static map.

    Use thin, bright lines in the broadcast image, separately for the whole
    map and each quadrant. This is a template-consistency diagnostic. Return
    rejected matches too. Never alter a registration, clock or coordinate.
    """
    mask = np.asarray(mask, dtype=np.float32)
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[:2] != mask.shape
        or not np.isfinite(mask).all()
    ):
        raise ValueError("Expected matching native BGR image and finite outline")
    if type(radius) is not int or radius < 2 or min(mask.shape) < 4 * radius + 8:
        raise ValueError("Invalid displacement search radius")
    neutral = np.minimum(np.minimum(image[:, :, 0], image[:, :, 1]), image[:, :, 2])
    bright = cv2.morphologyEx(neutral, cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))
    pixels = bright.astype(np.float32)
    h, w = mask.shape
    quadrants = []
    for ys in (slice(None, h // 2), slice(h // 2, None)):
        for xs in (slice(None, w // 2), slice(w // 2, None)):
            quadrants.append(_displacement(pixels[ys, xs], mask[ys, xs], radius))
    return dict(global_match=_displacement(pixels, mask, radius), quadrants=quadrants)
