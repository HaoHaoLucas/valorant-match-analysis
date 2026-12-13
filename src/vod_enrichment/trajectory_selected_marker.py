"""Find the white selected-player marker on a native spectator minimap."""

import math

import cv2
import numpy as np


_ANGLES = np.arange(32) * (2 * np.pi / 32)
_RADII = np.arange(23)[:, None] * .05
_POLAR_X = (_RADII * np.cos(_ANGLES)).astype(np.float32)
_POLAR_Y = (_RADII * np.sin(_ANGLES)).astype(np.float32)


def _three_sectors(values):
    return (np.roll(values, -1) + values + np.roll(values, 1)) / 3


def _wedge_shape(roi, center, diameter):
    """Keep the ordinary selection test and describe competing angular peaks."""
    x, y = center
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    height, width = roi.shape[:2]
    if min(x, y, width - 1 - x, height - 1 - y) < 1.25 * diameter:
        return None
    pixels = cv2.remap(roi, x + _POLAR_X * diameter, y + _POLAR_Y * diameter,
                       cv2.INTER_LINEAR).astype(np.float32)
    low = pixels.min(axis=2)
    white = low - .85 * (pixels.max(axis=2) - low)
    outline = white[6:11].max(axis=0)
    wedge = white[10:14].mean(axis=0)
    surroundings = white[18:23].mean(axis=0)
    inner = white[2:6].mean(axis=0)
    rim = (outline >= 130) & (outline - surroundings >= 21) & (outline - inner >= 16)
    if rim.mean() < .40:
        return None
    sector = _three_sectors(wedge)
    bright = sector - np.median(wedge) >= 32
    if not np.any((sector >= 185) & (sector - _three_sectors(surroundings) >= 48)
                  & (sector - white[:6].mean() >= 50) & bright):
        return None
    # A crisp rim protects a genuine wedge even when compression or a
    # subpixel offset creates a second peak. Look for a broad broken arc.
    if rim.mean() >= .80 or not np.any(np.logical_and.reduce(
        [np.roll(~rim, shift) for shift in range(5)]
    )):
        return "single"
    n = len(sector)
    delta = np.abs(np.arange(n) - sector.argmax())
    opposite = (np.minimum(delta, n - delta) >= n / 4) & bright
    return "multiple" if np.any(opposite & np.roll(opposite, 1)) else "single"


def _has_white_wedge(roi, center, diameter):
    return _wedge_shape(roi, center, diameter) is not None


def selected_marker(roi, centers, avatar_diameter_px):
    """Return the index of a unique white selected marker, or None.

    Centers and portrait diameter use native ROI pixels. Selection requires a
    bright near-neutral arc at the portrait edge plus a wider bright sector
    outside the portrait, with contrast against both the interior and nearby
    map. The extra sector distinguishes the directional wedge from a plain
    neutral outline. Cropped footprints, multiple matching centers and
    overlapping candidates within the selected portrait radius abstain.
    The caller validates the view and independently establishes the named POV.
    """
    if not math.isfinite(avatar_diameter_px) or avatar_diameter_px < 8:
        return None
    centers = list(centers)
    selected = None
    for index, center in enumerate(centers):
        if _has_white_wedge(roi, center, avatar_diameter_px):
            if selected is not None:
                return None
            selected = index
    if selected is not None and any(
            index != selected and math.dist(centers[selected], center) < avatar_diameter_px / 2
            for index, center in enumerate(centers)):
        return None
    return selected

def bind_selected_marker(detections, marker, uid, team):
    """Apply one verified POV to the local visual votes before tracking."""
    for det in detections:
        if det is marker:
            # White denotes the spectated player. Its color is not a team measurement.
            det.pop('mirror_candidate', None)
            det['visual_team_uid'] = team
            det['identity_scores'] = det['visual_identity_scores'] = {uid: 1.}
        else:
            if uid in det.get('mirror_candidate', {}).get('uids', ()):
                # Excluding one owner does not identify the other.
                det.pop('mirror_candidate')
            det['identity_scores'].pop(uid, None)
            det.get('visual_identity_scores', {}).pop(uid, None)
