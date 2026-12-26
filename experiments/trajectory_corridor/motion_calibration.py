"""Short local fits for detector jitter and gradual registration confidence."""

import numpy as np

# Offset corrections are in plot percentage points. All times are native ms.
_SIGMA_MS = 120
_SUPPORT_MS = 1200
_MAX_RESIDUAL = 0.30


def _confidence(times, measured, segment):
    """Fade linearly from the nearest measurement in the same live interval."""
    index = np.arange(len(times))
    left = np.maximum.accumulate(np.where(measured, index, -1))
    right = np.minimum.accumulate(np.where(measured, index, len(times))[::-1])[::-1]
    last = np.minimum(right, len(times) - 1)
    before = np.where(
        (left >= 0) & (segment[left] == segment), times - times[left], np.inf
    )
    after = np.where(
        (right < len(times)) & (segment[last] == segment), times[last] - times, np.inf
    )
    return np.maximum(0, 1 - np.minimum(before, after) / _SUPPORT_MS)


def _residuals(times, xy, measured, segment):
    """Fit local straight lines centered on actual PTS, never on a frame index."""
    # Accumulate weighted moments of the relative positions, avoiding an
    # all-pairs distance matrix and loss of precision on long recordings.
    n = len(times)
    mass, first, second = np.zeros((3, n))
    offset, slope = np.zeros((2, n, 2))
    earlier, later = np.zeros((2, n), dtype=bool)
    nearby = np.zeros(n, dtype=int)
    radius = 2.5 * _SIGMA_MS
    for shift in range(min(n, 96)):
        if shift and (times[shift:] - times[:-shift]).min() > radius:
            break
        left = slice(None, n - shift)
        right = slice(shift, None)
        pairs = ((left, right), (right, left)) if shift else ((left, left),)
        for target, source in pairs:
            dt = times[source] - times[target]
            keep = (
                measured[source]
                & (segment[target] == segment[source])
                & (np.abs(dt) <= radius)
            )
            earlier[target] |= keep & (dt < 0)
            later[target] |= keep & (dt > 0)
            nearby[target] += keep & (np.abs(dt) < 160)
            w = keep * np.exp(-0.5 * (dt / _SIGMA_MS) ** 2)
            step = w[:, None] * (xy[source] - xy[target])
            mass[target] += w
            first[target] += w * dt
            second[target] += w * dt**2
            offset[target] += step
            slope[target] += step * dt[:, None]
    determinant = mass * second - first**2
    valid = earlier & later & (nearby >= 2) & (determinant > 1e-8)
    adjustment = np.zeros_like(xy)
    adjustment[valid] = (
        second[valid, None] * offset[valid] - first[valid, None] * slope[valid]
    ) / determinant[valid, None]
    length = np.linalg.norm(adjustment, axis=1)
    return adjustment * (_MAX_RESIDUAL / np.maximum(_MAX_RESIDUAL, length))[:, None]


def stabilize_track(
    times, xy, available, assigned, measured, isolated, boundaries, scale, offset
):
    """Return proposed points for one track, before the common physical checks.

    Isolated centers vote for the full registration correction. A uniquely
    owned center in a crowd gets half that weight. Only measurements enter the
    local line fit. An ambiguous point can inherit a registration offset but
    can neither guide a neighbor nor receive a motion residual.
    """
    if not any(measured):
        return {}
    times = np.asarray(times, dtype=float)
    xy = np.asarray(xy, dtype=float)
    scale = np.asarray(scale, dtype=float)
    active, assigned, measured, isolated, cut = np.asarray(
        [available, assigned, measured, isolated, boundaries], dtype=bool
    )
    dt = np.diff(times)
    cut |= ~active
    cut[1:] |= ~active[:-1] | (dt > 120)
    sections = np.cumsum(cut)
    # Retain part of the original registration even on a fully supported
    # frame. The per-map calibration is estimated from other recordings.
    weight = 0.4 * (
        _confidence(times, measured, sections) + _confidence(times, isolated, sections)
    )
    cut |= ~assigned
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cut[1:] |= ~assigned[:-1] | (steps > 0.012 * dt + 0.2)
    residual = _residuals(times, xy, measured, np.cumsum(cut))
    delta = weight[:, None] * (xy * (scale - 1) + offset) + residual * scale
    selected = active & (np.linalg.norm(delta, axis=1) > 1e-10)
    return {int(i): (xy[i] + delta[i]).tolist() for i in np.flatnonzero(selected)}
