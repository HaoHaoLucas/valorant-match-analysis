"""Keep spatial offsets within the continuous path's speed and artwork limits."""

from collections import deque
from math import dist

from .physical_paths import _clear, _SPEED

# A bounded, monotone search along each original correction vector.
_LEVELS = 16


def _mix(a, b, fraction):
    return [x + (y - x) * fraction for x, y in zip(a, b)]


def _walkable(surface, a, b):
    start = surface.cell(a)
    if start == surface.cell(b):
        return bool(surface.walk[start[1], start[0]])
    return _clear(surface, a, b)


def _reductions(left, right):
    # Prefer the smallest total attenuation, resolving ties in time order.
    for removed in range(left + right + 1):
        for a in range(max(0, removed - right), min(removed, left) + 1):
            yield left - a, right - (removed - a)


def constrain(surface, times, track, positions, targets, weights, fade_ms):
    """Attenuate or discard corrections. No new route point can be invented."""
    levels = [(_LEVELS if i in targets else 0) for i in range(len(times))]
    trial = [
        _mix(positions[i], targets[i], weights[i]) if levels[i] else positions[i]
        for i in range(len(times))
    ]
    edges = {
        i
        for i in range(1, len(times))
        if (levels[i - 1] or levels[i])
        and positions[i - 1] is not None
        and positions[i] is not None
        and not track[i].get("break_before")
        and track[i].get("life_segment_id") == track[i - 1].get("life_segment_id")
        and times[i] - times[i - 1] <= 120
    }
    pending = deque(sorted(edges))
    while pending:
        j = pending.popleft()
        i = j - 1
        if not levels[i] and not levels[j]:
            continue
        dt = times[j] - times[i]
        # A raw observation can already exceed the walking limit. Never
        # increase that step or introduce a faster step on a valid edge.
        radius = max(_SPEED * dt, dist(positions[i], positions[j])) + 1e-8
        max_change = max(1 / _LEVELS, dt / fade_ms) + 1e-8
        for a, b in _reductions(levels[i], levels[j]):
            fa, fb = weights[i] * a / _LEVELS, weights[j] * b / _LEVELS
            if abs(fa - fb) > max_change:
                continue
            x = trial[i] if a == levels[i] else _mix(positions[i], targets[i], fa)
            y = trial[j] if b == levels[j] else _mix(positions[j], targets[j], fb)
            if (a or b) and (dist(x, y) > radius or not _walkable(surface, x, y)):
                continue
            # A reduction can invalidate the opposite edge of the same
            # point. Each level can only decrease, with the raw pair as fallback.
            if a < levels[i] and i in edges:
                pending.append(i)
            if b < levels[j] and j + 1 in edges:
                pending.append(j + 1)
            levels[i], levels[j] = a, b
            trial[i], trial[j] = x, y
            break
    # A single supported point can have no continuous neighbor. Its faded
    # location still needs an independent check against the artwork.
    return {
        i: trial[i]
        for i in targets
        if levels[i]
        and (i in edges or i + 1 in edges or _walkable(surface, trial[i], trial[i]))
    }
