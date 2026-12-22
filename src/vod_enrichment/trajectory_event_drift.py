"""Bounded local HUD timing for offline event diagnostics."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from .trajectory_clock import _finite
from .trajectory_countdown import Transition


@dataclass(frozen=True)
class DriftWindow:
    start_ms: int
    end_ms: int
    shift_ms: float
    support: int

    def correction(self, elapsed_ms):
        distance = min(elapsed_ms - self.start_ms, self.end_ms - elapsed_ms)
        return self.shift_ms * min(1, max(0, distance / 500))


@dataclass(frozen=True)
class EventWindow:
    source: str
    offset_ms: float
    action_ms: float
    first_ms: float
    last_ms: float
    drift: tuple[DriftWindow, ...] = ()

    def video_ms(self, rib_ms):
        if not self.first_ms <= _finite(rib_ms) <= self.last_ms:
            return None
        delta = sum(w.correction(rib_ms - self.action_ms) for w in self.drift)
        return rib_ms + self.offset_ms + delta


def later_edges(readings):
    """Keep stable, unique countdown transitions after the opening fit."""
    runs = []
    previous = None
    for t, seconds in readings:
        if previous is not None and _finite(t) <= previous:
            raise ValueError("Expected increasing timer PTS")
        previous = _finite(t)
        if seconds is None:
            continue
        if type(seconds) is not int or not 0 <= seconds < 600:
            raise ValueError("Invalid timer reading")
        if not 10 <= seconds <= 84:
            continue
        if runs and seconds == runs[-1][0] and t - runs[-1][2] <= 80:
            runs[-1][2] = t
            runs[-1][3] += 1
        else:
            runs.append([seconds, t, t, 1])
    stable = [r for r in runs if r[3] >= 3 and r[2] - r[1] >= 120]
    edges = [
        Transition(b[0], a[2], b[1])
        for a, b in pairwise(stable)
        if b[0] <= 80 and a[0] == b[0] + 1 and b[1] - a[2] <= 75
    ]
    counts = Counter(e.seconds for e in edges)
    return tuple(e for e in edges if counts[e.seconds] == 1)


def drift_windows(edges, origin_ms, *, outages=(), nonlive=()):
    """Never propagate a local phase shift past its last confirming edge."""
    windows = []
    run = []

    def emit():
        if len(run) < 4:
            return
        start, end = run[0][0], run[-1][0]
        shift = median(x for _, x in run)
        if end - start > 1000 * len(run) or any(abs(x - shift) > 15 for _, x in run):
            return
        # Include the possible time displacement in the discontinuity check.
        left, right = origin_ms + start - 100, origin_ms + end + 100
        if any(a <= right and b >= left for a, b in outages) or any(
            left <= t <= right for t in nonlive
        ):
            return
        windows.append(DriftWindow(start, end, shift, len(run)))

    for edge in edges:
        t = (99 - edge.seconds) * 1000
        residual = edge.origin_ms - origin_ms
        if not 20 <= abs(residual) <= 100 or edge.first_new_ms - edge.last_old_ms > 40:
            emit()
            run.clear()
            continue
        if run:
            prev, x = run[-1]
            if not 0 < t - prev <= 2000 or abs(residual - x) > 20:
                emit()
                run.clear()
        run.append((t, residual))
    emit()
    if any(a.end_ms >= b.start_ms for a, b in pairwise(windows)):
        return ()
    return tuple(windows)
