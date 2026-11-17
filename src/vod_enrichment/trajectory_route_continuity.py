"""Select a maximum-support speed-compatible path on actual presentation times."""
from __future__ import annotations

import math

import numpy as np


WEIGHT = {'observed': 6., 'tracked': 2., 'group_shared': .55, 'interpolated': .08,
          'extrapolated': .005, 'prior_only': .0001}


def consistent_knots(times, xy, weights, speed):
    """Longest weighted path in the time-ordered reachability DAG.

    Older points beyond the diameter of this trajectory's bounding box are all
    reachable. A prefix maximum avoids a quadratic scan on long rounds.
    """
    t = np.asarray(times, dtype=float)
    points = np.asarray(xy, dtype=float)
    best = np.asarray(weights, dtype=float).copy()
    previous = np.full(len(t), -1, dtype=int)
    horizon = np.linalg.norm(np.ptp(points, axis=0))/speed
    prefix = np.zeros(len(t), dtype=int)
    for i in range(1, len(t)):
        first = int(np.searchsorted(t[:i], t[i]-horizon, side='left'))
        parent = prefix[first-1] if first else -1
        delta = points[first:i]-points[i]
        reachable = np.flatnonzero(np.einsum('ij,ij->i', delta, delta)
                                   <= (speed*(t[i]-t[first:i])+1e-8)**2) + first
        if reachable.size:
            local = reachable[best[reachable].argmax()]
            if parent < 0 or best[local] > best[parent]:
                parent = local
        if parent >= 0:
            best[i] += best[parent]
            previous[i] = parent
        prefix[i] = i if best[i] > best[prefix[i-1]] else prefix[i-1]
    result = []
    current = prefix[-1]
    while current >= 0:
        result.append(int(current))
        current = previous[current]
    return result[::-1]


def preserved_evidence(s):
    return dict(position=s['position'], position_source=s['position_source'],
                identity_status=s['identity_status'], method=s['method'],
                observation_ids=s.get('observation_ids', []), support=s.get('support', []))


def choose(times, states, originals, indices, speed):
    if len(indices) < 2:
        return indices
    points = [states[i]['position'] for i in indices]
    ts = [times[i] for i in indices]
    if all(math.dist(a, b) <= speed*(v-u)+1e-8 for a, b, u, v in zip(points, points[1:], ts, ts[1:])):
        return indices
    weights = []
    last = {}
    for i in indices:
        s = states[i]
        source = s['position_source']
        # Limit votes from correlated native model samples; direct observations
        # and accurately reacquired portraits can outweigh a transient wrong track.
        elapsed = times[i]-last.get(source, times[i]-200.)
        # A visible clump supports its own geometry, while membership stays uncertain.
        support = .25 if s['method'] == 'possible_hidden_teammate' else WEIGHT[source]
        if s['method'] in ('one_sided_native_flow', 'bidirectional_native_flow'):
            support = .6 if s['method'] == 'one_sided_native_flow' else 1.5
        weight = support * min(1., elapsed/100.)
        if originals[i].get('provenance', {}).get('human_confirmed') is True:
            weight += 1.e8
        weights.append(weight)
        last[source] = times[i]
    return [indices[n] for n in consistent_knots(ts, points, weights, speed)]


def reconcile(times, states, originals, start, stop, speed, fill):
    """Keep accepted samples exact. Reconstruct intervals around incompatible points."""
    indices = [i for i in range(start, stop) if states[i].get('position') is not None]
    selected = choose(times, states, originals, indices, speed)
    if selected == indices:
        return
    for a, b in zip([None, *selected], [*selected, None]):
        lo = a+1 if a is not None else indices[0]
        hi = b if b is not None else indices[-1]+1
        for i in range(lo, hi):
            s = states[i]
            if s.get('position') is None:
                continue
            old = s.get('prior_to_motion_review') or preserved_evidence(s)
            fill(times, states, i, a, b)
            s['prior_to_motion_review'] = old
            s['method'] = 'motion_consistent_' + s['method']
