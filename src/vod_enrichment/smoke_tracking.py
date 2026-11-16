"""Pixel-verified temporal proposals; a missing detection is never interpolated."""
from __future__ import annotations

import math

from .smoke_centers import measure, temporal_measure

VERSION = 'pixel-supported-body-2'


def distance(a, b):
    return math.hypot(a['x'] - b['x'], a['y'] - b['y'])


class BodyTracker:
    """Carry a stationary center only while this frame still supports its disc.

    Hough voting can flicker although the actual arc is unchanged. Rechecking
    the previous proposal fixes that failure without relaxing the pixel gates.
    A new colored marker at the same point breaks an old body's continuity.
    """

    def __init__(self):
        self.previous_ms = None
        self.bodies = []
        self.markers = []
        self.dormant = []
        self.images = []

    def update(self, roi, pts, live, raw_bodies, markers, static=None):
        if (not live or self.previous_ms is None
                or not 0 < pts - self.previous_ms <= 250):
            self.bodies = []
            self.markers = []
            self.dormant = []
            self.images = []
        if not live:
            self.previous_ms = pts
            return []
        self.images = [(t, im) for t, im in self.images if pts-t <= 1000] + [(pts, roi.copy())]
        self.dormant = [b for b in self.dormant if pts-b['last_seen_ms'] <= 2000
                        and not any(distance(b, m) <= 5 for m in markers)]
        # An Omen release ring is not a settled gray body, even if its halo
        # happens to supply circular gradients.
        raw = [b for b in raw_bodies if not any(distance(b, m) <= 5 for m in markers)]
        kept = []
        for previous in self.dormant:
            if any(distance(previous, m) <= 5 for m in markers):
                continue
            neighbours = [b for b in raw if distance(previous, b) < 9]
            if len(neighbours) > 1 or any(distance(previous, b) > 3 for b in neighbours):
                continue
            # Compression/background changes alter the strongest arc radius.
            # Re-test the original search range; do not let a previously high
            # radius lock the tracker out when a smaller arc remains visible.
            hits = measure(roi, [(previous['x'], previous['y'], r) for r in range(9, 18)], static)
            if not hits:
                hits = temporal_measure([im for _, im in self.images], previous, static)
            if hits:
                hit = max(hits, key=lambda h: h['score'])
                if not any(distance(hit, b) < 9 for b in kept):
                    kept.append(hit | {'proposal_basis': hit.get('proposal_basis', 'previous_body_pixels')})
        for body in raw:
            if not any(distance(body, b) < 9 for b in kept):
                kept.append(body | {'proposal_basis': 'hough'})
        # On the next sampled frame a release ring may have become a gray
        # body before Hough can propose it. Test its location against pixels.
        for marker in self.markers:
            if (any(distance(marker, m) <= 5 for m in markers)
                    or sum(distance(marker, m) < 9 for m in self.markers) != 1):
                continue
            neighbours = [b for b in kept if distance(marker, b) < 9]
            if len(neighbours) > 1 or any(distance(marker, b) > 3 for b in neighbours):
                continue
            if neighbours:
                hit = neighbours[0]
            else:
                hits = measure(roi, [(marker['x'], marker['y'], r) for r in range(9, 18)], static)
                if not hits:
                    continue
                hit = max(hits, key=lambda h: h['score']) | {'proposal_basis': 'previous_marker_pixels'}
                kept.append(hit)
            hit['marker_transition'] = {'last_marker_video_ms': self.previous_ms,
                                        'first_body_video_ms': pts, 'colour': marker['colour']}
        self.bodies, self.markers, self.previous_ms = kept, markers, pts
        for hit in kept:
            self.dormant = [b for b in self.dormant if distance(b, hit) > 3]
            self.dormant.append(hit | {'last_seen_ms': pts})
        return kept


def retain_aliases(rows, previous):
    """Keep old links only for unique, overlapping observations at the same point.

    A nearby later cast is not an alias. Many old fragments may be contained
    by one newly continuous pixel-supported run; its gaps were checked above.
    """
    for old in previous:
        if old.get('position_basis') != 'smoke_body' or not old.get('samples'):
            continue
        a, b = old['samples'][0], old['samples'][-1]
        matches = [r for r in rows if r.get('position_basis') == 'smoke_body'
                   and r.get('alignment_version') == old.get('alignment_version')
                   and r['samples'][0]['video_ms'] <= a['video_ms'] + .01
                   and r['samples'][-1]['video_ms'] >= b['video_ms'] - .01
                   and math.dist(r['samples'][0]['point'], a['point']) <= .75]
        if len(matches) == 1:
            row = matches[0]
            row['legacy_ids'] = sorted((set(row.get('legacy_ids', []))
                | {old['id']} | set(old.get('legacy_ids', []))) - {row['id']})
    return rows
