"""Seek discriminating halves of a partly covered portrait in local groups."""
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_route_portrait_bank import _samples
from .trajectory_reconstruction_review import _inverse


def _templates(evidence, samples, radius):
    patches = {root: patch for items in samples.values() for patch, root, hue in items}
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = xx*xx+yy*yy <= (.82*radius)**2
    masks = [disk & side for side in (xx < 0, xx > 0, yy < 0, yy > 0)]
    bank = []
    included = set()
    for index, ex in enumerate(evidence['exemplars']):
        root = ex['seed_observation']
        if root not in patches or root in included:
            continue
        included.add(root)
        patch = patches[root]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        sides = []
        for mask in masks:
            y, x = np.where(mask)
            box = gray[y.min():y.max()+1, x.min():x.max()+1].copy()
            sides.append((box, int(x.min())-radius, int(y.min())-radius))
        bank.append((ex['uid'], index, sides, [visual._unit_vector(patch, mask) for mask in masks]))
    return bank, masks


def _match(roi, gray, uid, centers, bank, masks, radius):
    """Local appearance proposals require a spatial and a competing-identity margin."""
    h, w = gray.shape
    peaks = set()
    for name, index, sides, features in bank:
        if name != uid:
            continue
        for cx, cy in centers:
            pad = 2*radius+1
            x, y = max(0, cx-pad), max(0, cy-pad)
            region = gray[y:min(h, cy+pad+1), x:min(w, cx+pad+1)]
            for k, (kernel, dx, dy) in enumerate(sides):
                if min(region.shape) < max(kernel.shape) or kernel.std() < 9:
                    continue
                _, score, _, off = cv2.minMaxLoc(cv2.matchTemplate(region, kernel, cv2.TM_CCOEFF_NORMED))
                if score >= .79:
                    peaks.add((x+off[0]-dx, y+off[1]-dy, k))
    choices = []
    for x, y, k in peaks:
        patch = visual._patch(roi, x, y, radius)
        if patch is None:
            continue
        v = visual._unit_vector(patch, masks[k])
        scores = [(float(np.dot(v, f[k])), u, index) for u, index, _, f in bank]
        score, winner, index = max(scores)
        if winner != uid:
            continue
        other = max((s for s, u, _ in scores if u != uid), default=1.)
        if score >= .88 and score-other >= .10:
            choices.append((score, score-other, x, y, index))
    if not choices:
        return None
    score, margin, x, y, index = max(choices)
    second = max((s for s, _, a, b, _ in choices if math.hypot(a-x,b-y) > radius), default=0.)
    if score-second < .09:
        return None
    return dict(center_px=[x,y], similarity=round(score,5), identity_margin=round(margin,5),
                location_margin=round(score-second,5), exemplar=index, fragment=True)


def scan(bundle, source, evidence, peers=()):
    if not evidence['exemplars'] or not evidence['frames']:
        return evidence
    samples, _ = _samples(bundle, source)
    if any(e.get('donor_rounds') for e in evidence['exemplars']):
        for peer in peers:
            donor, _ = _samples(peer, source)
            for uid, items in donor.items():
                samples[uid].extend(items)
    reg = source['registration']
    radius = round(source['avatar_diameter_px']/2)
    bank, masks = _templates(evidence, samples, radius)
    known = {u for u, _, _, _ in bank}
    if len(known) < 2:
        return evidence
    inv = _inverse(reg['homography'])
    frames = {f['video_ms']: f for f in bundle['frames']}
    by_time = {}
    for row in evidence['frames']:
        t = row['video_ms']
        if by_time and t-next(reversed(by_time)) < 160:
            continue
        frame = frames[t]
        visible = {p['player_uid']: visual.project(inv, p['position'])
                   for p in frame['players'] if p.get('position') and p.get('life_state') != 'dead'}
        unresolved = [p for p in frame['players'] if p['player_uid'] in known-row['matches'].keys()
                      and p['life_state'] != 'dead' and not visual.named_root(p)
                      and not (p['position_source']=='tracked' and p['identity_status']=='assigned')]
        if unresolved and visible:
            by_time[t] = row, visible, unresolved
    for t, roi in visual._crops_at(source['media_path'], reg['rect'], by_time):
        row, visible, unresolved = by_time[t]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        added = {}
        for p in unresolved:
            uid = p['player_uid']
            own = visible.get(uid)
            centers = list(visible.values())
            if own is not None:
                centers = sorted(centers, key=lambda c: math.dist(c, own))[:5]
            region = {(round(x-reg['rect'][0]), round(y-reg['rect'][1])) for x,y in centers}
            m = _match(roi, gray, uid, region, bank, masks, radius)
            if not m:
                continue
            x, y = m['center_px']
            xy = visual.project(reg['homography'], (x+reg['rect'][0], y+reg['rect'][1]))
            if all(0 <= v <= 100 for v in xy):
                added[uid] = dict(m, position=list(xy))
        all_hits = {**row['matches'], **added}
        for uid, m in added.items():
            if all(math.dist(other['center_px'],m['center_px']) > .7*radius
                   for u, other in all_hits.items() if u != uid):
                row['matches'][uid] = m
    return evidence
