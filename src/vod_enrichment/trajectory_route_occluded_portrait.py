"""Refine a weak route using the visible part of a minimap portrait in a crowd."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse
from .trajectory_route_overlap import _apply as connect_knots
from .trajectory_routes import SPEED


def _weak(state):
    return (state.get('position') is not None and state['life_state'] != 'dead'
            and state.get('identity_status') == 'ambiguous'
            and state.get('position_source') in ('prior_only', 'extrapolated'))


def _gallery(bundle, source, appearance, peers, radius):
    reg = source['registration']
    wanted = {root: e['uid'] for e in appearance['exemplars'] for root in e['support'][:3]}
    if not wanted:
        return {}
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = (xx*xx + yy*yy <= (.86*radius)**2).astype(np.float32)
    gallery = defaultdict(list)
    for doc in (bundle, *peers):
        if (doc['asset_id'] != bundle['asset_id'] or doc['map_uid'] != bundle['map_uid']
                or doc['roster'] != bundle['roster'] or doc['mode'] != bundle['mode']):
            continue
        seeds = visual.seed_centers(doc['frames'], reg, source['avatar_diameter_px'])
        selected = {t: [s for s in cells if wanted.get(s[3]) == s[0]] for t, cells in seeds.items()}
        selected = {t: cells for t, cells in selected.items() if cells}
        for t, roi in visual._crops_at(source['media_path'], reg['rect'], selected):
            for uid, x, y, root in selected[t]:
                patch = visual._patch(roi, x, y, radius)
                if patch is not None:
                    template = patch.astype(np.float32) * disk[:, :, None]
                    gallery[uid].append((root, template, cv2.split(template), (template**2).sum(2)))
    return gallery


def _correlate(image, kernel):
    return cv2.matchTemplate(image, kernel, cv2.TM_CCORR)


def _exposed_signal(image, background, center, occluders, radius, template, disk, mask_radius):
    """Require portrait texture outside the localization error of foreground icons."""
    cx, cy = center
    y, x = np.ogrid[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
    clear = disk.astype(bool)
    for _, (ox, oy) in occluders:
        clear &= (x-ox)**2+(y-oy)**2 > mask_radius**2
    if clear.sum() < 7:
        return 0
    now = image[cy-radius:cy+radius+1, cx-radius:cx+radius+1].astype(np.float32)
    bare = background[cy-radius:cy+radius+1, cx-radius:cx+radius+1].astype(np.float32)
    change = np.abs(now-bare).max(2)
    # Terrain alone should explain an unchanged edge better than the portrait.
    improvement = np.abs(template-bare).mean(2)-np.abs(template-now).mean(2)
    signal = clear & (change >= 27) & (improvement >= 8)
    return int(signal.sum())


def _match(image, base, occluders, gallery, uid, disk, background, teammates=()):
    """Compare each identity over exactly the same exposed pixels at each center."""
    radius = disk.shape[0]//2
    height, width = image.shape[:2]
    cx, cy = np.rint(base).astype(int)
    pad = round(1.9*radius)
    x0, x1 = max(radius, cx-pad), min(width-radius-1, cx+pad)
    y0, y1 = max(radius, cy-pad), min(height-radius-1, cy+pad)
    if x1 <= x0 or y1 <= y0 or uid not in gallery:
        return None
    x, y = x0-radius, y0-radius
    patch = image[y:y1+radius+1, x:x1+radius+1].astype(np.float32)
    yy, xx = np.ogrid[y:y+patch.shape[0], x:x+patch.shape[1]]
    mask = np.ones(patch.shape[:2], np.float32)
    for _, (ox, oy) in occluders:
        mask[(xx-ox)**2+(yy-oy)**2 < (.92*radius)**2] = 0.
    count = _correlate(mask, disk)
    denominator = np.maximum(count, 1.)
    masked = patch*mask[:, :, None]
    sums = np.stack([_correlate(c, disk) for c in cv2.split(masked)], axis=2)
    energy = _correlate((patch*masked).sum(2), disk)
    variance = np.maximum(1., energy-(sums**2).sum(2)/denominator)
    own = np.full_like(count, -1.)
    other = np.full_like(count, -1.)
    roots = []
    chosen = np.zeros(count.shape, int)
    for name, entries in gallery.items():
        for root, template, channels, squares in entries:
            template_energy = _correlate(mask, squares)
            template_sums = np.stack([_correlate(mask, c) for c in channels], axis=2)
            cross = _correlate(masked, template)
            template_var = np.maximum(1., template_energy-(template_sums**2).sum(2)/denominator)
            covariance = cross-(sums*template_sums).sum(2)/denominator
            correlation = np.clip(covariance/np.sqrt(variance*template_var), 0., 1.)
            rms = np.sqrt(np.maximum(0., energy+template_energy-2*cross)/(3*denominator))
            score = .74*correlation + .26*np.exp(-rms/43)
            score[(count < .12*disk.sum()) | (template_var/denominator < 250)] = -1.
            if name == uid:
                chosen[score > own] = len(roots)
                np.maximum(own, score, out=own)
                roots.append(root)
            else:
                np.maximum(other, score, out=other)
    margin = own-other
    yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
    fraction = np.clip(count/disk.sum(), 0., 1.)
    ranking = (own + .25*np.minimum(margin, .25) + .07*np.sqrt(fraction)
               - .0015*np.hypot(xx-base[0], yy-base[1]))
    eligible = (own >= .50) & (margin >= .075) & (fraction <= .93)
    if not eligible.any():
        return None
    best = np.unravel_index(np.where(eligible, ranking, -np.inf).argmax(), ranking.shape)
    far = np.hypot(yy-yy[best], xx-xx[best]) > .7*radius
    alternative = ranking[far & (other >= 0) & (own >= 0)].max(initial=0.)
    separation = float(ranking[best]-alternative)
    if separation < .065 or other[best] < 0:
        return None
    center = [int(xx[best]), int(yy[best])]
    template = gallery[uid][chosen[best]][1]
    signal = _exposed_signal(image, background, center, occluders, radius, template, disk,
                             radius+max(3., .25*radius))
    kind = 'individual_partial'
    crowd = [(u, pt) for u, pt in occluders if u in teammates and math.dist(pt, center) < 2.75*radius]
    group_signal = 0
    if signal < 7:
        # A stack can support a group-level prior even when no individual patch
        # survives the localization error of its neighbors. Never promote it to tracking.
        distinct = any(math.dist(a, b) >= .75*radius for j, (_, a) in enumerate(crowd) for _, b in crowd[:j])
        if not distinct or min(math.dist(pt, base) for _, pt in crowd) > 1.85*radius:
            return None
        group_signal = _exposed_signal(image, background, center, occluders, radius, template, disk, .92*radius)
        if group_signal < 7:
            return None
        kind = 'crowd_hint'
    return dict(center_px=center, kind=kind, exposed_foreground_pixels=signal,
                crowd_foreground_pixels=group_signal, nearby_teammates=[u for u, _ in crowd], similarity=round(float(own[best]), 4),
                visible_fraction=round(float(fraction[best]), 4), identity_margin=round(float(margin[best]), 4),
                location_margin=round(separation, 4), seed_observation=roots[chosen[best]],
                occluding_candidates=[u for u, (ox, oy) in occluders
                                      if math.hypot(ox-xx[best], oy-yy[best]) < 2*radius])


def scan(bundle, source, appearance, peers, routes):
    if not appearance['exemplars'] or not source.get('avatar_diameter_px'):
        return []
    reg = source['registration']
    inverse = _inverse(reg['homography'])
    x0, y0, _, _ = reg['rect']
    radius = round(source['avatar_diameter_px']/2)
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = (xx*xx+yy*yy <= (.86*radius)**2).astype(np.float32)
    gallery = _gallery(bundle, source, appearance, peers, radius)
    if len(gallery) < 2:
        return []
    queries = {}
    previous = -math.inf
    for frame in routes['frames']:
        t = frame['video_ms']
        if t-previous < 123 or not visual.valid(frame):
            continue
        states = frame['players']
        coords = {p['player_uid']: np.asarray(visual.project(inverse, p['position']))-[x0,y0]
                  for p in states if p.get('position') is not None}
        occluders = [(p['player_uid'], coords[p['player_uid']]) for p in states
                     if p.get('position_source') in ('observed','tracked','interpolated','group_shared')
                     and p['player_uid'] in coords]
        jobs = []
        for p in states:
            uid = p['player_uid']
            if uid not in gallery or not _weak(p):
                continue
            base = coords[uid]
            nearby = [(u, pt) for u, pt in occluders if u != uid and math.dist(pt, base) < 4.1*radius]
            if nearby:
                jobs.append((uid, base, nearby))
        if jobs:
            queries[t] = jobs
            previous = t
    if not queries:
        return []
    valid_pts = [f['video_ms'] for f in routes['frames'] if visual.valid(f)]
    background_pts = [valid_pts[i] for i in np.linspace(0, len(valid_pts)-1, min(31, len(valid_pts)), dtype=int)]
    samples = [roi for _, roi in visual._crops_at(source['media_path'], reg['rect'], background_pts)]
    if len(samples) < 3:
        return []
    background = np.median(np.stack(samples), axis=0).astype(np.uint8)
    teams = {p['player_uid']: p['team_uid'] for p in routes['roster']}
    readings = []
    for t, roi in visual._crops_at(source['media_path'], reg['rect'], queries):
        for uid, base, nearby in queries[t]:
            teammates = {u for u, _ in nearby if teams[u] == teams[uid]}
            hit = _match(roi, base, nearby, gallery, uid, disk, background, teammates)
            if hit:
                x, y = hit['center_px']
                point = visual.project(reg['homography'], (x+x0, y+y0))
                if all(0 <= v <= 100 for v in point):
                    readings.append(dict(video_ms=t, player_uid=uid, position=list(point), **hit))
    return readings



def _consistent_runs(times, readings):
    run = []
    for i in sorted(readings):
        if run:
            prev = run[-1]
            elapsed = times[i]-times[prev]
            distance = math.dist(readings[i]['position'], readings[prev]['position'])
            if elapsed > 410 or distance > SPEED*elapsed+.45:
                yield run
                run = []
        run.append(i)
    if run:
        yield run


def _spans(frames, states):
    start = None
    for i, (f, p) in enumerate(zip(frames, states)):
        eligible = _weak(p) and visual.valid(f)
        cut = (p.get('break_before') or i > 0 and
               (f['video_ms']-frames[i-1]['video_ms'] > 300 or
                f['round_uid'] != frames[i-1]['round_uid'] or
                p.get('life_segment_id') != states[i-1].get('life_segment_id')))
        if start is not None and (not eligible or cut):
            yield start, i
            start = None
        if eligible and start is None:
            start = i
    if start is not None:
        yield start, len(states)


def _refine_span(times, states, readings, start, stop, surface):
    runs = [r for r in _consistent_runs(times, readings)
            if len(r) >= 2 and times[r[-1]]-times[r[0]] >= 100
            and max(readings[i]['similarity'] for i in r) >= .56]
    for j, run in enumerate(runs):
        left, right = run[0], run[-1]
        lo = start if j == 0 else (runs[j-1][-1]+left)//2
        hi = stop-1 if j+1 == len(runs) else (right+runs[j+1][0])//2
        while left > lo and times[run[0]]-times[left] < 500:
            left -= 1
        while right < hi and times[right]-times[run[-1]] < 500:
            right += 1
        proposals = {i: (readings[i]['position'], [i]) for i in run if left < i < right}
        updates = connect_knots(times, states, proposals, left, right, SPEED, surface)
        kept = {i for i, point, _ in updates if i in proposals and math.dist(point, proposals[i][0]) < 1.e-7}
        if len(kept) < 2:
            continue
        for i, point, supports in updates:
            state = states[i]
            supports = sorted(kept.intersection(supports))
            if not supports:
                continue
            # A one-sided bridge still depends on the original uncertain route.
            prior = state['position']
            state['before_occluded_portrait'] = dict(position=prior, position_source=state['position_source'],
                                                      method=state['method'])
            for key in ('overlap_prior', 'support', 'navigation'):
                if key in state:
                    state['before_occluded_portrait'][key] = state.pop(key)
            state['occluded_portrait_pts'] = [times[k] for k in supports]
            individual = all(readings[k].get('kind', 'individual_partial') == 'individual_partial' for k in supports)
            if i in kept:
                individual = readings[i].get('kind', 'individual_partial') == 'individual_partial'
            if not individual:
                state['position_source'] = 'prior_only'
                state['method'] = 'crowded_teammate_position_prior'
                candidates = {state['player_uid'], *(state.get('identity_candidates') or [])}
                for k in supports:
                    candidates.update(readings[k].get('nearby_teammates', []))
                state['identity_candidates'] = sorted(candidates)
                state['crowd_named_contacts'] = [dict(teammate_uid=u, video_ms=t) for u, t in sorted(
                    {tuple(readings[k]['named_contact']) for k in supports if 'named_contact' in readings[k]})]
            elif i in kept:
                state['position_source'] = 'tracked'
                state['method'] = 'occluded_portrait'
            elif len(supports) == 2:
                state['position_source'] = 'interpolated'
                state['method'] = 'interpolated_occluded_portraits'
            else:
                state['method'] = 'prior_bridged_to_occluded_portrait'
            # Candidate centers and identities remain ambiguous throughout the group.
            state['position'] = point
            state['identity_status'] = 'ambiguous'
            state['observation_ids'] = []
            uncertainty = dict(state.get('uncertainty') or {})
            radius = min(100., max(1., uncertainty.get('radius_percent') or 0.) + math.dist(prior, point))
            state['uncertainty'] = dict(uncertainty, radius_percent=radius, confidence=None,
                                        full_map=radius >= 100., basis=state['method'])


def _contact_anchors(frames, by_uid):
    """Find named contact with a proposed teammate within one uninterrupted life."""
    pairs = defaultdict(set)
    for uid, readings in by_uid.items():
        for i, reading in readings.items():
            if reading.get('kind') == 'crowd_hint':
                for mate in reading['nearby_teammates']:
                    pairs[uid, mate].add(i)
    anchors = {}
    if not pairs:
        return anchors
    players = [{p['player_uid']: p for p in f['players']} for f in frames]
    times = [f['video_ms'] for f in frames]
    for (uid, mate), requested in pairs.items():
        contacts = []
        pending = []
        def finish():
            for i in pending:
                k = bisect_left(contacts, i)
                for j in contacts[max(0, k-1):k+1]:
                    delay = abs(times[j]-times[i])
                    key = (uid, i)
                    if delay <= 12000 and (key not in anchors or delay < anchors[key][0]):
                        anchors[key] = (delay, mate, times[j])
            contacts.clear()
            pending.clear()
        prev = None
        for i, (f, actors) in enumerate(zip(frames, players)):
            a, b = actors.get(uid), actors.get(mate)
            if (not a or not b or not visual.valid(f) or
                    a['life_state'] == 'dead' or b['life_state'] == 'dead'):
                if prev is not None:
                    finish()
                prev = None
                continue
            segment = (f['round_uid'], a.get('life_segment_id'), b.get('life_segment_id'))
            if prev is not None and (segment != prev or times[i]-times[i-1] > 300
                                     or a.get('break_before') or b.get('break_before')):
                finish()
            prev = segment
            if i in requested:
                pending.append(i)
            if (a.get('position_source') == 'observed' and a.get('observation_ids')
                    and b.get('position_source') in ('observed', 'tracked')
                    and a.get('identity_status') == b.get('identity_status') == 'assigned'
                    and a.get('position') is not None and b.get('position') is not None
                    and math.dist(a['position'], b['position']) <= 4.5):
                contacts.append(i)
        finish()
    return anchors


def apply(routes, readings, surface):
    frames = routes['frames']
    times = [f['video_ms'] for f in frames]
    index = {t: i for i, t in enumerate(times)}
    by_uid = defaultdict(dict)
    for r in readings:
        by_uid[r['player_uid']][index[r['video_ms']]] = r
    anchors = _contact_anchors(frames, by_uid)
    for uid, points in by_uid.items():
        points = {i: (dict(r, named_contact=list(anchors[uid, i][1:])) if (uid, i) in anchors else r)
                  for i, r in points.items() if r.get('kind') != 'crowd_hint' or (uid, i) in anchors}
        states = [next(p for p in f['players'] if p['player_uid'] == uid) for f in frames]
        for start, stop in list(_spans(frames, states)):
            inside = {i: r for i, r in points.items() if start <= i < stop}
            if len(inside) >= 2:
                _refine_span(times, states, inside, start, stop, surface)
