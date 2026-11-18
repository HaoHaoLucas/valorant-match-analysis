"""Corroborate movement skills from named HUD changes and native icon relocation."""
from __future__ import annotations

from collections import defaultdict
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as appearance
from .trajectory_reconstruction_review import _inverse


def _casts(details, roster):
    omens = {p['player_uid']: p for p in roster if p.get('agent') == 'omen'}
    samples = defaultdict(list)
    for frame in details:
        if frame.get('layout', {}).get('coordinate_transform_valid') is not True:
            continue
        for slot in frame.get('hud_life', {}).get('slots', []):
            uid = slot.get('player_uid')
            raw = slot.get('raw', {})
            if (uid not in omens or slot.get('identity_status') != 'assigned' or
                    str(raw.get('name', {}).get('value') or '').casefold() != omens[uid]['name'].casefold()):
                continue
            ring = (raw.get('ultimate') or {}).get('raw') or {}
            full = ring.get('is_full')
            ratio = ring.get('white_pixel_ratio')
            if full is True and ratio is not None and ratio >= .30:
                state = 'ready'
            elif full is False and ratio is not None and ratio < .15:
                state = 'spent'
            else:
                state = None
            samples[uid].append((frame['video_ms'], state, slot['slot_index']))
    yield from _consumptions(samples, 'from-the-shadows')


def _rendezvous(details, roster):
    def name(value):
        return ''.join((value or '').casefold().split())
    names = defaultdict(list)
    for p in roster:
        names[name(p.get('name'))].append(p)
    samples = defaultdict(list)
    for frame in details:
        if frame.get('layout', {}).get('coordinate_transform_valid') is not True:
            continue
        for slot in frame.get('hud_life', {}).get('slots', []):
            raw = slot.get('raw', {})
            tag = raw.get('name') or {}
            candidates = names.get(name(tag.get('value')), [])
            portrait = raw.get('agent') or {}
            if (len(candidates)!=1 or candidates[0].get('agent')!='chamber' or (tag.get('score') or 0)<.90
                    or portrait.get('value')!='chamber' or (portrait.get('score') or 0)<.80
                    or (portrait.get('margin') or 0)<.12):
                continue
            uid = candidates[0]['player_uid']
            if slot.get('player_uid') not in (None,uid):
                continue
            charges = (raw.get('abilities',{}).get('ability_3') or {}).get('charges')
            state = 'ready' if charges == 1 else 'spent' if charges == 0 else None
            samples[uid].append((frame['video_ms'],state,slot['slot_index']))
    yield from _consumptions(samples, 'rendezvous')


def _consumptions(samples, ability):
    for uid, sequence in samples.items():
        for a, b, c, d in zip(sequence, sequence[1:], sequence[2:], sequence[3:]):
            if ([p[1] for p in (a,b,c,d)] == ['ready', 'ready', 'spent', 'spent']
                    and len({p[2] for p in (a,b,c,d)}) == 1
                    and all(0 < v[0]-u[0] <= 350 for u, v in ((a,b),(b,c),(c,d)))):
                yield uid, [a[0], b[0], c[0], d[0]], c[2], ability


def _native_change(source, frames, lo, hi, a, b, *, same_portrait=False, flanks=()):
    registration = source['registration']
    x, y, _, _ = registration['rect']
    inverse = _inverse(registration['homography'])
    centers = []
    for xy in (a, b):
        cx, cy = appearance.project(inverse, xy)
        centers.append((round(cx-x), round(cy-y)))
    radius = max(3, round(source['avatar_diameter_px']*.36))
    # Only decode the small bracket between the last old and first new readings.
    images = []
    for t, roi in appearance._crops_at(source['media_path'], registration['rect'],
                                        [f['video_ms'] for f in frames[lo:hi+1]]):
        patches = [appearance._patch(roi, cx, cy, radius+3) for cx, cy in centers]
        if any(p is None for p in patches):
            return None
        images.append((t, [p.copy() for p in patches]))
    cores = [images[0][1][0][3:-3,3:-3], images[-1][1][1][3:-3,3:-3]]
    if any(float(c.std()) < 8 for c in cores):
        return None
    portrait_score = None
    if same_portrait:
        # Use the face interior, away from the colored team ring. Check in both
        # directions, allowing small errors in the box center.
        radius_face = max(2, round(source['avatar_diameter_px']*.26))
        def face_similarity(reference, target):
            c = reference.shape[0]//2
            core = reference[c-radius_face:c+radius_face+1,c-radius_face:c+radius_face+1]
            search = target[c-radius_face-2:c+radius_face+3,c-radius_face-2:c+radius_face+3]
            gray = cv2.cvtColor(core,cv2.COLOR_BGR2GRAY)
            if gray.std() < 12:
                return 0.
            return cv2.minMaxLoc(cv2.matchTemplate(cv2.cvtColor(search,cv2.COLOR_BGR2GRAY),
                                                    gray,cv2.TM_CCOEFF_NORMED))[1]
        old, new = images[0][1][0], images[-1][1][1]
        portrait_score = min(face_similarity(old,new),face_similarity(new,old))
        if portrait_score < .67 and flanks:
            flank_patches = []
            points = {t:xy for t,xy in flanks}
            for t, roi in appearance._crops_at(source['media_path'],registration['rect'],list(points)):
                cx,cy = appearance.project(inverse,points[t])
                patch = appearance._patch(roi,round(cx-x),round(cy-y),radius+3)
                if patch is not None:
                    flank_patches.append(patch.copy())
            if len(flank_patches)==2:
                first,last = flank_patches
                scores = [min(face_similarity(u,v),face_similarity(v,u))
                          for u,v in ((first,new),(old,last),(first,last))]
                # Two cross-portal comparisons must corroborate a covered endpoint.
                portrait_score = sorted(scores)[1]
        if portrait_score < .67:
            return None
    scores = np.array([[cv2.minMaxLoc(cv2.matchTemplate(p, template, cv2.TM_CCOEFF_NORMED))[1]
                        for p, template in zip(pair, cores)] for _, pair in images])
    if len(scores) < 2 or scores[0,0]-scores[0,1] < .10 or scores[-1,1]-scores[-1,0] < .10:
        return None
    split = int(np.argmax(np.cumsum(scores[:-1,0]-scores[:-1,1])))+1
    if same_portrait:
        # A covered entrance may lose the old portrait seconds before arrival.
        # Time a portal from the new face appearing against the exit background.
        # Use the tighter face core to avoid matching the fixed portal artwork.
        c = images[-1][1][1].shape[0]//2
        gray = lambda patch: cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        core = gray(images[-1][1][1][c-radius_face:c+radius_face+1,c-radius_face:c+radius_face+1])
        arrival = [cv2.minMaxLoc(cv2.matchTemplate(gray(pair[1]),core,cv2.TM_CCOEFF_NORMED))[1]
                   for _,pair in images]
        candidates = [k for k in range(1,len(arrival))
                      if arrival[k] >= .67 and arrival[k]-arrival[k-1] >= .16
                      and min(arrival[k:k+3]) >= .63 and max(arrival[k:k+8]) >= .74
                      and max(arrival[:k]) < .67]
        if not candidates:
            return None
        split = candidates[0]
    return (lo+split, dict(before_after_observation_ms=[images[0][0], images[-1][0]],
                           old_center_px=centers[0], new_center_px=centers[1],
                           **({'same_portrait_score':round(portrait_score,4)} if same_portrait else {}),
                           native_switch_score_pairs=scores.round(3).tolist()))


# Fixed one-way entrance/exit pairs in the versioned Bind overview (plot percent).
BIND_OVERVIEW = '2dca680b1a38f4a46336e4b5e6fef3b65bab7aa2b736303f4734b14d9c3b2d5d'
BIND_PORTALS = (('B Long → A Lobby', (15.66,42.89),(93.59,50.84)),
                ('A Short → B Short', (62.70,40.24),(47.81,43.58)))


def _exclusive(frame, state):
    ids = set(state['observation_ids'])
    return not any(q['player_uid'] != state['player_uid'] and
                   (ids.intersection(q.get('observation_ids') or [])
                    or appearance.named_root(q) and math.dist(q['position'],state['position']) < 2.)
                   for q in frame['players'])


def _portals(bundle, source, roots):
    frames = bundle['frames']
    if source.get('registration',{}).get('overview_sha256') != BIND_OVERVIEW:
        return
    times = [f['video_ms'] for f in frames]
    for uid, nodes in roots.items():
        for j in range(1,len(nodes)-2):
            lo, old = nodes[j]
            hi, new = nodes[j+1]
            elapsed = times[hi]-times[lo]
            if not 0 < elapsed <= 2600:
                continue
            a,b = old['position'],new['position']
            portal = next((name for name,entry,exit_xy in BIND_PORTALS
                           if math.dist(entry,a) <= 4 and math.dist(exit_xy,b) <= 4),None)
            if not portal:
                continue
            before = next(((k,p) for k,p in reversed(nodes[:j]) if times[lo]-times[k] >= 85),None)
            after = next(((k,p) for k,p in nodes[j+2:] if times[k]-times[hi] >= 85),None)
            if not before or not after:
                continue
            pre, pold = before
            post, pnew = after
            if (max(times[lo]-times[pre],times[post]-times[hi]) > 1600 or
                    math.dist(pold['position'],a) > min(6.,1.5+.012*(times[lo]-times[pre])) or
                    math.dist(pnew['position'],b) > min(6.,1.5+.012*(times[post]-times[hi]))
                    or not all(_exclusive(frames[k],p) for k,p in ((pre,pold),(lo,old),(hi,new),(post,pnew)))):
                continue
            bracket = frames[pre:post+1]
            states = [next(p for p in f['players'] if p['player_uid']==uid) for f in bracket]
            if (not all(appearance.valid(f) for f in bracket)
                    or any(v['video_ms']-u['video_ms'] > 150 for u,v in zip(bracket,bracket[1:]))
                    or any(p['life_state']=='dead' for p in states)
                    or len({p.get('life_segment_id') for p in states if p.get('life_segment_id')}) > 1):
                continue
            result = _native_change(source, frames, lo, hi, a, b, same_portrait=True,
                                    flanks=[(times[pre],pold['position']),(times[post],pnew['position'])])
            if result is None:
                continue
            i,evidence = result
            yield dict(kind='map_teleporter', portal=portal, source='registered_portal_and_native_icon_relocation',
                       verified=True, human_confirmed=False, asset_id=bundle['asset_id'],
                       round_uid=frames[i]['round_uid'], player_uid=uid, video_ms=times[i],
                       previous_video_ms=times[i-1], overview_sha256=BIND_OVERVIEW,
                       evidence_id=f"video-portal:{frames[i]['round_uid']}:{uid}:{times[i]:.6f}",
                       observation_ids=[oid for p in (pold,old,new,pnew) for oid in p['observation_ids']],
                       native_evidence=evidence)


def _portal_roots(bundle, roots, evidence):
    if not evidence:
        return roots
    by_time = {f['video_ms']:i for i,f in enumerate(bundle['frames'])}
    combined = {u:dict(pts) for u,pts in roots.items()}
    for row in evidence['frames']:
        i = by_time[row['video_ms']]
        f = bundle['frames'][i]
        if not appearance.valid(f):
            continue
        states = {p['player_uid']:p for p in f['players']}
        for uid,m in row['matches'].items():
            if (m.get('fragment') or m['similarity'] < .82 or m['identity_margin'] < .10
                    or m['location_margin'] < .10 or states[uid]['life_state']=='dead'):
                continue
            bank = evidence['exemplars'][m['exemplar']]
            if bank['uid'] != uid or len(set(bank['support'])) < 2:
                continue
            pts = combined.setdefault(uid,{})
            if i not in pts:
                pts[i] = dict(player_uid=uid, position=m['position'], observation_ids=[bank['seed_observation']],
                              portrait_video_ms=row['video_ms'])
    return {u:sorted(pts.items()) for u,pts in combined.items()}


def find(bundle, source, details, evidence=None):
    frames = bundle['frames']
    times = [f['video_ms'] for f in frames]
    roots = defaultdict(list)
    for i, f in enumerate(frames):
        if appearance.valid(f):
            for p in f['players']:
                if appearance.named_root(p):
                    roots[p['player_uid']].append((i, p))
    events = []
    casts = [*_casts(details, bundle['roster']), *_rendezvous(details, bundle['roster'])]
    for uid, ticks, slot, ability in casts:
        chamber = ability == 'rendezvous'
        window = 400 if chamber else 4200
        nodes = [(i, p) for i,p in roots[uid] if ticks[1]-1500 <= times[i] <= ticks[2]+5200]
        departure = None
        for k in range(1,len(nodes)):
            lo, old = nodes[k-1]
            hi, new = nodes[k]
            if not ticks[1]-300 <= times[hi] <= ticks[2]+window or times[hi]-times[lo] > 650:
                continue
            a, b = old['position'], new['position']
            if math.dist(a,b) < max(5.5 if chamber else 12., (.028 if chamber else .045)*(times[hi]-times[lo])):
                continue
            bracket = frames[lo:hi+1]
            states = [next(p for p in f['players'] if p['player_uid']==uid) for f in bracket]
            if (not all(appearance.valid(f) for f in bracket) or any(p['life_state']=='dead' for p in states)
                    or len({p.get('life_segment_id') for p in states if p.get('life_segment_id')}) > 1):
                continue
            def corroborates(neighbors, anchor, center):
                return any(100 <= abs(times[i]-times[anchor]) <= 700 and math.dist(p['position'],center) <= 3
                           for i,p in neighbors)
            if (not corroborates(nodes[:k-1],lo,a) or not corroborates(nodes[k+1:],hi,b)
                    or departure is not None and math.dist(b,departure) > 5):
                continue
            result = _native_change(source, frames, lo, hi, a, b)
            if result is None:
                continue
            i, evidence = result
            events.append(dict(kind='ability_displacement', ability=ability,
                source=('named_hud_charge_and_native_icon_relocation' if chamber else 'named_hud_ring_change_and_native_icon_relocation'), verified=True, human_confirmed=False,
                asset_id=bundle['asset_id'], round_uid=frames[i]['round_uid'], player_uid=uid,
                previous_video_ms=times[i-1], video_ms=times[i],
                evidence_id=f"video-{ability}:{frames[i]['round_uid']}:{uid}:{times[i]:.6f}",
                observation_ids=old['observation_ids']+new['observation_ids'], hud_slot=slot,
                hud_pts_ms=ticks, native_evidence=evidence))
            if chamber or departure is not None:
                break
            departure = a
    occupied = {(e['player_uid'], e['video_ms']) for e in events}
    if source.get('registration',{}).get('overview_sha256') == BIND_OVERVIEW:
        portal_roots = _portal_roots(bundle, roots, evidence)
        events.extend(e for e in _portals(bundle, source, portal_roots) if (e['player_uid'], e['video_ms']) not in occupied)
    return events
