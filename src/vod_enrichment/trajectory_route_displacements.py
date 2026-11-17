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


def _native_change(source, frames, lo, hi, a, b):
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
    scores = np.array([[cv2.minMaxLoc(cv2.matchTemplate(p, template, cv2.TM_CCOEFF_NORMED))[1]
                        for p, template in zip(pair, cores)] for _, pair in images])
    if len(scores) < 2 or scores[0,0]-scores[0,1] < .10 or scores[-1,1]-scores[-1,0] < .10:
        return None
    split = int(np.argmax(np.cumsum(scores[:-1,0]-scores[:-1,1])))+1
    return (lo+split, dict(before_after_observation_ms=[images[0][0], images[-1][0]],
                           old_center_px=centers[0], new_center_px=centers[1],
                           native_switch_score_pairs=scores.round(3).tolist()))


def find(bundle, source, details):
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
    return events
