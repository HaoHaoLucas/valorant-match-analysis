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
                       position_evidence=[dict(video_ms=times[k],position=p['position'],observation_ids=p['observation_ids'])
                                          for k,p in ((pre,pold),(lo,old),(hi,new),(post,pnew))],
                       native_evidence=evidence)


def _continuous_players(roots, times, cut, uid):
    witnesses = []
    for other, samples in roots.items():
        if other == uid:
            continue
        before = [(k,p) for k,p in samples if 0 < times[cut]-times[k] <= 400]
        after = [(k,p) for k,p in samples if 0 < times[k]-times[cut] <= 400]
        if not before or not after:
            continue
        prev, old = before[-1]
        nxt, new = after[0]
        xy = old['position']
        if (math.dist(xy,new['position']) <= 1+.008*(times[nxt]-times[prev])
                and all(math.dist(xy,p['position']) > 3 for p in witnesses)):
            witnesses.append(dict(player_uid=other, position=xy,
                                  observation_ids=old['observation_ids']+new['observation_ids']))
    return witnesses


def _changed_pixels(old, new):
    core = old[2:-2,2:-2].astype(np.float32)
    h,w = core.shape[:2]
    return min(float(np.quantile(np.abs(core-new[y:y+h,x:x+w]).mean(axis=2),.8))
               for y in (1,2,3) for x in (1,2,3))


def _portal_departure(source, frames, lo, hi, cut, entry, exit_xy):
    registration = source['registration']
    rect = registration['rect']
    inverse = _inverse(registration['homography'])
    radius = round(.45*source['avatar_diameter_px'])
    if radius < 3:
        return None
    centers = [appearance.project(inverse,p) for p in (entry,exit_xy)]
    samples = []
    backgrounds = []
    times = [f['video_ms'] for f in frames[lo:hi+1]]
    for t,roi in appearance._crops_at(source['media_path'],rect,times):
        chips = [appearance._patch(roi,round(x-rect[0]),round(y-rect[1]),radius+3) for x,y in centers]
        if any(chip is None for chip in chips):
            return None
        samples.append((t,*chips))
        backgrounds.append(cv2.resize(roi,(32,32),interpolation=cv2.INTER_AREA))
    if [s[0] for s in samples] != times:
        return None
    gray = [cv2.cvtColor(s[1],cv2.COLOR_BGR2GRAY) for s in samples]
    face = gray[0][3:-3,3:-3]
    if face.std() < 15:
        return None
    scores = [cv2.minMaxLoc(cv2.matchTemplate(chip,face,cv2.TM_CCOEFF_NORMED))[1] for chip in gray]
    matches = []
    for j in range(2,len(samples)-2):
        # Only use a transition with a visible approach and a sustained disappearance entirely
        # within a single shot. A contrast jump on the camera cut cannot time a teleport.
        if (j-2 <= cut-lo <= j+2 or times[j+2]-times[j-2] > 150
                or min(scores[j-2:j]) < .65 or max(scores[j:j+3]) > .48
                or scores[j-1]-scores[j] < .32):
            continue
        if np.percentile(cv2.absdiff(backgrounds[j-1],backgrounds[j]),80) > 20:
            continue
        old, new = samples[j-1],samples[j]
        strengths = [_changed_pixels(a,b) for a,b in zip(old[1:],new[1:])]
        if strengths[0] >= 34 and strengths[1] >= 15:
            matches.append((lo+j,dict(departure_similarity=[round(s,3) for s in scores[j-2:j+3]],
                                      entrance_exit_change=[round(s,2) for s in strengths])))
    return matches[0] if len(matches)==1 else None


def _cut_portals(bundle, source, roots, known):
    if not source.get('avatar_diameter_px'):
        return
    frames = bundle['frames']
    times = [f['video_ms'] for f in frames]
    candidates = []
    for uid,nodes in roots.items():
        for (pre,pold),(lo,old),(hi,new),(post,pnew) in zip(nodes,nodes[1:],nodes[2:],nodes[3:]):
            if not 0 < times[hi]-times[lo] <= 2600 or max(times[lo]-times[pre],times[post]-times[hi]) > 1100:
                continue
            a,b = old['position'],new['position']
            gate = next((g for g in BIND_PORTALS if math.dist(a,g[1]) <= 4 and math.dist(b,g[2]) <= 6),None)
            if not gate or max(math.dist(a,pold['position']),math.dist(b,pnew['position'])) > 3:
                continue
            cuts = [k for k in range(pre,post+1) if not appearance.valid(frames[k])]
            if len(cuts)!=1 or not lo < cuts[0] < hi:
                continue
            cut = cuts[0]
            flags = frames[cut].get('validity',{})
            if not (flags.get('cut') and flags.get('layout_valid') and flags.get('registration_valid')):
                continue
            if (any(times[k]-times[k-1]>100 or frames[k]['round_uid']!=frames[lo]['round_uid'] for k in range(pre+1,post+1))
                    or any(e['player_uid']==uid and times[lo]-150 <= e['video_ms'] <= times[hi]+150 for e in known)):
                continue
            states = [next(p for p in f['players'] if p['player_uid']==uid) for f in frames[pre:post+1]]
            if any(s['life_state']=='dead' for s in states) or len({s['life_segment_id'] for s in states if s.get('life_segment_id')})>1:
                continue
            observers = _continuous_players(roots,times,cut,uid)
            if len(observers)<3:
                continue
            change = _portal_departure(source,frames,lo,hi,cut,a,gate[2])
            if not change:
                continue
            i,pixels = change
            if any(e.get('portal')==gate[0] and abs(e['video_ms']-times[i])<100 for e in known):
                continue
            observations = [oid for p in (pold,old,new,pnew) for oid in p['observation_ids']]
            candidates.append(dict(kind='map_teleporter',portal=gate[0],verified=True,human_confirmed=False,
                source='registered_portal_and_native_icon_relocation',asset_id=bundle['asset_id'],
                previous_video_ms=times[i-1],video_ms=times[i],player_uid=uid,round_uid=frames[i]['round_uid'],
                overview_sha256=BIND_OVERVIEW,evidence_id=f"video-portal-mouth:{frames[i]['round_uid']}:{uid}:{times[i]:.6f}",
                observation_ids=observations,position_evidence=[
                    dict(video_ms=times[i-1],position=a,observation_ids=old['observation_ids'],
                         method='portal_departure_match',named_observation_ms=times[lo]),
                    dict(video_ms=times[i],position=list(gate[2]),observation_ids=new['observation_ids'],
                         method='registered_portal_arrival',named_observation_ms=times[hi])],
                native_evidence=dict(**pixels,method='portal_mouth_change',cut_ms=times[cut],
                                     named_bracket_ms=[times[k] for k in (pre,lo,hi,post)],continuous_players=observers)))
    for e in candidates:
        if not any(q is not e and q['portal']==e['portal'] and abs(q['video_ms']-e['video_ms'])<100 for q in candidates):
            yield e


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


def _pixel_step(source, frames, lo, hi, position_a, position_b):
    reg = source['registration']
    inverse = _inverse(reg['homography'])
    centers = []
    for xy in (position_a,position_b):
        x,y = appearance.project(inverse,xy)
        centers.append((round(x-reg['rect'][0]),round(y-reg['rect'][1])))
    radius = max(3,round(source['avatar_diameter_px']*.42))
    previous = None
    strengths = []
    for t,roi in appearance._crops_at(source['media_path'],reg['rect'],[f['video_ms'] for f in frames[lo:hi+1]]):
        patches = [appearance._patch(roi,x,y,radius+1) for x,y in centers]
        if any(p is None for p in patches):
            return None
        if previous is not None:
            pair = []
            for old,new in zip(previous,patches):
                # Absorb one pixel of ordinary motion or broadcast jitter.
                core = old[1:-1,1:-1]
                diffs = [np.abs(core.astype(float)-new[dy:dy+len(core),dx:dx+len(core)]).mean(axis=2)
                         for dx in range(3) for dy in range(3)]
                pair.append(min(float(np.quantile(v,.80)) for v in diffs))
            strengths.append(pair)
        previous = [p.copy() for p in patches]
    if not strengths:
        return None
    best = np.min(strengths,axis=1)
    i = int(best.argmax())
    background = np.delete(best,i)
    if best[i]<10 or len(background) and best[i]<max(1.5*np.median(background),3+np.max(background)):
        return None
    return lo+1+i,dict(before_after_observation_ms=[frames[lo]['video_ms'],frames[hi]['video_ms']],
                       simultaneous_change_strength=[round(v,2) for v in strengths[i]])


def _group_portals(bundle, source, roots, initial, readings):
    frames = bundle['frames']
    times = [f['video_ms'] for f in frames]
    teams = {p['player_uid']:p['team_uid'] for p in bundle['roster']}
    existing = list(initial)
    for name,sequence in readings.items():
        for uid,nodes in roots.items():
            for j in range(2,len(sequence)-2):
                hi,ends = sequence[j]
                t = times[hi]
                new = ends[1].get(uid)
                if not new or uid in ends[0] or new['margin'] < .12:
                    continue
                peers = [e for e in initial if e['portal']==name and abs(e['video_ms']-t)<=1600
                         and teams[e['player_uid']]==teams[uid] and e['player_uid']!=uid]
                if not peers or any(e['player_uid']==uid and e['portal']==name and abs(e['video_ms']-t)<2500 for e in existing):
                    continue
                before = [(i,z) for i,z in sequence[max(0,j-20):j] if 0<t-times[i]<=650]
                after = [(i,z) for i,z in sequence[j:j+13] if 0<=times[i]-t<=420]
                source_hits = [(i,z[0][uid]) for i,z in before if uid in z[0]]
                if source_hits:
                    # A front teammate may hide most of the departing portrait.
                    # Keep the last gallery reading and add distinct, nearby direct
                    # readings of the same UID in the preceding approach.
                    last_i,last_hit = source_hits[-1]
                    by_frame = dict(source_hits)
                    for k,p in nodes:
                        if (0<=times[last_i]-times[k]<=650 and math.dist(p['position'],last_hit['position'])<2.5
                                and _exclusive(frames[k],p)):
                            by_frame.setdefault(k,p)
                    source_hits = sorted(by_frame.items())
                arrivals = [(i,z[1][uid]) for i,z in after if uid in z[1]]
                if (len(source_hits)<3 or len(arrivals)<3 or any(uid in z[1] for i,z in before)
                        or times[source_hits[-1][0]]-times[source_hits[0][0]]<60
                        or times[arrivals[-1][0]]-t<60 or max(m['score'] for _,m in arrivals)<.72):
                    continue
                lo,old = source_hits[-1]
                if t-times[lo]>500 or any(math.dist(m['position'],new['position'])>2.2 for _,m in arrivals):
                    continue
                interval = frames[lo:arrivals[-1][0]+1]
                states = [next(p for p in f['players'] if p['player_uid']==uid) for f in interval]
                if (not all(appearance.valid(f) for f in interval) or any(p['life_state']=='dead' for p in states)
                        or any(v['video_ms']-u['video_ms']>100 for u,v in zip(interval,interval[1:]))
                        or len({p.get('life_segment_id') for p in states if p.get('life_segment_id')})>1):
                    continue
                # An actual named observation must put this player on the corresponding side.
                named = [(i,p) for i,p in nodes if 0<=times[lo]-times[i]<=4500 and math.dist(p['position'],old['position'])<min(9.,3.+.004*(times[lo]-times[i]))
                         or 0<=times[i]-t<=4500 and math.dist(p['position'],new['position'])<min(9.,3.+.004*(times[i]-t))]
                if not named:
                    continue
                result = _pixel_step(source,frames,lo,hi,old['position'],new['position'])
                if result is None:
                    continue
                i,pixels = result
                if any(e['portal']==name and abs(e['video_ms']-times[i])<1 for e in existing):
                    continue
                evt = dict(kind='map_teleporter',portal=name,source='registered_portal_and_native_icon_relocation',
                           verified=True,human_confirmed=False,asset_id=bundle['asset_id'],round_uid=frames[i]['round_uid'],
                           player_uid=uid,previous_video_ms=times[i-1],video_ms=times[i],
                           overview_sha256=BIND_OVERVIEW,evidence_id=f"video-portal-group:{frames[i]['round_uid']}:{uid}:{times[i]:.6f}",
                           observation_ids=sorted({oid for _,p in named for oid in p['observation_ids']}),
                           position_evidence=[dict(video_ms=times[k],position=m['position'],observation_ids=m['observation_ids'])
                                              for k,m in (*source_hits,*arrivals)],
                           native_evidence=dict(**pixels,method='overlapping_portal_portraits',neighbors=[e['evidence_id'] for e in peers],
                               entry=[old['score'],old['margin']],exit=[new['score'],new['margin']],
                               exemplar_observations=sorted(set(old['observation_ids']+new['observation_ids']))))
                existing.append(evt)
                yield evt


def _semantic_return(source, frames, lo, hi, positions, victim_color, reader):
    """Check crowded endpoints against fresh native agent and team readings."""
    change = _native_change(source, frames, lo, hi, *positions)
    if not change:
        return None
    i, pixels = change
    if i - lo < 2 or hi - i < 1:
        return None
    centers = [pixels['old_center_px'], pixels['new_center_px']]
    diameter = source['avatar_diameter_px']
    samples = {frames[k]['video_ms']: side for side, indices in enumerate(((lo, lo+1), (hi-1, hi)))
               for k in indices}
    votes = []
    for t, roi in appearance._crops_at(source['media_path'], source['registration']['rect'], samples):
        side = samples[t]
        rows = reader().read(roi, diameter)
        faces = [r for r in rows if r.get('agent') == 'phoenix' and r['score'] >= .90
                 and r['color_score'] >= .90 and math.dist(r['center'], centers[side]) <= diameter * .45]
        if len(faces) != 1 or faces[0]['color'] != victim_color:
            return None
        face = faces[0]
        if any(r.get('agent') == 'phoenix' and r['score'] >= .65 and r['color'] == face['color']
               and math.dist(r['center'], centers[1-side]) <= diameter * .45 for r in rows):
            return None
        votes.append(dict(video_ms=t, side=side, center_px=face['center'], color=face['color'],
                          agent_score=float(face['score']), color_score=float(face['color_score'])))
    if len(votes) != 4:
        return None
    pixels['endpoint_portraits'] = votes
    return i, pixels


def _phoenix_returns(bundle, source, roots, banners, portrait_manifest):
    """Time a special-body return from the actual disappearance and arrival."""
    frames = bundle['frames']
    registration = source.get('registration') or {}
    diameter = source.get('avatar_diameter_px') or 0
    if not banners or not registration.get('rect') or not registration.get('homography') or diameter <= 0:
        return
    inverse = _inverse(registration['homography'])
    phoenix = {p['player_uid'] for p in bundle['roster'] if p.get('agent') == 'phoenix'}
    model = None

    def reader():
        nonlocal model
        if model is None:
            from .trajectory_route_camera_portraits import CameraPortraits
            model = CameraPortraits(portrait_manifest)
        return model

    for banner in banners:
        uid = banner['player_uid']
        readings = [r for r in banner['readings'] if r['player_uid'] == uid and r.get('victim_status_badge')]
        if uid not in phoenix or len({r['video_ms'] for r in readings}) < 2:
            continue
        onset = banner['video_ms']
        colors = {r.get('color') for r in readings}
        victim_color = next(iter(colors)) if len(colors) == 1 else None
        nodes = [(i, p) for i, p in roots[uid] if onset - 650 <= frames[i]['video_ms'] <= onset + 2200]
        matches = []
        for (lo, old), (hi, new) in zip(nodes, nodes[1:]):
            ta, tb = frames[lo]['video_ms'], frames[hi]['video_ms']
            if tb < onset or tb - ta > 650 or not (_exclusive(frames[lo], old) and _exclusive(frames[hi], new)):
                continue
            endpoints = [appearance.project(inverse, p['position']) for p in (old, new)]
            if math.dist(*endpoints) < diameter or set(old['observation_ids']) & set(new['observation_ids']):
                continue
            bracket = frames[lo:hi+1]
            states = [next(p for p in f['players'] if p['player_uid'] == uid) for f in bracket]
            if (any(not appearance.valid(f) or f['round_uid'] != frames[lo]['round_uid'] for f in bracket)
                    or any(p['life_state'] == 'dead' for p in states)
                    or len({p['life_segment_id'] for p in states if p.get('life_segment_id')}) > 1
                    or any(not 0 < b['video_ms'] - a['video_ms'] <= 100 for a, b in zip(bracket, bracket[1:]))):
                continue
            change = _native_change(source, frames, lo, hi, old['position'], new['position'], same_portrait=True)
            if not change and portrait_manifest and victim_color in ('red', 'teal'):
                change = _semantic_return(source, frames, lo, hi, (old['position'], new['position']), victim_color, reader)
            if not change:
                continue
            i, pixels = change
            off = i - lo
            scores = pixels['native_switch_score_pairs']
            # Insist that both endpoint textures switch across the same native
            # frame and persist on either side, even when a teammate is nearby.
            if (off < 2 or len(scores) - off < 2
                    or min(a-b for a,b in scores[off-2:off]) < .25
                    or min(b-a for a,b in scores[off:off+2]) < .25
                    or not onset <= frames[i]['video_ms'] <= min(onset + 1600, banner['last_seen_ms'])):
                continue
            t = frames[i]['video_ms']
            matches.append(dict(kind='ability_displacement', ability='run-it-back',
                                source='named_phoenix_badge_and_native_icon_relocation',
                                verified=True, human_confirmed=False, asset_id=bundle['asset_id'],
                                round_uid=frames[i]['round_uid'], player_uid=uid,
                                previous_video_ms=frames[i-1]['video_ms'], video_ms=t,
                                evidence_id=f"video-run-it-back:{frames[i]['round_uid']}:{uid}:{t:.6f}",
                                observation_ids=old['observation_ids'] + new['observation_ids'],
                                badge_readings=readings, native_evidence=pixels))
        if len(matches) == 1:
            yield matches[0]


def _extended_omen_switch(times, split, pixels):
    """Require sustained, opposite changes at both registered sites on the same frame."""
    scores = np.asarray(pixels['native_switch_score_pairs'])
    if not 0 < split < len(times) or len(times) != len(scores):
        return False
    if any(b-a > 85 for a, b in zip(times, times[1:])):
        return False
    before = scores[(np.asarray(times) >= times[split]-140) & (np.asarray(times) < times[split])]
    after = scores[(np.asarray(times) >= times[split]) & (np.asarray(times) <= times[split]+140)]
    if len(before) < 3 or len(after) < 3:
        return False
    return bool(before[:, 0].min() >= .78 and before[:, 0].min()-after[:, 0].max() >= .35
                and after[:, 1].min()-before[:, 1].max() >= .15
                and scores[-1, 1] >= .78)


def find(bundle, source, details, evidence=None, *, special_banners=(), portrait_manifest=None, portal_readings=None):
    frames = bundle['frames']
    times = [f['video_ms'] for f in frames]
    roots = defaultdict(list)
    for i, f in enumerate(frames):
        if appearance.valid(f):
            for p in f['players']:
                if appearance.named_root(p):
                    roots[p['player_uid']].append((i, p))
    events = list(_phoenix_returns(bundle, source, roots, special_banners, portrait_manifest))
    casts = [*_casts(details, bundle['roster']), *_rendezvous(details, bundle['roster'])]
    for uid, ticks, slot, ability in casts:
        chamber = ability == 'rendezvous'
        window = 400 if chamber else 4200
        nodes = [(i, p) for i,p in roots[uid] if ticks[1]-1500 <= times[i] <= ticks[2]+5200]
        departure = None
        for k in range(1,len(nodes)):
            lo, old = nodes[k-1]
            hi, new = nodes[k]
            duration = times[hi]-times[lo]
            if not ticks[1]-300 <= times[hi] <= ticks[2]+window or duration > (650 if chamber else 1250):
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
            i, pixels = result
            if duration > 650:
                if not _extended_omen_switch(times[lo:hi+1], i-lo, pixels):
                    continue
                pixels['extended_bracket_ms'] = duration
            events.append(dict(kind='ability_displacement', ability=ability,
                source=('named_hud_charge_and_native_icon_relocation' if chamber else 'named_hud_ring_change_and_native_icon_relocation'), verified=True, human_confirmed=False,
                asset_id=bundle['asset_id'], round_uid=frames[i]['round_uid'], player_uid=uid,
                previous_video_ms=times[i-1], video_ms=times[i],
                evidence_id=f"video-{ability}:{frames[i]['round_uid']}:{uid}:{times[i]:.6f}",
                observation_ids=old['observation_ids']+new['observation_ids'], hud_slot=slot,
                hud_pts_ms=ticks, native_evidence=pixels))
            if chamber or departure is not None:
                break
            departure = a
    occupied = {(e['player_uid'], e['video_ms']) for e in events}
    if source.get('registration',{}).get('overview_sha256') == BIND_OVERVIEW:
        portal_roots = _portal_roots(bundle, roots, evidence)
        first = list(_portals(bundle, source, portal_roots))
        if first and evidence:
            from . import trajectory_route_portal_gallery
            windows = [(e['portal'],e['video_ms']-1600,e['video_ms']+1600) for e in first]
            gallery = trajectory_route_portal_gallery.read(bundle,source,BIND_PORTALS,windows)
            if portal_readings is not None:
                portal_readings.update(gallery)
            first += list(_group_portals(bundle, source, roots, first, gallery))
        first.extend(_cut_portals(bundle, source, roots, [*events,*first]))
        events.extend(e for e in first if (e['player_uid'], e['video_ms']) not in occupied)
    return events
