"""Trace native icon texture from named measurements on both sides of an overlap."""
from collections import Counter
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse


def _advance(tracks, before, after, elapsed, source, surface):
    if not tracks:
        return {}
    # Round-trip consistency and rigid local displacement reject lost features.
    origins = np.concatenate([z['points'] for z in tracks.values()]).astype(np.float32).reshape(-1,1,2)
    options = dict(winSize=(11,11), maxLevel=2)
    dest, ok, error = cv2.calcOpticalFlowPyrLK(before, after, origins, None, **options)
    reverse, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, dest, None, **options)
    valid = (ok[:,0] > 0) & (reverse_ok[:,0] > 0) & (error[:,0] < 22)
    valid &= np.linalg.norm((reverse-origins)[:,0], axis=1) < .85
    movement = (dest-origins)[:,0]
    x,y,_,_ = source['registration']['rect']
    output = {}
    start = 0
    for uid, track in tracks.items():
        part = slice(start,start+len(track['points']))
        start = part.stop
        mask = valid[part].copy()
        if mask.sum() < 4:
            continue
        delta = movement[part]
        mask &= np.linalg.norm(delta-np.median(delta[mask],axis=0),axis=1) < 1.3
        if mask.sum() < 4:
            continue
        center = track['center'] + np.median(delta[mask],axis=0)
        xy = visual.project(source['registration']['homography'], (x+center[0],y+center[1]))
        if (not all(0 <= v <= 100 for v in xy) or math.dist(track['position'],xy) > .024*elapsed+.25
                or surface is not None and surface.distance_at(xy) > 1.5):
            continue
        output[uid] = {**track, 'center':center, 'position':xy, 'points':dest[part][mask,0]}
    return output


def _sweep(records, source, surface):
    reg = source['registration']
    inverse = _inverse(reg['homography'])
    origin = np.asarray(reg['rect'][:2])
    scale = source['avatar_diameter_px']/18
    offsets = np.asarray([(dx,dy) for dx in (-4,-2,0,2,4) for dy in (-4,-2,0,2,4)
                          if dx*dx+dy*dy <= 20])*scale
    traces, tracks = {}, {}
    prev = None
    for t, gray, scopes, roots in records:
        if prev is not None and abs(t-prev[0]) <= 300:
            allowed = {u:z for u,z in tracks.items() if scopes[u] >= 0 and scopes[u] == prev[2][u]
                       and abs(t-z['seed_pts']) <= 3000}
            tracks = _advance(allowed,prev[1],gray,abs(t-prev[0]),source,surface)
            for u,z in tracks.items():
                traces[t,u] = dict(position=z['position'],seed_pts=z['seed_pts'],
                                   root=z['root'],features=len(z['points']))
        else:
            tracks = {}
        for uid,p in roots.items():
            center = np.asarray(visual.project(inverse,p['position']))-origin
            tracks[uid] = dict(center=center,points=center+offsets,position=p['position'],
                               seed_pts=t,root=p['observation_ids'][0])
        prev = t,gray,scopes
    return traces


def _fuse(t, forward, backward):
    if forward and backward and math.dist(forward['position'],backward['position']) <= 1.5:
        blend = (t-forward['seed_pts'])/(backward['seed_pts']-forward['seed_pts'])
        xy = [a+(b-a)*blend for a,b in zip(forward['position'],backward['position'])]
        supports = [forward,backward]
    else:
        if forward and backward:
            distances = sorted(abs(t-q['seed_pts']) for q in (forward,backward))
            if distances[0]*2 >= distances[1]:
                return None
        supports = [min((q for q in (forward,backward) if q is not None),
                        key=lambda q:abs(q['seed_pts']-t), default=None)]
        reading = supports[0]
        if reading is None or abs(reading['seed_pts']-t) > 1200 or reading['features'] < 8:
            return None
        xy = reading['position']
    return dict(position=xy, observation_ids=[q['root'] for q in supports],
                seed_pts_ms=[q['seed_pts'] for q in supports], bidirectional=len(supports)==2)


def search(bundle, source, surface, events):
    from .trajectory_routes import _intervals, transition_indices
    frames = bundle['frames']
    uids = [p['player_uid'] for p in bundle['roster']]
    scopes = {u:np.full(len(frames),-1,int) for u in uids}
    transitions = transition_indices(bundle,events)
    by_uid = {u:[] for u in uids}
    for f in frames:
        for p in f['players']:
            by_uid[p['player_uid']].append(p)
    for u in uids:
        for scope,(lo,hi) in enumerate(_intervals(frames,by_uid[u],transitions[u])):
            scopes[u][lo:hi] = scope
    selected = {}
    for i,f in enumerate(frames):
        if not visual.valid(f):
            continue
        roots = [p for p in f['players'] if visual.named_root(p) and scopes[p['player_uid']][i] >= 0]
        owners = Counter(d for p in roots for d in set(p['observation_ids']))
        exclusive = {p['player_uid']:p for p in roots if all(owners[d]==1 for d in p['observation_ids'])}
        t = f['video_ms']
        if exclusive or not selected or t-next(reversed(selected)) >= 90:
            selected[t] = ({u:scopes[u][i] for u in uids},exclusive)
    if not any(roots for _,roots in selected.values()):
        return []
    records = [(t,cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),*selected[t])
               for t,roi in visual._crops_at(source['media_path'],source['registration']['rect'],selected)]
    forward = _sweep(records,source,surface)
    backward = _sweep(reversed(records),source,surface)
    output = []
    for t,_,scopes,roots in records:
        matches = {}
        for uid in uids:
            if uid in roots or scopes[uid] < 0:
                continue
            match = _fuse(t,forward.get((t,uid)),backward.get((t,uid)))
            if match is not None:
                matches[uid] = match
        if matches:
            output.append(dict(video_ms=t,matches=matches))
    return output
