"""Read crowded portal mouths against time-separated, named portraits from the same video."""
from collections import defaultdict
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse


def _bank(bundle, source, radius, masks):
    seeds = visual.seed_centers(bundle['frames'], source['registration'], 2*radius)
    samples = []
    for t,roi in visual._crops_at(source['media_path'],source['registration']['rect'],seeds):
        for uid,x,y,oid in seeds[t]:
            patch = visual._patch(roi,x,y,radius)
            if patch is not None:
                samples.append((uid,oid,patch.copy()))
    if not samples:
        return None
    vectors = [np.stack([visual._unit_vector(p,m) for _,_,p in samples]) for m in masks]
    scores = vectors[0] @ vectors[0].T
    np.fill_diagonal(scores,-1.)
    ids = np.array([s[0] for s in samples])
    good = []
    for j,uid in enumerate(ids):
        own = np.sort(scores[j,ids==uid])
        rival = scores[j,ids!=uid]
        if len(own)>=3 and len(rival) and own[-2]>=.63 and own[-1]>max(rival)+.04:
            good.append(j)
    names = sorted(set(ids[good]))
    if len(names)<2:
        return None
    return [v[good] for v in vectors], ids[good], [samples[j][1] for j in good]


def _site_scores(roi, center, pad, radius, masks, bank):
    vectors, uids, oids = bank
    cx,cy = center
    size = radius+pad
    padded = cv2.copyMakeBorder(roi,size,size,size,size,cv2.BORDER_CONSTANT)
    tile = padded[cy:cy+2*size+1,cx:cx+2*size+1]
    windows = np.lib.stride_tricks.sliding_window_view(tile,(2*radius+1,2*radius+1),axis=(0,1)).transpose(0,1,3,4,2)
    classes = sorted(set(uids))
    grouped = [np.flatnonzero(uids==u) for u in classes]
    # Only contrast-bearing portrait interiors compete. This rejects peaks on
    # the fixed map outline next to an overlapping icon.
    inner = windows[:,:,radius-3:radius+4,radius-3:radius+4].astype(np.float32).mean(axis=-1)
    plausible = (inner.std(axis=(2,3))>=11) & (inner.mean(axis=(2,3))>=32)
    yy,xx = np.nonzero(plausible)
    if not len(xx):
        return {}
    crops = windows[yy,xx]
    scores = []
    full = None
    for m,templates in zip(masks,vectors):
        raw = np.ascontiguousarray(crops[:,m,:].reshape(len(xx),-1),dtype=np.float32)
        raw -= raw.mean(axis=1,keepdims=True)
        raw /= np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-6)
        dots = raw @ templates.T
        if full is None:
            full = dots
        pairs = [np.partition(dots[:,g],-2,axis=1)[:,-2:].mean(axis=1)
                 if len(g)>=2 else np.zeros(len(xx)) for g in grouped]
        scores.append(np.stack(pairs,axis=1))
    halves = np.sort(np.stack(scores[1:]),axis=0)[-2:].mean(axis=0)
    joint = .65*scores[0]+.35*halves
    found = {}
    for j,uid in enumerate(classes):
        n = int(np.argmax(joint[:,j]))
        score = float(joint[n,j])
        margin = score-float(np.max(np.delete(joint[n],j)))
        if score < .66 or margin < .12:
            continue
        x,y = int(cx-pad+xx[n]),int(cy-pad+yy[n])
        if not (radius<=x<roi.shape[1]-radius and radius<=y<roi.shape[0]-radius):
            continue
        donors = grouped[j][np.argsort(full[n,grouped[j]])[-2:]]
        found[uid] = dict(center_px=[x,y], score=score, margin=margin,
                          observation_ids=[oids[k] for k in donors])
    return {uid:m for uid,m in found.items() if not any(
        other!=uid and math.dist(m['center_px'],q['center_px']) < .75*radius and q['score']>=m['score']-.06
        for other,q in found.items())}


def read(bundle, source, portals, windows):
    """Return named patch readings near a crossing, separate from direct detections."""
    if not windows:
        return {}
    reg = source['registration']
    radius = round(source['avatar_diameter_px']/2)
    yy,xx = np.ogrid[-radius:radius+1,-radius:radius+1]
    disk = xx*xx+yy*yy <= (.84*radius)**2
    masks = [disk,disk & (yy<=2),disk & (xx<=2),disk & (xx>=-2),disk & (yy>=-2)]
    bank = _bank(bundle,source,radius,masks)
    if bank is None:
        return {}
    inverse = _inverse(reg['homography'])
    pad = max(radius,round(.04*max(reg['rect'][2:])))
    gates = {}
    for name,entry,exit_xy in portals:
        points = [visual.project(inverse,c) for c in (entry,exit_xy)]
        gates[name] = [(round(x-reg['rect'][0]),round(y-reg['rect'][1])) for x,y in points]
    selected = {}
    previous = {}
    for i,f in enumerate(bundle['frames']):
        if not visual.valid(f):
            continue
        t = f['video_ms']
        names = {name for name,start,stop in windows if start<=t<=stop and t-previous.get(name,-1e8)>=32}
        if names:
            previous.update(dict.fromkeys(names,t))
            selected[t] = i,names
    output = defaultdict(list)
    for t,roi in visual._crops_at(source['media_path'],reg['rect'],selected):
        i,names = selected[t]
        for name in names:
            sites = [_site_scores(roi,xy,pad,radius,masks,bank) for xy in gates[name]]
            for hits in sites:
                for m in hits.values():
                    x,y = m['center_px']
                    m['position'] = list(visual.project(reg['homography'],(x+reg['rect'][0],y+reg['rect'][1])))
            output[name].append((i,sites))
    return dict(output)
