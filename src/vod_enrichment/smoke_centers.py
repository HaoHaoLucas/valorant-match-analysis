"""Unseeded minimap disc centers. No cast, path, or duration inputs.

Radii are internal search parameters, never published as measured contours.
Thresholds are development parameters for the 270 broadcast at native scale.
"""
from __future__ import annotations
import math
import cv2
import numpy as np

VERSION = 'grey-center-3'


def detect(roi, static_edges=None):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Gradients propose circles anywhere in the minimap, including partial arcs.
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 10,
                              param1=45, param2=14, minRadius=9, maxRadius=17)
    if circles is None:
        return []
    hits = measure(roi, circles[0], static_edges)
    # Nonmax suppression within one frame; overlaps remain a single unresolved
    # observation rather than two identified smokes with one estimated center.
    kept=[]
    for hit in sorted(hits,key=lambda a:-a['score']):
        if not any(math.dist((hit['x'],hit['y']),(b['x'],b['y']))<9 for b in kept):
            kept.append(hit)
    return kept


def measure(roi, circles, static_edges=None):
    """Check actual pixels at proposed circles, including prior-frame proposals.

    A previous center only proposes a location: it must pass the same fill,
    portrait exclusion and distributed-arc evidence as a new Hough proposal.
    This does not infer presence from an expected smoke duration.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    angles = np.arange(72)*np.pi/36
    hits = []
    for cx, cy, radius in circles:
        if min(cx, cy)<20 or cx+20>=gray.shape[1] or cy+20>=gray.shape[0]:
            continue
        # Only the small disc interior is needed. Allocating a full minimap
        # mask for every temporal proposal made dense tracking needlessly slow.
        size=radius*.62
        x0,x1=int(math.floor(cx-size)),int(math.ceil(cx+size))+1
        y0,y1=int(math.floor(cy-size)),int(math.ceil(cy+size))+1
        yy,xx=np.ogrid[y0:y1,x0:x1]
        core = (xx-cx)**2+(yy-cy)**2 < size**2
        values = gray[y0:y1,x0:x1][core].astype(float)
        saturation=hsv[y0:y1,x0:x1,1][core]
        # Portraits have colour and high-frequency internal detail. Background
        # changes alone do not meet the filled-disc AND distributed-arc gates.
        if np.median(saturation)>55 or np.mean(saturation>85)>.24:
            continue
        if np.mean(values>155)>.12 or np.percentile(values,80)-np.percentile(values,20)>24:
            continue
        radii = radius+np.array([-2, 2])[:,None]
        px = np.rint(cx+radii*np.cos(angles)).astype(int)
        py = np.rint(cy+radii*np.sin(angles)).astype(int)
        valid = ((hsv[:,:,1][py,px]<85)&(gray[py,px]<170)).all(axis=0)
        delta = gray[py[1],px[1]].astype(float)-gray[py[0],px[0]].astype(float)
        support = (delta>7)&valid
        if static_edges is not None:
            ex=np.rint(cx+radius*np.cos(angles)).astype(int)
            ey=np.rint(cy+radius*np.sin(angles)).astype(int)
            # A mapped wall corner/arc cannot itself supply smoke evidence.
            novel=support & ~static_edges[ey,ex]
            if novel.sum()<18 or novel.sum()<support.sum()*.45:
                continue
        sectors = int((support.reshape(8,9).mean(axis=1)>=.45).sum())
        if support.mean()<.45 or sectors<5 or np.median(delta[valid])<7:
            continue
        hits.append({'x':float(cx),'y':float(cy),'colour':'grey',
                     'score':float(support.mean()),'arc_sectors':sectors,
                     'core_level':float(np.median(values)),
                     'radius_internal_px':float(radius)})
    return hits


def temporal_measure(images, point, static_edges=None):
    """Use >=3 recent frames to recover an occluded disc, with current evidence.

    Coloured/bright portrait pixels are excluded before the temporal median.
    Current-frame core and >=3 arc sectors must still support the proposal;
    an old disc in the median cannot resurrect a currently empty location.
    """
    if len(images) < 3:
        return []
    cx, cy = int(round(point['x'])), int(round(point['y']))
    if min(cx, cy) < 24 or cy+25 > images[-1].shape[0] or cx+25 > images[-1].shape[1]:
        return []
    patches = np.asarray([im[cy-24:cy+25, cx-24:cx+25] for im in images])
    masks = []
    for patch in patches:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        masks.append((hsv[:, :, 1] < 85) & (hsv[:, :, 2] < 170))
    masks = np.asarray(masks)
    values = patches.astype(float)
    values[~masks] = np.nan
    # Empty pixels are filled with background, never evidence for a smoke.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        merged = np.nanmedian(values, axis=0)
    merged = np.nan_to_num(merged, nan=200).astype(np.uint8)
    merged[masks.sum(axis=0) < 3] = 200
    static = static_edges[cy-24:cy+25, cx-24:cx+25] if static_edges is not None else None
    hits = measure(merged, [(24, 24, r) for r in range(9, 18)], static)
    current = cv2.cvtColor(patches[-1], cv2.COLOR_BGR2GRAY).astype(float)
    yy, xx = np.ogrid[:49, :49]
    angles = np.arange(72)*np.pi/36
    kept = []
    for hit in hits:
        r = hit['radius_internal_px']
        core = (xx-24)**2+(yy-24)**2 < (.62*r)**2
        valid_core = core & masks[-1]
        if valid_core.sum() < .4*core.sum():
            continue
        if abs(np.median(current[valid_core])-hit['core_level']) > 12:
            continue
        radii = r+np.array([-2, 2])[:, None]
        px = np.rint(24+radii*np.cos(angles)).astype(int)
        py = np.rint(24+radii*np.sin(angles)).astype(int)
        support = ((current[py[1], px[1]]-current[py[0], px[0]]) > 7) & masks[-1][py, px].all(axis=0)
        if static is not None:
            ex = np.rint(24+r*np.cos(angles)).astype(int)
            ey = np.rint(24+r*np.sin(angles)).astype(int)
            support &= ~static[ey, ex]
        if support.sum() >= 18 and (support.reshape(8, 9).mean(axis=1) >= .45).sum() >= 3:
            kept.append(hit | {'x': float(cx), 'y': float(cy), 'proposal_basis': 'multi_frame_pixels'})
    return kept
