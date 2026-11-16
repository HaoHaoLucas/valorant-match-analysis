"""Opt-in hollow-centre check for additional low-saturation Omen candidates.

Original candidates always survive. This module assigns neither owner nor time.
"""
from __future__ import annotations

import cv2
import numpy as np

VERSION = 'omen-ring-hollow-centre-2'


def features(roi, hit):
    x, y = int(round(hit['x'])), int(round(hit['y']))
    patch = roi[y-8:y+9, x-8:x+9]
    if patch.shape[:2] != (17, 17):
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    yy, xx = np.ogrid[-8:9, -8:9]
    rr = xx*xx + yy*yy
    core = rr <= 9
    ring = (rr >= 25) & (rr <= 49)
    teal = (h >= 72) & (h <= 100) & (s >= 30) & (v >= 85)
    return {
        'core_teal_fraction': float(teal[core].mean()),
        'hollow_contrast': float(np.median(v[ring])) - float(np.median(v[core])),
        'ring_teal_fraction': float(teal[ring].mean()),
    }


def accepted(metrics, *, min_ring_fraction, min_hollow_contrast):
    return metrics is not None and (metrics['ring_teal_fraction'] >= min_ring_fraction
        and metrics['hollow_contrast'] >= min_hollow_contrast)


def candidates(roi, template, min_score=.61, *, min_ring_fraction, min_hollow_contrast):
    from .omen_flight import candidates as detect
    out = []
    for hit in detect(roi, template, min_score, teal_saturation_min=30):
        if hit['detector_branch'] == 'original':
            out.append(hit)
            continue
        metrics = features(roi, hit)
        if accepted(metrics, min_ring_fraction=min_ring_fraction, min_hollow_contrast=min_hollow_contrast):
            out.append({**hit, 'shape_version': VERSION, 'shape': metrics})
    return out
