"""Segmented ultimate rings in the 2026 Americas 1080p broadcast layout.

Every output remains a candidate until checked against independent annotations.
An absent/ambiguous ring returns None, never zero.
"""
from __future__ import annotations

import cv2
import numpy as np


def annulus(gray, cx, cy, radius, angles):
    angles = np.asarray(angles)
    x = (cx + radius * np.sin(angles)).astype(np.float32).reshape(1, -1)
    y = (cy - radius * np.cos(angles)).astype(np.float32).reshape(1, -1)
    return cv2.remap(gray, x, y, cv2.INTER_LINEAR).ravel().astype(float)


def calibrate_ring(frame, cx: float, cy: float) -> dict:
    """Fit an empty first-round ring, including the visually observed denominator."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    angles = np.arange(720) * (2*np.pi/720)
    best = None
    for x in np.arange(cx-1.5, cx+1.6, .5):
        for y in np.arange(cy-1.5, cy+1.6, .5):
            for radius in np.arange(20, 21.1, .5):
                values = annulus(gray, x, y, radius, angles)
                spectrum = np.abs(np.fft.rfft(values-values.mean()))
                n = int(np.argmax(spectrum[6:13])) + 6
                strength = float(spectrum[n] / (np.linalg.norm(spectrum[2:20])+1e-6))
                if best is None or strength > best[0]:
                    best = (strength, x, y, radius, n, values)
    strength, x, y, radius, n, values = best
    if strength < .55:
        raise ValueError(f"No readable empty ring at {cx}, {cy}: {strength:.3f}")
    # Empty segments are dark; find the periodic segment centers without relying on hero names.
    pitch = 2*np.pi/n
    phases = np.linspace(.15*pitch, .85*pitch, 80)
    phase = min(phases, key=lambda p: float(annulus(gray,x,y,radius,p+np.arange(n)*pitch).mean()))
    return {"cx":float(x), "cy":float(y), "radius":float(radius), "required":n,
            "phase":float(phase), "calibration_score":strength}


def text_mask(frame, rect):
    x,y,w,h = rect
    roi = frame[y:y+h,x:x+w]
    # White name lettering remains stable on the highlighted observer card.
    return ((roi.min(axis=2)>170) & ((roi.max(axis=2).astype(int)-roi.min(axis=2))<55)).astype(np.uint8)


def name_template(frame, side, index) -> dict:
    rect = [83, 556+106*index, 150, 28] if side == 0 else [1670,556+106*index,166,28]
    mask = text_mask(frame,rect)
    return {"rect":rect, "shape":list(mask.shape), "white_pixels":np.flatnonzero(mask).tolist()}


def name_visible(frame, template) -> bool:
    mask = text_mask(frame,template["rect"])
    ref = np.zeros(template["shape"],np.uint8)
    ref.flat[template["white_pixels"]] = 1
    # Small codec changes are allowed, but switched/reordered HUD slots are rejected.
    intersection = int((mask & ref).sum())
    return intersection / max(1,int(ref.sum())) > .65 and intersection / max(1,int(mask.sum())) > .5


def read_ring(frame, config, *, check_name=True):
    if check_name and config.get("name_template") and not name_visible(frame,config["name_template"]):
        return None
    gray = cv2.cvtColor(frame[max(0,int(config['cy'])-25):int(config['cy'])+26,
                                  max(0,int(config['cx'])-25):int(config['cx'])+26],cv2.COLOR_BGR2GRAY)
    cx = config['cx']-max(0,int(config['cx'])-25)
    cy = config['cy']-max(0,int(config['cy'])-25)
    n, radius = config['required'],config['radius']
    icon = gray[16:35,16:35]
    if (icon>150).sum() < 12:
        return None
    continuous = [float((annulus(gray,cx,cy,r,np.arange(180)*np.pi/90)>170).mean()) for r in (20,21)]
    if min(continuous) > .88:
        return {"points":n,"required":n,"ready":True,"active":None,"score":.9}
    angles = config['phase']+np.arange(n)*2*np.pi/n
    samples = np.stack([annulus(gray,cx,cy,radius+dr,angles+da*2*np.pi/n)
                        for dr in (-.35,0,.35) for da in (-.10,0,.10)])
    medians = np.median(samples,axis=0)
    lit, unlit = medians >= 150, medians <= 65
    if not np.all(lit | unlit):
        return None
    # Rings fill clockwise. Reject isolated bright background pixels or effects.
    if any(lit[i] and not lit[i-1] for i in range(1,n)):
        return None
    if not lit.any():
        values=annulus(gray,cx,cy,radius,np.arange(360)*np.pi/180)
        spectrum=np.abs(np.fft.rfft(values-values.mean()))
        # A dead card can keep the ultimate icon but remove its surrounding meter.
        if values.std()<4 or spectrum[n]/(np.linalg.norm(spectrum[2:20])+1e-6)<.45:
            return None
    # Ult icon must still be visible; dead/hidden cards are not a zero observation.
    margin = np.where(lit,medians-150,65-medians)
    return {"points":int(lit.sum()),"required":n,"ready":bool(lit.all()),"active":None,
            "score":float(min(.95,.6+margin.min()/100))}
