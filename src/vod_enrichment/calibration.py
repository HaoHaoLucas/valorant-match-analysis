"""Reproducible broadcast-layout calibration, kept separate from validation labels."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .rings import calibrate_ring, name_template


def calibrate_overview(frame, overview_path: Path) -> dict:
    ref = cv2.imread(str(overview_path),cv2.IMREAD_UNCHANGED)
    color = ref[:,:,:3]
    white = (color.min(axis=2)>180).astype(np.uint8)*255
    if ref.shape[2] == 4:
        white[ref[:,:,3]<128]=0
    roi = frame[:500,:500]
    edges = cv2.Canny(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),50,130)
    target = cv2.GaussianBlur(edges.astype(np.float32)/255,(3,3),.65)
    best = None
    # These pilots have a north-up, square broadcast minimap. Other layouts fail closed.
    for size in range(370,451):
        template = cv2.resize(white,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        result = cv2.matchTemplate(target,template,cv2.TM_CCORR_NORMED)
        _,score,_,xy = cv2.minMaxLoc(result)
        if best is None or score>best[0]:
            best=(score,size,xy)
    score,size,(x,y)=best
    if score < .2:
        raise ValueError(f"Map overview registration is ambiguous: {score:.3f}")
    return {"rect":[x,y,size,size],"homography":[[100/size,0,-100*x/size],[0,100/size,-100*y/size],[0,0,1]],
            "template_score":score,"overview_sha256":hashlib.sha256(overview_path.read_bytes()).hexdigest(),
            "spatial_error_percent":None,"status":"candidate","method":"outline_template",
            "reason":"Template fit is not an independent spatial error measurement"}


def calibrate_slots(frame, player_ids: list[str]):
    if len(player_ids)!=10:
        raise ValueError("Ten explicitly bound player IDs required")
    result=[]
    for slot,pid in enumerate(player_ids):
        side,index=divmod(slot,5)
        config=calibrate_ring(frame,41 if side==0 else 1879,614+106*index)
        config.update(player_id=pid,name_template=name_template(frame,side,index))
        result.append(config)
    return result
