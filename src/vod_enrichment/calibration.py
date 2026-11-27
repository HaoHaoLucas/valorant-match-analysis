"""Reproducible broadcast-layout calibration, kept separate from validation labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .rings import calibrate_ring, name_template


def calibrate_overview(frame, overview_path: Path) -> dict:
    ref = cv2.imread(str(overview_path),cv2.IMREAD_UNCHANGED)
    if ref is None or ref.ndim != 3:
        raise ValueError("Unreadable overview artwork")
    color = ref[:,:,:3]
    white = (color.min(axis=2)>180).astype(np.uint8)*255
    if ref.shape[2] == 4:
        white[ref[:,:,3]<128]=0
    # The historical preset was measured on a 1080p frame. Search at the
    # native resolution so the emitted matrix always accepts native pixels.
    scale = min(frame.shape[0] / 1080, frame.shape[1] / 1920)
    limit = max(1, round(500 * scale))
    roi = frame[:limit, :limit]
    edges = cv2.Canny(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),50,130)
    target = cv2.GaussianBlur(edges.astype(np.float32)/255,(3,3),.65)
    best = None
    # These pilots have a north-up, square broadcast minimap. Other layouts fail closed.
    for size in range(max(1, round(370 * scale)), min(*roi.shape[:2], round(450 * scale)) + 1):
        template = cv2.resize(white,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        result = cv2.matchTemplate(target,template,cv2.TM_CCORR_NORMED)
        _,score,_,xy = cv2.minMaxLoc(result)
        if best is None or score>best[0]:
            best=(score,size,xy)
    if best is None:
        raise ValueError("Frame is too small for minimap registration")
    score,size,(x,y)=best
    if score < .2:
        raise ValueError(f"Map overview registration is ambiguous: {score:.3f}")
    return {"rect":[x,y,size,size],"homography":[[100/size,0,-100*x/size],[0,100/size,-100*y/size],[0,0,1]],
            "native_size":[frame.shape[1],frame.shape[0]],"template_score":score,"overview_sha256":hashlib.sha256(overview_path.read_bytes()).hexdigest(),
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


def landmark_registration(frame, overview_path, controls):
    """Fit a similarity in native pixels and audit disjoint artwork landmarks."""
    height, width = frame.shape[:2]
    x, y, w, h = controls["rect"]
    if not all(type(v) is int for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
        raise ValueError("Landmark rect must fit the native frame")
    ids, native_points, map_points = set(), set(), set()

    def pairs(rows):
        native, artwork = [], []
        for row in rows:
            name = row["instance_id"]
            nx, ny = row["center_px"]  # crop-local, as in Stage 0 paired references
            mx, my = row["map_point"]
            if not name or name in ids or (nx, ny) in native_points or (mx, my) in map_points:
                raise ValueError("Duplicate fitting or check landmark")
            if not (0 <= nx < w and 0 <= ny < h and 0 <= mx <= 100 and 0 <= my <= 100):
                raise ValueError("Landmark outside registration")
            ids.add(name)
            native_points.add((nx, ny))
            map_points.add((mx, my))
            native.append((x + nx, y + ny))
            artwork.append((mx, my))
        pts = np.asarray(artwork, dtype=float)
        if len(pts) < 3 or np.linalg.matrix_rank(pts - pts.mean(axis=0)) < 2:
            raise ValueError("Three non-collinear landmarks required per group")
        return pts, np.asarray(native, dtype=float)

    fit, measured = pairs(controls["fit"])
    check, held_out = pairs(controls["check"])
    # Fit artwork -> native so validation errors are measured in native pixels.
    offsets = fit - fit.mean(axis=0)
    delta = measured - measured.mean(axis=0)
    norm = np.sum(offsets**2)
    a = np.sum(offsets * delta) / norm
    b = np.sum(offsets[:, 0]*delta[:, 1] - offsets[:, 1]*delta[:, 0]) / norm
    rotation_scale = np.array([[a, -b], [b, a]])
    if a*a + b*b < 1e-12:
        raise ValueError("Degenerate native landmark fit")
    shift = measured.mean(axis=0) - rotation_scale @ fit.mean(axis=0)
    inverse = np.eye(3)
    inverse[:2, :2], inverse[:2, 2] = rotation_scale, shift
    errors = np.linalg.norm(check @ rotation_scale.T + shift - held_out, axis=1)
    fit_errors = np.linalg.norm(fit @ rotation_scale.T + shift - measured, axis=1)
    p95 = float(np.percentile(errors, 95))
    if p95 > 1.0:
        raise ValueError(f"Held-out landmark P95 {p95:.2f} native px exceeds 1 px")
    return dict(rect=[x, y, w, h], homography=np.linalg.inv(inverse).tolist(),
                overview_sha256=hashlib.sha256(overview_path.read_bytes()).hexdigest(),
                native_size=[width, height], method="paired_landmark_similarity",
                status="landmark_checked", spatial_error_percent=p95 / np.hypot(a,b),
                landmark_p95_px=p95, fit_max_px=float(fit_errors.max()),
                check_errors_px={row["instance_id"]: float(error)
                                 for row, error in zip(controls["check"], errors)})


def main():
    parser = argparse.ArgumentParser(description="Register native broadcast pixels against a minimap PNG")
    parser.add_argument("--frame", required=True, type=Path)
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--landmarks", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frame = cv2.imread(str(args.frame))
    if frame is None:
        parser.error("Unreadable native frame")
    record = (landmark_registration(frame, args.overview, json.loads(args.landmarks.read_bytes()))
              if args.landmarks else calibrate_overview(frame, args.overview))
    from .store import atomic_json
    atomic_json(args.output, record)


if __name__ == "__main__":
    main()
