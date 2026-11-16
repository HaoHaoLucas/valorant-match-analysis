"""Layout-specific visual candidates; no generic model accuracy claims."""
from __future__ import annotations

import hashlib
import re

import cv2
import numpy as np


def crop(frame, rect):
    x, y, w, h = map(int, rect)
    if min(x,y) < 0 or min(w,h) <= 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
        raise ValueError("ROI outside native video frame")
    return frame[y:y+h, x:x+w]


def parse_points(text: str) -> tuple[int, int] | None:
    # Deliberately do not guess O -> 0 / S -> 5: ambiguous OCR goes to review.
    match = re.fullmatch(r"\s*(\d{1,2})\s*[/／]\s*(\d{1,2})\s*", text)
    if not match:
        return None
    points, required = map(int, match.groups())
    return (points, required) if 1 <= required <= 30 and 0 <= points <= required else None


class PointReader:
    def __init__(self):
        self.engine = None
        self.cache: dict[str, tuple[int, int, float] | None] = {}

    def read(self, image) -> tuple[int, int, float] | None:
        key = hashlib.sha256(image.tobytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.engine is None:
            from paddleocr import PaddleOCR
            self.engine = PaddleOCR(lang="en", device="cpu", enable_mkldnn=False, use_doc_orientation_classify=False,
                                    use_doc_unwarping=False, use_textline_orientation=False)
        # Ordinary resampling helps OCR of small HUD digits, but is not new visual evidence.
        enlarged = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        values = list(self.engine.predict(enlarged))
        result = None
        for value in values:
            data = value.json
            if callable(data):
                data = data()
            if isinstance(data, str):
                import json
                data = json.loads(data)
            data = data.get("res", data)
            texts, scores = data.get("rec_texts", []), data.get("rec_scores", [])
            candidates = [(str(t),float(s)) for t,s in zip(texts,scores)]
            if texts:
                candidates.append(("".join(texts),min(map(float,scores),default=0)))
            for text, score in candidates:
                points = parse_points(text)
                if points and score >= 0.9 and (result is None or score > result[2]):
                    result = (*points,score)
        if len(self.cache) > 10000:
            self.cache.clear()
        self.cache[key] = result
        return result


def read_pips(image, config: dict) -> tuple[int, int, float] | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    means = [float(crop(gray, rect).mean()) for rect in config["pip_rects"]]
    low, high = float(config["off_max"]), float(config["on_min"])
    if low >= high or any(low < value < high for value in means):
        return None
    lit = [value >= high for value in means]
    # Do not count partial/unordered highlights as known progress.
    if any(lit[i] and not lit[i-1] for i in range(1,len(lit))):
        return None
    return sum(lit), len(lit), min(1.0, min(abs(v-(high+low)/2) for v in means) / max(1, high-low))


def register_map(source_points: list, plot_points: list) -> tuple[list, float]:
    if len(source_points) != len(plot_points) or len(source_points) < 4:
        raise ValueError("At least four corresponding minimap landmarks are required")
    src = np.asarray(source_points,dtype=np.float64)
    target = np.asarray(plot_points,dtype=np.float64)
    matrix, mask = cv2.findHomography(src,target,cv2.RANSAC,0.25)
    if matrix is None or mask is None or int(mask.sum()) < 4:
        raise ValueError("Map registration failed")
    predicted = cv2.perspectiveTransform(src.reshape(-1,1,2),matrix).reshape(-1,2)
    residual = np.linalg.norm(predicted-target,axis=1)
    # This is fitting residual, not an independent spatial accuracy estimate.
    return matrix.tolist(), float(residual.max())


def project(points, matrix):
    array = cv2.perspectiveTransform(np.asarray(points,dtype=np.float32).reshape(-1,1,2),np.asarray(matrix,dtype=np.float64)).reshape(-1,2)
    if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 100):
        return None
    return array.tolist()


def utility_shapes(frame, config: dict) -> list[dict]:
    roi = crop(frame,config["rect"])
    hsv = cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    results=[]
    for detector in config.get("detectors",[]):
        mask=np.zeros(hsv.shape[:2],np.uint8)
        for bounds in detector["hsv_ranges"]:
            mask |= cv2.inRange(hsv,np.array(bounds[0],np.uint8),np.array(bounds[1],np.uint8))
        # Calibrated exclusion masks remove HUD icons/legends, not uncertain skills.
        for rect in config.get("exclude_rects",[]):
            x,y,w,h=map(int,rect);mask[y:y+h,x:x+w]=0
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area=cv2.contourArea(contour)
            if not detector.get("min_area",4) <= area <= detector.get("max_area",roi.shape[0]*roi.shape[1]/8):
                continue
            vertices=cv2.approxPolyDP(contour,float(detector.get("epsilon_px",0.5)),True).reshape(-1,2)
            if len(vertices)<3:
                continue
            vertices=vertices+np.asarray(config["rect"][:2])
            points=project(vertices,config["homography"])
            if points is None:
                continue
            results.append({"category":detector["category"],"ability_id":detector.get("ability_id"),
                            "geometry":{"kind":"polygon","points":points,"center":None,"radius":None},
                            "center":np.mean(points,axis=0).tolist(),"score":0.5})
    return results
