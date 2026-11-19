"""Bound a live camera interval when its clock and round label fade in separately."""

import re
from pathlib import Path

import cv2
import numpy as np

from .media import frames


def read_face(ocr, image):
    h, w = image.shape[:2]
    x, y = round(w * 0.39), 0
    crop = image[y : round(h * 0.078), x : round(w * 0.61)]
    text, _ = ocr(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR))
    labels, clocks = set(), []
    for vertices, token, score in text or ():
        token = token.upper().replace(" ", "")
        if token.startswith("ROUND") and score >= 0.8:
            if not re.fullmatch(r"ROUND\d{1,2}", token):
                return None
            labels.add(int(token[5:]))
        if score < 0.92 or not re.fullmatch(r"[01]:[0-5]\d", token):
            continue
        box = np.asarray(vertices, dtype=float) / 2
        cx, cy = box.mean(axis=0)
        clocks.append(
            dict(
                seconds=int(token[0]) * 60 + int(token[2:]),
                x=(cx + x) / w,
                y=(cy + y) / h,
                height=float(np.ptp(box[:, 1])) / h,
            )
        )
    if len(labels) > 1 or len(clocks) != 1:
        return None
    return dict(round_ocr=next(iter(labels), None), **clocks[0])


def coherent_prefix(samples, anchor):
    """Never propagate a round identity across a missing reading or clock reset."""
    t0, number, seconds = anchor
    if not samples or abs(samples[-1][0] - t0) > 1:
        return []
    face = samples[-1][1]
    if (
        face is None
        or face["seconds"] != seconds
        or face["round_ocr"] not in (None, number)
    ):
        return []
    accepted = []
    later_t, later_seconds = t0, seconds
    for t, token in reversed(samples[:-1]):
        if token is None or token["round_ocr"] not in (None, number):
            break
        elapsed = later_t - t
        if not 0 < elapsed <= 200 or t0 - t > 1000:
            break
        # At most one clock tick can land inside this entire subsecond prefix.
        if not later_seconds <= token["seconds"] <= seconds + 1:
            break
        if (
            abs(token["x"] - face["x"]) > 0.008
            or abs(token["y"] - face["y"]) > 0.007
            or not 0.75 * face["height"] <= token["height"] <= 1.3 * face["height"]
        ):
            break
        accepted.append(dict(video_ms=t, **token))
        later_t, later_seconds = t, token["seconds"]
    return list(reversed(accepted)) if len(accepted) >= 2 else []


def recover(ocr, source, left, anchor):
    t0 = anchor[0]
    if t0 - left < 120:
        return []
    # Read the exact anchor image too. Starting each decode on the same phase
    # as the source clock would otherwise lose the anchor to sampling jitter.
    samples = []
    last = -float("inf")
    for t, im in frames(
        Path(source["media_path"]), max(left, t0 - 1000) - 0.01, t0 + 1, fps=None
    ):
        if t < left - 0.01 or (t - last < 95 and abs(t - t0) > 1):
            continue
        if t0 - t < 65 and abs(t - t0) > 1:
            continue
        samples.append((t, read_face(ocr, im)))
        last = t
    return coherent_prefix(samples, anchor)
