"""Read signed team-color witnesses next to roster names in observer sidebars."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
import re

import cv2
import numpy as np

from .trajectory_route_appearance import _crops_at


@lru_cache(maxsize=1)
def _engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)


def read_sidebar(image, roster, pts, ocr):
    names = defaultdict(set)
    for p in roster:
        names[p["name"].casefold()].add(p["player_uid"])
    height, width = image.shape[:2]
    span = round(0.20 * width)
    votes = []
    for side, strip in enumerate((image[:, :span], image[:, -span:])):
        # Ignore the top scoreboard, minimap and kill feed.
        panel = strip[round(height * 0.30) :]
        results, _ = ocr(panel)
        for box, name, score in results or ():
            if float(score) < 0.90:
                continue
            words = re.findall(r"[\w.-]+", name.casefold())
            matches = set().union(*(names.get(w, set()) for w in words))
            if len(matches) != 1:
                continue
            pts_box = np.asarray(box)
            x, y = pts_box.min(axis=0).astype(int)
            xx, yy = pts_box.max(axis=0).astype(int)
            h = max(1, yy - y)
            patch = panel[
                max(0, y - h) : min(len(panel), yy + 2 * h),
                max(0, x - 7 * h) : min(span, xx + 7 * h),
            ]
            if not patch.size:
                continue
            hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
            vivid = (sat >= 85) & (val >= 70)
            # Broadcast cards often put a thin health bar beside the name.
            # Require a horizontal run on adjacent rows to reject scattered icon pixels.
            kernel = np.ones((2, max(12, 2 * h)), np.uint8)

            def bar_width(mask):
                runs = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
                return int(runs.sum(axis=1).max())

            red = bar_width(vivid & ((hue <= 10) | (hue >= 168)))
            teal = bar_width(vivid & (hue >= 76) & (hue <= 103))
            if max(red, teal) < max(2.5 * h, 3 * min(red, teal), 16):
                continue
            uid = matches.pop()
            votes.append(
                (
                    pts,
                    uid,
                    "red" if red > teal else "teal",
                    f"sidebar:{pts}:{side}:{uid}",
                )
            )
    return votes


def sidebar_witnesses(video, times, roster):
    ocr = _engine()
    if ocr is None:
        return []
    wanted = set()
    for offset in (0, 650, 1300, 3500, 4800):
        i = bisect_left(times, times[0] + offset)
        if i < len(times) and times[i] <= times[0] + offset + 350:
            wanted.add(times[i])
    votes = []
    for pts, image in _crops_at(video, None, wanted):
        votes.extend(read_sidebar(image, roster, pts, ocr))
    return votes
