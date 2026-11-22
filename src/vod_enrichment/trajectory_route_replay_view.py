"""Identify native presentation timestamps occupied by a centered broadcast replay title."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from .media import frames


def _header(image):
    h, w = image.shape[:2]
    return cv2.resize(image[:max(1, round(.10*h)), round(.39*w):round(.61*w)], (420, 108))


def _title(header, ocr):
    # This graphic has a bright cyan panel. Require the word, its size and its
    # position as well: transition animations can share exactly the same color.
    panel = header[18:56, 120:300].astype(np.int16)
    blue, green, red = panel.transpose(2, 0, 1)
    if np.mean((blue-red > 32) & (green-red > 32)) < .35:
        return False
    lines, _ = ocr(header)
    for corners, word, confidence in lines or ():
        if word.strip().upper() != 'REPLAY' or confidence < .94:
            continue
        xs, ys = np.asarray(corners).T
        if (abs(xs.mean()-210) <= 26 and 22 <= ys.mean() <= 54
                and 95 <= np.ptp(xs) <= 225 and 17 <= np.ptp(ys) <= 47):
            return True
    return False


def scan(path, start_ms, end_ms, ocr=None):
    """Bound runs with repeated OCR and verify both edges at native frame rate."""
    if ocr is None:
        if find_spec('rapidocr_onnxruntime') is None:
            return dict(status='ocr_unavailable', intervals=[])
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    runs = []
    group = []
    for t, image in frames(Path(path), start_ms, end_ms, fps=4):
        if _title(_header(image), ocr):
            if group and t-group[-1] > 430:
                if len(group) >= 2:
                    runs.append(group)
                group = []
            group.append(t)
        elif group:
            if len(group) >= 2:
                runs.append(group)
            group = []
    if len(group) >= 2:
        runs.append(group)
    intervals = []
    for hits in runs:
        left = hits[0]
        edge = []
        for t, image in frames(Path(path), max(start_ms, left-430), left, fps=None):
            if _title(_header(image), ocr):
                edge.append(t)
            else:
                edge.clear()
        if edge:
            left = edge[0]
        right = hits[-1]
        for t, image in frames(Path(path), right+.01, min(end_ms, right+430), fps=None):
            if not _title(_header(image), ocr):
                break
            right = t
        intervals.append(dict(start_ms=left, end_ms=right, native_ocr_ms=hits))
    return dict(status='scanned', intervals=intervals)

def in_replay(t, intervals):
    return t is not None and any(row['start_ms']-.001 <= t <= row['end_ms']+.001 for row in intervals)


def mask(bundle, report):
    intervals = report['intervals']
    if not intervals:
        return bundle
    output = []
    after_replay = False
    for frame in bundle['frames']:
        if in_replay(frame['video_ms'], intervals):
            players = [dict(player_uid=p['player_uid'], position=None, position_source=None,
                            identity_status='unassigned', identity_candidates=[], life_state='unknown',
                            life_segment_id=None, observation_ids=[], break_before=True,
                            conditional_alive=False, method='broadcast_replay', uncertainty=None)
                       for p in frame['players']]
            frame = dict(frame, view_valid=False, validity=dict(frame.get('validity') or {}, broadcast_replay=True),
                         players=players)
            after_replay = True
        elif after_replay:
            frame = dict(frame, players=[dict(p, break_before=True) for p in frame['players']])
            after_replay = False
        output.append(frame)
    result = dict(bundle, frames=output)
    for key in ('observations', 'route_hud'):
        if key in result:
            result[key] = [r for r in result[key] if not in_replay(r.get('video_ms'), intervals)]
    return result
