"""Register an inset broadcast from the scoreboard, independently of all kills."""

from functools import lru_cache
from statistics import median

import cv2
import numpy as np

from src.vod_enrichment.trajectory_clock_repeats import STRIP, banner_rows
from src.vod_enrichment.trajectory_countdown import MAX_BANNER_AGE_MS
from .clock_recovery_capture import _banners, _video_frames


def _logos(gray, width):
    # Both team graphics exclude the score digits and the running timer.
    r = width / 1920
    for left, right in ((658, 897), (1023, 1262)):
        roi = gray[round(3 * r) : round(69 * r), round(left * r) : round(right * r)]
        patch = cv2.resize(roi, (92, 38)).astype(np.float32)
        patch -= patch.mean()
        yield patch / max(1.0, float(np.linalg.norm(patch)))


def _width(gray, reference):
    def score(w):
        left, right = (
            float((a * b).sum())
            for a, b in zip(_logos(gray, w), reference, strict=True)
        )
        low, mean = min(left, right), (left + right) / 2
        return (low + mean) / 2, w, low, mean, max(left, right)

    # Always refine the transition. Even the final two pixels of the zoom
    # can move the name far enough to invalidate an otherwise valid reading.
    coarse = max(score(w) for w in range(1280, 1921, 8))[1]
    search = range(max(1280, coarse - 7), min(1920, coarse + 7) + 1)
    _, width, low, mean, _ = max(score(w) for w in search)
    if low < 0.75 or mean < 0.82:
        return None, False
    return width, width <= 1840 and mean - score(1920)[-1] >= 0.15


@lru_cache(maxsize=8)
def _grid(width):
    y, x = np.mgrid[90:330, 1470:1920].astype(np.float32)
    return (x + 0.5) * (width / 1920) - 0.5, (y + 0.5) * (width / 1920) - 0.5


def gallery_images(video, records):
    requests = []
    for clock, feed in records.values():
        if (
            feed.get("status") != "scanned"
            or tuple(feed["killfeed_layout"]["rect"]) != STRIP
        ):
            continue
        for event in feed["events"]:
            pts = {r["video_ms"] for r in event.get("readings", ())}
            if (
                len(pts) == 2
                and clock.video_window[0]
                <= min(pts)
                < max(pts)
                <= clock.video_window[1]
            ):
                requests.append((min(pts), max(pts), pts))
    merged = []
    for start, end, pts in sorted(requests):
        if merged and start - merged[-1][1] <= 1500:
            merged[-1][1] = max(end, merged[-1][1])
            merged[-1][2].update(pts)
        else:
            merged.append([start, end, pts])
    return {round(t, 3): rows for t, rows in _banners(video, merged).items()}


def inset_images(video, original, feed):
    """Return full-rate widths and crops over one short all-blocked interval."""
    if (
        not original.appearances
        or not original.timer.transitions
        or original.timer.origin_ms is None
        or any(t not in original.blocked_pts for _, t in original.appearances)
        or feed.get("status") != "scanned"
        or tuple(feed["killfeed_layout"]["rect"]) != STRIP
    ):
        return None
    first = min(t for _, t in original.appearances)
    start = max(original.video_window[0], first - MAX_BANNER_AGE_MS - 1000)
    stop = min(
        original.video_window[1], max(e["last_seen_ms"] for e in feed["events"]) + 250
    )
    reference_pts = original.timer.transitions[0].first_new_ms
    if reference_pts >= start or not 0 < stop - start <= 2 * MAX_BANNER_AGE_MS + 2000:
        return None
    reference = None
    observations, plateau = {}, []
    canvas = np.zeros((1080, 1920, 3), np.uint8)
    requests = [(reference_pts - 0.01, reference_pts + 0.01, ()), (start, stop, ())]
    for pts, image in _video_frames(video, requests, every_frame=True):
        if image.shape != canvas.shape:
            return None
        header = cv2.cvtColor(image[:78, :1400], cv2.COLOR_BGR2GRAY)
        if abs(pts - reference_pts) <= 0.01:
            reference = tuple(_logos(header, 1920))
            continue
        if reference is None:
            return None
        w, small = _width(header, reference)
        if pts <= start + 1000 and small:
            plateau.append((pts, w))
        if w == 1920:
            rows = banner_rows(image)
        elif w:
            canvas[90:330, 1470:] = cv2.remap(image, *_grid(w), cv2.INTER_LINEAR)
            rows = banner_rows(canvas)
        else:
            rows = {}
        observations[round(pts, 3)] = (w, small, rows)
    if not plateau or plateau[-1][0] - plateau[0][0] < 500:
        return None
    widths = [w for t, w in plateau]
    if max(widths) - min(widths) > 4:
        return None
    return round(median(widths)), observations
