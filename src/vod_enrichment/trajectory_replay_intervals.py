"""Bracket visible replay segments with broadcast graphics and the returning map."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .media import frames


MAX_CUE_GAP_MS = 2500
OPENING_FADE_MS = 500
SAMPLE_FPS = 10


@dataclass(frozen=True)
class Cue:
    video_ms: float
    title: bool = False
    bumper: bool = False
    registered: bool = False
    opening_ribbon: bool = False


def _orange_opening_ribbon(image):
    height, width = image.shape[:2]

    def orange(rect, size):
        left, top, right, bottom = rect
        crop = image[round(top*height/180):round(bottom*height/180),
                     round(left*width/320):round(right*width/320)]
        if not crop.size:
            return None
        blue, green, red = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(np.int16).transpose(2, 0, 1)
        return (red > 150) & (red - green > 25) & (green - blue > 12)

    top = orange((20, 0, 53, 7), (33, 7))
    if top is not None and top.mean() >= .10 and top.mean(axis=1).max() >= .75:
        return True
    bottom = orange((288, 174, 317, 180), (29, 6))
    return bool(bottom is not None and bottom.mean() >= .50 and bottom.mean(axis=1).max() >= .80)


def _white_bumper(crop, read_word):
    # The mask removes the moving artwork underneath the broadcast text.
    low = crop.min(axis=2)
    ink = (low > 190) & (crop.max(axis=2) - low < 65)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    boxes = [(x, y, w, h) for x, y, w, h, area in stats[1:]
             if w >= 4 and 25 <= h < 160 and area >= 200]
    if len(boxes) < 3:
        return False
    left = max(0, min(x for x, y, w, h in boxes) - 5)
    top = max(0, min(y for x, y, w, h in boxes) - 5)
    right = max(x + w for x, y, w, h in boxes) + 5
    bottom = max(y + h for x, y, w, h in boxes) + 5
    if right - left < 160:
        return False
    word = crop[top:bottom, left:right]
    if read_word(word):
        return True
    mask = ink[top:bottom, left:right].astype(np.uint8) * 255
    return read_word(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))


def _gold_bumper(band, read_word):
    blue, green, red = band.astype(np.int16).transpose(2, 0, 1)
    ink = (green > 154) & (red > 154) & (green - blue > 44) & (red - blue > 44)
    if (ink.sum(axis=0) > 8).mean() < .85 or not .45 < ink.mean() < .75:
        return False
    # The broadcast's gold superimposed letters can merge E and P in OCR.
    # Only this large center graphic accepts the missing E. Its span still
    # needs a separate, nearby exact gameplay wordmark.
    return read_word(band) or read_word(band, "RPLAY", minimum_score=.96)


def _bumper_visible(image, read_word):
    preview = cv2.resize(image, (384, 216), interpolation=cv2.INTER_AREA)
    return (_white_bumper(preview[21:191, 7:377], read_word)
            or _gold_bumper(preview[86:129, 12:-12], read_word))


def bracket(cues):
    """Return witnessed replay spans and optional visual return brackets."""
    spans = []
    hits = []
    pending_live = None
    previous = None
    title_seen = False

    def finish(live=None):
        nonlocal title_seen
        if len(hits) >= 2 and title_seen:
            first, last = hits[0], hits[-1]
            # A bumper can appear without a replay. Require a nearby gameplay
            # wordmark to bracket its entrance or the corresponding exit wipe.
            spans.append((first.video_ms, last.video_ms, live if last.bumper else None))
        hits.clear()
        title_seen = False

    for cue in cues:
        if hits and (cue.video_ms - hits[-1].video_ms > MAX_CUE_GAP_MS
                     or cue.video_ms - previous > 350):
            finish()
            pending_live = None
        previous = cue.video_ms
        if cue.title or cue.bumper:
            hits.append(cue)
            pending_live = None
            title_seen |= cue.title
        elif cue.registered and hits:
            # A north-up replay can already register before its corner label
            # appears. Give the opening graphic a short chance to be confirmed.
            if not title_seen and (cue.opening_ribbon or cue.video_ms - hits[-1].video_ms <= OPENING_FADE_MS):
                pending_live = None
                continue
            if pending_live is None:
                pending_live = cue.video_ms
            elif cue.video_ms - pending_live >= 100:
                finish(pending_live)
                pending_live = None
        else:
            pending_live = None
    finish()
    return spans


def scan(path: Path, start, end, title, registered):
    cues = []
    recent = float("-inf")
    # The bracket may open before the crop or acquire its wordmark just after
    # the crop. The extra decoded footage supplies evidence only.
    for t, image in frames(path, max(0, start - MAX_CUE_GAP_MS), end + MAX_CUE_GAP_MS,
                           fps=SAMPLE_FPS, decode_threads=2):
        named = title.visible(image)
        bumper = not named and _bumper_visible(image, title._read)
        if named or bumper:
            recent = t
        usable = (not (named or bumper) and t - recent <= MAX_CUE_GAP_MS
                  and not title.teal_panel(image) and registered(image))
        cues.append(Cue(t, named, bumper, usable, usable and _orange_opening_ribbon(image)))

    intervals = []
    for first, last, live in bracket(cues):
        stop = last + .001
        if live is not None:
            # Resolve only the terminal wipe. A return clears the exclusion on
            # the first native frame with the live map registration restored.
            for t, image in frames(path, stop, live + .001, fps=None, decode_threads=2):
                if (t > last and registered(image) and not title.teal_panel(image)
                        and not title.visible(image) and not _bumper_visible(image, title._read)):
                    stop = t
                    break
        intervals.append((first, stop))
    title.cache.clear()
    return intervals
