"""Recognize the broadcast's centered and lower-right REPLAY wordmarks."""

import cv2
import numpy as np


def _right_replay_panel(b, g, r):
    orange = (r > 135) & (r - g > 38) & (g - b > 24) & (r - b > 68)
    return (orange[29:].mean() >= .65 and orange[29:, :45].mean() >= .65
            and orange[1:10].mean() < .4)


class ReplayTitle:
    def __init__(self, additional=()):
        self.recognizer = None
        self.cache = {}
        self.additional = []
        for mark in additional:
            left, top, right, bottom = mark["rect_fraction"]
            word = mark["text"].strip().upper()
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1 and word):
                raise ValueError("Invalid replay wordmark crop or text")
            self.additional.append(((left, top, right, bottom), word))

    def _read(self, crop, word="REPLAY", minimum_score=.90):
        if self.recognizer is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:
                raise RuntimeError("Replay title recognition requires RapidOCR") from exc
            self.recognizer = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        labels, _ = self.recognizer.text_rec([crop])
        return any(token.strip().upper() == word and score >= minimum_score
                   for token, score in labels or ())

    @staticmethod
    def teal_panel(image):
        height, width = image.shape[:2]
        band = image[round(.969 * height)::4, round(.846 * width)::4]
        blue, green, red = band.astype(np.int16).transpose(2, 0, 1)
        return bool(band.size and ((green > red + 14) & (blue > red + 20)).mean() >= .90)

    def _teal_wordmark(self, image):
        height, width = image.shape[:2]
        region = image[round(.90 * height):, round(.82 * width):]
        crop = cv2.resize(region, (172, 54), interpolation=cv2.INTER_AREA)
        blue, green, red = crop.astype(np.int16).transpose(2, 0, 1)
        ink = (green > 142) & (red > 142) & (blue > 85) & (green - blue > 12) & (red - blue > 12)
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        boxes = [(x, y, w, h) for x, y, w, h, area in stats[1:]
                 if 2 <= w <= 20 and 7 <= h <= 19 and area >= 18]
        for _, top, _, _ in boxes:
            line = [box for box in boxes if abs(box[1] - top) <= 4]
            if not 5 <= len(line) <= 7:
                continue
            left = min(x for x, y, w, h in line)
            right = max(x + w for x, y, w, h in line)
            if not 50 <= right - left <= 106:
                continue
            bottom = max(y + h for x, y, w, h in line)
            word = crop[max(0, min(y for _, y, _, _ in line) - 2):bottom + 2,
                        max(0, left - 2):right + 2]
            cached = self.cache.get("teal")
            if cached is not None and np.array_equal(word, cached[0]):
                return cached[1]
            answer = self._read(word)
            self.cache["teal"] = word, answer
            return answer
        return False

    def visible(self, image):
        height, width = image.shape[:2]
        for corner, (x1, y1, x2, y2) in enumerate((
                (.437, .010, .563, .066), (.815, .90, .98, .98))):
            region = image[round(height*y1):round(height*y2), round(width*x1):round(width*x2)]
            if not region.size:
                continue
            crop = cv2.resize(region, (160, 42), interpolation=cv2.INTER_AREA)
            b, g, r = crop.astype(np.int16).transpose(2, 0, 1)
            if corner:
                ink = (r > 168) & (g > 126) & (r-b > 55) & (g-b > 45) & (r-g < 92)
            else:
                ink = (crop.min(axis=2) > 170) & (crop.max(axis=2)-crop.min(axis=2) < 50)
            panel = bool(corner and _right_replay_panel(b, g, r) and .05 < ink.mean() < .50)
            cached = self.cache.get(corner)
            if cached is not None:
                previous, old_panel, old_crop, answer = cached
                tolerance = .03 if panel else .09
                same_ink = (previous ^ ink).sum() <= tolerance * previous.sum()
                if panel == old_panel and same_ink:
                    if answer:
                        return True
                    if not panel or np.array_equal(crop, old_crop):
                        continue
            _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
            # A textured panel can join a letter to its background. Require at
            # least four full-height glyphs on the same baseline before OCR.
            letters = [x for x, y, w, h, area in stats[1:]
                       if 3 <= y <= 15 and 25 <= y+h <= 38 and 6 <= w <= 32 and area >= 48]
            glyphs = len(letters) >= 4 and max(letters)-min(letters) >= 65
            # The broadcast panel can join letters to its gradient even after
            # the word is fully visible. The exact OCR word remains required.
            answer = bool((glyphs or panel) and self._read(crop))
            self.cache[corner] = ink, panel, crop, answer
            if answer:
                return True
        # Other packages can register a tight full-word crop, independently
        # of the two known fonts/colors. Reuse only identical rendered pixels.
        for index, ((x1, y1, x2, y2), word) in enumerate(self.additional, start=2):
            region = image[round(height*y1):round(height*y2), round(width*x1):round(width*x2)]
            if not region.size:
                continue
            crop = cv2.resize(region, (160, 42), interpolation=cv2.INTER_AREA)
            cached = self.cache.get(index)
            if cached is not None and np.array_equal(crop, cached[0]):
                answer = cached[1]
            else:
                answer = self._read(crop, word)
                self.cache[index] = crop, answer
            if answer:
                return True
        return self.teal_panel(image) and self._teal_wordmark(image)
