"""Recognize the broadcast's centered and lower-right REPLAY wordmarks."""

import cv2
import numpy as np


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

    def _read(self, crop, word="REPLAY"):
        if self.recognizer is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:
                raise RuntimeError("Replay title recognition requires RapidOCR") from exc
            self.recognizer = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        labels, _ = self.recognizer.text_rec([crop])
        return any(token.strip().upper() == word and score >= .90 for token, score in labels or ())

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
            cached = self.cache.get(corner)
            if cached is not None:
                previous, answer = cached
                if (previous ^ ink).sum() <= .09 * previous.sum():
                    if answer:
                        return True
                    continue
            _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
            # A textured panel can join a letter to its background. Require at
            # least four full-height glyphs on the same baseline before OCR.
            letters = [x for x, y, w, h, area in stats[1:]
                       if 3 <= y <= 15 and 25 <= y+h <= 38 and 6 <= w <= 32 and area >= 48]
            answer = len(letters) >= 4 and max(letters)-min(letters) >= 65 and self._read(crop)
            self.cache[corner] = ink, answer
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
        return False
