"""Read action-phase clock digits from native luma frames for offline diagnostics.

The caller supplies an independent glyph atlas, a coarse per-round PTS and the
registered timer rectangle. No replay events or coordinates enter the reader.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np
import orjson

from .evidence_io import publish


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def glyphs(luma):
    """Normalize connected white timer digits from a registered 120 x 75 crop."""
    if luma.shape != (75, 120) or luma.dtype != np.uint8:
        raise ValueError("Expected a 120 by 75 unsigned luma crop")
    mask = (luma[26:66, 15:105] > 150).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    shapes = []
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if 25 <= h <= 37 and 6 <= w <= 20:
            cropped = labels[y : y + h, x : x + w] == i
            bitmap = cv2.resize(
                cropped.astype(np.uint8), (16, 32), interpolation=cv2.INTER_NEAREST
            )
            shapes.append((int(x), bitmap, int(w)))
    return sorted(shapes, key=lambda row: row[0])


@dataclass(eq=False)
class TimerAtlas:
    digits: np.ndarray
    images: np.ndarray
    widths: np.ndarray

    def __post_init__(self):
        n = self.digits.size
        if (
            self.digits.shape != (n,)
            or not np.issubdtype(self.digits.dtype, np.integer)
            or not np.issubdtype(self.widths.dtype, np.integer)
            or n > 10000
            or self.images.shape != (n, 32, 16)
            or self.widths.shape != (n,)
            or set(self.digits.tolist()) != set(range(10))
            or not np.isin(self.images, [0, 1]).all()
            or not np.isin(self.widths, range(6, 21)).all()
        ):
            raise ValueError("Invalid glyph atlas")
        self.widths = self.widths.astype(np.int32)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(*(data[key] for key in ("digits", "images", "widths")))

    @classmethod
    def train(cls, labelled_crops):
        rows = []
        for luma, label in labelled_crops:
            parts = glyphs(luma)
            if (
                len(parts) != 3
                or len(label) != 3
                or not label.isascii()
                or not label.isdecimal()
            ):
                raise ValueError(
                    "Each training image must contain three labelled digits"
                )
            rows.extend(
                (int(ch), bitmap, w) for ch, (_, bitmap, w) in zip(label, parts)
            )
        if not rows:
            raise ValueError("No training images")
        return cls(*(np.asarray(values) for values in zip(*rows)))

    @lru_cache(maxsize=8192)
    def _digit(self, width, payload):
        bitmap = np.frombuffer(payload, dtype=np.uint8).reshape(32, 16)
        err = np.count_nonzero(self.images != bitmap, axis=(1, 2)) / 512 + 0.01 * abs(
            self.widths - width
        )
        winner = np.argmin(err)
        top = self.digits[winner]
        if err[winner] < 0.14 and min(err[self.digits != top]) - err[winner] > 0.025:
            return int(top)
        return None

    def read(self, luma):
        parts = glyphs(luma)
        if len(parts) != 3:
            return None
        value = 0
        for _, image, width in parts:
            digit = self._digit(width, image.tobytes())
            if digit is None:
                return None
            value = value * 10 + digit
        if value % 100 >= 60:
            return None
        return (value // 100) * 60 + value % 100


def capture(video, atlas, start_ms, *, rect=(900, 0, 120, 75), duration_ms=18000):
    """Read original frame PTS without rounding to a nominal broadcast frame rate."""
    import av

    x, y, w, h = rect
    if (
        any(type(value) is not int for value in rect)
        or x < 0
        or y < 0
        or w <= 0
        or h <= 0
        or type(start_ms) not in (int, float)
        or type(duration_ms) not in (int, float)
        or not np.isfinite(start_ms)
        or start_ms < 0
        or not 5000 <= duration_ms <= 40000
    ):
        raise ValueError("Invalid crop or extraction interval")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        if x + w > stream.width or y + h > stream.height:
            raise ValueError("Timer outside source video")
        start = max(0, start_ms - 1500)
        container.seek(int(start / 1000 / stream.time_base), stream=stream)
        last = None
        for f in container.decode(stream):
            if f.pts is None:
                continue
            t = float(f.pts * f.time_base * 1000)
            if t < start:
                continue
            if t > start_ms + duration_ms:
                break
            if last is not None and t <= last:
                raise ValueError("Unexpected PTS order")
            if f.format.name not in ("yuv420p", "yuvj420p", "yuv422p", "yuv444p"):
                raise ValueError("Expected planar 8-bit luma")
            last = t
            if x + w > f.width or y + h > f.height:
                raise ValueError("Resolution changed during extraction")
            plane = f.planes[0]
            luma = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)[
                y : y + h, x : x + w
            ]
            if luma.shape != (h, w):
                raise ValueError("Resolution changed during extraction")
            if luma.shape != (75, 120):
                luma = cv2.resize(luma, (120, 75), interpolation=cv2.INTER_LINEAR)
            yield t, atlas.read(luma)


def run(video, atlas, starts, output, rect=(900, 0, 120, 75)):
    reference = TimerAtlas.load(atlas)
    rounds = orjson.loads(starts.read_bytes())
    if not isinstance(rounds, dict) or not rounds:
        raise ValueError("Supply an object of round IDs and start PTS in ms")
    result = dict(
        media_sha256=digest(video),
        atlas_sha256=digest(atlas),
        rect=rect,
        rounds={
            k: dict(start_ms=t, readings=list(capture(video, reference, t, rect=rect)))
            for k, t in rounds.items()
        },
    )
    publish(output, orjson.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "atlas", "starts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rect", nargs=4, type=int, default=(900, 0, 120, 75))
    run(**vars(parser.parse_args()))
