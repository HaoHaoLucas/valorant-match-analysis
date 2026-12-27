"""Measure native minimap pixels without fitting a scale to the detector box.

Use the radial estimate on isolated icons with a visible outer rim. It measures
the strongest coherent edge near the expected perimeter. A halo, an outline
or an occluder can dominate that edge. Report the number of usable estimates
alongside their distribution. The estimate is unsuitable as a training label.

Compare decoded planes only after verifying their common frame and spatial
support. A paired transcode of identical input pixels isolates codec damage.
Comparing independently delivered renditions also includes source differences.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Rim:
    diameter_px: float
    median_contrast: float


def rim_diameter(image, center_px, expected_px):
    """Return the estimated rim diameter in source pixels, or None if weak.

    Centers use pixel-edge coordinates, so the first pixel center is (.5,.5).
    The median color change across 72 spokes resists a partial obstruction.
    Reject truncated windows, flat profiles and peaks at the search limits.
    """
    import cv2

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected native uint8 BGR pixels")
    x, y = center_px
    if not all(math.isfinite(v) for v in (x, y, expected_px)) or expected_px < 6:
        raise ValueError("Expected a finite center and an icon at least 6 pixels wide")
    # Bilinear sampling is used only to localize the annular edge.
    extent = .75 * expected_px + 1.25
    h, w = image.shape[:2]
    if min(x, y, w - x, h - y) < extent:
        return None
    radii = np.linspace(.325, .75, 35, dtype=np.float32) * expected_px
    angles = np.arange(72, dtype=np.float32) * (2 * np.pi / 72)
    dx, dy = np.cos(angles), np.sin(angles)
    distances = np.concatenate([radii - .75, radii + .75])[:, None]
    pixels = cv2.remap(image, (x - .5 + distances * dx).astype(np.float32),
                       (y - .5 + distances * dy).astype(np.float32), cv2.INTER_LINEAR)
    inner, outer = np.split(pixels.astype(np.float32), 2)
    contrast = np.median(np.sqrt(np.mean((inner - outer) ** 2, axis=2)), axis=1)
    peak = int(np.argmax(contrast))
    if peak in (0, len(radii) - 1) or contrast[peak] < 12:
        return None
    return Rim(2 * float(radii[peak]), float(contrast[peak]))


@dataclass
class PixelError:
    """Accumulate decoded 8-bit plane differences with pixel weighting."""

    samples: int = 0
    absolute_error: int = 0
    squared_error: int = 0

    def add(self, first, second):
        if (first.shape != second.shape or first.ndim != 2 or not first.size
                or first.dtype != np.uint8 or second.dtype != np.uint8):
            raise ValueError("Expected two nonempty, same-size uint8 planes")
        delta = first.astype(np.int32) - second
        self.samples += delta.size
        self.absolute_error += int(np.abs(delta).sum(dtype=np.int64))
        self.squared_error += int(np.square(delta).sum(dtype=np.int64))

    def report(self):
        """Represent infinite PSNR with a null value and an exact-match flag."""
        if not self.samples:
            raise ValueError("No pixels compared")
        mse = self.squared_error / self.samples
        return dict(pixels=self.samples, mae=self.absolute_error / self.samples,
                    mse=mse, identical=not self.squared_error,
                    psnr_db=10 * math.log10(255 ** 2 / mse) if mse else None)
