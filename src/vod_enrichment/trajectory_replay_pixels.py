"""Optional, lossless native pixels for repeated V2 solves.

This sidecar is independent of detection cadence. It contains each registered
minimap with enough border for the portrait probes, and the existing named
focus-card measurement where that HUD profile applies. A replay must supply
the external digest, the same native timeline, source and registration.
"""

from bisect import bisect_left
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


SCHEMA = "trajectory-replay-pixels-v1"
_active = ContextVar("trajectory_replay_pixels", default=None)


def _digest(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _binding(raw, source):
    media = raw["provenance"]["media_sha256"]
    frames = raw["frames"]
    if (
        not frames or not frames[0]["round_uid"]
        or not media or source.get("media_sha256") != media
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or any(f["round_uid"] != frames[0]["round_uid"] for f in frames)
    ):
        raise ValueError("Expected one video-only round with verified media")
    times = [f["video_ms"] for f in frames]
    if (
        not all(type(t) in (int, float) and math.isfinite(t) for t in times)
        or any(round(a, 3) >= round(b, 3) for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Expected unambiguous, increasing native times")
    reg = source["registration"]
    width, height = reg["native_size"]
    x, y, w, h = reg["rect"]
    diameter = source["avatar_diameter_px"]
    if (
        not all(type(i) is int for i in (x, y, w, h, width, height))
        or not (0 <= x < x + w <= width and 0 <= y < y + h <= height)
        or not math.isfinite(diameter) or diameter <= 0
    ):
        raise ValueError("Invalid native registration or portrait scale")
    radius = max(20, math.ceil(diameter * 12 / 18)) + 1
    bounds = [max(0, x - radius), max(0, y - radius),
              min(width, x + w + radius), min(height, y + h + radius)]
    # A path can change on relocation. Never save local paths in the sidecar.
    profile = {key: source.get(key) for key in (
        "registration", "avatar_diameter_px", "roster", "name_templates", "hud_card_profile"
    )}
    encoded = json.dumps(profile, sort_keys=True, allow_nan=False).encode()
    return dict(schema=SCHEMA, round_uid=frames[0]["round_uid"], media_sha256=media,
                profile_sha256=hashlib.sha256(encoded).hexdigest(), times=times,
                bounds=bounds, rect=list(reg["rect"]), native_size=[width, height])


def _decode(path, times):
    import av

    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1
        stream.thread_type = "FRAME"
        reader.seek(max(0, int(times[0] / 1000 / stream.time_base) - 1), stream=stream, backward=True)
        index = 0
        for frame in reader.decode(stream):
            if frame.pts is None:
                raise ValueError("Native frame without a timestamp")
            pts = float(frame.pts * frame.time_base) * 1000
            if pts < times[0] - 0.001:
                continue
            if pts > times[-1] + 0.001:
                break
            if (index >= len(times) or abs(pts - times[index]) > 0.001 or frame.is_corrupt
                    or frame.time_base != stream.time_base):
                raise ValueError("Decoder and native frame grid disagree")
            yield frame.pts, frame.time_base, frame.to_ndarray(format="bgr24")
            index += 1
        if index != len(times):
            raise ValueError("Incomplete native frame grid")


def capture(output, raw, source):
    """Make a new round sidecar in one pass. Return its SHA-256 for separate storage."""
    from .trajectory_focus_evidence import _selected_card, _templates

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    binding = _binding(raw, source)
    path = Path(source["media_path"])
    stat = path.stat()
    if _digest(path) != binding["media_sha256"]:
        raise ValueError("Source video digest mismatch")
    left, top, right, bottom = binding["bounds"]
    width, height = binding["native_size"]
    masks = _templates(source) if (width, height) == (1920, 1080) else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        target = Path(scratch) / "pixels.zip"
        ticks, cards = [], {}
        with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=1) as archive:
            for index, (tick, scale, frame) in enumerate(_decode(path, binding["times"])):
                if frame.dtype != np.uint8 or frame.shape != (height, width, 3):
                    raise ValueError("Native frame size changed")
                ticks.append([tick, scale.numerator, scale.denominator])
                if masks and (card := _selected_card(frame, masks)):
                    cards[str(index)] = card
                archive.writestr(f"{index}.bgr", frame[top:bottom, left:right].tobytes())
            archive.writestr("manifest.json", json.dumps(dict(
                binding=binding, ticks=ticks, focus=cards
            ), separators=(",", ":"), allow_nan=False))
        final = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise ValueError("Source changed during capture")
        digest = _digest(target)
        if os.name == "nt":
            target.rename(output)
        else:
            output.hardlink_to(target)
    return digest


class _Pixels:
    def __init__(self, archive, binding, media):
        self.archive = archive
        self.path = Path(media).resolve()
        self.binding = binding
        self.times = binding["times"]
        self.index = {round(t, 3): i for i, t in enumerate(self.times)}
        manifest = json.loads(archive.read("manifest.json"))
        ticks = manifest["ticks"]
        if manifest["binding"] != binding or len(ticks) != len(self.times):
            raise ValueError("Pixel sidecar does not match this round or layout")
        self.actual = [float(t * Fraction(p, q)) * 1000 for t, p, q in ticks]
        if (any(abs(a - b) > 0.001 for a, b in zip(self.times, self.actual, strict=True))
                or any(a >= b for a, b in zip(self.actual, self.actual[1:]))):
            raise ValueError("Pixel timestamps differ from the registered timeline")
        self.focus = manifest["focus"]
        self.reads = 0

    def _window(self, i):
        left, top, right, bottom = self.binding["bounds"]
        shape = (bottom - top, right - left, 3)
        data = self.archive.read(f"{i}.bgr")
        self.reads += 1
        return np.frombuffer(data, dtype=np.uint8).reshape(shape)

    def _exact(self, time):
        index = self.index.get(round(time, 3))
        if index is None:
            raise ValueError("Requested time is outside the native pixel grid")
        return index

    def _roi(self, i, rect):
        if not rect or list(rect) != self.binding["rect"]:
            raise ValueError("Requested crop differs from the captured minimap")
        x, y, w, h = rect
        left, top, _, _ = self.binding["bounds"]
        return self._window(i)[y-top:y-top+h, x-left:x-left+w].copy()

    def crops(self, rect, times):
        for t in sorted(set(times)):
            yield t, self._roi(self._exact(t), rect)

    def nearest(self, rect, time):
        """Replicate the slot reader's tie break and 8.4 ms acceptance window."""
        i = bisect_left(self.actual, time)
        nearest = min((j for j in (i - 1, i) if 0 <= j < len(self.times)),
                      key=lambda j: abs(self.actual[j] - time))
        if abs(self.actual[nearest] - time) <= 8.4:
            return self.actual[nearest], self._roi(nearest, rect)
        return None

    def marks(self, plan, native_size, radius):
        if (plan["media_sha256"] != self.binding["media_sha256"]
                or list(plan["rect"]) != self.binding["rect"]
                or native_size and list(native_size) != self.binding["native_size"]):
            raise ValueError("Mark request and pixel binding disagree")
        width, height = self.binding["native_size"]
        left, top, right, bottom = self.binding["bounds"]
        x, y, _, _ = plan["rect"]
        result = {}
        for item in plan["requests"]:
            image = self._window(self._exact(item["video_ms"]))
            for box in item["boxes"]:
                a, b = map(round, box["center_px"])
                u, v = x + a, y + b
                if not (radius <= u < width - radius and radius <= v < height - radius):
                    continue
                if not (left + radius <= u < right - radius and top + radius <= v < bottom - radius):
                    raise ValueError("Mark request exceeds the captured border")
                u -= left
                v -= top
                result[box["detection_id"]] = image[
                    v-radius:v+radius+1, u-radius:u+radius+1
                ].copy()
        return result

    def focus_card(self, time):
        i = self._exact(time)
        card = self.focus.get(str(i))
        return dict(card) if card else None


def active(media):
    """Look up pixels only within the current solve, never fall back to other media."""
    cached = _active.get()
    if cached is not None and Path(media).resolve() != cached.path:
        raise ValueError("Pixel replay requested the wrong media")
    return cached


@contextmanager
def use(path, expected, raw, source):
    """Read from the same file descriptor whose digest was verified."""
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("Pixel archive digest mismatch")
        file.seek(0)
        with ZipFile(file) as archive:
            cache = _Pixels(archive, _binding(raw, source), source["media_path"])
            token = _active.set(cache)
            try:
                yield cache
            finally:
                _active.reset(token)
