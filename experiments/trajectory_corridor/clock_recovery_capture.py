"""Extract clock-only HUD evidence from the exact video used by the first pass."""

from dataclasses import dataclass, replace
from pathlib import Path

from src.vod_enrichment.trajectory_clock_repeats import banner_rows, repeat_windows
from src.vod_enrichment.trajectory_clock_overflow import (
    overflow_windows,
    stack_frame,
    trace_overflow,
)
from src.vod_enrichment.trajectory_clock_resume import resume_window
from .clock_recovery import observe_evidence
from .countdown_capture import TimerAtlas, digest, glyphs

import cv2
import numpy as np


def _banner_windows(feed, frames):
    windows = []
    for _, episodes, reads in repeat_windows(feed):
        begin = max(frames[0]["video_ms"], episodes[0]["video_ms"] - 350)
        end = min(frames[-1]["video_ms"], reads[-1]["video_ms"] + 250)
        times = {
            t
            for e in episodes
            for t in (
                e["video_ms"],
                e["last_seen_ms"],
                *(r["video_ms"] for r in e["readings"]),
            )
            if begin <= t <= end
        }
        times.update(
            f["video_ms"]
            for f in frames
            if begin <= f["video_ms"] <= end
            and (f.get("cut") or f.get("validity", {}).get("cut"))
        )
        windows.append((begin, end, times))
    merged = []
    for begin, end, times in sorted(windows, key=lambda w: w[0]):
        if merged and begin <= merged[-1][1] + 0.001:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2].update(times)
        else:
            merged.append([begin, end, times])
    return merged


def _video_frames(video, windows, *, every_frame=False):
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for begin, end, times in windows:
            required = {round(t, 3) for t in times}
            container.seek(
                max(0, int(begin / 1000 / stream.time_base) - 1), stream=stream
            )
            previous = None
            tick = begin
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                pts = float(frame.pts * frame.time_base * 1000)
                if pts < begin - 0.001:
                    continue
                if pts > end + 0.001:
                    break
                if previous is not None and pts <= previous:
                    raise ValueError("Non-increasing banner PTS")
                previous = pts
                # Include every exact OCR and cut PTS in addition to 20 Hz samples.
                if (
                    not every_frame
                    and pts + 0.001 < tick
                    and round(pts, 3) not in required
                ):
                    continue
                while tick <= pts + 0.001:
                    tick += 50
                yield pts, frame.to_ndarray(format="bgr24")


def _banners(video, windows):
    return {pts: banner_rows(image) for pts, image in _video_frames(video, windows)}


def _overflow(video, feed, frames):
    for event, start, end in overflow_windows(feed):
        samples = {}
        windows = [(max(start, frames[0]["video_ms"]), end, ())]
        for pts, image in _video_frames(video, windows, every_frame=True):
            samples[round(pts, 3)] = stack_frame(image)
        trace = trace_overflow(feed, event, frames, samples)
        if trace is not None:
            yield trace


def _red_seconds(atlas, luma, red):
    """Read the two leading digits of the red seconds and hundredths display."""
    choices = []
    # The red display has a much lower luma than the white opening digits.
    # Reject conflicting masks and shapes with no visible fractional part.
    for level in (49, 50, 51, 52):
        parts = glyphs(np.uint8((luma > level) & (red > 170)) * 255)
        if (
            len(parts) != 4
            or parts[1][0] + parts[1][2] / 2 >= 40
            or parts[2][0] + parts[2][2] / 2 <= 45
        ):
            continue
        tens, units = (atlas._digit(w, image.tobytes()) for _, image, w in parts[:2])
        if tens is not None and units is not None:
            choices.append(10 * tens + units)
    if len(choices) < 2 or len(set(choices)) != 1 or not 0 <= choices[0] < 15:
        return None
    return int(choices[0])


def _resume_digits(video, atlas, rect, start, stop):
    """Decode only the chosen native interval, including the final red seconds."""
    import av

    x, y, w, h = rect
    if any(type(a) is not int for a in rect) or min(x, y) < 0 or min(w, h) <= 0:
        raise ValueError("Invalid registered clock crop")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        container.seek(max(0, int(start / 1000 / stream.time_base) - 1), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts = float(frame.pts * frame.time_base * 1000)
            if pts < start - 0.001:
                continue
            if pts > stop + 0.001:
                break
            if (
                x + w > frame.width
                or y + h > frame.height
                or frame.format.name
                not in ("yuv420p", "yuvj420p", "yuv422p", "yuv444p")
            ):
                raise ValueError("Unsupported timer image")
            plane, _, cr = frame.planes
            luma = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)[
                y : y + h, x : x + w
            ]
            if luma.shape != (75, 120):
                luma = cv2.resize(luma, (120, 75))
            value = atlas.read(luma)
            if value is None:
                # Scale the registered crop to native chroma sampling. Read the
                # actual Cr plane so spectator tint is not mistaken for white.
                sx, sy = frame.width // cr.width, frame.height // cr.height
                chroma = np.frombuffer(cr, dtype=np.uint8).reshape(-1, cr.line_size)[
                    y // sy : (y + h + sy - 1) // sy, x // sx : (x + w + sx - 1) // sx
                ]
                if chroma.max() > 170:
                    red = cv2.resize(chroma, (120, 75), interpolation=cv2.INTER_NEAREST)
                    value = _red_seconds(
                        atlas, luma, cv2.dilate(red, np.ones((3, 3), np.uint8))
                    )
            yield pts, value


@dataclass
class ClockReader:
    video: Path
    media_sha256: str
    atlas_sha256: str
    atlas: TimerAtlas
    rect: tuple[int, int, int, int]

    @classmethod
    def open(cls, video, atlas, timer):
        options = atlas if isinstance(atlas, (tuple, list)) else (atlas,)
        # Different recordings may use different leave-video-out atlases.
        # Select by the original receipt before reading a single timer glyph.
        glyphs = timer["atlas_sha256"]
        selected = next((path for path in options if digest(path) == glyphs), None)
        media = digest(video)
        if media != timer["media_sha256"] or selected is None:
            raise ValueError("Changed clock media or timer atlas")
        return cls(
            video, media, glyphs, TimerAtlas.load(selected), tuple(timer["rect"])
        )

    def later_readings(self, original):
        if self.media_sha256 != original.media_sha256:
            raise ValueError("Mismatched clock media")
        origin = original.timer.origin_ms
        if origin is None:
            return
        start = max(original.video_window[0], origin + 16600)
        stop = min(original.video_window[1], origin + 89000)
        if start < stop:
            yield from _resume_digits(self.video, self.atlas, self.rect, start, stop)

    def observe(self, original, frames, feed):
        if self.media_sha256 != original.media_sha256:
            raise ValueError("Mismatched clock media")
        images, readings = {}, []
        if original.timer.origin_ms is not None:
            if not original.blocked_pts:
                windows = _banner_windows(feed, frames)
                if windows:
                    images = _banners(self.video, windows)
            elif (interval := resume_window(original)) is not None:
                start, stop = interval
                if any(t >= start for _, t in original.appearances):
                    readings = list(
                        _resume_digits(self.video, self.atlas, self.rect, start, stop)
                    )
        evidence = observe_evidence(
            original, frames, feed, images=images, readings=readings
        )
        if evidence.repeats:
            evidence = replace(
                evidence, overflow=tuple(_overflow(self.video, feed, frames))
            )
        return evidence
