"""Capture independent timer and spike observations at original frame timestamps."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.vod_enrichment.trajectory_clock import FrameIndex
from src.vod_enrichment.trajectory_clock_repeats import BannerTrace, trace_repeats

from .clock_recovery_capture import _banner_windows, _banners
from .countdown_capture import digest


@dataclass(frozen=True)
class TailEvidence:
    round_uid: str
    media_sha256: str
    # One row per decoded frame, including unreadable frames. Missing ranges
    # between requested windows can never provide clock support.
    readings: tuple[tuple[float, str, int | None], ...]
    repeats: tuple[BannerTrace, ...] = ()


def read_display(atlas, luma, chroma):
    """Read the standard 16:9 timer, using red Cr for the two non-white states."""
    if (
        luma.shape != (98, 200)
        or chroma.shape != (49, 100)
        or luma.dtype != np.uint8
        or chroma.dtype != np.uint8
    ):
        raise ValueError("Invalid timer crop")
    crop = luma[:75, 40:160]
    digit = atlas.read(crop)
    if digit is not None:
        return "white", digit
    if np.count_nonzero(crop[26:66, 15:105] > 150) >= 20:
        return "unknown", None
    # The triangular spike extends below the red digits on both compact and
    # large HUDs. Its narrow centre has less ink than either row of digits.
    widths = np.count_nonzero(chroma[9:44, 34:66] > 170, axis=1)
    n = widths.sum()
    tip = widths[22:].sum()
    if (
        105 <= n <= 425
        and widths[:10].max() >= 15
        and widths[12:19].min() <= 14
        and 8 <= tip <= 150
    ):
        return "spike", None
    if widths[:27].sum() >= 210 and widths[:7].sum() <= 32:
        return "red", None
    return ("blank" if widths[:27].sum() < 10 else "unknown"), None


def capture_tail(video, atlas, raw):
    """Decode the supplied video and bind the timer to the frozen raw PTS grid."""
    import av

    media = digest(Path(video))
    if (
        media != raw["provenance"]["media_sha256"]
        or raw["provenance"]["matched_replay_positions_used"] is not False
        or raw["asset_id"] != media[:24]
    ):
        raise ValueError("Unmatched timer source")
    index = FrameIndex(raw["frames"])
    if not index.times:
        raise ValueError("Empty capture")
    uid = index.frames[0]["round_uid"]
    if any(f["round_uid"] != uid for f in index.frames):
        raise ValueError("Multiple rounds in timer capture")
    readings = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        start = int(index.times[0] / 1000 / stream.time_base)
        container.seek(max(0, start - 1), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base * 1000)
            if t < index.times[0] - 0.001:
                continue
            if t > index.times[-1] + 0.001:
                break
            i = len(readings)
            if i >= len(index.times) or abs(t - index.times[i]) > 0.001:
                raise ValueError("Native timer PTS disagree with capture")
            w, h = frame.width, frame.height
            if frame.format.name != "yuv420p" or (w, h) not in (
                (1280, 720),
                (1920, 1080),
            ):
                raise ValueError("Unsupported timer video")
            y, _, cr = frame.planes
            dx, dy = round(100 * w / 1920), round(98 * h / 1080)
            left, right = w // 2 - dx, w // 2 + dx
            luma = np.frombuffer(y, np.uint8).reshape(-1, y.line_size)
            red = np.frombuffer(cr, np.uint8).reshape(-1, cr.line_size)
            state = read_display(
                atlas,
                cv2.resize(luma[:dy, left:right], (200, 98)),
                cv2.resize(
                    red[: (dy + 1) // 2, left // 2 : (right + 1) // 2], (100, 49)
                ),
            )
            readings.append((index.times[i], *state))
    if len(readings) != len(index.times):
        raise ValueError("Incomplete native timer capture")
    repeats = ()
    feed = raw.get("killfeed_evidence")
    if feed:
        if feed["round_uid"] != uid or feed["asset_id"] != raw["asset_id"]:
            raise ValueError("Mismatched feed in timer capture")
        windows = _banner_windows(feed, index.frames)
        if windows:
            repeats = trace_repeats(feed, index.frames, _banners(video, windows))
    return TailEvidence(uid, media, tuple(readings), repeats)
