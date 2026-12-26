"""Measure the 720p minimap Spike and its independently named holder."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_visual_trials import transform

from .countdown_capture import digest


@dataclass(frozen=True)
class CarrierEvidence:
    round_uid: str
    media_sha256: str
    rect: tuple
    readings: tuple  # (native video_ms, named player or None, plot position or None)


def _templates():
    # An inverted bright triangular outline with a dark interior. Chroma
    # has a wider footprint than luminance in subsampled broadcasts.
    y, x = np.mgrid[-5:6, -5:6].astype("float32")
    triangle = np.minimum(y + 3.5, (4.6 - y) * 0.55 - np.abs(x))
    outer = np.clip(1.05 + triangle * 1.6, 0, 1)
    border = outer * np.clip(2.05 - triangle * 1.15, 0, 1)
    core = np.minimum(outer, 1 - border)
    return border - 0.7 * core, cv2.GaussianBlur(outer, (5, 5), 1.2)


_OUTLINE, _COLOR = _templates()


def _candidates(roi):
    b, g, r = cv2.split(roi)
    yellow = cv2.subtract(cv2.min(g, r), b)
    mask = ((cv2.min(g, r) > 115) & (yellow > 44)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(mask, np.ones((3, 3), np.uint8))
    )
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (5 <= w <= 15 and 5 <= h <= 15 and 23 <= area <= 155):
            continue
        region = np.s_[y : y + h, x : x + w]
        ys, xs = np.nonzero((labels[region] == k) & mask[region])
        if len(xs) < 4:
            continue
        cx, cy = round(x + xs.mean()), round(y + ys.mean())
        if min(cx, cy, roi.shape[1] - cx - 1, roi.shape[0] - cy - 1) < 7:
            continue
        window = np.s_[cy - 7 : cy + 8, cx - 7 : cx + 8]
        tile = yellow[window].astype("float32")
        gray = cv2.cvtColor(roi[window], cv2.COLOR_BGR2GRAY).astype("float32")
        color = cv2.matchTemplate(tile, _COLOR, cv2.TM_CCOEFF_NORMED)
        bright = cv2.matchTemplate(gray, _OUTLINE, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(0.5 * color + 0.5 * bright)
        box = np.s_[dy : dy + 11, dx : dx + 11]
        col, lum = tile[box], gray[box]
        clear = (
            color[dy, dx] > 0.54
            and bright[dy, dx] > 0.14
            and col[_COLOR > 0.6].mean() - col[_COLOR < 0.25].mean() > 23
            and lum[_OUTLINE > 0.75].mean() - lum[_OUTLINE < -0.3].mean() > 15
        )
        yield score, (cx + dx - 2, cy + dy - 2), clear


def marker(roi, registration):
    """Return the implied portrait center only for a unique compact marker."""
    candidates = sorted(_candidates(roi), reverse=True)
    if not candidates:
        return None
    score, (x, y), clear = candidates[0]
    if (
        not clear
        or score < 0.43
        or (len(candidates) > 1 and score - candidates[1][0] <= 0.06)
    ):
        return None
    # Median offset measured on isolated, confidently assigned portraits.
    point = transform((x + 5, y - 4), registration)
    return point if valid_point(point) else None


def sample_times(raw):
    return [o["video_ms"] for o in raw["observations"] if valid_minimap_frame(o)][::3]


def capture(video, raw, source):
    """Pair both badges on the same decoded frame at each sampled detector PTS."""
    import av

    from .carrier_cards import named_carrier

    media = digest(Path(video))
    if (
        media != raw["provenance"]["media_sha256"]
        or media != source["media_sha256"]
        or raw["asset_id"] != media[:24]
        or raw["provenance"].get("matched_replay_positions_used") is not False
    ):
        raise ValueError("Unmatched carrier source")
    reg = source["registration"]
    x, y, w, h = reg["rect"]
    if (
        reg["native_size"] != [1280, 720]
        or source.get("hud_card_profile") != "name_over_hp"
        or w != h
        or min(x, y) < 0
        or w <= 0
        or x + w > 1280
        or y + h > 720
    ):
        raise ValueError("Unsupported carrier layout")
    times = sample_times(raw)
    readings = []
    if times:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            container.seek(
                max(0, int(times[0] / 1000 / stream.time_base) - 1), stream=stream
            )
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                t = float(frame.pts * frame.time_base * 1000)
                requested = times[len(readings)]
                if t < requested - 0.001:
                    continue
                if abs(t - requested) > 0.001 or (frame.width, frame.height) != (
                    1280,
                    720,
                ):
                    raise ValueError("Unmatched native carrier frame")
                image = frame.to_ndarray(format="bgr24")
                holder = named_carrier(image, source)
                readings.append(
                    (
                        requested,
                        holder and holder["player_uid"],
                        marker(image[y : y + h, x : x + w], reg),
                    )
                )
                if len(readings) == len(times):
                    break
    if len(readings) != len(times):
        raise ValueError("Incomplete carrier capture")
    return CarrierEvidence(
        raw["frames"][0]["round_uid"], media, tuple(reg["rect"]), tuple(readings)
    )
