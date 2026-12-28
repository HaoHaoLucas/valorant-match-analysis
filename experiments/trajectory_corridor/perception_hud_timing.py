"""Video-only checks for standard international HUDs at multiple native sizes."""

from dataclasses import asdict
from math import isfinite
from statistics import median

import cv2
import numpy as np

from src.vod_enrichment import smoke_layout
from src.vod_enrichment.hud_candidates import card_rect, health_bar_evidence
from src.vod_enrichment.rings import name_template, name_visible
from src.vod_enrichment.trajectory_countdown import fit_countdown
from src.vod_enrichment.trajectory_stage1_video import _colour_evidence

from .perception_registration import outline_displacements


SIZES = ((1280, 720), (1920, 1080), (2560, 1440))


def timer_crop(luma):
    """Read the fixed timer region from the unpadded native 8-bit Y plane."""
    if luma.ndim != 2 or luma.dtype != np.uint8 or luma.shape[::-1] not in SIZES:
        raise ValueError("Unsupported native timer plane")
    width = luma.shape[1]
    x = round(100 * width / 1920)
    y = round(98 * width / 1920)
    region = luma[:y, width // 2 - x : width // 2 + x]
    return cv2.resize(region, (200, 98))[:75, 40:160]


def countdown_candidates(readings):
    """Keep rejected fits. A score/round check is still required for enrollment."""
    readings = tuple(readings)
    guesses = []
    last = None
    for pts, value in readings:
        if not isfinite(pts) or (last is not None and last >= pts):
            raise ValueError("Non-increasing native video timestamps")
        if value is not None and (type(value) is not int or not 0 <= value < 600):
            raise ValueError("Invalid timer reading")
        last = pts
        if value not in (99, 98, 97):
            continue
        origin = pts - 1000 * (99 - value)
        if not guesses or origin > guesses[-1] + 5000:
            guesses.append(origin)
    return [
        dict(coarse_start_ms=guess, fit=asdict(fit_countdown(readings, guess)))
        for guess in guesses
    ]


def standard_hud(image):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a native BGR image")
    if image.shape[1::-1] not in SIZES:
        raise ValueError("Unsupported HUD dimensions")
    if image.shape[:2] == (1080, 1920):
        return image
    return cv2.resize(image, (1920, 1080))


def standard_templates(image):
    """Use this only after independently verifying the visible names and order."""
    hud = standard_hud(image)
    templates = [name_template(hud, *divmod(i, 5)) for i in range(10)]
    if any(len(t["white_pixels"]) < 12 for t in templates):
        raise ValueError("Incomplete name template")
    return templates


def standard_slots(image, templates, layout):
    """Expose positive bar evidence independently of the observer or killfeed."""
    if len(templates) != 10:
        raise ValueError("Expected ten standard templates")
    hud = standard_hud(image)
    result = []
    for i, template in enumerate(templates):
        named = name_visible(hud, template)
        x, y, w, h = card_rect(layout, i)
        card = hud[y : y + h, x : x + w]
        side = "left" if i < 5 else "right"
        bar = health_bar_evidence(card, side, named)
        if side == "right":
            card = card[:, ::-1]
        color = _colour_evidence(card[37:44, 60:310])["label"] if named else None
        result.append(
            dict(
                slot_index=i,
                named=named,
                color=color,
                life="alive" if bar["active_candidate"] else "unknown",
                bar=bar,
            )
        )
    return result


def independent_outline(frame, registration, reference):
    """Check an unused native frame. Do not refit from this check or any actor."""
    x, y, w, h = registration["rect"]
    if (
        list(frame.shape[1::-1]) != registration["native_size"]
        or frame.shape[1::-1] not in SIZES
        or min(x, y) < 0
        or x + w > frame.shape[1]
        or y + h > frame.shape[0]
    ):
        raise ValueError("Registration does not match native dimensions")
    roi = frame[y : y + h, x : x + w]
    layout = smoke_layout.check(roi, reference)
    shifts = outline_displacements(
        roi, reference["mask"], radius=round(8 * frame.shape[0] / 1080)
    )
    return dict(layout=layout, **shifts)


def independent_summary(rows, *, template_ms, native_height):
    """Require disjoint frame times. Retain the observed shifts in native pixels."""
    if native_height not in {h for _, h in SIZES} or not isfinite(template_ms):
        raise ValueError("Invalid template metadata")
    seen = set()
    residuals = []
    for row in rows:
        t = row["video_ms"]
        if not isfinite(t) or t in seen or abs(t - template_ms) < 1:
            raise ValueError("Check must use distinct non-template PTS")
        seen.add(t)
        g = row["global_match"]
        if row["layout"]["coordinate_transform_valid"] and g["reason"] is None:
            err = float(np.hypot(g["dx_px"], g["dy_px"]))
            if not isfinite(err):
                raise ValueError("Non-finite displacement")
            residuals.append(err)
    return dict(
        attempted=len(seen),
        supported=len(residuals),
        median_native_px=median(residuals) if residuals else None,
        maximum_native_px=max(residuals, default=None),
        native_height=native_height,
    )
