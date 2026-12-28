"""Independent timer, native-size and HUD checks for the broadcast audit."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.trajectory_corridor.perception_hud_timing import (
    SIZES,
    countdown_candidates,
    independent_outline,
    independent_summary,
    standard_slots,
    standard_templates,
    timer_crop,
)
from src.vod_enrichment.hud_candidates import card_rect


LAYOUT = json.loads(
    (
        Path(__file__).parents[1] / "src/vod_enrichment/hud_americas2026.json"
    ).read_bytes()
)


@pytest.mark.parametrize("width,height", SIZES)
def test_native_timer_region_takes_luma_and_does_not_read_padding(width, height):
    raw = np.zeros((height, width + 37), dtype=np.uint8)
    raw[:, width:] = 255
    raw[: round(98 * width / 1920), width // 2 - 100 : width // 2 + 100] = 129
    assert np.all(timer_crop(raw[:, :width]) == 129)
    with pytest.raises(ValueError):
        timer_crop(raw)


def test_candidate_clock_retains_short_rejected_window_and_full_fit():
    pts = [i * 1000 / 30 for i in range(30 * 12)]
    clock = [(t, 99 - int(t // 1000)) for t in pts]
    clock += [(t + 25000, v) for t, v in clock[:90]]
    first, second = countdown_candidates(clock)
    assert countdown_candidates(iter(clock)) == [first, second]
    assert first["fit"]["origin_ms"] == pytest.approx(-1000 / 60)
    assert len(first["fit"]["transitions"]) == 11
    assert second["fit"]["reason"] == "insufficient_edges"
    with pytest.raises(ValueError):
        countdown_candidates(clock * 2)
    with pytest.raises(ValueError):
        countdown_candidates([(10, 600)])
    assert countdown_candidates([(10, None)]) == []


def card_image():
    image = np.zeros((1080, 1920, 3), np.uint8)
    for i in range(10):
        x, y, w, h = card_rect(LAYOUT, i)
        roi = image[y : y + h, x : x + w]
        cv2.putText(roi, f"Name{i}", (98, 25), 0, 0.6, (255, 255, 255), 2)
        if i >= 5:
            roi = roi[:, ::-1]
        roi[16:25, 277:285] = 255
        roi[37:44, 60:290] = (0, 0, 243) if i < 5 else (225, 232, 0)
    return image


@pytest.mark.parametrize("size", SIZES)
def test_named_bar_is_positive_evidence_and_missing_bar_is_unknown(size):
    image = cv2.resize(card_image(), size)
    templates = standard_templates(image)
    slots = standard_slots(image, templates, LAYOUT)
    assert [s["color"] for s in slots] == ["red"] * 5 + ["teal"] * 5
    assert {s["life"] for s in slots} == {"alive"}
    blank = np.zeros_like(image)
    slots = standard_slots(blank, templates, LAYOUT)
    assert all(s["life"] == "unknown" and not s["named"] for s in slots)
    with pytest.raises(ValueError):
        standard_templates(blank)
    with pytest.raises(ValueError):
        standard_slots(image, templates[:9], LAYOUT)


def test_holdout_has_no_template_or_duplicated_pts_and_retains_failures():
    positive = dict(
        video_ms=1100,
        layout={"coordinate_transform_valid": True},
        global_match=dict(reason=None, dx_px=3, dy_px=4),
    )
    rows = [
        positive,
        dict(positive, video_ms=1200, global_match={"reason": "weak_match"}),
        dict(positive, video_ms=1300, layout={"coordinate_transform_valid": False}),
    ]
    info = independent_summary(rows, template_ms=1000, native_height=1440)
    assert (info["supported"], info["attempted"]) == (1, 3)
    assert info["median_native_px"] == info["maximum_native_px"] == 5
    for times in [rows + [positive], [dict(positive, video_ms=1000)]]:
        with pytest.raises(ValueError):
            independent_summary(times, template_ms=1000, native_height=1440)
    with pytest.raises(ValueError):
        independent_outline(
            card_image(), {"rect": [20, 20, 380, 380], "native_size": [1280, 720]}, {}
        )
