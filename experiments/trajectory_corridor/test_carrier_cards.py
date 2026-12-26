"""Synthetic compact HUD fixtures with independent name and HP evidence."""

import cv2
import numpy as np
import pytest

from src.vod_enrichment.rings import text_mask

from . import carrier_cards as cards


def _draw_badge(image, i, *, offset=0):
    left = i < 5
    x = 10 if left else 1250
    y = round((585 + 100 * (i % 5)) * 2 / 3) + 33
    mask = cards._BADGE[:, ::-1] if left else cards._BADGE
    image[y : y + 19, x + offset : x + offset + 20] = 240 * mask[:, :, None]


def _fixture(*badges, hue=178):
    full = np.zeros((1080, 1920, 3), np.uint8)
    roster = []
    rects = []
    color = tuple(
        int(v)
        for v in cv2.cvtColor(np.uint8([[[hue, 246, 246]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    for i in range(10):
        left = i < 5
        rect = (
            [94, 585 + 100 * i, 138, 22]
            if left
            else [1670, 585 + 100 * (i - 5), 157, 22]
        )
        x, y, w, h = rect
        # Distinctive white lettering inside each card's registered box.
        cv2.putText(
            full, f"P{i}", (x + 5, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,) * 3, 2
        )
        side = full if left else full[:, ::-1]
        u = x if left else full.shape[1] - x - w
        side[y + h + 5 : y + h + 16, u + h + 2 : u + h + 12] = 255
        side[y + h + 9 : y + h + 15, u + 3 * h - 5 : u + 7 * h + 5] = color
        rects.append(rect)
        roster.append(dict(player_uid=f"slot-{i}"))
    im = cv2.resize(full, (1280, 720))
    hud = cv2.resize(im, (1920, 1080))
    templates = []
    for rect in rects:
        mask = text_mask(hud, rect)
        templates.append(
            dict(
                rect=rect,
                shape=list(mask.shape),
                white_pixels=np.flatnonzero(mask).tolist(),
            )
        )
    for i in badges:
        _draw_badge(im, i)
    return im, dict(
        hud_card_profile="name_over_hp", name_templates=templates, roster=roster
    )


@pytest.mark.parametrize("slot", range(10))
def test_native_named_card_on_both_sides(slot):
    hue = 178 if slot < 5 else 91
    image, source = _fixture(slot, hue=hue)
    before = image.copy()
    evidence = cards.named_carrier(image, source)
    assert evidence["player_uid"] == f"slot-{slot}"
    assert evidence["slot_index"] == slot
    assert evidence["team_color"] == ("red" if slot < 5 else "teal")
    assert evidence["score"] > 0.95
    x, y, w, h = evidence["badge_rect"]
    assert (w, h) == (20, 19)
    assert np.count_nonzero(image[y : y + h, x : x + w, 0]) == cards._BADGE.sum()
    assert np.array_equal(image, before)


def test_must_not_assign_without_badge_or_on_conflict():
    image, source = _fixture()
    # A yellow minimap mark and the KDA eye alone cannot name a holder.
    cv2.circle(image, (125, 160), 5, (0, 240, 240), 2)
    cv2.ellipse(image, (1072, 458), (6, 4), 0, 0, 360, (255,) * 3, 2)
    assert cards.named_carrier(image, source) is None
    image, source = _fixture(0, 9)
    assert cards.named_carrier(image, source) is None
    source["name_templates"][0]["white_pixels"] = []
    assert cards.named_carrier(image, source) is None


def test_requires_positive_pixels_in_name_and_living_bar():
    image, source = _fixture(0)
    image[390:405, 62:155] = 0
    assert cards.named_carrier(image, source) is None
    image, source = _fixture(0)
    image[405:420, 62:205] = 0
    assert cards.named_carrier(image, source) is None
    image, source = _fixture(0, hue=168)
    assert cards.named_carrier(image, source) is None


def test_rejects_card_animation_and_unsupported_layouts():
    image, source = _fixture()
    _draw_badge(image, 9, offset=8)
    assert cards.named_carrier(image, source) is None
    image, source = _fixture(9)
    assert cards.named_carrier(None, source) is None
    assert cards.named_carrier(cv2.resize(image, (1920, 1080)), source) is None
    assert cards.named_carrier(image.astype("float32"), source) is None
    assert (
        cards.named_carrier(image, {**source, "hud_card_profile": "standard"}) is None
    )


def test_rejects_missing_and_ambiguous_metadata():
    image, source = _fixture(3)
    assert cards.named_carrier(image, {**source, "name_templates": []}) is None
    assert (
        cards.named_carrier(image, {**source, "roster": source["roster"][:-1]}) is None
    )
    templ = source["name_templates"][3]
    templ["white_pixels"] = [-1]
    assert cards.named_carrier(image, source) is None
    image, source = _fixture(3)
    source["name_templates"][3], source["name_templates"][2] = (
        source["name_templates"][2],
        source["name_templates"][3],
    )
    assert cards.named_carrier(image, source) is None
    image, source = _fixture(3)
    source["roster"][7]["player_uid"] = "slot-3"
    assert cards.named_carrier(image, source) is None


def test_compressed_row_still_requires_strict_red_support():
    image, source = _fixture(0)
    # Simulate a row with red pixels and a substantial magenta-tinged part.
    # The strict row finder alone misses it, but the bar is independently red.
    magenta = cv2.cvtColor(np.uint8([[[168, 252, 249]]]), cv2.COLOR_HSV2BGR)[0, 0]
    image[410:415, 122:148] = magenta
    hud = cv2.resize(image, (1920, 1080))
    assert cards.compact_bar_color(hud, source["name_templates"][0], "left") is None
    assert cards.named_carrier(image, source)["team_color"] == "red"
