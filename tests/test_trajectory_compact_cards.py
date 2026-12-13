"""A compact broadcast uses name-over-HP cards instead of the standard layout."""

import numpy as np
import pytest

from src.vod_enrichment.rings import text_mask
from src.vod_enrichment.trajectory_video_hud import RoundHUD, compact_bar_color


def sample():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    members, templates = [], []
    for i in range(10):
        team = "A" if i < 5 else "B"
        image = frame if i < 5 else frame[:, ::-1]
        x, y, w, h = 95, 586 + (i % 5) * 100, 145, 21
        image[y + 3 : y + 12, x : x + 55] = 255
        image[y + 23 : y + 35, x + 24 : x + 47] = 255
        image[y + 30 : y + 36, x + 55 : x + 198] = (
            (220, 240, 20) if i < 5 else (5, 5, 235)
        )
        rect = [x if i < 5 else 1920 - x - w, y, w, h]
        mask = text_mask(frame, rect)
        templates.append(
            dict(
                rect=rect,
                shape=list(mask.shape),
                white_pixels=np.flatnonzero(mask).tolist(),
            )
        )
        members.append(dict(player_uid=str(i), name=str(i), team_uid=team))
    return frame, dict(
        hud_card_profile="name_over_hp", name_templates=templates, roster=members
    )


def test_compact_reader_uses_name_and_hp_without_inventing_other_fields():
    frame, source = sample()
    reader = RoundHUD(source, {"dependency": "not-a-standard-layout"})
    reader.observe("r", 1000, frame, True)
    assert len(reader.life) == 10
    binding = reader.details[1000]["team_bindings"]
    assert binding["teal"]["team_uid"] == "A"
    assert binding["red"]["team_uid"] == "B"
    for slot in reader.slots[0]["hud_life"]["slots"]:
        assert set(slot["raw"]) == {"name"}
    frame[586:607, 95:240] = 0
    frame[716:722, 150:293] = 0
    reader.observe("r", 1250, frame, True)
    assert set(reader.life) == {str(i) for i in range(2, 10)}
    reader.observe("r", 1500, frame, True, broadcast_replay=True)
    assert not reader.life


def test_compact_color_requires_digits_and_coherent_team_strip():
    frame, source = sample()
    template = source["name_templates"][0]
    assert compact_bar_color(frame, template, "left") == "teal"
    frame[609:621, 119:142] = 0
    assert compact_bar_color(frame, template, "left") is None
    with pytest.raises(ValueError, match="profile"):
        RoundHUD(dict(source, hud_card_profile="other"), {})


def test_compact_color_only_uses_rows_of_the_confirmed_strip():
    frame, source = sample()
    left = source["name_templates"][0]
    frame[607:616, 158:242] = frame[622:628, 158:242] = (10, 10, 150)
    assert compact_bar_color(frame, left, "left") == "teal"
    frame[616:622, 158:200] = (5, 5, 235)
    assert compact_bar_color(frame, left, "left") is None
