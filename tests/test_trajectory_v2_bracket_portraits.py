import numpy as np

from src.vod_enrichment import trajectory_v2_bracket_portraits as brackets


def test_distant_bracket_requires_both_portraits_at_one_location(monkeypatch):
    # Nearby interpolation, a matching portrait, different texture and an empty map.
    rng = np.random.default_rng(42)
    portrait = rng.integers(30, 190, size=(7, 7, 3), dtype=np.uint8)
    different = 255 - portrait
    images = {}
    frames = []
    for time in (0, 100, 600, 700, 800, 1400):
        image = np.full((30, 30, 3), 50, dtype=np.uint8)
        if time in (0, 600, 1400):
            image[12:19, 12:19] = portrait
        elif time == 700:
            image[12:19, 12:19] = different
        images[time] = image
        measured = time in (0, 1400)
        player = dict(player_uid="u", position=[25, 35],
                      position_source="observed" if measured else "interpolated",
                      observation_ids=[str(time)] if measured else [],
                      identity_status="assigned" if measured else "ambiguous",
                      life_state="unknown", life_segment_id="life", break_before=False)
        if not measured:
            player.update(method="v2_bracket", conditional_alive=True, support_ids=["0", "1400"])
        frames.append(dict(video_ms=time, players=[player]))

    def crops(path, rect, times):
        assert set(times) == {0, 600, 700, 800, 1400}
        return ((t, images[t]) for t in sorted(times))

    monkeypatch.setattr(brackets, "_crops_at", crops)
    source = dict(media_path="clip", avatar_diameter_px=8, minimap_team_uid="team",
                  registration=dict(rect=[10, 20, 30, 30], homography=np.eye(3)))
    assert brackets.withhold_unsupported_brackets(dict(frames=frames), source) == 2
    states = [frame["players"][0] for frame in frames]
    assert [s["position"] is not None for s in states] == [True, True, True, False, False, True]
    assert states[2]["position_source"] == "interpolated"
    assert states[3]["life_segment_id"] == "life" and "conditional_alive" not in states[3]
    assert "support_ids" not in states[3] and states[-1]["break_before"]

    # A texture matching only the left endpoint cannot certify the middle.
    images[1400][12:19, 12:19] = different
    states[3].update(method="v2_bracket", position=[25, 35], position_source="interpolated",
                     support_ids=["0", "1400"])
    states[4].update(method="v2_bracket", position=[25, 35], position_source="interpolated",
                     support_ids=["0", "1400"])
    assert brackets.withhold_unsupported_brackets(dict(frames=frames), source) == 3
    assert states[2]["position"] is None


def test_full_observer_map_needs_no_portrait_pass():
    assert brackets.withhold_unsupported_brackets({}, {}) == 0
