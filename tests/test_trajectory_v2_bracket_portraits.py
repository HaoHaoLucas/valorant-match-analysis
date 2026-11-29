import numpy as np
import pytest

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
    assert brackets.withhold_unsupported_brackets(dict(frames=frames), source, {}) == 2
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
    for state in states:
        state["break_before"] = False
    assert brackets.withhold_unsupported_brackets(dict(frames=frames), source, {}) == 3
    assert states[2]["position"] is None


@pytest.mark.parametrize("named,synthetic,keep", [(False, False, False), (True, True, False),
                                                   (True, False, True)])
def test_weak_endpoints_need_a_witness_on_an_unbroken_native_track(monkeypatch, named, synthetic, keep):
    # Even richly textured static map art matches at all three timestamps.
    image = np.random.default_rng(1).integers(10, 240, (32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(brackets, "_crops_at",
                        lambda path, rect, times: ((t, image) for t in sorted(times)))
    observations = []
    frames = []
    for time in range(0, 1600, 100):
        did = str(time)
        det = dict(detection_id=did, center_px=[16, 16])
        if time != 700 or not synthetic:
            det["detector_score"] = .9
        observations.append(dict(video_ms=time, view_valid=True, roi_px=[0, 0, 32, 32], detections=[det]))
        if time not in (0, 700, 1400, 1500):
            continue
        state = dict(player_uid="u", position=[16, 16], position_source="tracked",
                     identity_status="ambiguous", observation_ids=[did], life_state="alive")
        if time == 700:
            state.update(position_source="interpolated", method="v2_bracket",
                         observation_ids=[], support_ids=["0", "1400"])
        elif time == 1500 and named:
            state.update(position_source="observed", identity_status="assigned")
        frames.append(dict(video_ms=time, players=[state]))
    source = dict(media_path="clip", avatar_diameter_px=8, minimap_team_uid="team",
                  registration=dict(rect=[0, 0, 32, 32], homography=np.eye(3)))
    assert brackets.withhold_unsupported_brackets(dict(frames=frames), source,
                                                  dict(observations=observations)) == int(not keep)
    assert (frames[1]["players"][0]["position"] is not None) == keep


def test_full_observer_map_needs_no_portrait_pass():
    assert brackets.withhold_unsupported_brackets({}, {}, {}) == 0
