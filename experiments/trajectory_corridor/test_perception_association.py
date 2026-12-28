from copy import deepcopy

import numpy as np
import pytest

from .perception_association import Association, FEATURES


def scene():
    raw = dict(asset_id="asset", coordinate_space="plot_percent",
               provenance=dict(matched_replay_positions_used=False, upstream=dict(old_positions_used=False)),
               roster=[dict(player_uid=u, team_uid="t", agent="omen") for u in "ab"],
               frames=[], observations=[])
    for i, t in enumerate((0, 33, 67, 100, 133)):
        players = [dict(player_uid=u, life_state="alive", life_segment_id=1) for u in "ab"]
        raw["frames"].append(dict(video_ms=t, round_uid="r", view_valid=True, players=players))
        if i % 2:
            continue
        detection = dict(detection_id=str(i), center_plot=[20 + i * .1, 30], detector_score=.98,
                         visual_identity_scores={"a": .92, "b": .04})
        raw["observations"].append(dict(video_ms=t, view_valid=True, round_uid="r", detections=[detection]))
    return raw


def fitted():
    return dict(features=list(FEATURES), coefficients=[10] + [0] * (len(FEATURES) - 1), intercept=-5)


def test_global_ownership_and_estimates_stay_separate():
    raw = scene()
    original = deepcopy(raw)
    grid = Association(raw)
    for mode in ("motion", "learned", "visual"):
        result = grid.solve(mode, model=fitted() if mode == "learned" else None)
        assert list(result["measured"]) == ["a"]
        assert set(result["measured"]["a"]) == {0, 2, 4}
        assert set(result["estimated"]["a"]) == {1, 3}
        assert result["estimated"]["a"][1]["source_indices"] == [0, 2]
        assert "detection_id" not in result["estimated"]["a"][1]
        assert result["diagnostics"]["assigned"] == 3
    assert raw == original
    pairs, positives = grid.training_pairs("2", "a")
    assert positives.tolist() == [True, False]
    assert (pairs[0, 4:7] > 0).all()
    pairs[:] = 0
    assert grid.training_pairs("2", "a")[0][0, 0] == .92


@pytest.mark.parametrize("boundary", ["dead", "segment", "invalid", "relocation", "cut"])
def test_motion_support_cannot_jump_over_a_boundary(boundary):
    raw = scene()
    if boundary == "dead":
        raw["frames"][1]["players"][0]["life_state"] = "dead"
    if boundary == "segment":
        for f in raw["frames"][2:]:
            f["players"][0]["life_segment_id"] = 2
    if boundary == "invalid":
        raw["frames"][1]["view_valid"] = False
    if boundary == "cut":
        raw["frames"][1]["cut"] = True
    if boundary == "relocation":
        raw["visual_relocations"] = [
            dict(asset_id="asset", player_uid="a", verified=True, round_uid="r", video_ms=67, evidence_id="move")
        ]
    grid = Association(raw)
    assert grid.training_pairs("2", "a")[0][0, 4] == 0
    assert 1 not in grid.solve("motion")["estimated"].get("a", {})


def test_no_softmax_forcing_and_no_duplicate_ownership():
    raw = scene()
    for o in raw["observations"]:
        o["detections"][0]["visual_identity_scores"] = {}
    assert not Association(raw).solve("learned", model=fitted())["measured"]
    for o in raw["observations"]:
        o["detections"][0]["visual_identity_scores"] = {"a": .48, "b": .48}
    grid = Association(raw)
    assert np.isclose(grid.training_pairs("2", "b")[0][:, 2], .48).all()
    out = grid.solve("visual")
    ids = [p["detection_id"] for player in out["measured"].values() for p in player.values()]
    assert len(ids) == len(set(ids)) == 3


def test_suppression_also_vetoes_neighbor_motion_votes_and_training_targets():
    raw = scene()
    raw["observations"][1]["detections"][0]["suppressed_uids"] = ["a"]
    grid = Association(raw)
    with pytest.raises(ValueError):
        grid.training_pairs("2", "a")
    assert 2 not in grid.solve("motion")["measured"].get("a", {})


def test_large_gaps_and_fast_moves_are_not_interpolated():
    raw = scene()
    raw["observations"][1]["detections"][0]["center_plot"] = [90, 90]
    # The distant singleton loses to the two mutually compatible endpoints.
    rejected = Association(raw).solve("motion")
    assert 2 not in rejected["measured"]["a"]
    assert rejected["estimated"]["a"][2]["source_indices"] == [0, 4]
    raw["observations"].pop()
    assert not Association(raw).solve("motion")["estimated"]
    raw = scene()
    for o in raw["frames"] + raw["observations"]:
        o["video_ms"] *= 10
    assert not Association(raw).solve("visual")["estimated"]


def test_conditional_or_repaired_evidence_and_mismatched_model_rejected():
    raw = scene()
    with pytest.raises(ValueError):
        Association(dict(raw, killfeed_evidence={}))
    with pytest.raises(ValueError):
        Association(dict(raw, minimap_team_uid="t"))
    with pytest.raises(ValueError):
        Association(raw).solve("learned", model=dict(fitted(), features=["unknown"]))
    with pytest.raises(ValueError):
        Association(raw).solve("learned", model=dict(fitted(), intercept=float("nan")))
    raw["observations"][0]["roi_px"] = [0, 0, 10, 10]
    with pytest.raises(ValueError):
        Association(raw)
    raw = scene()
    raw["observations"][1]["detections"][0]["detection_id"] = "0"
    with pytest.raises(ValueError):
        Association(raw)
