from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_compact_identity import native_square_crop

from .visibility_tasks import TASKS, augmented_offset, isolated_offset_proxy, supervision


def sample():
    common = dict(k="round", i=3, t=1120, pts=1130.125, roi_sha256="b" * 64)
    row = dict(common, cohort="fit", common_eligible=True, negative_supervision=False,
               detection_id="r:1130.125:0", pixel_hash="a" * 64, detection_xy=[10.5, 20.4],
               native_size_px=[14, 14],
               identity_source="rib_isolated_weak", identity_target="p", identity_weight=1,
               geometry="isolated", geometry_eligible=True,
               position_candidates=[dict(player_uid="p", event_index=37, same_life=True)])
    frame = dict(common, view_valid=True, complete=True, strict=True,
                 players=[dict(player_uid="p", x=11.25, y=19., alive=True,
                               isolated=True, same_life=True, event_index=37)],
                 detections=[dict(id=row["detection_id"], x=10.5, y=20.4)])
    return row, frame


def votes(row, a, b):
    keys = {key: row[key] for key in ("detection_id", "pixel_hash", "pts")}
    return [dict(keys, reader=name, code=code) for name, code in zip(("a", "b"), (a, b), strict=True)]


def test_offset_uses_original_snapshot_and_actual_integer_crop_center():
    row, frame = sample()
    before = deepcopy((row, frame))
    out = supervision(row, frame)
    assert out["targets"] == dict(team_color=None, visibility=None, readability=None, offset_proxy=(.25, -1.))
    assert out["fit_mask"] == dict(team_color=False, visibility=False, readability=False, offset_proxy=True)
    assert (row, frame) == before


@pytest.mark.parametrize("side", [13, 14, 21])
def test_offset_uses_actual_native_crop_geometry_for_both_parities(side):
    row, frame = sample()
    _, geometry = native_square_crop(np.zeros((48, 48, 3), dtype=np.uint8), row["detection_xy"],
                                     avatar_diameter_px=side, margin=1, measurement_id="rim")
    row["native_size_px"] = geometry["native_size_px"]
    x, y = geometry["actual_center_px"]
    assert isolated_offset_proxy(row, frame) == pytest.approx((11.25 - x, 19 - y))


def test_missing_native_geometry_masks_only_offset():
    row, frame = sample()
    del row["native_size_px"]
    out = supervision(row, frame, votes(row, "CYt", "CYt"))
    assert out["targets"]["offset_proxy"] is None and not out["fit_mask"]["offset_proxy"]
    assert out["fit_mask"]["team_color"]


@pytest.mark.parametrize("bad", [0, [], [13, 14], [True, True], [0, 0], [14., 14.]])
def test_invalid_native_geometry_does_not_teach_offsets(bad):
    row, frame = sample()
    row["native_size_px"] = bad
    with pytest.raises(ValueError, match="square native crop"):
        isolated_offset_proxy(row, frame)


@pytest.mark.parametrize("key", ["k", "t", "i", "pts", "roi_sha256"])
def test_no_transfer_to_different_frame(key):
    row, frame = sample()
    frame[key] = "different"
    with pytest.raises(ValueError, match="Frame"):
        isolated_offset_proxy(row, frame)


@pytest.mark.parametrize("field", ["strict", "view_valid", "complete"])
def test_unusable_frames_do_not_teach_offsets(field):
    row, frame = sample()
    frame[field] = False
    assert isolated_offset_proxy(row, frame) is None


@pytest.mark.parametrize("field", ["alive", "same_life", "isolated"])
def test_invalid_position_does_not_teach_offsets(field):
    row, frame = sample()
    frame["players"][0][field] = False
    assert isolated_offset_proxy(row, frame) is None


def test_position_support_and_detection_must_both_be_unique():
    row, frame = sample()
    row["position_candidates"].append(dict(player_uid="q"))
    assert isolated_offset_proxy(row, frame) is None
    row["position_candidates"].pop()
    frame["detections"].append(dict(id="other", x=15.25, y=19.))
    assert isolated_offset_proxy(row, frame) is None
    frame["detections"].pop()
    frame["players"][0]["event_index"] = 38
    with pytest.raises(ValueError, match="unique original snapshot"):
        isolated_offset_proxy(row, frame)


def test_projection_and_measured_center_cannot_move_silently():
    row, frame = sample()
    row["detection_xy"][0] += .03
    with pytest.raises(ValueError, match="center changed"):
        isolated_offset_proxy(row, frame)
    frame["players"][0]["x"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        isolated_offset_proxy(row, frame)


def test_unreadable_crowd_keeps_position_without_any_identity_loss():
    row, frame = sample()
    row.update(geometry="overlap", identity_source=None, identity_target=None, identity_weight=0)
    before = deepcopy((row, frame))
    out = supervision(row, frame, votes(row, "SUro", "PUro"))
    assert out["fit_mask"] == dict(team_color=True, readability=True, visibility=False, offset_proxy=False)
    assert TASKS["team_color"][out["targets"]["team_color"]] == "red"
    assert TASKS["readability"][out["targets"]["readability"]] == "unreadable"
    assert out["targets"]["visibility"] is None and out["targets"]["offset_proxy"] is None
    assert (row, frame) == before


@pytest.mark.parametrize("cohort, common", [("calibration", True), ("dev", True), ("fit", False)])
def test_never_train_on_evaluation_or_incomplete_examples(cohort, common):
    row, frame = sample()
    row.update(cohort=cohort, common_eligible=common)
    out = supervision(row, frame, votes(row, "CYt", "CYt"))
    assert all(value is not None for value in out["targets"].values())
    assert not any(out["fit_mask"].values())


def test_unknown_split_and_background_training_are_rejected():
    row, frame = sample()
    with pytest.raises(ValueError, match="cohort"):
        supervision(dict(row, cohort="unknown"), frame)
    with pytest.raises(ValueError, match="negative identity"):
        supervision(dict(row, negative_supervision=True), frame)


def test_inverse_of_sampling_grid_in_native_pixel_units():
    native = (1.4, -2.2)
    scale = 1.06
    shift = (-.6, .3)
    adjusted = augmented_offset(native, scale, shift)
    assert tuple(x * scale + d for x, d in zip(adjusted, shift, strict=True)) == pytest.approx(native)
    with pytest.raises(ValueError):
        augmented_offset(native, scale, (float("inf"), 0))


@pytest.mark.parametrize("scale", [0., -1., float("nan"), True])
def test_grid_rejects_invalid_scales(scale):
    with pytest.raises(ValueError):
        augmented_offset((0, 0), scale, (0, 0))
