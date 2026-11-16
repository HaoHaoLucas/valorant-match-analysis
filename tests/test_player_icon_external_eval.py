import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vod_enrichment import player_icon_external_eval as ev


def test_exact_duplicate_labels_are_deduplicated_and_target_id_is_stable():
    tmp_path = Path("exports/vod_enrichment/yolo/player-icons-external-eval/_unit-tmp")
    shutil.rmtree(tmp_path, ignore_errors=True)
    tmp_path.mkdir(parents=True, exist_ok=True)
    label = tmp_path / "label.txt"
    label.write_text("3 0.5 0.5 0.1 0.2\n51 0.5 0.5 0.1 0.2\n4 0.2 0.2 0.1 0.1\n", encoding="utf8")
    raw, grouped = ev._parse_and_dedupe_label(label, 640, 640)
    assert len(raw) == 3 and len(grouped) == 2
    first = next(v for v in grouped.values() if v["xywh"][0] == pytest.approx(0.5))
    assert first["raw_count"] == 2 and first["class_ids"] == [3, 51]
    a = ev._target_id("image-a", first["xywh"])
    b = ev._target_id("image-a", first["xywh"])
    assert a == b and a.startswith("tgt-")
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_640_to_415_scaling_and_fixed_box_bounds():
    center, box, out = ev._local_reference((320, 320), 10)
    assert center == pytest.approx([320 * 415 / 640, 320 * 415 / 640])
    assert box[2] - box[0] == pytest.approx(18)
    assert out is False
    _, edge_box, edge_out = ev._local_reference((2, 2), 4)
    assert edge_out is True and edge_box[0] < 0


def test_arrow_offset_recovers_circle_not_box_midpoint():
    height = width = 180
    rng = np.random.default_rng(7)
    image = np.full((height, width, 3), 55, np.uint8)
    image = np.clip(image.astype(np.int16) + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    cx, cy, radius = 90.0, 90.0, 10.0
    yy, xx = np.mgrid[:height, :width]
    distance = np.hypot(xx - cx, yy - cy)
    core = distance <= radius - 2
    portrait = np.clip(120 + rng.normal(0, 35, image.shape), 0, 255).astype(np.uint8)
    image[core] = portrait[core]
    rim = (distance >= radius - 2) & (distance <= radius)
    image[rim] = [220, 180, 40]
    # A vision fan / arrow extends to the right and pulls the original box.
    cv2.fillPoly(image, [np.array([[100, 84], [125, 74], [125, 106], [100, 96]], np.int32)], [180, 190, 40])
    box = [80.0, 78.0, 106.0, 102.0]  # centre (93, 90), 3 px left of the circle centre
    result = ev._recover_target(ev._image_features(image), {"target_id": "synthetic", "box": box})
    assert result["status"] == "converted", result["reason"]
    assert math.dist(result["center"], [cx, cy]) <= 1.5
    assert abs(result["center"][0] - 93.0) > 1.0


def test_shared_centre_and_overlapping_avatar_are_rejected():
    same = [
        {"target_id": "a", "status": "converted", "center": [50.0, 50.0], "radius_px": 8.0},
        {"target_id": "b", "status": "converted", "center": [50.5, 50.5], "radius_px": 8.0},
    ]
    result = ev._postprocess_image(same)
    assert all(row["status"] == "failed" for row in result)
    assert all(row["reason"] == "shared_center_conflict" for row in result)

    overlap = [
        {"target_id": "c", "status": "converted", "center": [50.0, 50.0], "radius_px": 10.0},
        {"target_id": "d", "status": "converted", "center": [63.0, 50.0], "radius_px": 10.0},
    ]
    result = ev._postprocess_image(overlap)
    assert all(row["status"] == "failed" for row in result)
    assert all(row["reason"] == "overlapping_adjacent_avatar" for row in result)


def test_centre_matching_maximises_cardinality_before_distance():
    predictions = [{"box": [9, 0, 19, 10], "score": .9}, {"box": [0, 0, 10, 10], "score": .8}]
    targets = [[0, 0, 10, 10], [10, 0, 20, 10]]
    matches, unmatched_predictions, unmatched_targets = ev._match_center(predictions, targets, [12, 12])
    assert len(matches) == 2
    assert unmatched_predictions == [] and unmatched_targets == []
    assert {(i, j) for i, j, _ in matches} == {(0, 1), (1, 0)}


def test_partial_conversion_does_not_count_unmatched_prediction_as_fp():
    predictions = {"img": [{"box": [0, 0, 10, 10], "score": .9},
                             {"box": [80, 80, 90, 90], "score": .8}]}
    targets = {"img": [[5.0, 5.0]]}
    limits = {"img": [12.0]}
    partial = ev._center_metrics(predictions, targets, limits, set(), ["img"])
    assert partial["tp"] == 1 and partial["fp"] == 0 and partial["fn"] == 0
    complete = ev._center_metrics(predictions, targets, limits, {"img"}, ["img"])
    assert complete["tp"] == 1 and complete["fp"] == 1


def test_common_targets_and_new_or_lost_matches_are_separate():
    conversion = {"targets": [{"image_id": "i", "target_id": "t1"},
                                {"image_id": "i", "target_id": "t2"},
                                {"image_id": "i", "target_id": "t3"}]}
    new = {"all": {"per_target": {
        ("i", 0): {"matched": True, "distance": 1.0},
        ("i", 1): {"matched": True, "distance": 2.0},
        ("i", 2): {"matched": False, "distance": None},
    }}}
    old = {"all": {"per_target": {
        ("i", 0): {"matched": True, "distance": 3.0},
        ("i", 1): {"matched": False, "distance": None},
        ("i", 2): {"matched": True, "distance": 4.0},
    }}}
    result = ev._common_comparison(new, old, conversion, "test")
    assert result["common_matched"] == 1
    assert result["new_only_matched"] == 1
    assert result["lost_matched"] == 1
    assert result["improved"] == 1
    assert result["common_old_median_px"] == pytest.approx(3.0)
    assert result["common_new_median_px"] == pytest.approx(1.0)


def test_input_digest_changes_with_model_or_image_identity():
    models = [{"id": "m", "weights_sha256": "a", "metadata_sha256": "b"}]
    images = [{"sha256": "img", "label_sha256": "lab",
               "targets": [{"target_id": "t", "xywh": [.5, .5, .1, .1], "class_ids": [0]}]}]
    baseline = ev._input_digest("manifest", "yaml", models, images, "algorithm")
    assert baseline == ev._input_digest("manifest", "yaml", models, images, "algorithm")
    changed_model = [dict(models[0], weights_sha256="c")]
    changed_image = [dict(images[0], sha256="other")]
    assert baseline != ev._input_digest("manifest", "yaml", changed_model, images, "algorithm")
    assert baseline != ev._input_digest("manifest", "yaml", models, changed_image, "algorithm")


def test_standard_ap_uses_low_confidence_predictions():
    images = ["a", "b"]
    targets = {"a": [[10, 10, 28, 28]], "b": [[50, 50, 68, 68]]}
    perfect = {"a": [{"box": [10, 10, 28, 28], "score": .9}],
               "b": [{"box": [50, 50, 68, 68], "score": .8}]}
    result = ev._ap_standard(images, targets, perfect)
    assert result["ap50"] > .99 and result["ap50_95"] > .99
    noisy = {"a": [{"box": [10, 10, 28, 28], "score": .9}],
             "b": [{"box": [0, 0, 18, 18], "score": .8},
                   {"box": [0, 0, 18, 18], "score": .001}]}
    low = ev._ap_standard(images, targets, noisy)
    assert low["ap50"] < result["ap50"]
    assert low["ap50_95"] < result["ap50_95"]
