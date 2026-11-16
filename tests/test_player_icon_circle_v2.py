import copy

import pytest

from src.vod_enrichment import player_icon_circle_v2 as v2, store


def _record(frame_id="f", round_num=2):
    return {
        "id": frame_id,
        "round_num": round_num,
        "image_sha256": f"image-{frame_id}",
        "label_sha256": f"label-{frame_id}",
        "annotations": [{"annotation_id": f"rib:{frame_id}:{i}"} for i in range(10)],
    }


def _row_and_ring():
    row = {
        "id": "f",
        "image_sha256": "image-f",
        "width": 120,
        "height": 120,
        "annotations": [
            {"annotation_id": "rib:f:1", "box": [20, 20, 38, 38], "rib_player_id": "1"},
            {"annotation_id": "rib:f:2", "box": [60, 60, 78, 78], "rib_player_id": "2"},
        ],
    }
    ring = {"rows": {"f": {"image_sha256": "image-f", "annotations": [
        {"annotation_id": "rib:f:1", "original_box": [20, 20, 38, 38],
         "box": [18, 20, 36, 38], "status": "adjusted"},
        {"annotation_id": "rib:f:2", "original_box": [60, 60, 78, 78],
         "box": [60, 60, 78, 78], "status": "unchanged"},
    ]}},
    }
    detections = [
        {"box": [21, 21, 39, 39], "score": .95, "class_name": "player_icon"},
        {"box": [62, 60, 80, 78], "score": .93, "class_name": "player_icon"},
        {"box": [99, 9, 117, 27], "score": .81, "class_name": "player_icon"},
    ]
    return row, ring, detections


def test_center_matching_prefers_cardinality_then_distance():
    targets = [{"id": "a", "box": [0, 0, 18, 18]}, {"id": "b", "box": [10, 0, 28, 18]}]
    predictions = [{"id": "p1", "box": [1, 0, 19, 18]}, {"id": "p2", "box": [11, 0, 29, 18]}]
    result = v2._match_center(predictions, targets)
    assert result["tp"] == 2 and result["fp"] == 0 and result["fn"] == 0
    assert result["median"] == pytest.approx(1.0)
    ambiguous = v2._match_center([{"id": "p", "box": [5, 0, 23, 18]}], targets)
    assert ambiguous["tp"] == 1
    assert ambiguous["fn"] == 1
    out_of_range = v2._match_center([{"id": "p", "box": [100, 100, 118, 118]}], targets)
    assert out_of_range["tp"] == 0 and out_of_range["fp"] == 1 and out_of_range["fn"] == 2


def test_assistance_keeps_ring_priority_and_missing_is_display_only():
    row, ring, detections = _row_and_ring()
    record = v2._review_record(row, ring)
    result = v2._assist_frame(record, detections)
    hints = {item["annotation_id"]: item for item in result["hints"]}
    assert hints["rib:f:1"]["status"] == "conflict"
    assert hints["rib:f:1"]["ring_priority"] is True
    assert hints["rib:f:2"]["status"] == "suggested"
    first = next(item for item in result["new"] if item["id"] == "rib:f:1")
    assert first["box"] == [18, 20, 36, 38]
    second = next(item for item in result["new"] if item["id"] == "rib:f:2")
    assert second["box"] == [62, 60, 80, 78]
    assert len(result["missing"]) == 1
    assert result["missing"][0]["box"][2] - result["missing"][0]["box"][0] == 18
    # The sidecar never inserts boxes into the review rows.
    assert len(row["annotations"]) == 2
    original = copy.deepcopy(row)
    assistance = v2.build_model_assistance([row], ring, [detections], model_sha256="model-a")
    assert row == original
    assert assistance["version"] == "player-icon-model-assistance-1"
    assert assistance["summary"]["possible_missed"] == 1
    assert len(assistance["rows"]["f"]["annotations"]) == 2


def test_assistance_requires_unique_neighbour_and_fixed_box():
    row, ring, detections = _row_and_ring()
    row["annotations"].append({"annotation_id": "rib:f:3", "box": [44, 20, 62, 38],
                               "rib_player_id": "3"})
    ring["rows"]["f"]["annotations"].append(
        {"annotation_id": "rib:f:3", "original_box": [44, 20, 62, 38],
         "box": [44, 20, 62, 38], "status": "unchanged"})
    record = v2._review_record(row, ring)
    result = v2._assist_frame(record, detections)
    ids = {item["annotation_id"] for item in result["hints"]}
    assert "rib:f:1" not in ids  # neighbour within 24 px
    assert "rib:f:3" not in ids
    # Model boxes are always fixed 18x18 after native-pixel restoration.
    for item in result["hints"]:
        assert abs((item["model_box"][2] - item["model_box"][0]) - 18) <= 1e-9


def _aggregate(common_targets=100, baseline_median=2.0, new_median=1.5,
               baseline_p95=4.0, new_p95=4.1, extra_fp=0, extra_fn=0):
    return {
        "baseline": {"tp": 100, "fp": 0, "fn": 0},
        "new": {"tp": 100, "fp": extra_fp, "fn": extra_fn},
        "common": {
            "targets": common_targets,
            "baseline_median_px": baseline_median,
            "new_median_px": new_median,
            "baseline_p95_px": baseline_p95,
            "new_p95_px": new_p95,
            "p95_increase_px": new_p95 - baseline_p95,
            "median_improvement_fraction": (baseline_median - new_median) / baseline_median,
            "median_absolute_improvement_px": baseline_median - new_median,
        },
        "extra_tp": 0,
        "extra_fp": extra_fp,
        "extra_fn": extra_fn,
    }


def test_gate_accepts_center_improvement_but_not_p95_or_per_fold_regression():
    folds = {"a": {"extra_fp": 0, "extra_fn": 0}, "b": {"extra_fp": 0, "extra_fn": 0}}
    assert v2._gate(_aggregate(), folds)["passed"] is True
    assert v2._gate(_aggregate(new_p95=4.6), folds)["passed"] is False
    assert v2._gate(_aggregate(new_median=1.95), folds)["passed"] is False
    assert v2._gate(_aggregate(common_targets=29), folds)["passed"] is False
    bad_fold = {"a": {"extra_fp": 0, "extra_fn": 0}, "b": {"extra_fp": 2, "extra_fn": 0}}
    assert v2._gate(_aggregate(), bad_fold)["passed"] is False
    assert "某一折额外误检或漏检超过 1 个" in v2._gate(_aggregate(), bad_fold)["failure_reasons"]


def test_fold_assignment_has_no_pixel_or_label_leakage():
    records = []
    for round_num, count in ((2, 14), (17, 13)):
        for index in range(count):
            records.append(_record(f"r{round_num}-{index}", round_num))
    folds = v2._assign_folds(records)
    first = folds["r2-train-r17-eval"]
    second = folds["r17-train-r2-eval"]
    assert first["train_images"] == 14 and first["eval_images"] == 13
    assert second["train_images"] == 13 and second["eval_images"] == 14
    assert set(first["train_ids"]).isdisjoint(first["eval_ids"])
    assert set(first["train_image_hashes"]).isdisjoint(first["eval_image_hashes"])
    assert first["validation_used"] is False and first["local_repeat"] == 1
    assert folds["final-all-27"]["train_images"] == 27


def test_candidate_rejects_best_checkpoint_and_mixed_initialization(tmp_path):
    weights = tmp_path / "last.pt"
    weights.write_bytes(b"weights")
    initial = tmp_path / "initial.pt"
    initial.write_bytes(b"initial")
    manifest = {
        "initial_copy": {"path": str(initial), "sha256": v2._sha256(initial)},
        "folds": {"r2-train-r17-eval": {
            "train_ids": ["a"], "eval_ids": ["b"]}},
    }
    candidate = {
        "fold": "r2-train-r17-eval",
        "selected_checkpoint": "last.pt",
        "epochs_completed": 30,
        "validation_used": False,
        "best_checkpoint_used": True,
        "initial_model": {"path": str(initial), "sha256": v2._sha256(initial)},
        "weights": str(weights),
        "model_sha256": v2._sha256(weights),
        "train_ids": ["a"],
        "eval_ids": ["b"],
    }
    fold_dir = tmp_path / "folds" / "r2-train-r17-eval"
    store.atomic_json(fold_dir / "candidate-model.json", candidate)
    with pytest.raises(ValueError, match="best"):
        v2._candidate_for_fold(tmp_path, "r2-train-r17-eval", manifest)
    candidate["best_checkpoint_used"] = False
    candidate["validation_used"] = True
    store.atomic_json(fold_dir / "candidate-model.json", candidate)
    with pytest.raises(ValueError, match="validation"):
        v2._candidate_for_fold(tmp_path, "r2-train-r17-eval", manifest)


def test_apply_gate_failure_keeps_ring_only(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    store.atomic_json(run / "manifest.json", {"digest": "d"})
    store.atomic_json(run / "crossval/evaluation.json", {
        "gate": {"passed": False, "failure_reasons": ["common P95 regression"]}})
    active = tmp_path / "active.json"
    monkeypatch.setattr(v2, "ACTIVE", active)
    monkeypatch.setattr(v2, "resolve_run", lambda *args, **kwargs: run)
    monkeypatch.setattr(v2, "verify_prepared", lambda path: True)
    monkeypatch.setattr(v2, "_page_summary", lambda root: {"pages": [{"page": str(root / "page.html")}]})
    result = v2.apply(run, tmp_path, root=tmp_path / "review")
    assert result["status"] == "not_applied"
    assert "common P95 regression" in result["reason"]


def test_rollback_restores_ring_only_without_touching_human_reviews(tmp_path, monkeypatch):
    active = tmp_path / "active.json"
    store.atomic_json(active, {"status": "enabled", "assistance_path": "x"})
    monkeypatch.setattr(v2, "ACTIVE", active)
    monkeypatch.setattr(v2, "_page_summary", lambda root: {"pages": [{"page": str(root / "page.html")}]})
    result = v2.rollback(output_root=tmp_path, root=tmp_path / "review")
    assert result["status"] == "reverted"
    assert result["previous"]["status"] == "enabled"
    assert (tmp_path / "rollback.json").is_file()
