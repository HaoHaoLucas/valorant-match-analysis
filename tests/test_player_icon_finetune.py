import pytest

from src.vod_enrichment import player_icon_finetune as fine, store


def test_public_54_class_labels_map_to_one_and_keep_box_geometry():
    rows = [
        {"class_id": 3, "raw": ["3", "0.25000000", "0.50000000", "0.04000000", "0.06000000"]},
        {"class_id": 51, "raw": ["51", "0.75000000", "0.40000000", "0.02000000", "0.03000000"]},
    ]
    assert fine._mapped_label_text(rows) == (
        "0 0.25000000 0.50000000 0.04000000 0.06000000\n"
        "0 0.75000000 0.40000000 0.02000000 0.03000000")


def test_cross_class_predictions_are_merged_before_one_class_matching():
    predictions = [
        {"box": [10, 10, 28, 28], "score": .95, "class_name": "player_icon"},
        {"box": [10, 10, 28, 28], "score": .60, "class_name": "player_icon"},
        {"box": [50, 50, 68, 68], "score": .80, "class_name": "player_icon"},
    ]
    matched, flags, false_negatives, errors = fine._match_image(predictions, [[10, 10, 28, 28]], .5)
    assert len(matched) == 1 and false_negatives == 0
    assert [row["tp"] for row in flags] == [True, False, False]
    assert errors == [0.0]
    assert fine._ap50(flags, 1) == pytest.approx(1.0, abs=.01)


def candidate_rows():
    row = {
        "id": "f", "width": 120, "height": 120, "image_sha256": "image-a",
        "annotations": [
            {"annotation_id": "rib:f:1", "box": [20, 20, 38, 38]},
            {"annotation_id": "rib:f:2", "box": [60, 60, 78, 78]},
        ],
    }
    ring = {"rows": {"f": {"annotations": [
        {"annotation_id": "rib:f:1", "original_box": [20, 20, 38, 38],
         "box": [18, 20, 36, 38], "status": "adjusted"},
        {"annotation_id": "rib:f:2", "original_box": [60, 60, 78, 78],
         "box": [60, 60, 78, 78], "status": "unchanged"},
    ]}}}
    detections = [
        {"box": [23, 20, 41, 38], "score": .90, "class_name": "player_icon"},
        {"box": [60, 60, 78, 78], "score": .88, "class_name": "player_icon"},
        {"box": [99, 9, 117, 27], "score": .81, "class_name": "player_icon"},
    ]
    return row, ring, detections


def test_model_hint_conflict_keeps_ring_and_missing_stays_sidecar_only():
    row, ring, detections = candidate_rows()
    result = fine.build_model_assistance([row], ring, [detections], model_sha256="model-a")
    frame = result["rows"]["f"]
    first = next(item for item in frame["annotations"] if item["annotation_id"] == "rib:f:1")
    assert first["status"] == "conflict" and first["ring_priority"] is True
    assert first["ring_center_distance_px"] > 2
    second = next(item for item in frame["annotations"] if item["annotation_id"] == "rib:f:2")
    assert second["status"] == "suggested"
    assert len(frame["missing"]) == 1
    assert frame["missing"][0]["candidate_id"].startswith("miss:f:")
    assert frame["missing"][0]["box"][2] - frame["missing"][0]["box"][0] == 18
    assert result["summary"]["possible_missed"] == 1
    # The sidecar never injects boxes into training annotations.
    assert len(row["annotations"]) == 2
    assert all(item["annotation_id"].startswith("rib:") for item in row["annotations"])


def test_model_hint_requires_unique_nearby_rib_target():
    row, ring, detections = candidate_rows()
    row["annotations"].append({"annotation_id": "rib:f:3", "box": [42, 20, 60, 38]})
    result = fine.build_model_assistance([row], ring, [detections], model_sha256="model-a")
    ids = {item["annotation_id"] for item in result["rows"]["f"]["annotations"]}
    assert "rib:f:1" not in ids  # another RIB target lies within 24px


def test_cross_split_overlap_reports_pixels_and_source_groups():
    records = [
        {"split": "train", "image_sha256": "same", "source_group": "Pearl"},
        {"split": "test", "image_sha256": "same", "source_group": "Pearl"},
        {"split": "val", "image_sha256": "different", "source_group": "icebox"},
    ]
    overlap = fine.cross_split_overlaps(records)
    assert overlap["image"]["train_vs_test"] == ["same"]
    assert overlap["source_group"]["train_vs_test"] == ["Pearl"]
    assert overlap["image"]["train_vs_val"] == []


def test_perfect_single_class_evaluation_and_center_scale(tmp_path):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"x")
    label = tmp_path / "label.txt"
    label.write_text("0 0.5 0.5 0.1 0.2\n", encoding="utf8")
    record = {"id": "f", "image_sha256": "a", "width": 415, "height": 415,
              "dataset_label": str(label)}
    predictions = [[{"box": [186.75, 166, 228.25, 249], "score": .9, "class_name": "player_icon"}]]
    result = fine._score_records([record], predictions)
    assert result["precision"] == result["recall"] == result["map50"] == 1
    assert result["center_error_p95_equivalent_px"] == 0


def test_collapsed_duplicate_targets_are_deduplicated(tmp_path):
    label = tmp_path / "label.txt"
    label.write_text("0 0.5 0.5 0.1 0.2\n0 0.5 0.5 0.1 0.2\n", encoding="utf8")
    assert len(fine._target_boxes(label, 415, 415)) == 1


def test_acceptance_gate_requires_stable_quality_and_improvement():
    old = {'precision': .80, 'recall': .60, 'map50': .70,
           'center_error_median_equivalent_px': 1.5,
           'center_error_p95_equivalent_px': 4.0}
    improved = {**old, 'recall': .63}
    assert fine._gate(old, improved)['passed'] is True
    noisy = {**improved, 'precision': .785}
    assert fine._gate(old, noisy)['passed'] is False
    worse_tail = {**improved, 'center_error_p95_equivalent_px': 4.1}
    assert fine._gate(old, worse_tail)['passed'] is False
    steady = {**old, 'recall': .61}
    assert fine._gate(old, steady)['passed'] is False


def test_apply_keeps_ring_default_without_gate_or_visual_pass(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    run.mkdir()
    store.atomic_json(run / 'manifest.json', {'digest': 'test'})
    weights = run / 'best.pt'
    weights.write_bytes(b'weights')
    store.atomic_json(run / 'candidate-model.json', {
        'weights': str(weights), 'model_sha256': fine._sha256(weights), 'classes': ['player_icon']})
    store.atomic_json(run / 'evaluation.json', {'external_test': {'gate': {'passed': False}}})
    monkeypatch.setattr(fine, 'verify_prepared', lambda path: True)
    monkeypatch.setattr(fine, '_active_page_summary', lambda root: {'pages': [{'page': str(root / 'page.html')}]})
    result = fine.apply(run, tmp_path, root=tmp_path / 'review')
    assert result['status'] == 'not_applied'
    assert fine._read(tmp_path / 'active.json')['status'] == 'not_applied'
    evaluation = fine._read(run / 'evaluation.json')
    evaluation['external_test']['gate']['passed'] = True
    store.atomic_json(run / 'evaluation.json', evaluation)
    result = fine.apply(run, tmp_path, root=tmp_path / 'review')
    assert result['status'] == 'not_applied' and '视觉' in result['reason']
    result = fine.apply(run, tmp_path, revert=True, root=tmp_path / 'review')
    assert result['status'] == 'reverted'
    assert fine._read(tmp_path / 'active.json')['status'] == 'reverted'


def test_protected_input_change_is_detected(tmp_path):
    manifest = {"version": fine.VERSION, "records": [], "sampling": {"train_sample_lines": 0},
                "local": {"frames": 0, "records": []}, "data_yaml_sha256": "x", "train_list_sha256": "x",
                "old_model": {"weights": str(tmp_path / "weights.pt"), "weights_sha256": "x",
                              "metadata": str(tmp_path / "candidate.json"), "metadata_sha256": "x"},
                "protected_hashes_before": {}}
    store.atomic_json(tmp_path / "manifest.json", manifest)
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset/train.txt").write_text("", encoding="utf8")
    (tmp_path / "dataset/data.yaml").write_text("x", encoding="utf8")
    with pytest.raises(ValueError):
        fine.verify_prepared(tmp_path)
