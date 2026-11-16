import hashlib
import json

import pytest

from src.vod_enrichment.agent_identity_evaluate import calibrate_validation, evaluate, freeze_predictions, main, object_sha256, sha256


def reference(sid, agent="omen", *, series="s1", **kwargs):
    return dict(sample_id=sid, agent=agent, split="independent_test", is_player=agent is not None,
        identity_eligible=agent is not None, review_state="human_verified", readability="readable",
        series_id=series, source_family=series, image_sha256=sid, pixel_sha256=sid,
        prediction_seen=False, augmentation=None, **kwargs)


def prediction(sid, agent="omen", accepted=True):
    return dict(sample_id=sid, predicted_agent=agent, accepted=accepted)


def run(refs, preds):
    return evaluate(preds, {"samples": refs}, classes=["omen", "sova"], replicates=30)


def test_precision_counts_wrong_class_and_negative_false_accepts():
    report = run([reference("a"), reference("b", "sova"), reference("c", None)],
                 [prediction("a"), prediction("b"), prediction("c")])
    m = report["layers"]["gt_crop"]["metrics"]
    assert m["accepted_precision"] == pytest.approx(1 / 3)
    assert m["per_class"]["omen"]["accepted_precision"] == pytest.approx(1 / 3)
    assert m["negative_false_accept_rate"] == 1
    assert m["macro_top1"] == .5


def test_correct_coverage_differs_from_acceptance_and_rejections_count_in_recall():
    report = run([reference("a"), reference("b", "sova"), reference("c", "sova")],
                 [prediction("a"), prediction("b", "omen"), prediction("c", "sova", False)])
    m = report["layers"]["gt_crop"]["metrics"]
    assert m["accepted_coverage"] == pytest.approx(2 / 3)
    assert m["reliable_coverage"] == pytest.approx(1 / 3)
    assert m["per_class"]["sova"]["top1_recall"] == .5
    assert m["per_class"]["sova"]["reliable_coverage"] == 0


def test_undefined_is_null_and_layers_are_separate():
    report = run([reference("a")], [prediction("a", accepted=False)])
    m = report["layers"]["gt_crop"]["metrics"]
    assert m["macro_top1"] is None
    assert m["accepted_precision"] is None
    assert m["negative_false_accept_rate"] is None
    assert report["layers"]["detected_crop"]["metrics"]["top1_accuracy"] is None
    assert report["formal_acceptance"] is None
    assert report["layers"]["gt_crop"]["bootstrap"]["intervals"] is None


def test_unreadable_unknown_and_unsupported_fail_closed():
    refs = [reference("a"), reference("b", "sova"), reference("c", "sova")]
    refs[1]["readability"] = "unreadable"
    refs[2]["agent"] = "unknown"
    report = run(refs, [prediction("a", "unsupported"), prediction("b", "sova", False), prediction("c", "omen")])
    m = report["layers"]["gt_crop"]["metrics"]
    assert m["positive_count"] == 1
    assert m["accepted_precision"] == 0
    assert m["unresolved_accepted_count"] == 1
    assert report["layers"]["gt_crop"]["strata"]["unreadable"]["count"] == 1
    assert "unsupported_accepted_prediction" in {b["reason"] for b in report["blockers"]}


def test_series_bootstrap_deterministic_not_frame_iid():
    refs = [reference(str(i), "omen" if i < 4 else "sova", series="s1" if i % 2 else "s2") for i in range(8)]
    preds = [prediction(str(i), "omen") for i in range(8)]
    first = run(refs, preds)["layers"]["gt_crop"]["bootstrap"]
    assert first == run(refs, preds)["layers"]["gt_crop"]["bootstrap"]
    assert first["series_count"] == 2
    assert first["method"] == "series_grouped_bootstrap"


@pytest.mark.parametrize("field", ["series_id", "source_family", "pixel_sha256", "source_image_sha256"])
def test_cross_partition_leaks_block(field):
    test = reference("a")
    train = reference("b")
    train["split"] = "train"
    test[field] = train[field] = "shared"
    report = run([test, train], [prediction("a")])
    assert any(b.get("field") == field for b in report["blockers"])


def test_duplicate_or_extraneous_predictions_error_and_missing_is_failure():
    with pytest.raises(ValueError, match="duplicate prediction"):
        run([reference("a")], [prediction("a"), prediction("a")])
    with pytest.raises(ValueError, match="outside"):
        run([reference("a")], [prediction("other")])
    report = run([reference("a")], [])
    assert report["layers"]["gt_crop"]["metrics"]["top1_accuracy"] == 0
    assert any(b["reason"] == "missing_predictions" for b in report["blockers"])


def test_freeze_exclusive_and_hash_tampering_rejected_before_refs(tmp_path):
    pred = tmp_path / "predictions.json"
    receipt = tmp_path / "receipt.json"
    pred.write_text(json.dumps({"predictions": []}))
    freeze_predictions(pred, receipt)
    with pytest.raises(FileExistsError):
        freeze_predictions(pred, receipt)
    pred.write_text("{}")
    args = ["evaluate", "--predictions", str(pred), "--receipt", str(receipt)]
    for name in ("manifest", "model", "classes", "policy", "output"):
        args += ["--" + name, str(tmp_path / name)]
    with pytest.raises(ValueError, match="frozen predictions digest mismatch"):
        main(args)


def test_model_binding_required_before_reference_load(tmp_path):
    pred = tmp_path / "predictions.json"
    receipt = tmp_path / "receipt.json"
    pred.write_text(json.dumps({"predictions": [], "metadata": {}}))
    freeze_predictions(pred, receipt)
    args = ["evaluate", "--predictions", str(pred), "--receipt", str(receipt)]
    for name in ("manifest", "model", "classes", "policy"):
        path = tmp_path / name
        path.write_text("{}")
        args += ["--" + name, str(path)]
    args += ["--output", str(tmp_path / "out.json")]
    with pytest.raises(ValueError, match="prediction artifact hash mismatch"):
        main(args)


def test_training_predict_freeze_evaluate_contract(tmp_path, monkeypatch):
    """Exercise the actual writer/reader pipeline; synthetic logits prove plumbing only."""
    from PIL import Image
    from src.vod_enrichment import agent_identity_train as training
    package = tmp_path / "package"
    package.mkdir()
    (package / "model.pt").write_bytes(b"fixture weights")
    metadata = dict(classes=list(training.CLASSES), preprocessing=training.PREPROCESSING,
        weights_sha256=sha256(package / "model.pt"), calibration={"status": "uncalibrated", "temperature": 1.})
    training.write_json(package / "package.json", metadata)
    image = tmp_path / "image.png"
    Image.new("RGB", (30, 20)).save(image)
    row = reference("a")
    row.update(image_path=str(image), image_sha256=sha256(image))
    with Image.open(image) as im:
        row["pixel_sha256"] = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        row['alignment'] = dict(policy_version=training.ALIGNMENT_POLICY,
            source_coordinate_space='downloaded_image_pixels', center_xy=[15., 10.],
            diameter_px=12., accepted=False, human_confirmed=True,
            geometry_verified=False)
        from src.vod_enrichment.agent_identity_geometry import render_aligned_crop
        aligned = render_aligned_crop(im, row)
        row['alignment']['aligned_pixel_sha256'] = hashlib.sha256(str(aligned.size).encode()+aligned.tobytes()).hexdigest()
        row['crop_route'] = 'aligned_player'
    manifest = tmp_path / "manifest.json"
    training.write_json(manifest, {"samples": [row]})
    class FakePredictor:
        def __init__(self, *args, **kwargs):
            self.metadata = metadata
            self.policy = metadata["calibration"]
        def predict(self, image, **geometry):
            assert geometry['standardized'] is True
            assert geometry['alignment']['human_confirmed'] is True
            assert image.size == (128, 128)
            return dict(predicted_agent="omen", accepted=False, confidence=.1)
    monkeypatch.setattr(training, "Predictor", FakePredictor)
    monkeypatch.setattr(training, "require_ignored_output", lambda path: path)
    output = tmp_path / "predicted"
    training.predict_manifest(package, manifest, output)
    receipt = tmp_path / "receipt.json"
    freeze_predictions(output / "predictions.json", receipt)
    report = tmp_path / "report.json"
    main(["evaluate", "--predictions", str(output / "predictions.json"),
        "--metadata", str(output / "freeze.json"), "--receipt", str(receipt),
        "--manifest", str(manifest), "--model", str(package / "model.pt"),
        "--classes", str(package / "package.json"), "--policy", str(package / "package.json"),
        "--output", str(report), "--bootstrap", "10"])
    result = json.loads(report.read_text())
    assert result["freeze_receipt_verified"] is True
    assert result["artifact_hashes"]["model_sha256"] == metadata["weights_sha256"]
    assert result["layers"]["gt_crop"]["metrics"]["accepted_count"] == 0
    assert result["formal_acceptance"] is None


def calibration_fixture():
    refs = [reference("a"), reference("b", "sova"), reference("c", None)]
    for row in refs:
        row["split"] = "validation"
    probs = [dict(omen=.8, sova=.1, non_player=.1), dict(omen=.1, sova=.8, non_player=.1), dict(omen=.1, sova=.1, non_player=.8)]
    preds = [dict(sample_id=r["sample_id"], class_scores=p, readability=.9) for r, p in zip(refs, probs)]
    return refs, preds


def test_validation_calibration_log_probability_temperature_and_precision_selection():
    refs, preds = calibration_fixture()
    policy = calibrate_validation(preds, {"samples": refs}, classes=["omen", "sova"], min_per_class=1)
    assert policy["status"] == "calibrated"
    assert policy["temperature"] == .5
    # p/T followed by renormalization would leave NLL unchanged for every T.
    assert policy["temperature_nll"]["0.5"] < policy["temperature_nll"]["1.0"]
    assert policy["validation_selection_metrics"]["accepted_precision"] == 1
    assert policy["validation_selection_metrics"]["macro_reliable_coverage"] == 1
    assert policy["fitted_on"] == "validation"


def test_calibration_rejects_test_fit_and_missing_support():
    refs, preds = calibration_fixture()
    refs[0]["split"] = "independent_test"
    with pytest.raises(ValueError, match="validation predictions only"):
        calibrate_validation(preds, {"samples": refs}, classes=["omen", "sova"], min_per_class=1)
    refs[0]["split"] = "validation"
    with pytest.raises(ValueError, match="subset calibration"):
        calibrate_validation(preds[:-1], {"samples": refs}, classes=["omen", "sova"], min_per_class=1)
    policy = calibrate_validation(preds[:-1], {"samples": refs[:-1]}, classes=["omen", "sova"], min_per_class=1)
    assert policy["status"] == "no_valid_policy"
    assert policy["negative_support"] == 0
    policy = calibrate_validation(preds, {"samples": refs}, classes=["omen", "sova"])
    assert policy["status"] == "no_valid_policy"
    assert policy["missing_classes"] == ["omen", "sova"]


def test_no_acceptance_is_not_a_passing_calibration():
    refs, preds = calibration_fixture()
    for p in preds:
        p["readability"] = 0
    policy = calibrate_validation(preds, {"samples": refs}, classes=["omen", "sova"], min_per_class=1)
    assert policy["status"] == "no_valid_policy"
    assert policy["reason"] == "no_threshold_meets_precision"


def test_calibrate_cli_full_class_artifact_binding(tmp_path):
    from src.vod_enrichment.agent_identity_data import MODEL_AGENTS
    names = list(MODEL_AGENTS) + ["non_player"]
    refs, preds = [], []
    for agent in names:
        for i in range(60 if agent != "non_player" else 1):
            sid = f"{agent}-{i}"
            row = reference(sid, agent if agent != "non_player" else None)
            row.update(split="validation", image_path="fixture.png", source_id="fixture", group_id="fixture",
                source_image_sha256=sid, reviewer="fixture", previously_used=False)
            refs.append(row)
            probs = {a: .1 / (len(names) - 1) for a in names}
            probs[agent] = .9
            preds.append(dict(sample_id=sid, class_scores=probs, readability=.9))
    manifest, predictions, model, metadata, output = [tmp_path / n for n in ("manifest.json", "predictions.json", "model.pt", "metadata.json", "policy.json")]
    manifest.write_text(json.dumps({"samples": refs}))
    predictions.write_text(json.dumps(preds))
    model.write_bytes(b"fixture model bytes")
    metadata.write_text(json.dumps(dict(split="validation", model_sha256=sha256(model),
        manifest_sha256=sha256(manifest), predictions_sha256=sha256(predictions),
        calibration_sha256=object_sha256(dict(status="uncalibrated", temperature=1., fitted_on=None)))))
    main(["calibrate", "--manifest", str(manifest), "--predictions", str(predictions),
          "--metadata", str(metadata), "--model", str(model), "--output", str(output)])
    policy = json.loads(output.read_text())
    assert policy["status"] == "calibrated"
    assert policy["model_sha256"] == sha256(model)
    assert policy["manifest_sha256"] == sha256(manifest)
    assert policy["temperature"] == .5
