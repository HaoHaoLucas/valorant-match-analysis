import json
import pytest
from src.vod_enrichment import player_icon_circle_v2 as v2


def fixture(root):
    image, label, initial, review, source = [root / x for x in ("image", "label", "initial", "reviews", "source")]
    for p in (image, label, initial, review, source):
        p.write_bytes(p.name.encode())
    manifest = {"version": v2.PROTOCOL, "data": {"frames": 27, "boxes": 270,
        "records": [{"id": "270-m1-r002", "image_path": str(image), "image_sha256": v2._sha256(image),
                     "label_path": str(label), "label_sha256": v2._sha256(label)}]},
        "folds": {}, "initial_copy": {"path": str(initial), "sha256": v2._sha256(initial)},
        "models": {"v1_mixed_candidate": {"used_for_crossval": False}},
        "protected_hashes_before": {"source_batch_reviews": {"path": str(review), "sha256": v2._sha256(review)},
                                   "snapshot_manifest": {"path": str(source), "sha256": v2._sha256(source)}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return image, label, initial, review, source


def test_review_drift_is_audited_for_inference_only(tmp_path):
    *_, review, source = fixture(tmp_path)
    before = (tmp_path / "manifest.json").read_bytes()
    review.write_bytes(b"human review update")
    assert v2.verify_prepared(tmp_path, purpose="inference")
    audit = v2.protected_input_audit(tmp_path)
    assert [x["name"] for x in audit if not x["matches"]] == ["source_batch_reviews"]
    with pytest.raises(ValueError, match="source_batch_reviews"):
        v2.verify_prepared(tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("index", [0, 1, 2, 4])
def test_training_inputs_stay_strict(tmp_path, index):
    paths = fixture(tmp_path)
    paths[index].write_bytes(b"corruption")
    with pytest.raises(ValueError):
        v2.verify_prepared(tmp_path, purpose="inference")


def test_missing_reviews_and_unknown_purpose_block(tmp_path):
    paths = fixture(tmp_path)
    paths[3].unlink()
    with pytest.raises(ValueError, match="source_batch_reviews"):
        v2.verify_prepared(tmp_path, purpose="inference")
    with pytest.raises(ValueError, match="purpose"):
        v2.verify_prepared(tmp_path, purpose="skip")
