import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from src.vod_enrichment.agent_identity_assisted_review import (
    SCHEMA, import_review, prepare_import, provenance, render_page, sha256,
)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def packet(tmp_path):
    p = tmp_path / "packet"
    p.mkdir()
    image = Image.new("RGB", (150, 150), "#6688aa")
    image.putpixel((70, 70), (255, 0, 0))
    image.save(p / "frame.png")
    image.crop((60, 60, 80, 80)).save(p / "native.png")
    image.crop((10, 10, 130, 130)).save(p / "context.png")
    candidates = []
    for sid in ("known", "unknown", "rejected", "pending"):
        candidates.append({"sample_id": sid, "candidate_agent": "veto",
                           "series_id": "series-a", "split": "train_candidate",
                           "frame": {"path": str(p / "frame.png"), "sha256": sha256(p / "frame.png"),
                                     "video_id": "video-a", "source_video_time_s": 100},
                           "native_path": str(p / "native.png"),
                           "native_path_sha256": sha256(p / "native.png"),
                           "native_size_px": [20, 20], "source_box_xyxy": [60, 60, 80, 80],
                           "context_path": str(p / "context.png"),
                           "context_path_sha256": sha256(p / "context.png"), "center_xy": [70, 70],
                           "scale_measurement_id": "scale-a",
                           "geometry": {"scale_measurement_id": "scale-a"}})
    write(p / "candidates.json", candidates)
    write(p / "sources.json", [{"series_id": "series-a", "source_url": "https://youtube.com/watch?v=video-a", "split": "train"}])
    write(p / "scale-measurements.json", {"video-a": {"measurement_id": "scale-a",
          "source_frame_path": str(p / "frame.png"), "source_frame_sha256": sha256(p / "frame.png")}})
    manifest = {"packet_id": "fixture", "files": {n: sha256(p / n) for n in
                ("candidates.json", "sources.json", "scale-measurements.json")}}
    write(p / "packet-manifest.json", manifest)
    review = {"schema_version": SCHEMA, "packet_id": "fixture", "prediction_seen": True,
              "packet_manifest_sha256": sha256(p / "packet-manifest.json"), "samples": []}
    for c in candidates[:-1]:
        review["samples"].append({"sample_id": c["sample_id"], "provenance": provenance(c, sha256(p / "candidates.json")),
                                  "candidate_agent": "veto", "identity_confirmed": True,
                                  "geometry_confirmed": c["sample_id"] != "rejected",
                                  "agent": None if c["sample_id"] == "unknown" else "veto",
                                  "is_player": True, "agent_readable": None, "notes": "",
                                  "prediction_seen": True})
    review_path = tmp_path / "review.json"
    write(review_path, review)
    return p, review_path, review


def test_import_preserves_original_unknown_pending_and_geometry(packet, tmp_path):
    p, path, _ = packet
    original = path.read_bytes()
    result = import_review(p, path, tmp_path / "output", readability_statement="all reviewed readable")
    rows = {r["sample_id"]: r for r in result["samples"]}
    assert result["summary"]["identity_ready_count"] == 1
    assert rows["unknown"]["label"]["agent"] is None
    assert rows["unknown"]["masks"]["readability"] is True
    assert rows["unknown"]["masks"]["hard_negative"] is False
    assert rows["rejected"]["label"]["geometry_confirmed"] is False
    assert rows["rejected"]["label"]["agent_readable"] is True
    assert rows["rejected"]["identity_eligible"] is False
    assert rows["pending"]["label"]["agent_readable"] is None
    assert rows["pending"]["readability_override"] is None
    assert all(r["training_eligible"] is False for r in rows.values())
    assert (tmp_path / "output/original-review.json").read_bytes() == original
    assert result["original_review_sha256"] == hashlib.sha256(original).hexdigest()
    html = (tmp_path / "output/review.html").read_text(encoding="utf-8")
    assert "__REVIEW_DATA__" not in html
    assert "data:image/png;base64," in html
    with pytest.raises(ValueError, match="already exists"):
        import_review(p, path, tmp_path / "output")


@pytest.mark.parametrize("field", ["native_sha256", "source_frame_sha256", "series_id", "video_id",
                                     "source_video_time_s", "source_box_xyxy", "scale_measurement_id",
                                     "candidate_manifest_sha256"])
def test_every_protected_field_rejected_before_output(packet, tmp_path, field):
    p, path, review = packet
    review["samples"][0]["provenance"][field] = "tampered"
    write(path, review)
    output = tmp_path / "uncreated-parent/output"
    with pytest.raises(ValueError, match="provenance mismatch"):
        import_review(p, path, output)
    assert not output.parent.exists()


@pytest.mark.parametrize("mutation,match", [
    ("duplicate", "Duplicate review"), ("foreign", "Unknown review"),
    ("unconfirmed", "unconfirmed"), ("unsupported", "Unsupported agent"),
    ("contradiction", "Non-player"), ("bool", "boolean"),
])
def test_invalid_review_rejected(packet, mutation, match):
    p, path, review = packet
    row = review["samples"][0]
    if mutation == "duplicate":
        review["samples"].append(row)
    elif mutation == "foreign":
        row["sample_id"] = "foreign"
    elif mutation == "unconfirmed":
        row["identity_confirmed"] = False
    elif mutation == "unsupported":
        row["agent"] = "invented"
    elif mutation == "contradiction":
        row["is_player"] = False
    else:
        row["geometry_confirmed"] = 1
    write(path, review)
    with pytest.raises(ValueError, match=match):
        prepare_import(p, path)


@pytest.mark.parametrize("filename", ["sources.json", "scale-measurements.json", "native.png", "frame.png", "context.png"])
def test_hash_tampering_is_rejected(packet, filename):
    p, path, _ = packet
    with (p / filename).open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prepare_import(p, path)


def test_correctly_hashed_wrong_pixels_still_rejected(packet):
    p, path, review = packet
    Image.new("RGB", (20, 20), "black").save(p / "native.png")
    candidates = json.loads((p / "candidates.json").read_text())
    for c in candidates:
        c["native_path_sha256"] = sha256(p / "native.png")
    write(p / "candidates.json", candidates)
    manifest = json.loads((p / "packet-manifest.json").read_text())
    manifest["files"]["candidates.json"] = sha256(p / "candidates.json")
    write(p / "packet-manifest.json", manifest)
    review["packet_manifest_sha256"] = sha256(p / "packet-manifest.json")
    for row, c in zip(review["samples"], candidates):
        row["provenance"] = provenance(c, sha256(p / "candidates.json"))
    write(path, review)
    with pytest.raises(ValueError, match="crop pixels mismatch"):
        prepare_import(p, path)


def test_explicit_unreadable_exception_is_preserved(packet):
    p, path, review = packet
    review["samples"][0]["agent_readable"] = False
    write(path, review)
    result, _ = prepare_import(p, path, readability_statement="all readable")
    row = result["samples"][0]
    assert row["label"]["agent_readable"] is False
    assert row["readability_override"] is None
    assert row["identity_eligible"] is False


def test_draft_namespace_binds_imported_labels_and_readability_statement(packet):
    p, path, _ = packet
    first, _ = prepare_import(p, path)
    second, _ = prepare_import(p, path, readability_statement="reviewed players readable")
    # Remove incidental import timestamps: semantic changes alone must isolate drafts.
    second["imported_at"] = first["imported_at"]
    def page_data(manifest):
        html = render_page(manifest)
        return json.loads(html.split('<script id="review-data" type="application/json">', 1)[1].split('</script>', 1)[0])
    a, b = page_data(first), page_data(second)
    assert a["packet_manifest_sha256"] == b["packet_manifest_sha256"]
    assert a["import_state_sha256"] != b["import_state_sha256"]
    assert page_data(first)["import_state_sha256"] == a["import_state_sha256"]
