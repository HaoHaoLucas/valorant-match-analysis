"""Lossless native measurements, including evidence rejected before assignment."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.vod_enrichment import trajectory_native_evidence as recording, trajectory_upstream as upstream


class _DetectionPredictor:
    def postprocess(self, preds, img, orig_imgs, **kwargs):
        # Simulate an in-place NMS conversion dropping the weaker overlapping box.
        preds[0].zero_()
        return [SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([[12., 12., 28., 28., .875, 0.]])))
                for _ in orig_imgs]


class _Detector:
    def predict(self, crops, predictor=_DetectionPredictor, **options):
        detector = predictor()
        detector.model = SimpleNamespace(names={0: "icon"})
        array = torch.tensor([[20., 21.], [20., 21.], [16., 16.], [16., 16.], [.875, .75]])
        return detector.postprocess((array.repeat(len(crops), 1, 1),), torch.empty(1, 3, 40, 40), crops)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    video = tmp_path / "media"
    video.write_bytes(b"test")
    roster = [dict(player_uid="p", team_uid="A", agent="omen")]
    frames = [dict(video_ms=i * 67., round_uid="r", view_valid=i != 5, validity={},
                   players=[dict(life_state="alive", life_segment_id="life", player_uid="p")])
              for i in range(12)]
    timeline = dict(map_uid="m", frames=frames, roster=roster,
                    provenance=dict(media_sha256=upstream.file_sha256(video), life_sha256="hud"))
    source = dict(roster=roster, media_path=str(video), crop_margin=1.1, measurement_id="test",
                  registration=dict(rect=[0, 0, 40, 40], homography=np.eye(3).tolist()), avatar_diameter_px=16)
    mapping = dict(round_uid="r", intervals=[])
    models = dict(detector=dict(weights="center.pt", model_sha256="center"),
                  checkpoint="portrait.pt", checkpoint_sha256="portrait",
                  team_color_checkpoint="color.pt", team_color_checkpoint_sha256="color")
    paths = []
    for key, data in zip(("timeline", "config", "mapping", "models"),
                         (timeline, dict(sources={"m": source}), mapping, models), strict=True):
        path = tmp_path / (key + ".json")
        path.write_text(json.dumps(data))
        paths.append(path)

    monkeypatch.setitem(sys.modules, "ultralytics.models.yolo.detect",
                        SimpleNamespace(DetectionPredictor=_DetectionPredictor))
    monkeypatch.setattr(upstream, "_load_detector", lambda spec: _Detector())
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    monkeypatch.setattr(upstream, "_crops_at", lambda path, rect, times: ((t, image) for t in sorted(times)))
    monkeypatch.setattr(upstream, "CompactIdentity", lambda *a: SimpleNamespace(
        predict_batch=lambda batch: [dict(identity_probabilities={"omen": .7, "non_player": .3},
                                          identity_logits={"omen": 2., "non_player": 1.}) for _ in batch]))
    monkeypatch.setattr(upstream, "TeamColor", lambda *a: SimpleNamespace(
        predict_batch=lambda batch: [dict(color="red", probabilities={"red": .93, "teal": .07}) for _ in batch]))
    return paths


@pytest.mark.parametrize("mode", [dict(evidence_only=True, color_chain=True), dict(direct=True), {}])
def test_native_roundtrip(inputs, tmp_path, mode):
    normal = tmp_path / "normal"
    output = tmp_path / "capture"
    upstream.run(*inputs, normal, **mode)
    upstream.run(*inputs, output, capture_native=True, **mode)
    assert not (normal / "native-evidence").exists()
    raw = output / "raw.json"
    assert raw.read_bytes() == (normal / "raw.json").read_bytes()
    expected = json.loads(raw.read_bytes())
    root = output / "native-evidence"
    batches = list(recording.iter_native_batches(root, raw_path=raw))
    if not mode.get("direct"):
        assert [b["pre_nms"].shape for b in batches] == [(8, 5, 2), (3, 5, 2)]
    assert batches[0]["pre_nms"][0, -1].tolist() == [.875, .75]
    det = next(recording.load_native_evidence(root))["detections"][0]
    assert det["post_nms"] == [12., 12., 28., 28., .875, 0.]
    assert det["portrait"]["identity_probabilities"]["non_player"] == .3
    assert det["team_color"]["probabilities"]["teal"] == .07
    assert det["quality_weight"] == .875
    assert "color_evidence" not in det["portrait"]
    for path in [*inputs, raw, tmp_path / "media"]:
        path.unlink()
    assert recording.replay_native_evidence(root) == expected


def test_reject_mixed_or_corrupt_recording(inputs, tmp_path):
    output = tmp_path / "capture"
    upstream.run(*inputs, output, capture_native=True, evidence_only=True)
    root = output / "native-evidence"
    with pytest.raises(ValueError, match="different raw"):
        list(recording.load_native_evidence(root, raw_path=inputs[0]))
    with (root / "measurements.zip").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="archive"):
        recording.replay_native_evidence(root)


def test_capture_requires_actual_pre_nms(inputs, tmp_path, monkeypatch):
    output = tmp_path / "capture"
    monkeypatch.setattr(recording.NativeEvidenceWriter, "predictor", lambda self: _DetectionPredictor)
    with pytest.raises(ValueError, match="pre-NMS"):
        upstream.run(*inputs, output, capture_native=True)
    assert not output.exists()
