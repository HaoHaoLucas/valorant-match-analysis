import gzip
import json

import numpy as np
import pytest

from src.vod_enrichment import trajectory_video_recovery as video
from src.vod_enrichment.trajectory_evidence_replay import replay
from src.vod_enrichment.trajectory_pipeline import encode
from src.vod_enrichment.trajectory_explain import explain, _before_nms
from src.vod_enrichment.trajectory_reconstruction import read, sha


def _round(tmp_path, monkeypatch):
    media, config, models = [tmp_path / key for key in ("stream", "config", "models")]
    media.write_bytes(b"broadcast")
    config.write_bytes(encode({"sources": {"m": dict(map_id="m", registration=dict(rect=[0, 0, 200, 200], homography=[[.5, 0, 0], [0, .5, 0], [0, 0, 1]]), avatar_diameter_px=15)}}))
    models.write_bytes(b"{}")
    rid = "m-r001"

    def timeline(*args):
        return dict(map_uid="m", asset_id="video", coordinate_space="plot_percent",
                    roster=[dict(player_uid="p", team_uid="A", agent="omen", name="O")],
                    frames=[dict(round_uid=rid, video_ms=t, view_valid=True, validity={},
                                 players=[dict(player_uid="p", identity_status="unassigned", life_state="alive")])
                            for t in (0, 100, 200)], hud_mapping={"round_uid": rid},
                    spike_carrier_samples={}, provenance={"media_sha256": sha(media)})

    def detect(path, config, mapping, models, stage, **kwargs):
        raw = read(path)
        raw["observations"] = [
            dict(video_ms=t, view_valid=True,
                 detections=[dict(detection_id=str(t), center_plot=[40, 40], center_px=[80, 80],
                                  identity_scores={"p": 1.0}, visual_team_uid="A")]) for t in (0, 100, 200)]
        stage.mkdir()
        (stage / "raw.json").write_bytes(encode(raw))

    monkeypatch.setattr(video, "timeline", timeline)
    monkeypatch.setattr(video, "detect", detect)
    for capture, name in [(False, "original"), (True, "captured")]:
        video.run(media, config, "m", 1, models, tmp_path / name, deaths=False, movements=False,
                  team_groups=False, team_color_chain=False, lookback=False, capture_evidence=capture)
    return tmp_path / "captured"


def test_freeze_reproduces_default_without_detection(tmp_path, monkeypatch):
    run = _round(tmp_path, monkeypatch)
    monkeypatch.setattr(video, "detect", lambda *a, **kw: pytest.fail("unexpected inference"))
    new = tmp_path / "replay"
    assert replay(run, new)["identical"]
    for name in ("raw.json", "routes.json"):
        assert (run / name).read_bytes() == (new / name).read_bytes() == (tmp_path / "original" / name).read_bytes()
    assert not (tmp_path / "original" / "evidence").exists()
    assert "visual_relocations" not in json.loads(gzip.decompress((run / "evidence/initial.json.gz").read_bytes()))
    with gzip.open(new / "decisions.jsonl.gz") as f:
        rows = [json.loads(row) for row in f]
    assert rows[0]["kind"] == "input"
    assert any(row.get("owner") == "p" for row in rows)
    assert rows[-1]["stage"] == "expiry"
    trace = explain(new, "p", 100., capture=run)
    assert [d["detection_id"] for d in trace["detections"]] == ["0", "100", "200"]
    assert trace["changes"][-1]["player"]["observation_ids"] == ["100"]
    assert trace["tracks"][0]["verdict"] == "selected"
    with pytest.raises(ValueError, match="native PTS"):
        explain(new, "p", 101, capture=run)
    with pytest.raises(FileExistsError):
        replay(run, new)


@pytest.mark.parametrize("item", ["context", "observations", "video", "routes"])
def test_corruption_refused(tmp_path, monkeypatch, item):
    run = _round(tmp_path, monkeypatch)
    if item == "context":
        (run / "evidence/context.json").write_bytes(b"{}")
    elif item == "observations":
        (run / "evidence/initial.json.gz").write_bytes(gzip.compress(b"{}"))
    elif item == "video":
        (tmp_path / "stream").write_bytes(b"replacement")
    else:
        (run / "routes.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        replay(run, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_native_center_respects_capture_threshold_and_padding():
    # 200 x 100 crop padded to 640 x 640.
    raw = np.array([[[320, 320, 80], [320, 320, 180], [0]*3, [0]*3, [.1, .2, .8]]])
    batch = dict(input_hw=[640, 640], pre_nms=raw, detector_policy={"conf": .15})
    counts = _before_nms(batch, 0, (100, 50), [10, 20, 200, 100])
    assert counts == dict(within_4px=2, above_threshold=1, best_score=.2)


def test_static_marks_replay_keeps_unaffected_round(tmp_path, monkeypatch):
    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "marks"
    check = replay(run, out, experiments=("static-marks",))
    assert read(out / "routes.json")["frames"] == read(run / "routes.json")["frames"]
    assert check["static_marks"]["sites"] == []
    assert check["static_marks"] == read(out / "receipt.json")["static_marks"]
    assert check["experiments"] == ["static-marks"]
