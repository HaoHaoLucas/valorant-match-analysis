import cv2
import numpy as np
import pytest

from src.team_analysis.minimap import rib_to_broadcast_plot, rib_to_plot
from src.vod_enrichment.alignment import Segment, inverse_map_time, shift_live_clock
from src.vod_enrichment.calibration import landmark_registration
from src.vod_enrichment.smoke_layout import is_cut
from src.vod_enrichment.utility_clock import exclude_unreadable


def test_bind_video_projection_uses_full_artwork():
    bounds = {"min": {"x": 0, "y": -10000}, "max": {"x": 16000, "y": 8000}}
    assert rib_to_broadcast_plot(10000, -5000, bounds, "bind") == pytest.approx((28.1941, 37.7566))


def test_summit_video_projection_uses_full_artwork():
    bounds = {"min": {"x": -300, "y": -800}, "max": {"x": 13450, "y": 13250}}
    # Map metadata's Mid Bottom and A Site world landmarks.
    assert rib_to_broadcast_plot(7500, 5825, bounds, "summit") == pytest.approx((48.4276, 41.6391))
    assert rib_to_broadcast_plot(7675, 11600, bounds, "summit") == pytest.approx((91.7401, 40.3266))
    assert rib_to_broadcast_plot(7500, 5825, bounds, "haven") == rib_to_plot(7500, 5825, bounds, "haven")


def test_landmark_fit_checks_separate_points_on_rotated_offset_minimap(tmp_path):
    image = np.zeros((720, 1280, 3), np.uint8)
    artwork = tmp_path / "map.png"
    cv2.imwrite(str(artwork), image[:100, :100])
    controls = {"rect": [700, 40, 300, 300], "fit": [], "check": []}
    native_from_map = np.array([[1.5, -.7], [.7, 1.5]])
    for i, xy in enumerate([(10, 10), (80, 10), (10, 90), (90, 80), (25, 50), (60, 20)]):
        native = native_from_map @ xy + [90., 10.]
        controls["fit" if i < 3 else "check"].append(
            {"instance_id": str(i), "map_point": xy, "center_px": native.tolist()})
    result = landmark_registration(image, artwork, controls)
    assert result["landmark_p95_px"] < 1e-6
    assert result["native_size"] == [1280, 720]
    assert np.array(result["homography"]) @ [790, 50, 1] == pytest.approx([0, 0, 1])
    controls["check"][0]["center_px"][0] += 5
    with pytest.raises(ValueError, match="P95"):
        landmark_registration(image, artwork, controls)
    controls["check"][0] = controls["fit"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        landmark_registration(image, artwork, controls)


def test_clock_shift_preserves_exclusion_and_accounts_for_slope():
    spans = [Segment(0, 1000, 0, 900, 80), Segment(1000, 1400, 900, 900, 0, "replay"),
             Segment(1400, 2400, 1000, 2000, 80)]
    shifted = shift_live_clock(spans, 100)
    assert inverse_map_time(shifted, 800) == pytest.approx((988.88889, 80))
    assert inverse_map_time(shifted, 850) is None
    assert shifted[1] == spans[1]


def test_single_unreadable_timestamp_splits_clock():
    record = {"segments": [vars(Segment(0, 1000, 0, 1000, 200))]}
    samples = [dict(video_ms=t, live=t != 300, source_segment=0) for t in (0, 200, 300, 400, 600)]
    spans = exclude_unreadable(record, samples)["segments"]
    assert [(s["video_start_ms"], s["video_end_ms"]) for s in spans] == [(0, 300), (400, 800)]


def test_exposure_change_requires_registered_texture_on_both_frames():
    old = np.random.default_rng(5).integers(10, 155, (32, 32, 3), dtype=np.uint8)
    bright = old + 85
    assert not is_cut(old, bright, registered_pair=True)
    assert is_cut(old, bright, registered_pair=False)
    assert is_cut(old, bright[::-1], registered_pair=True)
    assert is_cut(old, np.full_like(old, 255), registered_pair=True)


def test_registered_wordmark_requires_matching_text(monkeypatch):
    from src.vod_enrichment.trajectory_replay_title import ReplayTitle

    detector = ReplayTitle([{"rect_fraction": [0.1, 0.1, 0.3, 0.25], "text": "Review"}])
    image = np.zeros((180, 320, 3), np.uint8)
    calls = []

    def read(crop, word):
        calls.append(word)
        return crop.mean() > 100 and word == "REVIEW"

    monkeypatch.setattr(detector, "_read", read)
    assert not detector.visible(image)
    image[18:45, 32:96] = 180
    assert detector.visible(image) and detector.visible(image)
    assert calls == ["REVIEW", "REVIEW"]


def test_native_timeline_respects_sparse_clock_spans_and_frame_dimensions(monkeypatch):
    from pathlib import Path
    from src.vod_enrichment import trajectory_video_recovery as video

    roster = [{"player_uid": str(i), "team_uid": str(i//5), "agent": "omen"} for i in range(10)]
    source = dict(map_id="sample", media_path="sample.mp4", intervals={"1": [0, 50]},
                  roster=roster, registration=dict(rect=[0, 0, 40, 40], native_size=[100, 80]),
                  clock_segments={"1": [vars(Segment(0, 20, 0, 20, 500)),
                                        vars(Segment(20, 30, 20, 20, 500, "replay")),
                                        vars(Segment(40, 60, 30, 50, 500))]})
    monkeypatch.setattr(video, "map_image", lambda s: Path(__file__).resolve())
    monkeypatch.setattr(video.smoke_layout, "template", lambda *a: {})
    monkeypatch.setattr(video.smoke_layout, "check", lambda *a: {"coordinate_transform_valid": True})
    frames = [(t, np.zeros((80, 100 if t < 50 else 90, 3), np.uint8)) for t in range(0, 51, 10)]
    monkeypatch.setattr(video.media, "frames", lambda *a, **k: iter(frames))
    out = video.timeline(source, 1, "media")["frames"]
    assert [f["view_valid"] for f in out] == [True, True, False, False, True, False]
    assert [f["validity"]["broadcast_replay"] for f in out] == [False, False, True, False, False, False]
    assert out[3]["validity"]["clock_span_kind"] == "missing"


def test_ambiguous_native_fit_falls_back_or_uses_reviewed_segments(tmp_path):
    import json
    from src.vod_enrichment.utility_clock import propose

    cfg = {"map_id": "example", "video": {"asset_id": "clip"}}
    spans = [vars(Segment(0, 1000, 0, 1000, 80)), vars(Segment(1000, 1200, 1000, 1000, 0, "pause")),
             vars(Segment(1200, 2200, 1000, 1900, 80))]
    rnd = {"round_num": 1, "anchor_video_ms": 500, "segments": spans}
    (tmp_path / "sources").mkdir()
    clock = {"status": "candidate", "edges": [{}, {}], "tick_fit_spread_ms": 3,
             "anchor_video_ms": 250, "shift_ms": -250}
    (tmp_path / "sources/example-native-clock.json").write_text(json.dumps({"1": clock}))
    result = propose(cfg, rnd, tmp_path)
    assert result["status"] == "coarse_index_only"
    assert result["rejected_clock_shift"]["shift_ms"] == -250
    assert result["segments"][0]["action_end_ms"] == 1000
    checked = tmp_path / "alignment/example"
    checked.mkdir(parents=True)
    anchors = [{"kind": "native", "evidence": name, "error_ms": 10} for name in ("a", "b")]
    (checked / "r001.json").write_text(json.dumps({"status": "reviewed", "source_asset_id": "clip",
                                        "independent_anchors": anchors, "segments": spans}))
    assert propose(cfg, rnd, tmp_path)["status"] == "independently_checked"
