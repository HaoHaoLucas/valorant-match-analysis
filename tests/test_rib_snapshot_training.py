import json
from pathlib import Path

import pytest

from src.vod_enrichment import alignment, media, rib_snapshot_training as training, store


def _segment(v0, v1, a0, a1, kind="live", error=1500):
    return alignment.Segment(v0, v1, a0, a1, error, kind)


def test_inverse_clock_round_trip_and_half_open_pause_boundaries():
    segments = [_segment(1000, 3000, 0, 2000), _segment(3000, 4000, 2000, 3000, "pause"),
                _segment(5000, 9000, 3000, 5000)]
    assert alignment.inverse_map_time(segments, 1000) == (2000, 1500)
    assert alignment.inverse_map_time(segments, 2000) is None
    assert alignment.inverse_map_time(segments, 3000) == (5000, 1500)
    assert alignment.inverse_map_time(segments, 5000) is None
    assert alignment.inverse_map_time(segments, float("nan")) is None


def test_inverse_clock_rejects_ambiguous_action_ranges():
    segments = [_segment(0, 1000, 0, 1000), _segment(2000, 3000, 500, 1500)]
    assert alignment.inverse_map_time(segments, 750) is None


@pytest.mark.parametrize("rows,want", [
    ([(100.0, "before"), (116.0, "after")], (100.0, "before")),
    ([(90.0, "earlier"), (110.0, "later")], (90.0, "earlier")),
    ([(40.0, "too_far")], None),
])
def test_nearest_frame_uses_both_sides_real_pts_and_earlier_tie(monkeypatch, rows, want):
    monkeypatch.setattr(media, "frames", lambda *args, **kwargs: iter(rows))
    result = media.nearest_frame(Path("video"), 100.0, 0.0, 200.0, 50.0)
    assert result == want


def _ctx():
    return {
        "players": [{"player_id": "7", "name": "Player", "agent": "omen", "team": "A"}],
        "life_states": [{"player_id": "7", "action_ms": 0, "alive": True}],
        "positions": [{"player_id": "7", "action_ms": 1000, "valid_until_ms": 2000,
                       "x": 10.0, "y": 20.0}],
        "geometry": {"bounds": {}}, "map_name": "split",
    }


def _projection_stubs(monkeypatch):
    from src.team_analysis import minimap
    from src.vod_enrichment import attribution_features
    monkeypatch.setattr(minimap, "rib_to_plot", lambda x, y, *_: (x, y))
    monkeypatch.setattr(attribution_features, "inverse_points", lambda points, _: points)


def test_snapshot_cues_require_tight_anchor_and_video_time_and_preserve_identity_candidate(monkeypatch):
    _projection_stubs(monkeypatch)
    cues, skipped = training.snapshot_cues(
        _ctx(), 1000, 1050, {"status": "candidate"}, [0, 0, 64, 64], 64, 64,
        [{"player_uid": "video-p01", "name": "Player", "agent": "omen"}], None)
    assert not skipped
    assert cues[0]["pixel"] == [10.0, 20.0]
    assert cues[0]["player_uid"] == "video-p01"
    assert cues[0]["anchor_delta_ms"] == 0
    assert not training.snapshot_cues(
        _ctx(), 1000, 1101, {"status": "candidate"}, [0, 0, 64, 64], 64, 64,
        [{"player_uid": "video-p01", "name": "Player", "agent": "omen"}], None)[0]


def test_snapshot_cues_linearly_interpolate_bracketed_positions(monkeypatch):
    _projection_stubs(monkeypatch)
    ctx = _ctx()
    ctx["positions"].append({"player_id": "7", "action_ms": 2000, "valid_until_ms": 3000,
                             "x": 110.0, "y": 220.0})
    cues, skipped = training.snapshot_cues(
        ctx, 1500, 1500, {"status": "candidate"}, [0, 0, 256, 256], 256, 256,
        [{"player_uid": "video-p01", "name": "Player", "agent": "omen"}], None)
    assert not skipped
    assert cues[0]["pixel"] == [60.0, 120.0]
    assert cues[0]["position_method"] == "linear_interpolation"
    assert cues[0]["interpolation_gap_ms"] == 1000
    assert cues[0]["interpolation_fraction"] == 0.5
    assert cues[0]["position_time_residual_ms"] == 0


def test_interpolation_rejects_large_gaps_and_large_displacements_with_strict_nearby_fallback():
    ctx = _ctx()
    ctx["positions"].append({"player_id": "7", "action_ms": 2600, "valid_until_ms": 3000,
                             "x": 110.0, "y": 220.0})
    position, _, reason = training._position_at_action(ctx, "7", 1800)
    assert position is None
    assert reason == "interpolation_gap_too_large"

    ctx = _ctx()
    ctx["positions"].append({"player_id": "7", "action_ms": 2000, "valid_until_ms": 3000,
                             "x": 1000.0, "y": 20.0})
    position, metadata, reason = training._position_at_action(ctx, "7", 1950)
    assert reason is None
    assert position["action_ms"] == 2000
    assert metadata["position_method"] == "nearest_snapshot"
    assert metadata["interpolation_rejected_reason"] == "interpolation_displacement_too_large"


def test_interpolation_never_crosses_a_life_transition():
    ctx = _ctx()
    ctx["positions"].append({"player_id": "7", "action_ms": 2000, "valid_until_ms": 3000,
                             "x": 110.0, "y": 220.0})
    ctx["life_states"].append({"player_id": "7", "action_ms": 1400, "alive": False})
    position, _, reason = training._position_at_action(ctx, "7", 1500)
    assert position is None
    assert reason == "interpolation_crosses_life_transition"


def test_nearby_snapshot_fallback_rejects_source_snapshot_across_life_transitions(monkeypatch):
    _projection_stubs(monkeypatch)
    ctx = _ctx()
    ctx["life_states"].extend([
        {"player_id": "7", "action_ms": 1020, "alive": False},
        {"player_id": "7", "action_ms": 1040, "alive": True},
    ])
    cues, skipped = training.snapshot_cues(
        ctx, 1050, 1050, {"status": "candidate"}, [0, 0, 64, 64], 64, 64,
        [{"player_uid": "video-p01", "name": "Player", "agent": "omen"}], None)
    assert not cues
    assert skipped[0]["reason"] == "rib_life_transition_between_snapshot_and_video"


def test_snapshot_cues_suppress_life_and_identity_conflicts(monkeypatch):
    _projection_stubs(monkeypatch)
    ctx = _ctx()
    ctx["life_states"].append({"player_id": "7", "action_ms": 1020, "alive": False})
    cues, skipped = training.snapshot_cues(
        ctx, 1000, 1050, {"status": "candidate"}, [0, 0, 64, 64], 64, 64,
        [{"player_uid": "video-p01", "name": "Player", "agent": "omen"}], None)
    assert not cues
    assert skipped[0]["reason"] == "rib_life_transition_between_snapshot_and_video"

    cues, skipped = training.snapshot_cues(
        _ctx(), 1000, 1000, {"status": "candidate"}, [0, 0, 64, 64], 64, 64,
        [{"player_uid": "video-p01", "name": "Player", "agent": "tejo"}], None)
    assert cues[0]["identity_status"] == "needs_review"
    assert skipped[0]["reason"] == "identity_agent_conflict"

    cues, skipped = training.snapshot_cues(
        _ctx(), 1000, 1000, {"status": "candidate"}, [0, 0, 64, 64], 64, 64,
        [{"player_uid": "video-p01", "name": "Player", "agent": "omen"}],
        {"slots": [{"player_uid": "rib:7", "video_life": {"value": "dead"}}]})
    assert not cues
    assert skipped[0]["reason"] == "video_rib_life_conflict"


def test_round_quotas_are_stable_and_balanced():
    assert training._sample_quotas((2, 13, 17), 40) == {2: 14, 13: 13, 17: 13}
    with pytest.raises(ValueError):
        training._sample_quotas((2, 2), 40)


def test_anchor_ranking_prefers_more_live_players_then_smaller_snapshot_gaps():
    ctx = {"players": [{"player_id": "7"}, {"player_id": "8"}],
           "life_states": [{"player_id": pid, "action_ms": 0, "alive": True} for pid in ("7", "8")],
           "positions": []}
    positions = {
        "7": [{"player_id": "7", "action_ms": 1000, "valid_until_ms": 4000, "x": 1, "y": 1},
              {"player_id": "7", "action_ms": 1990, "valid_until_ms": 4000, "x": 1, "y": 1},
              {"player_id": "7", "action_ms": 3000, "valid_until_ms": 4000, "x": 1, "y": 1}],
        "8": [{"player_id": "8", "action_ms": 1090, "valid_until_ms": 4000, "x": 2, "y": 2},
              {"player_id": "8", "action_ms": 2050, "valid_until_ms": 4000, "x": 2, "y": 2}],
    }
    best = training._snapshot_anchor_score(ctx, 1990, positions)
    assert best < training._snapshot_anchor_score(ctx, 1000, positions)
    assert best < training._snapshot_anchor_score(ctx, 3000, positions)


def test_freeze_exports_reviewed_training_only_without_validation_split(tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"fixture image")
    source = {"id": "sample", "image_path": str(image), "image_sha256": training.sha256(image),
              "width": 64, "height": 64, "split": "train", "source_covered": True,
              "players": [], "annotations": []}
    store.atomic_json(tmp_path / "proposals.json", {"version": training.VERSION, "rows": [source]})
    store.atomic_json(tmp_path / "selection.json", {"rows": [source]})
    review = {"id": "sample", "image_sha256": source["image_sha256"], "status": "negative",
              "reviewer": "tester", "reviewer_type": "human", "fully_checked": True,
              "note": "", "annotations": [], "reviewed_at": "2026-10-30T00:00:00Z",
              "review_duration_ms": 1200}
    store.atomic_json(tmp_path / "train-human-reviews.json", {"rows": {"sample": review}})

    result = training.freeze(tmp_path)
    destination = Path(result["snapshot"])
    data_yaml = (destination / "data.yaml").read_text(encoding="utf-8")
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert "train: images/train" in data_yaml
    assert "val:" not in data_yaml
    assert not (destination / "images/val").exists()
    assert manifest["split"] == "train_only"
    assert result["splits"] == {"train": 1}
    assert training.report(tmp_path)["manual_metrics"]["review_duration_ms"] == [1200]


def test_sealed_round_intervals_are_read_from_avatar_reserve_not_challenge_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    path = tmp_path / "yolo/circle-trial/windows.json"
    store.atomic_json(path, {"windows": [
        {"map_id": "270-m1", "round_num": 13,
         "segments": [{"kind": "live", "video_start_ms": 1000, "video_end_ms": 2000}]},
    ]})
    whole, windows = training._protected_windows("270-m1", 13)
    assert not whole and windows == [{"start_ms": 1000, "end_ms": 2000}]
    assert training._in_intervals(1000, windows)
    assert not training._in_intervals(2000, windows)
    assert training._protected_windows("270-m1", 2) == (False, [])


def test_human_roster_confirmation_is_verified_against_both_source_digests(tmp_path):
    roster = [{"player_uid": f"p{i}", "team_uid": f"t{i//5}",
               "name": f"player{i}", "agent": "omen"} for i in range(10)]
    source_review = tmp_path / "original-review.json"
    confirmation = tmp_path / "confirmation.json"
    source_review.write_text(json.dumps({"reviewer_type": "human", "inputs": {
        "270-m1": {"roster": roster}}}), encoding="utf-8")
    source_digest = training._file_sha256(source_review)
    receipt = {"source": "user_message_in_current_conversation", "reviewer_type": "human",
               "status": "human_roster_confirmation_received", "applies_to": ["270-m1"],
               "source_review_sha256": source_digest, "video_frame_evidence_added": False}
    confirmation.write_text(json.dumps(receipt), encoding="utf-8")
    video_input = {"roster_verified": False, "roster": roster, "roster_confirmation": {
        **receipt, "confirmation_path": str(confirmation),
        "confirmation_sha256": training._file_sha256(confirmation),
        "source_review_path": str(source_review)}}
    result = training._verified_roster_input(video_input, "270-m1")
    assert result["method"] == "hashed_human_roster_confirmation"
    receipt["applies_to"] = ["274-m2"]
    confirmation.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="digest changed"):
        training._verified_roster_input(video_input, "270-m1")


def test_frame_conflicts_must_be_acknowledged_before_training_review_confirmation():
    source = {"id": "sample", "image_sha256": "a" * 64, "split": "train",
              "source_covered": True, "players": [],
              "prefill_conflicts": [{"player_id": "7", "reason": "video_rib_life_conflict"}]}
    record = {"id": "sample", "image_sha256": source["image_sha256"], "status": "negative",
              "reviewer": "tester", "reviewer_type": "human", "fully_checked": True,
              "note": "", "annotations": [], "reviewed_at": "2026-10-30T00:00:00Z"}
    from src.vod_enrichment import player_icon_rib_review as review
    with pytest.raises(ValueError, match="Review each RIB prefill conflict"):
        review.validate_record(record, source, "train")
    record["resolved_prefill_conflicts"] = ["7:video_rib_life_conflict"]
    review.validate_record(record, source, "train")
