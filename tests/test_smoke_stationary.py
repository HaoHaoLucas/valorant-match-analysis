"""Fixed geometry rescan is source evidence, not activation or prior identity."""
import copy
import json
import pytest

from src.vod_enrichment import smoke_stationary as stationary


def _target():
    return {"id": "visual-smoke-a", "geometry_prior": {"kind": "circle", "center": [50, 50], "radius": 3},
            "source_pts": [1000, 2000], "search_video_ms": [0, 3500]}


def _sample(t, colour=None, *, action_offset=500, segment=0):
    return {"video_ms": t, "action_ms": t-action_offset, "alignment_error_ms": 1500,
            "source_segment": segment, "live_segment": str(segment), "live": True,
            "accepted": True, "dark_disc": True, "core_std": 3,
            "radial_support": .9, "marker_colour": colour}


def _config():
    return {"video": {"fps": 60, "asset_id": "native-test"}}


def test_fixed_circle_prior_does_not_reuse_old_action_or_owner():
    automatic = {"utility_instances": [{"id": "visual-smoke-a", "category": "smoke",
        "player_id": "old-owner", "cast_id": "old-cast", "geometry_frames": [
            {"action_ms": -900000, "geometry": _target()["geometry_prior"], "evidence": {"video_ms": 1000}},
            {"action_ms": 900000, "geometry": _target()["geometry_prior"], "evidence": {"video_ms": 2000}}]}]}
    targets = stationary.select_targets(automatic, ["visual-smoke-a"])
    assert targets == [_target()]
    assert "player_id" not in targets[0]


def test_moving_or_large_geometry_change_is_not_frozen_into_roi():
    geometry = _target()["geometry_prior"]
    changed = {**geometry, "center": [52, 50]}
    automatic = {"utility_instances": [{"id": "visual-smoke-a", "category": "smoke", "geometry_frames": [
        {"geometry": geometry, "evidence": {"video_ms": 1000}},
        {"geometry": changed, "evidence": {"video_ms": 2000}}]}]}
    assert stationary.select_targets(automatic, ["visual-smoke-a"]) == []


def test_native_ring_grey_recovery_never_claims_activation_or_identity():
    samples = [_sample(t, "red" if t < 1300 else None) for t in range(1000, 1800, 100)]
    record = stationary.summarize_samples(_target(), samples, _config(), [])
    assert record["transition"]["status"] == "supported"
    assert record["transition"]["marker_action_ms"] == 500
    assert record["observed_colour"] == "red"
    assert record["active_intervals"] == [] and record["identity_status"] == "unassigned"
    assert record["obstruction_status"] == "unknown"
    assert all(e["kind"] == "marker" for e in record["lifecycle_events"])
    assert record["observed_intervals"] == [{"start_ms": 800, "end_ms": 1200}]


def test_insufficient_grey_evidence_stays_unknown_without_relaxing_threshold():
    samples = [_sample(t, "red" if t < 1300 else None) for t in range(1000, 1800, 100)]
    for sample in samples[3:]:
        sample["core_std"] = 6.5
    record = stationary.summarize_samples(_target(), samples, _config(), [])
    assert record["status"] == "unknown" and not record["geometry_frames"]


def test_hidden_header_break_prevents_transition_and_grey_interpolation():
    samples = [_sample(t, "red" if t < 1300 else None) for t in range(1000, 2000, 100)]
    samples[3]["live"] = False
    rows = stationary._segment_continuity(samples)
    record = stationary.summarize_samples(_target(), rows, _config(), [])
    assert record["status"] == "unknown"
    assert record["observed_intervals"] == [{"start_ms": 900, "end_ms": 1400}]


def test_possible_duplicates_require_native_geometry_and_pts_not_owner():
    frames = [{"geometry": _target()["geometry_prior"], "evidence": {"video_ms": t}} for t in [1000, 1100, 1200]]
    far = copy.deepcopy(frames)
    for frame in far:
        frame["geometry"]["center"] = [55, 55]
    effective = {"utility_instances": [
        {"id": "same-location", "category": "smoke", "player_id": "p1", "geometry_frames": frames},
        {"id": "same-owner", "category": "smoke", "player_id": "p1", "geometry_frames": far}]}
    result = stationary.matching_candidates(_target(), effective)
    assert [r["id"] for r in result] == ["same-location"]
    assert result[0]["merge_status"] == "review_required"


def test_reader_rejects_stale_source_or_alignment(tmp_path, monkeypatch):
    path = tmp_path / "smoke-stationary.json"
    path.write_text(json.dumps({"version": stationary.VERSION, "fingerprint": "old", "target_ids": [],
                               "records": {}, "coverage": {}}))
    monkeypatch.setattr(stationary, "_state", lambda *_, **__: (tmp_path, {}, {"utility_instances": []}, {}))
    monkeypatch.setattr(stationary, "_fingerprint", lambda *_: "new")
    result = stationary.read_stationary_overlay("270-m1", 2, tmp_path)
    assert result["status"] == "stale" and result["records"] == {}


def test_review_revert_removes_alignment_without_nested_lock():
    first = {"revision": 1, "operation": "review_alignment", "alignment": ["first"]}
    second = {"revision": 2, "operation": "review_alignment", "alignment": ["second"]}
    undo = {"revision": 3, "operation": "revert", "revert_revision": 2}
    assert stationary._active_review([first, second, undo]) == first


def test_development_scope_only_accepts_named_legacy_validation_maps():
    assert stationary._development_scope("270-m1", "calibration")
    assert stationary._development_scope("274-m1", "regression")
    assert stationary._development_scope("274-m1", "validation")
    assert stationary._development_scope("274-m2", "validation")
    assert not stationary._development_scope("272-m1", "validation")
    assert not stationary._development_scope("274-m1", "holdout")
    assert not stationary._development_scope("other-map", "validation")
    assert not stationary._development_scope("270-m1", None)


def test_validate_records_rejects_stale_actions_and_unverified_activation():
    alignment = [{"video_start_ms": 0, "video_end_ms": 3000, "action_start_ms": -500,
                  "action_end_ms": 2500, "error_ms": 1500, "kind": "live"}]
    config = _config()
    samples = [_sample(t, "red" if t < 1300 else None) for t in range(1000, 1800, 100)]
    record = stationary.summarize_samples(_target(), samples, config, alignment)
    overlay = {"records": {record["id"]: record}, "alignment_version": stationary.digest(alignment),
               "coordinate_version": "map-1", "source_asset_id": "native-test"}
    effective = {"alignment": alignment, "coordinate_version": "map-1"}
    stationary._validate_records(overlay, [_target()], config, effective)
    broken = copy.deepcopy(overlay)
    broken["records"][record["id"]]["samples"][0]["action_ms"] = 123456
    with pytest.raises(ValueError, match="mapped"):
        stationary._validate_records(broken, [_target()], config, effective)
    broken = copy.deepcopy(overlay)
    broken["records"][record["id"]]["active_intervals"] = [{"start_ms": 800, "end_ms": 1200}]
    with pytest.raises(ValueError, match="unverified"):
        stationary._validate_records(broken, [_target()], config, effective)
