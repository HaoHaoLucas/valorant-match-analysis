"""Real geometry and current upstream versions are required for coverage."""
import copy
import json

from src.vod_enrichment import skill_events, skill_report
from src.vod_enrichment.store import digest


ALIGNMENT = [{"video_start_ms": 1000, "video_end_ms": 3000, "action_start_ms": 0,
              "action_end_ms": 2000, "error_ms": 40, "kind": "live"}]


def observation(identifier="event-1"):
    return {
        "id": identifier, "cast_id": identifier, "player_id": "1", "ability_id": "recon-bolt",
        "cast_action_ms": 500, "cast_video_ms": 1500, "cast_pos_rib": {"x": 10, "y": 20},
        "direction_rib": {"dx": 1, "dy": 0}, "trajectory_rib": [{"x": 10, "y": 20}, {"x": 100, "y": 20}],
        "evidence": [{"asset_id": "native", "video_ms": 1500, "frame_ms": 17}],
        "quality": {"status": "candidate", "method": "inferred", "score": 0},
        "visual_status": "reviewed", "reason": "Review status alone is insufficient",
        "alignment_version": digest(ALIGNMENT),
    }


def spatial():
    return {
        "id": "track-1", "kind": "path", "coordinate_space": "plot_percent",
        "map_asset_version": "rib-overview-v1", "alignment_version": digest(ALIGNMENT),
        "samples": [{"video_ms": 1500, "action_ms": 500, "point": [10, 20], "alignment_error_ms": 40},
                    {"video_ms": 1600, "action_ms": 600, "point": [20, 30], "alignment_error_ms": 40}],
        "evidence": [{"asset_id": "native", "video_ms": 1500, "frame_ms": 17}],
        "quality": {"status": "candidate", "method": "observed", "score": .8},
        "association": {"status": "ambiguous", "candidate_cast_ids": ["event-1", "event-2"],
                        "reason": "Two temporally compatible casts"},
    }


def artifact(tmp_path, monkeypatch, observations):
    base = {"alignment": ALIGNMENT, "coordinate_version": "rib-overview-v1", "generation": "current"}
    monkeypatch.setattr(skill_report, "_base_without_skills", lambda *_: copy.deepcopy(base))
    monkeypatch.setattr(skill_report, "_fingerprint", lambda *_: "current-fingerprint")
    monkeypatch.setattr(skill_report, "load", lambda *_: ({**copy.deepcopy(base), "ability_observations": copy.deepcopy(observations)}, []))
    directory = tmp_path / "maps/1-m1/r001"
    directory.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/1-m1.json").write_text("{}")
    value = {"map_id": "1-m1", "round_num": 1, "version": skill_events.VERSION,
             "fingerprint": "current-fingerprint", "base_digest": digest(base),
             "ability_observations": observations}
    path = directory / "skills.json"
    path.write_text(json.dumps(value))
    return path, value


def test_status_only_or_rib_ray_never_counts_as_visual_geometry(tmp_path, monkeypatch):
    artifact(tmp_path, monkeypatch, [observation()])
    result = skill_report.build(tmp_path)
    assert result["events"] == 1
    assert result["trajectories"] == 1
    assert result["visual_targets"] == result["visual_candidates"] == 0
    assert result["unknown_impact"] == 1


def test_stale_upstream_does_not_contribute_coverage(tmp_path, monkeypatch):
    path, value = artifact(tmp_path, monkeypatch, [observation()])
    value["base_digest"] = "previous-base"
    path.write_text(json.dumps(value))
    result = skill_report.build(tmp_path)
    assert result["stale_rounds"] == 1
    assert result["events"] == result["processed_rounds"] == 0
    assert result["maps"][0]["stored_events"] == 1
    assert "upstream_changed" in result["maps"][0]["reasons"]


def test_shared_ambiguous_visual_track_is_counted_once_and_not_associated(tmp_path, monkeypatch):
    first, second = observation(), observation("event-2")
    first["visual_spatial"] = [spatial()]
    second["visual_spatial"] = [spatial()]
    artifact(tmp_path, monkeypatch, [first, second])
    result = skill_report.build(tmp_path)
    assert result["visual_candidates"] == 1
    assert result["visual_by_kind"] == {"point": 0, "path": 1, "direction": 0}
    assert result["visual_associated"] == 0
    assert result["unknown_impact"] == 2


def test_associated_visual_geometry_is_distinct_from_research_confirmation(tmp_path, monkeypatch):
    row = observation()
    shape = spatial()
    shape["association"] = {"status": "inferred", "candidate_cast_ids": ["event-1"], "reason": "Unique compatible owner"}
    row["visual_spatial"] = [shape]
    artifact(tmp_path, monkeypatch, [row])
    result = skill_report.build(tmp_path)
    assert result["visual_associated"] == 1
    assert result["visual_targets"] == 0
    assert result["visual_research_confirmed"] == 0


def test_stale_spatial_alignment_and_coordinates_remain_excluded(tmp_path, monkeypatch):
    row = observation()
    first, second = spatial(), spatial()
    first["alignment_version"] = "old-clock"
    second.update(id="track-2", map_asset_version="old-map")
    row["visual_spatial"] = [first, second]
    artifact(tmp_path, monkeypatch, [row])
    result = skill_report.build(tmp_path)
    assert result["visual_candidates"] == 0
    assert result["excluded_visual_results"] == {"stale_alignment": 1, "stale_coordinate_version": 1}


def test_unmapped_or_wrong_action_time_cannot_count_as_current_visual_result(tmp_path, monkeypatch):
    row = observation()
    shape = spatial()
    shape["samples"][0]["action_ms"] = 1500
    row["visual_spatial"] = [shape]
    artifact(tmp_path, monkeypatch, [row])
    result = skill_report.build(tmp_path)
    assert result["visual_candidates"] == 0
    assert result["excluded_visual_results"] == {"stale_action_time": 1}


def test_report_separates_automatic_and_actual_manual_materialization(tmp_path, monkeypatch):
    row = observation()
    artifact(tmp_path, monkeypatch, [row])
    reviewed = {**row, "quality": {"status": "candidate", "method": "manual", "score": 1},
                "visual_spatial": [spatial()]}
    reviewed["visual_spatial"][0]["association"] = {
        "status": "reviewed", "candidate_cast_ids": ["event-1"], "reason": "Reviewed original video"}
    monkeypatch.setattr(skill_report, "load", lambda *_: ({"alignment": ALIGNMENT,
                        "ability_observations": [reviewed]}, [{"revision": 1}]))

    result = skill_report.build(tmp_path)

    assert result["automatic"]["visual_candidates"] == 0
    assert result["corrected"]["visual_candidates"] == 1
    assert result["corrected"]["visual_associated"] == 1
    assert result["corrected"]["visual_targets"] == 0
    assert result["corrected"]["maps"][0]["correction_revision"] == 1


def test_manual_alignment_conflict_excludes_visual_result_until_rereview(tmp_path, monkeypatch):
    row = observation()
    artifact(tmp_path, monkeypatch, [row])
    reviewed = {**row, "visual_spatial": [spatial()]}
    monkeypatch.setattr(skill_report, "load", lambda *_: ({"alignment": ALIGNMENT,
        "ability_observations": [reviewed], "coverage": {"review_conflicts": [
            {"collection": "ability_observations", "record_id": row["id"], "kind": "alignment_changed"}]}}, []))

    result = skill_report.build(tmp_path)

    assert result["corrected"]["visual_candidates"] == 0
    assert result["corrected"]["manual_review_conflicts"] == 1
    assert result["corrected"]["excluded_observations"] == 1
