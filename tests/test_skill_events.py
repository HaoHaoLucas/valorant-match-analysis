"""Focused contracts for the all-ability RIB/VOD alignment sidecar.

These tests deliberately exercise the source-event layer rather than visual
impact detection.  The replay dump contains a caster position and sometimes a
nearby facing vector, but it does not contain a projectile target or path.
"""

from __future__ import annotations

import copy
import json

import pytest

import src.vod_enrichment.skill_events as skill_events
from src.vod_enrichment.schema import AbilityObservation, AbilityVisualSpatial


def _live_config(*, segments=None):
    return {
        "video": {"asset_id": "fixture-vod", "fps": 30},
        "rounds": [{
            "round_num": 1,
            "anchor_video_ms": 1_000,
            "segments": segments if segments is not None else [{
                "kind": "live",
                "video_start_ms": 1_000,
                "video_end_ms": 3_000,
                "action_start_ms": 0,
                "action_end_ms": 2_000,
                "error_ms": 40,
            }],
        }],
    }


def _replay(events):
    return {
        "bounds": {"min": {"x": -100, "y": -100}, "max": {"x": 100, "y": 100}},
        "agents": {"p1": "sova", "p2": "neon"},
        "rounds": [{"roundNum": 1, "freezetimeEndT": 1_000, "events": events}],
    }


def _ability(index, actor="p1", ability="recon-bolt", t=1_500, x=10, y=20):
    return {
        "type": "ability", "actorId": actor, "ability": ability,
        "t": t, "pos": {"x": x, "y": y},
    }


def test_round_events_preserves_a_source_point_for_each_ability(monkeypatch):
    events = [
        _ability(0, ability="dark-cover", t=1_300, x=1, y=2),
        _ability(1, ability="toxic-screen", t=1_600, x=3, y=4),
        _ability(2, ability="recon-bolt", t=1_900, x=5, y=6),
    ]
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay(events)))

    rows = skill_events._round_events("fixture-m1", 1, _live_config())

    assert len(rows) == len(events)
    assert [row["cast_pos_rib"] for row in rows] == [
        {"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}, {"x": 5.0, "y": 6.0}
    ]
    assert all(row["cast_id"].startswith("fixture-m1-r1-e") for row in rows)


def test_nearest_facing_is_normalised_and_used_as_an_inferred_direction(monkeypatch):
    events = [
        {"type": "snapshot", "actorId": "p1", "t": 1_490,
         "pos": {"x": 9, "y": 19}, "viewVector": {"x": 3, "y": 4}},
        _ability(1, ability="recon-bolt", t=1_500, x=10, y=20),
    ]
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay(events)))

    row = skill_events._round_events("fixture-m1", 1, _live_config())[0]

    assert row["direction_rib"] == {"dx": 0.6, "dy": 0.8,
                                    "snapshot_id": "fixture-m1-r1-snapshot-0", "snapshot_dt_ms": -10}
    assert row["trajectory_rib"][0] == {"x": 10.0, "y": 20.0}
    assert row["trajectory_rib"][-1] == {"x": 70.0, "y": 100.0}
    assert "inferred" in row["reason"]


def test_high_gear_rows_form_one_continuous_movement_group():
    rows = [
        {"cast_id": "m-r1-e2", "player_id": "p2", "ability_id": "high-gear",
         "cast_action_ms": 100, "cast_pos_rib": {"x": 0, "y": 0}},
        {"cast_id": "m-r1-e9", "player_id": "p2", "ability_id": "high-gear",
         "cast_action_ms": 1_700, "cast_pos_rib": {"x": 90, "y": 20}},
        {"cast_id": "m-r1-e10", "player_id": "p2", "ability_id": "high-gear",
         "cast_action_ms": 4_000, "cast_pos_rib": {"x": -20, "y": 40}},
        {"cast_id": "m-r1-e11", "player_id": "p1", "ability_id": "high-gear",
         "cast_action_ms": 120, "cast_pos_rib": {"x": 2, "y": 3}},
    ]

    skill_events._assign_repeat_groups(rows, "fixture-m1", 1)

    p2 = rows[:3]
    assert len({row["repeat_group_id"] for row in p2}) == 1
    assert all(row["event_role"] == "movement_sample" for row in p2)
    assert p2[0]["source_event_ids"] == ["m-r1-e2", "m-r1-e9", "m-r1-e10"]
    assert len({row["repeat_group_id"] for row in rows}) == 2


def test_short_duplicate_casts_keep_all_source_event_ids_and_split_later_cast():
    rows = [
        {"cast_id": "m-r1-e1", "player_id": "p1", "ability_id": "dark-cover",
         "cast_action_ms": 100, "cast_pos_rib": {"x": 10, "y": 20}},
        {"cast_id": "m-r1-e2", "player_id": "p1", "ability_id": "dark-cover",
         "cast_action_ms": 350, "cast_pos_rib": {"x": 12, "y": 19}},
        {"cast_id": "m-r1-e3", "player_id": "p1", "ability_id": "dark-cover",
         "cast_action_ms": 1_000, "cast_pos_rib": {"x": 12, "y": 19}},
    ]

    skill_events._assign_repeat_groups(rows, "fixture-m1", 1)

    assert rows[0]["source_event_ids"] == ["m-r1-e1", "m-r1-e2"]
    assert rows[1]["source_event_ids"] == ["m-r1-e1", "m-r1-e2"]
    assert rows[0]["event_role"] == "cast_source"
    assert rows[1]["event_role"] == "repeat_observation"
    assert rows[2]["source_event_ids"] == ["m-r1-e3"]
    assert rows[2]["repeat_group_id"] != rows[0]["repeat_group_id"]


def test_cast_outside_video_segments_retains_unknown_video_time(monkeypatch):
    events = [_ability(0, ability="dark-cover", t=1_500, x=1, y=2)]
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay(events)))

    row = skill_events._round_events("fixture-m1", 1, _live_config(segments=[]))[0]

    assert row["cast_action_ms"] == 500
    assert row["cast_video_ms"] is None
    assert row["cast_video_window_ms"] is None
    assert row["alignment_error_ms"] is None
    assert "outside a usable live video segment" in row["reason"]
    assert row["evidence"] == []
    assert AbilityObservation.model_validate(row).evidence == []


def test_process_round_uses_effective_alignment_and_segment_error(monkeypatch, tmp_path):
    config = _live_config()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/1-m1.json").write_text(json.dumps(config))
    segments = [{**config["rounds"][0]["segments"][0], "video_start_ms": 4_000,
                 "video_end_ms": 6_000, "error_ms": 20}]
    base = {"map_id": "1-m1", "round_num": 1, "alignment": segments, "generation": "effective-visual"}
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay([_ability(0)])))
    monkeypatch.setattr(skill_events, "_base_without_skills", lambda *_: base)
    captured = []
    monkeypatch.setattr(skill_events, "write_skills", lambda _map, _round, overlay, _root: captured.append(overlay))

    skill_events.process_round("1-m1", 1, tmp_path)

    row = captured[0]["ability_observations"][0]
    assert row["cast_video_ms"] == 4_500
    assert row["alignment_error_ms"] == 20
    assert row["alignment_version"] == skill_events.digest(segments)
    assert row["evidence"][0]["video_ms"] == 4_500


def test_uncertainty_does_not_jump_over_pause_and_uses_local_error(monkeypatch):
    segments = [
        {"kind": "live", "video_start_ms": 1000, "video_end_ms": 2000,
         "action_start_ms": 0, "action_end_ms": 1000, "error_ms": 30},
        {"kind": "pause", "video_start_ms": 2000, "video_end_ms": 6000,
         "action_start_ms": 1000, "action_end_ms": 1000, "error_ms": 0},
        {"kind": "live", "video_start_ms": 6000, "video_end_ms": 7000,
         "action_start_ms": 1000, "action_end_ms": 2000, "error_ms": 1500},
    ]
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay([_ability(0, t=1990)])))

    row = skill_events._round_events("fixture-m1", 1, _live_config(segments=segments))[0]

    assert row["alignment_error_ms"] == 30
    assert row["cast_video_ms"] == 1990
    assert row["cast_video_window_ms"] == {"earliest_ms": 1960, "latest_ms": None}


def test_interleaved_player_does_not_break_duplicate_event_group():
    rows = [
        {"cast_id": "m-r1-e1", "player_id": "p1", "ability_id": "dark-cover",
         "cast_action_ms": 100, "cast_pos_rib": {"x": 10, "y": 20}},
        {"cast_id": "m-r1-e2", "player_id": "p2", "ability_id": "dark-cover",
         "cast_action_ms": 215, "cast_pos_rib": {"x": 10, "y": 20}},
        {"cast_id": "m-r1-e3", "player_id": "p1", "ability_id": "dark-cover",
         "cast_action_ms": 300, "cast_pos_rib": {"x": 12, "y": 19}},
    ]
    skill_events._assign_repeat_groups(rows, "fixture-m1", 1)
    assert rows[0]["source_event_ids"] == rows[2]["source_event_ids"] == ["m-r1-e1", "m-r1-e3"]
    assert rows[1]["source_event_ids"] == ["m-r1-e2"]


def test_high_gear_keeps_facing_without_fabricating_a_projectile_ray(monkeypatch):
    events = [
        {"type": "snapshot", "actorId": "p2", "t": 1490,
         "viewVector": {"x": 3, "y": 4}},
        _ability(1, actor="p2", ability="high-gear"),
    ]
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay(events)))
    row = skill_events._round_events("fixture-m1", 1, _live_config())[0]
    assert row["direction_rib"]["snapshot_dt_ms"] == -10
    assert row["trajectory_rib"] == []
    assert row["event_role"] == "movement_sample"


def _visual_spatial(**updates):
    result = {
        "id": "native-dot-track", "kind": "path", "coordinate_space": "plot_percent",
        "map_asset_version": "rib-overview-v1", "alignment_version": "clock-v1",
        "samples": [
            {"video_ms": 1500, "action_ms": 500, "point": [10, 20],
             "alignment_error_ms": 40, "observation_error_ms": 17},
            {"video_ms": 1600, "action_ms": 600, "point": [20, 30],
             "alignment_error_ms": 40, "observation_error_ms": 17},
        ],
        "evidence": [{"asset_id": "fixture-vod", "video_ms": 1500, "frame_ms": 1000 / 30}],
        "quality": {"status": "candidate", "method": "observed", "score": .8},
        "association": {"status": "ambiguous", "candidate_cast_ids": ["c1", "c2"],
                        "reason": "Two compatible casts share the same video window"},
    }
    result.update(updates)
    return result


def test_visual_spatial_path_preserves_pts_and_does_not_imply_association():
    parsed = AbilityVisualSpatial.model_validate(_visual_spatial())
    assert parsed.coordinate_space == "plot_percent"
    assert parsed.samples[0].video_ms == 1500
    assert parsed.samples[0].point == (10, 20)
    assert parsed.association.status == "ambiguous"
    assert parsed.quality.status == "candidate"


@pytest.mark.parametrize("patch", [
    {"coordinate_space": "rib"},
    {"kind": "path", "samples": [{"video_ms": 1500, "point": [10, 20]}]},
    {"kind": "direction", "direction": {"dx": 0, "dy": 0}},
    {"samples": [{"video_ms": 1500, "point": [-1, 20]}]},
    {"samples": [{"video_ms": 1600, "point": [10, 20]}, {"video_ms": 1500, "point": [20, 30]}]},
])
def test_visual_spatial_rejects_wrong_coordinates_shapes_or_time_order(patch):
    with pytest.raises(ValueError):
        AbilityVisualSpatial.model_validate(_visual_spatial(**patch))


def test_research_confirmation_includes_alignment_error_and_reviewed_association():
    raw = _visual_spatial(
        quality={"status": "confirmed", "method": "manual", "score": 1,
                 "time_error_ms": 57, "spatial_error_percent": .4},
        association={"status": "reviewed", "candidate_cast_ids": ["c1"], "reason": "Source reviewed"})
    assert AbilityVisualSpatial.model_validate(raw).quality.status == "confirmed"
    for patch in [
        {"quality": {**raw["quality"], "time_error_ms": 50}},
        {"quality": {**raw["quality"], "spatial_error_percent": .6}},
        {"association": {**raw["association"], "status": "inferred"}},
    ]:
        with pytest.raises(ValueError):
            AbilityVisualSpatial.model_validate({**copy.deepcopy(raw), **patch})


@pytest.mark.parametrize("stage", ["processed", "stale"])
def test_only_current_visual_sidecar_merges_and_changes_skill_fingerprint(monkeypatch, tmp_path, stage):
    config = _live_config()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/1-m1.json").write_text(json.dumps(config))
    base = {"map_id": "1-m1", "round_num": 1, "generation": "effective-visual",
            "alignment": config["rounds"][0]["segments"]}
    shape = _visual_spatial(alignment_version=skill_events.digest(base["alignment"]))
    overlay = {"status": stage, "fingerprint": "native-scan-v1",
               "by_cast": {"1-m1-r1-e0": [shape]}, "reason": "Native visual marker scan"}
    monkeypatch.setattr(skill_events, "load_replay", lambda *_: ({}, _replay([_ability(0)])))
    monkeypatch.setattr(skill_events, "_base_without_skills", lambda *_: base)
    monkeypatch.setattr(skill_events, "_visual_overlay", lambda *_: overlay)
    captured = []
    monkeypatch.setattr(skill_events, "write_skills", lambda _map, _round, value, _root: captured.append(value))

    skill_events.process_round("1-m1", 1, tmp_path)

    record = captured[0]
    spatial = record["ability_observations"][0].get("visual_spatial", [])
    assert bool(spatial) is (stage == "processed")
    assert record["coverage"]["ability_visual_stage"] == stage
    no_scan = skill_events._fingerprint(config, base, tmp_path,
                                       visual={"status": "not_processed", "fingerprint": None})
    assert record["fingerprint"] != no_scan
