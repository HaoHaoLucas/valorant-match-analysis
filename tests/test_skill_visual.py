"""Visual marker paths must require native pixels and retain uncertainty."""
import json

import cv2
import numpy as np
import pytest

from src.vod_enrichment import skill_visual
from src.vod_enrichment.alignment import Segment


def _icon():
    image = np.full((23, 23, 3), 130, np.uint8)
    cv2.circle(image, (11, 11), 9, (0, 0, 210), -1)
    cv2.circle(image, (11, 11), 6, (25, 25, 25), -1)
    cv2.line(image, (7, 10), (15, 10), (255, 255, 255), 1)
    cv2.line(image, (11, 8), (11, 15), (255, 255, 255), 1)
    return image


def test_marker_requires_colour_dark_core_and_no_player_overlap():
    icon = _icon()
    glyph = skill_visual.glyph_template(icon[3:20, 3:20])
    roi = np.zeros((80, 80, 3), np.uint8)
    roi[20:43, 20:43] = icon
    result = skill_visual.marker_candidates(roi, glyph)
    assert len(result) == 1
    assert result[0]["x"] == 31 and result[0]["y"] == 31
    assert result[0]["colour"] == "red"
    assert not skill_visual.marker_candidates(roi, glyph, players=[(31, 31)])
    grayscale = cv2.cvtColor(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert not skill_visual.marker_candidates(grayscale, glyph)


def _candidate(x, y=20, colour="red"):
    return {"x": x, "y": y, "colour": colour, "score": .9}


def test_tracking_rejects_static_icons_and_splits_missing_observations():
    static = [{"video_ms": i*200, "candidates": [_candidate(20)]} for i in range(5)]
    assert not skill_visual.track_candidates(static)
    rows = [{"video_ms": i*200, "candidates": [_candidate(20+i*5)]} for i in [0, 1, 2, 7, 8, 9]]
    tracks = skill_visual.track_candidates(rows)
    assert [[r["video_ms"] for r in t] for t in tracks] == [[0, 200, 400], [1400, 1600, 1800]]


def test_crossing_markers_are_not_assigned_using_nearest_only():
    observations = [
        {"video_ms": 0, "candidates": [_candidate(20), _candidate(70)]},
        {"video_ms": 200, "candidates": [_candidate(25), _candidate(65)]},
        {"video_ms": 400, "candidates": [_candidate(30), _candidate(60)]},
        {"video_ms": 600, "candidates": [_candidate(43), _candidate(47)]},
    ]
    tracks = skill_visual.track_candidates(observations, max_speed_px_s=80)
    assert len(tracks) == 2
    assert all(track[-1]["video_ms"] == 400 for track in tracks)


def test_even_short_live_segment_or_hidden_header_break_cannot_connect_paths():
    rows = [{"video_ms": i*100, "candidates": [_candidate(20+i*5)],
             "segment_id": "live-1" if i < 4 else "live-2"} for i in range(8)]
    # Each piece is only 300 ms, so neither passes sustained-motion evidence.
    assert not skill_visual.track_candidates(rows)


def test_publish_rechecks_current_alignment_not_the_scan_snapshot(tmp_path, monkeypatch):
    import src.vod_enrichment.skill_events as producer
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "270-m1.json").write_text("{}")
    monkeypatch.setattr(producer, "_base_without_skills", lambda *_: {"alignment": ["current"], "coordinate_version": "plot-1"})
    monkeypatch.setattr(skill_visual, "visual_input_fingerprint", lambda _m, _r, _c, alignment, _root: alignment[0])
    with pytest.raises(ValueError, match="inputs changed"):
        skill_visual._assert_scan_inputs_current("270-m1", 3, "stale", "plot-1", tmp_path)
    skill_visual._assert_scan_inputs_current("270-m1", 3, "current", "plot-1", tmp_path)


def test_association_needs_calibrated_colour_and_keeps_same_team_candidates():
    track = [{"video_ms": 10_000, "colour": "red"}, {"video_ms": 10_500, "colour": "red"}]
    casts = [
        {"cast_id": "a", "cast_video_ms": 9_000, "alignment_error_ms": 1500, "player_id": "p1"},
        {"cast_id": "b", "cast_video_ms": 9_100, "alignment_error_ms": 1500, "player_id": "p2"},
    ]
    teams = {"p1": "A", "p2": "B"}
    unknown = skill_visual._associate(track, casts, {"status": "unknown"}, teams)
    assert unknown["status"] == "ambiguous"
    assert unknown["candidate_cast_ids"] == ["a", "b"]
    calibrated = {"status": "calibrated", "team_to_colour": {"A": "red", "B": "teal"}}
    assert skill_visual._associate(track, casts, calibrated, teams)["candidate_cast_ids"] == ["a"]
    teams["p2"] = "A"
    assert skill_visual._associate(track, casts, calibrated, teams)["status"] == "ambiguous"


def test_search_does_not_cross_pause_or_map_unmapped_casts():
    segments = [Segment(0, 5000, 0, 5000, 1500), Segment(5000, 7000, 5000, 5000, 0, "pause"),
                Segment(7000, 10000, 5000, 8000, 1500)]
    casts = [{"cast_video_ms": 4900, "alignment_error_ms": 1500}, {"cast_video_ms": None}]
    assert skill_visual._search_windows(casts, segments) == [(1400, 5000)]


def test_overlay_invalidates_when_source_alignment_or_template_fingerprint_changes(tmp_path, monkeypatch):
    directory = tmp_path / "maps" / "270-m1" / "r001"
    directory.mkdir(parents=True)
    overlay = {"map_id": "270-m1", "round_num": 1, "version": skill_visual.VERSION,
               "fingerprint": "source-alignment-template-1", "by_cast": {}}
    (directory / "skill-visual.json").write_text(json.dumps(overlay))
    monkeypatch.setattr(skill_visual, "visual_input_fingerprint", lambda *_: "source-alignment-template-1")
    assert skill_visual.read_visual_overlay("270-m1", 1, {}, [], tmp_path)["status"] == "processed"
    monkeypatch.setattr(skill_visual, "visual_input_fingerprint", lambda *_: "source-alignment-template-2")
    result = skill_visual.read_visual_overlay("270-m1", 1, {}, [], tmp_path)
    assert result["status"] == "stale" and result["by_cast"] == {}
