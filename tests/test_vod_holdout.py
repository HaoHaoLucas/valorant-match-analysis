from copy import deepcopy

import pytest

from src.vod_enrichment.holdout import build_manifest, select_rounds, verify_source


def test_holdout_rounds_fixed_and_stratified_without_visual_predictions():
    rounds = [{"roundNum": n} for n in range(1, 29)]
    selected = select_rounds(rounds)
    assert len(selected) == len(set(selected)) == 20
    assert {1, 2, 11, 12, 13, 14, 24, 25, 28} <= set(selected)
    assert 7 <= sum(n <= 12 for n in selected) <= 10
    assert 7 <= sum(12 < n <= 24 for n in selected) <= 10
    assert select_rounds(list(reversed(rounds))) == selected
    with pytest.raises(ValueError):
        select_rounds(rounds[:19])


def test_holdout_enforces_publication_native_quality_and_unused_match():
    row = {"map_id": "272-m1", "series_id": 272, "map_number": 1, "teams": ["G2", "LOUD"], "start_date": "2026-08-08"}
    replay = {"map": "sunset", "rounds": [{"roundNum": n, "winner": "A", "events": [
        {"type": "ability", "ability": "dark-cover"}, {"type": "ability", "ability": "fast-lane"}]} for n in range(1, 21)]}
    remote = {"region": "americas", "teamA": {"name": "G2"}, "teamB": {"name": "LOUD"}, "maps": ["Sunset"], "date": "2026-08-07"}
    video = {"width": 1920, "height": 1080, "fps": 59.94}
    assert verify_source(row, replay, remote, video, {"272-m1"})["date_delta_days"] == 1
    for invalid_video in ({**video, "height": 720}, {**video, "fps": 25}):
        with pytest.raises(ValueError):
            verify_source(row, replay, remote, invalid_video, {"272-m1"})
    with pytest.raises(ValueError):
        verify_source(row, replay, remote, video, set())
    with pytest.raises(ValueError):
        verify_source({**row, "series_id": 270}, replay, remote, video, {"272-m1"})


def test_blind_manifest_has_empty_slots_not_predicted_truth():
    rounds = [{"roundNum": n} for n in range(1, 29)]
    config = {"map_id": "272-m1", "video": {"series_id": "272", "asset_id": "native-video"}, "rounds": [
        {"round_num": n, "segments": [{"video_start_ms": n * 100000, "video_end_ms": n * 100000 + 90000}]} for n in range(1, 29)]}
    manifest = build_manifest(config, {"rounds": rounds}, {})
    assert len(manifest["round_tasks"]) == 20
    assert len(manifest["detail_reference_slots"]) == 40
    assert all(slot["reference"] is None and slot["round_task_id"] is None for slot in manifest["detail_reference_slots"])
    assert manifest["final_detection_permitted"] is False
    assert manifest["reference_submission_count"] == 0
    assert manifest["sample_sha256"] == build_manifest(deepcopy(config), {"rounds": rounds}, {})["sample_sha256"]
