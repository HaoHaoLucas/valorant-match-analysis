import copy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_fragments as fragments
from src.vod_enrichment import trajectory_route_portrait_controls as controls


def scene(monkeypatch, *, persistent=True, unique=True):
    rng = np.random.default_rng(31)
    face = rng.integers(0, 255, (9, 9, 3), dtype=np.uint8)
    frames, crops = [], {}
    for i in range(11):
        t = i * 800.0
        xy = [16, 16] if i <= 1 else [40, 40]
        p = dict(
            player_uid="a",
            life_state="alive",
            identity_status="assigned",
            position_source="observed",
            observation_ids=[f"obs-{i}"],
            position=xy,
        )
        players = [p]
        if not unique and i > 1:
            players.append(dict(p, player_uid="other"))
        frames.append(dict(round_uid="round", view_valid=True, video_ms=t, players=players))
        frame = rng.integers(0, 255, (60, 60, 3), dtype=np.uint8)
        if persistent or i <= 1:
            frame[12:21, 12:21] = face
        crops[t] = frame

    def decode(path, rect, times):
        return ((t, crops[t]) for t in sorted(times))

    monkeypatch.setattr(controls.visual, "_crops_at", decode)
    source = dict(
        media_path="video",
        avatar_diameter_px=8,
        registration=dict(rect=[0, 0, 60, 60], homography=np.eye(3).tolist()),
    )
    exemplars = [
        dict(uid="a", seed_observation="obs-0", support=["obs-0", "obs-1"]),
        dict(uid="b", seed_observation="other", support=["other"]),
    ]
    data = dict(
        exemplars=exemplars,
        frames=[dict(video_ms=0.0, matches={"a": dict(exemplar=0), "b": dict(exemplar=1)})],
    )
    return dict(frames=frames), source, data


def test_contaminated_exemplar_is_removed_and_retained_indices_are_remapped(monkeypatch):
    bundle, source, data = scene(monkeypatch)
    original = copy.deepcopy((bundle, data))
    result, report = controls.filter_evidence(bundle, source, data)
    assert report["removed_matches"] == 1 and report["tested_exemplars"] == 1
    first, second = report["rejected"][0]["seeds"]
    assert len(first["negative_observations"]) >= 3 and first["seed_ms"] != second["seed_ms"]
    assert result["frames"][0]["matches"] == {"b": {"exemplar": 0}}
    assert result["exemplars"] == data["exemplars"][1:]
    assert (bundle, data) == original


@pytest.mark.parametrize("case", ["true_portrait", "shared_ids", "same_seed", "invalid_view", "weak_support"])
def test_insufficient_negative_or_positive_evidence_preserves_stationary_player(monkeypatch, case):
    bundle, source, data = scene(monkeypatch, persistent=case != "true_portrait", unique=case != "shared_ids")
    if case == "same_seed":
        data["exemplars"][0]["support"] = ["obs-0", "obs-0"]
    elif case == "invalid_view":
        for f in bundle["frames"][2:]:
            f["view_valid"] = False
    elif case == "weak_support":
        bundle["frames"] = bundle["frames"][:4]
    result, report = controls.filter_evidence(bundle, source, data)
    assert not report["rejected"] and result is data


def test_negative_frames_are_separated_in_time_and_space():
    assert controls._controls(
        [(3000, [15, 10]), (5000, [40, 40]), (5100, [45, 45]), (6500, [40, 40])], 5000, [10, 10], 8
    ) == [(6500, [40, 40])]


def test_clean_gallery_research_adds_only_unclaimed_centers_for_affected_player(monkeypatch):
    frame = dict(video_ms=100.0, view_valid=True)
    image = np.zeros((50, 50, 3), np.uint8)
    ex = fragments.visual.Portrait("a", None, None, ())
    monkeypatch.setattr(fragments, "_full_bank", lambda *_: ([ex], [7], None, None))
    monkeypatch.setattr(fragments.visual, "_crops_at", lambda *args: [(100.0, image)])
    monkeypatch.setattr(
        fragments.visual,
        "match_frame",
        lambda *args: {
            "a": dict(exemplar=0, center_px=[7, 7]),
            "other": dict(exemplar=0, center_px=[38, 38]),
        },
    )
    source = dict(media_path="video", registration=dict(rect=[0, 0, 50, 50]))
    for neighbor, expected in [([9, 7], False), ([30, 30], True)]:
        original = dict(exemplar=2, center_px=neighbor)
        data = dict(exemplars=[], frames=[dict(video_ms=100.0, matches={"b": original})])
        fragments._search_islands(dict(frames=[frame]), source, data, {}, 4, {"a"})
        found = data["frames"][0]["matches"]
        assert found["b"] == original and "other" not in found and ("a" in found) == expected
        if expected:
            assert found["a"]["gallery_rechecked"] and found["a"]["exemplar"] == 7
