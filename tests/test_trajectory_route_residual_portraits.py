import copy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_residual_portraits as portraits
from src.vod_enrichment import trajectory_routes as routes


def scene(monkeypatch, *, stationary=False, duplicate=False):
    rng = np.random.default_rng(2)
    textures = [rng.integers(10, 245, (13, 13, 3), dtype=np.uint8) for _ in range(3)]
    frames, centers, images = [], [], {}
    for i in range(10):
        t = i * 400
        ds, players = [], []
        im = np.zeros((60, 100, 3), dtype=np.uint8)
        for j, uid in enumerate(("first", "second", "unknown")):
            x, y = (
                (13, 12)
                if j == 0
                else (80, 16)
                if j == 1
                else (20 if stationary else 20 + i * 4, 42)
            )
            det = f"{i}-{j}"
            im[y - 6 : y + 7, x - 6 : x + 7] = textures[j]
            ds.append(dict(id=det, center_px=[x, y], position=[x, y]))
            named = (j < 2 and (j == 0 or i < 5)) or (j == 2 and i == 9)
            players.append(
                dict(
                    player_uid=uid,
                    position=[x, y] if named else None,
                    life_state="alive",
                    identity_status="assigned" if named else "unassigned",
                    position_source="observed" if named else None,
                    observation_ids=[f"{i}-0" if duplicate else det] if named else [],
                )
            )
        frames.append(dict(video_ms=t, view_valid=True, players=players))
        centers.append(dict(video_ms=t, detections=ds))
        images[t] = im
    monkeypatch.setattr(
        portraits.visual,
        "_crops_at",
        lambda media, rect, ts: ((t, images[t]) for t in sorted(ts)),
    )
    return (
        dict(
            roster=[dict(player_uid=u) for u in ("first", "second", "unknown")],
            frames=frames,
        ),
        dict(
            avatar_diameter_px=12,
            media_path="video",
            registration=dict(rect=[0, 0, 100, 60]),
        ),
        dict(frames=centers),
        dict(exemplars=[dict(uid="first"), dict(uid="second")]),
    )


def test_missing_gallery_reacquires_detector_centers_outside_the_seed_frames(
    monkeypatch,
):
    args = scene(monkeypatch)
    matches = portraits.search(*args)
    assert len(matches) == 9
    for i, m in enumerate(matches):
        assert m["player_uid"] == "unknown" and m["detection_id"] == f"{i}-2"
        assert m["named_confirmation"] == "9-2"
        assert len(set(m["seed_ids"])) == 2 and m["similarity"] > 0.99
    args[0]["frames"][8]["players"][2]["life_state"] = "dead"
    assert 3200 not in [m["video_ms"] for m in portraits.search(*args)]


@pytest.mark.parametrize(
    "change",
    [
        "stationary",
        "duplicate",
        "gallery_exists",
        "bad_layout",
        "extra_detection",
        "no_named_confirmation",
    ],
)
def test_insufficient_or_ambiguous_roster_evidence_abstains(monkeypatch, change):
    args = scene(
        monkeypatch, stationary=change == "stationary", duplicate=change == "duplicate"
    )
    if change == "gallery_exists":
        args[3]["exemplars"].append(dict(uid="unknown"))
    elif change == "no_named_confirmation":
        args[0]["frames"][-1]["players"][2]["observation_ids"] = []
    elif change == "bad_layout":
        for frame in args[0]["frames"]:
            frame["view_valid"] = False
    elif change == "extra_detection":
        for frame in args[2]["frames"]:
            frame["detections"].append(
                dict(id="extra", center_px=[45, 7], position=[45, 7])
            )
    assert portraits.search(*args) == []


def test_bracketed_disagreement_protects_manual_roots_and_requires_two_supported_sides():
    times = list(range(0, 1400, 200))
    original = [dict(position=None) for _ in times]
    original[3] = dict(
        position=[90, 90],
        position_source="observed",
        player_uid="missing",
        identity_status="assigned",
        observation_ids=["bad"],
    )
    residual = {
        i: dict(position=[10 + i, 11], residual_portrait=dict(detection_id=str(i)))
        for i in (0, 1, 2, 4, 5, 6)
    }
    assert routes._contradicted_roots(times, original, residual, 0, 7) == {
        3: ["2", "4"]
    }
    assert routes._contradicted_roots(times, original, residual, 3, 7) == {}
    confirmed = copy.deepcopy(original)
    confirmed[3]["provenance"] = dict(human_confirmed=True)
    assert routes._contradicted_roots(times, confirmed, residual, 0, 7) == {}


def test_tracklet_bridges_one_missing_detector_tick_at_its_measured_cadence():
    times = list(range(0, 1000, 200))
    points = {
        i: dict(position=[20 + i, 30], residual_portrait=dict(detector_cadence_ms=200))
        for i in (0, 2, 4)
    }
    assert list(routes._accept_tracklets(times, points, 0, 5)) == [0, 2, 4]
    assert list(routes._accept_tracklets(times, points, 2, 5)) == []
    for m in points.values():
        m["residual_portrait"]["detector_cadence_ms"] = 80
    assert list(routes._accept_tracklets(times, points, 0, 5)) == []
