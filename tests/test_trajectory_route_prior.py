import copy
import json

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_prior as prior
from src.vod_enrichment import trajectory_route_prior_training as training


@pytest.fixture
def model_file(tmp_path, monkeypatch):
    # Three series share a curved run, with far more samples from the first.
    x = np.linspace(20, 30, 6)
    tracks = {}
    for i, height in enumerate((2.0, 3.0, 4.0), 1):
        track = np.column_stack([x, 20 + height * np.sin(np.linspace(0, np.pi, 6))])
        tracks[f"{i}-m1"] = [track] * (30 if i == 1 else 1)
    replay = tmp_path / "exports/vct_2026/r.json"
    replay.parent.mkdir(parents=True)
    replay.write_text("{}")
    monkeypatch.setattr(
        training,
        "load_replay",
        lambda mid, _: (
            dict(series_id=int(mid.split("-")[0]), rel_path="r.json"),
            dict(map="haven"),
        ),
    )
    monkeypatch.setattr(training, "_map_tracks", lambda repo, mid, replay: tracks[mid])
    dest = tmp_path / "prior.npz"
    training.build(tmp_path, list(tracks), dest)
    return dest


def test_aggregate_vote_and_model_refuses_target_series(model_file):
    with np.load(model_file) as model:
        (row,) = model["seconds_5"]
        assert row[-1] == 3
        assert row[11] == pytest.approx(3 * np.sin(2 * np.pi / 5))
        assert model["seconds_8"].shape == (0, 20)
    for name, mid in (
        ("haven", "2-m2"),
        ("split", "5-m1"),
        ("haven", "video-only"),
        ("haven", "02-m2"),
    ):
        with pytest.raises(ValueError):
            prior.RoutePrior(model_file, name, mid)


def test_sparse_corrupt_or_wall_crossing_shapes(model_file, tmp_path):
    model = prior.RoutePrior(model_file, "haven", "5-m1")
    base = [[20, 20], [30, 20]]
    assert model.shape(base, [0, 1], 8000) is None
    assert model.shape(base, [0, 1], 12000) is None
    assert model.shape([[40, 40], [50, 40]], [0, 1], 5000) is None

    class Wall:
        def distance_at(self, xy):
            return 5 if xy[1] > 21 else 0

    assert model.shape(base, [0, 1], 5000, Wall()) is None
    assert not prior._feasible(
        np.array([[2, 2], [90, 80]]), np.array(base), [0, 1], 4000, None
    )
    points, phase, support = model.shape(base, [0, 1], 5000)
    np.testing.assert_equal(points[[0, -1]], base)
    assert support["minimum_series"] == 3
    assert 22 < points[np.flatnonzero(phase == 0.5)[0], 1] < 23
    with np.load(model_file) as m:
        data = dict(m)
    data["seconds_5"][0, -1] = 2
    damaged = tmp_path / "bad.npz"
    np.savez(damaged, **data)
    with pytest.raises(ValueError, match="statistics"):
        prior.RoutePrior(damaged, "haven", "7-m2")


def test_only_living_unmeasured_interval_is_shaped(model_file):
    model = prior.RoutePrior(model_file, "haven", "6-m2")
    uids = ["eligible", "shared", "death", "cut"]
    frames = []
    for i in range(21):
        players = []
        for uid in uids:
            measured = i in (0, 20)
            state = dict(
                player_uid=uid,
                position=[20 + i / 2, 20],
                life_state="alive",
                identity_status="assigned" if measured else "ambiguous",
                position_source="observed" if measured else "prior_only",
                method="portrait" if measured else "long_gap_visual_prior",
                uncertainty=dict(radius_percent=4, full_map=False),
            )
            if i == 10 and uid == "shared":
                state.update(
                    position_source="shared", method="crowded_teammate_position_prior"
                )
            if i == 10 and uid == "cut":
                state["break_before"] = True
            if i == 10 and uid == "death":
                state["life_state"] = "dead"
            players.append(state)
        frames.append(
            dict(
                round_uid="r",
                video_ms=250 * i,
                view_valid=True,
                players=players if i % 2 == 0 else players[::-1],
            )
        )
    routes = dict(frames=frames, roster=[dict(player_uid=u) for u in uids])
    old = copy.deepcopy(routes)
    report = prior.apply(routes, model, None)
    assert len(report) == 1 and report[0]["player_uid"] == "eligible"
    json.dumps(report, allow_nan=False)
    for i, (a, b) in enumerate(zip(old["frames"], frames)):
        for p, q in zip(a["players"], b["players"]):
            if p["player_uid"] != "eligible" or i in (0, 20):
                assert p == q
            else:
                assert q["method"] == "historical_route_prior"
                assert (
                    q["identity_status"] == "ambiguous"
                    and q["position_source"] == "prior_only"
                )
                assert q["uncertainty"]["radius_percent"] >= 4
    assert frames[10]["players"][0]["position"][1] > 22


@pytest.mark.parametrize("break_kind", ["death", "time", "speed"])
def test_training_cannot_bridge_invalid_snapshots(break_kind):
    points = [(i * 1000, (i + 1) * 1000, i + 20, 30) for i in range(7)]
    if break_kind == "death":
        points[2] = (2000, 2400, 22, 30)
    elif break_kind == "time":
        del points[3]
    else:
        points[3] = (3000, 4000, 80, 80)
    assert not list(training._sample_track(points))
