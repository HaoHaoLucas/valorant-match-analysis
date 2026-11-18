import copy
import math

import pytest

from src.vod_enrichment import trajectory_route_gap_benchmark as benchmark
from src.vod_enrichment import trajectory_route_motion_curve as motion
from src.vod_enrichment.trajectory_routes import SPEED


def sample_route():
    frames = []
    for i in range(13):
        if i < 5:
            xy = [20.0, 20.0 + i]
        elif i > 8:
            xy = [24.0 + i - 9, 24.0]
        else:
            xy = [20.0 + (i - 4) * 0.8, 24.0]
        measured = i < 5 or i > 8
        p = dict(
            player_uid="a",
            position=xy,
            life_state="alive",
            identity_status="assigned" if measured else "ambiguous",
            position_source="observed" if measured else "interpolated",
            method="input_reconstruction" if measured else "bracketed_motion",
            observation_ids=[str(i)] if measured else [],
        )
        frames.append(dict(video_ms=i * 100.0, round_uid="r", view_valid=True, players=[p]))
    return dict(roster=[dict(player_uid="a")], frames=frames)


def test_motion_keeps_anchors_provenance_speed_and_identity():
    b = sample_route()
    original = copy.deepcopy(b)
    motion.apply(b, None)
    assert len(b["motion_curves"]) == 1
    for i, f in enumerate(b["frames"]):
        p = f["players"][0]
        if 4 < i < 9:
            assert p["motion_curve_index"] == 0 and p["position"][1] > 24.0
            assert p["identity_status"] == "ambiguous" and p["position_source"] == "interpolated"
        else:
            assert p == original["frames"][i]["players"][0]
    replay = copy.deepcopy(b)
    motion.apply(replay, None)
    assert b == replay
    ref = b["motion_curves"][0]
    ts = [
        motion.position([20.0, 24.0], [24.0, 24.0], ref["tangent_corrections"], k / 500) for k in range(501)
    ]
    assert max(math.dist(a, z) for a, z in zip(ts, ts[1:])) <= SPEED + 1e-10


@pytest.mark.parametrize("barrier", ["death", "life", "cut", "teleport", "surface", "shared"])
def test_curve_respects_boundaries_and_shared_evidence(barrier):
    b = sample_route()
    frame = b["frames"][6]
    player = frame["players"][0]
    surface = None
    if barrier == "death":
        player["life_state"] = "dead"
    elif barrier == "life":
        player["life_segment_id"] = "next-life"
    elif barrier == "cut":
        frame["view_valid"] = False
    elif barrier == "teleport":
        player["break_before"] = True
    elif barrier == "shared":
        player.update(position_source="group_shared", method="supported_shared_passage")
    else:

        class Wall:
            def distance_at(self, xy):
                return 5.0 if xy[1] > 24.0 else 0.0

        surface = Wall()
    motion.apply(b, surface)
    assert b["motion_curves"] == []


@pytest.mark.parametrize("adjacent_death", [True, False])
def test_one_sided_motion_stops_at_a_death_boundary(adjacent_death):
    b = sample_route()
    frames = b["frames"][:9]
    b["frames"] = frames
    for f in frames[5:]:
        f["players"][0].update(
            position=[20.0, 24.0], method="short_visual_hold", position_source="extrapolated"
        )
    if adjacent_death:
        frames[-1]["players"][0].update(position=None, life_state="dead", position_source=None)
    motion.apply(b, None)
    if adjacent_death:
        assert b["motion_curves"] == []
    else:
        assert len(b["motion_curves"]) == 1
        point = frames[-1]["players"][0]
        assert point["method"] == "damped_velocity_prior" and 24.0 < point["position"][1] < 28.0


def test_gap_benchmark_excludes_every_hidden_observation():
    route = sample_route()
    refs = [
        dict(
            round_uid="r",
            video_ms=600.0,
            player_uid="a",
            position=[21.6, 24.6],
            position_evaluable=True,
            visible=True,
        )
    ]
    result = benchmark.evaluate(route, refs, [400.0])
    (case,) = result["cases"]
    assert max(case["left_pts"]) <= 400 and min(case["right_pts"]) >= 800
    baseline, candidate = case["scores"]["bridge"]
    assert math.isfinite(candidate) and candidate != pytest.approx(baseline)
    for i in (5, 6, 7):
        route["frames"][i]["players"][0].update(
            position_source="observed",
            identity_status="assigned",
            observation_ids=["hidden"],
            position=[98.0, 97.0],
        )
    assert benchmark.evaluate(route, refs, [400.0]) == result
