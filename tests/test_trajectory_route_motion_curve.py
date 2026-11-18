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
        frames.append(
            dict(video_ms=i * 100.0, round_uid="r", view_valid=True, players=[p])
        )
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
            assert (
                p["identity_status"] == "ambiguous"
                and p["position_source"] == "interpolated"
            )
        else:
            assert p == original["frames"][i]["players"][0]
    replay = copy.deepcopy(b)
    motion.apply(replay, None)
    assert b == replay
    ref = b["motion_curves"][0]
    ts = [
        motion.position([20.0, 24.0], [24.0, 24.0], ref["tangent_corrections"], k / 500)
        for k in range(501)
    ]
    assert max(math.dist(a, z) for a, z in zip(ts, ts[1:])) <= SPEED + 1e-10


@pytest.mark.parametrize(
    "barrier", ["death", "life", "cut", "teleport", "surface", "shared"]
)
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
            position=[20.0, 24.0],
            method="short_visual_hold",
            position_source="extrapolated",
        )
    if adjacent_death:
        frames[-1]["players"][0].update(
            position=None, life_state="dead", position_source=None
        )
    motion.apply(b, None)
    if adjacent_death:
        assert b["motion_curves"] == []
    else:
        assert len(b["motion_curves"]) == 1
        point = frames[-1]["players"][0]
        assert (
            point["method"] == "damped_velocity_prior"
            and 24.0 < point["position"][1] < 28.0
        )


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


def test_edge_motion_shrinks_jitter_and_persists_for_consistent_travel():
    steady = [(float(t), 20 + t * 0.01, 10.0) for t in range(0, 601, 100)]
    jitter = [
        (t, 20.0 + (0.15 if i % 2 else -0.15), 10.0) for i, (t, *_) in enumerate(steady)
    ]
    velocity, persistence = motion.edge_motion(steady, steady[-1])
    _, short = motion.edge_motion(jitter, jitter[-1])
    assert velocity == pytest.approx([0.01, 0.0])
    assert 250 <= short < persistence <= 1500
    two = [(0, 10.0, 10.0), (100, 10.1, 10.0)]
    sparse, _ = motion.edge_motion(two, two[-1])
    assert 0 < sparse[0] < 0.0001
    assert motion.edge_motion(two[:1], two[0]) is None


def peer_route():
    b = sample_route()
    b["roster"] = [dict(player_uid=u, team_uid="team") for u in ("a", "b")]
    b["frames"] = b["frames"][:9]
    for i, f in enumerate(b["frames"]):
        a = f["players"][0]
        if i > 4:
            a.update(
                position=[20.0, 24.0],
                method="short_visual_hold",
                position_source="extrapolated",
            )
        f["players"].append(
            dict(
                a,
                player_uid="b",
                position=[20.15, 20.0 + i],
                position_source="observed",
                method="input_reconstruction",
                identity_status="assigned",
                observation_ids=[f"b-{i}"],
            )
        )
    return b


def test_peer_extrapolation_lists_raw_support_and_keeps_identity():
    b = peer_route()
    motion.apply(b, None)
    (record,) = b["motion_curves"]
    peer = record["teammate_motion"]
    assert peer["player_uid"] == "b" and peer["weight"] > 0.9
    assert peer["support_pts"] == [f["video_ms"] for f in b["frames"]]
    q = b["frames"][-1]["players"][0]
    assert q["method"] == "relative_velocity_prior" and q["position"][1] > 27.5
    assert (
        q["identity_status"] == "ambiguous" and q["position_source"] == "extrapolated"
    )


@pytest.mark.parametrize(
    "barrier", ["duplicate", "group", "identity", "cut", "gap", "enemy", "inferred"]
)
def test_peer_evidence_requires_contiguous_independent_measurements(barrier):
    b = peer_route()
    if barrier == "enemy":
        b["roster"][1]["team_uid"] = "opponent"
    for f in b["frames"][5:]:
        a, peer = f["players"]
        if barrier == "duplicate":
            a["observation_ids"] = list(peer["observation_ids"])
        elif barrier == "group":
            a["group_evidence_ids"] = list(peer["observation_ids"])
        elif barrier == "identity":
            peer["identity_status"] = "ambiguous"
        elif barrier == "cut":
            peer["break_before"] = True
        elif barrier == "gap":
            peer["position"] = None
        elif barrier == "inferred":
            peer["position_source"] = "interpolated"
    motion.apply(b, None)
    assert "teammate_motion" not in b["motion_curves"][0]
    assert b["frames"][-1]["players"][0]["method"] == "damped_velocity_prior"


def test_mask_benchmark_can_score_open_endpoint_without_opposite_anchor():
    b = peer_route()
    ref = [
        dict(
            round_uid="r",
            video_ms=800.0,
            player_uid="a",
            position=[20.0, 28.0],
            position_evaluable=True,
            visible=True,
        )
    ]
    result = benchmark.evaluate(b, ref, [400.0])
    (case,) = result["cases"]
    assert case["right_pts"] == [] and set(case["scores"]) == {"past_only"}
    hold, recovered = case["scores"]["past_only"]
    assert recovered < hold
    for f in b["frames"][7:]:
        f["players"][0].update(
            position_source="observed",
            identity_status="assigned",
            observation_ids=["hidden-subject"],
            position=[99.0, 98.0],
        )
    assert benchmark.evaluate(b, ref, [400.0]) == result
