import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_bridge_motion as pace


def evidence(velocity):
    return dict(velocity=velocity, decay_ms=1200, support_ms=[0, 200, 400])


def test_stationary_departure_and_moving_arrival_change_progress():
    path = np.array([[0.0, 0.0], [20.0, 0.0]]), np.array([0.0, 20.0])
    result, receipt = pace.retime(path, 4000, evidence([0, 0]), evidence([0.01, 0]))
    points, times = result
    assert np.interp(0.5, times, points[:, 0]) < 10
    assert points[0].tolist() == [0, 0] and points[-1].tolist() == [20, 0]
    assert times[0] == 0 and times[-1] == 1
    assert receipt["maximum_time_shift_ms"] > 0


def test_corners_and_speed_limit_survive_retiming_nonuniform_prior():
    points = np.array([[4.0, 8.0], [14.0, 8.0], [14.0, 12.0], [22.0, 12.0]])
    base = np.array([0, 0.15, 0.8, 1])
    path, timing = pace.retime(
        (points, base), 4000, evidence([0.017, 0]), evidence([0, 0])
    )
    xy, phase = path
    assert all(any(np.allclose(q, p) for q in xy) for p in points)
    assert (
        max(np.linalg.norm(np.diff(xy, axis=0), axis=1) / (4000 * np.diff(phase)))
        <= pace.SPEED + 1e-10
    )
    assert 0 < timing["speed_limit_weight"] <= 1
    assert (np.diff(phase) > 0).all()


def test_no_timing_fit_from_shared_inherited_or_duplicate_single_frame():
    a = dict(video_ms=1000, position=[4, 5])
    rows = [(600, [4, 5]), (800, [4, 5])]
    steady = pace.edge(rows, a, True)
    assert steady["velocity"] == pytest.approx([0, 0])
    assert not pace.edge(rows, {**a, "shared_members": ["u", "v"]}, True)
    assert not pace.edge(rows, {**a, "inherited_method": "prior"}, True)
    assert not pace.edge([rows[0]] * 3, a, True)
    assert not pace.edge([*rows, (800, [40, 60])], a, True)
    assert not pace.edge(rows, a, False)


def test_unusable_path_keeps_existing_timing():
    p = np.array([[2.0, 2.0], [5.0, 5.0]])
    fit = evidence([0.01, 0])
    assert pace.retime((p, np.array([0.0, 0.0])), 4000, fit, None) is None
    assert pace.retime((p, np.array([0.0, 1.0])), 50, fit, None) is None
    assert pace.retime((p, np.array([0.0, 1.0])), 4000, None, None) is None


def test_mask_uses_outside_pixels_and_cannot_cross_a_life_or_view_break():
    from src.vod_enrichment.trajectory_route_bridge_benchmark import evaluate

    frames = []
    for t in range(0, 6001, 100):
        point = [5 + 0.004 * t, 3]
        state = dict(
            player_uid="u",
            position=point,
            life_state="alive",
            identity_status="assigned",
            position_source="observed",
            observation_ids=["det"],
        )
        frames.append(
            dict(round_uid="r1", view_valid=True, video_ms=t, players=[state])
        )
    bundle = dict(frames=frames)
    refs = [
        dict(
            round_uid="r1",
            video_ms=3000,
            player_uid="u",
            position=[17, 3],
            visible=True,
            position_evaluable=True,
        )
    ]
    report = evaluate(bundle, refs, [1000])
    assert report["summary"]["1000"]["before"]["scored"] == 1
    for f in frames[29:32]:
        f["players"][0]["position"] = [82, 74]
    assert evaluate(bundle, refs, [1000]) == report
    frames[31]["players"][0]["verified_displacement"] = True
    assert evaluate(bundle, refs, [1000])["cases"] == []
    frames[31]["players"][0]["verified_displacement"] = False
    frames[29]["view_valid"] = False
    assert evaluate(bundle, refs, [1000])["cases"] == []


def test_velocity_bridge_recovers_return_to_same_place_and_respects_wall():
    point = np.array([[40.0, 20.0], [40.0, 20.0]])
    path = point, np.zeros(2)
    fits = evidence([0, 0.009]), evidence([0, -0.009])
    (xy, phase), report = pace.refine(path, 3000, *fits, None)
    assert np.array_equal(xy[[0, -1]], point)
    assert np.interp(0.5, phase, xy[:, 1]) > 22
    assert report["kind"] == "edge_velocity_bridge"
    assert np.all(
        np.linalg.norm(np.diff(xy, axis=0), axis=1)
        <= pace.SPEED * 3000 * np.diff(phase)
    )

    class Wall:
        def distance_at(self, xy):
            return 20 if xy[1] > 20.01 else 0

    assert pace.refine(path, 3000, *fits, Wall()) is None


def route_example():
    samples = [
        [40, 18],
        [40, 19],
        [40, 20],
        [41, 20],
        [42, 20],
        [43, 20],
        [44, 20],
        [44, 19],
        [44, 18],
    ]
    frames = []
    for i, xy in enumerate(samples):
        fill = 3 <= i <= 5
        state = dict(
            player_uid="u",
            life_state="alive",
            life_segment_id="life1",
            position=xy,
            identity_status="ambiguous" if fill else "assigned",
            position_source="prior_only" if fill else "observed",
            method="inferred_prior_path" if fill else "detection",
            observation_ids=[] if fill else [str(i)],
            uncertainty={"radius_percent": 3},
        )
        frames.append(
            dict(video_ms=i * 200, round_uid="r", view_valid=True, players=[state])
        )
    return dict(frames=frames, roster=[{"player_uid": "u"}])


def test_ordinary_bridge_preserves_sources_identity_knots_and_increases_uncertainty():
    from copy import deepcopy

    routes = route_example()
    old = deepcopy(routes)
    (receipt,) = pace.apply(routes, None)
    assert receipt["before"]["support_ms"] == [400, 200, 0]
    for i, (a, b) in enumerate(zip(old["frames"], routes["frames"])):
        if i not in (3, 4, 5):
            assert a == b
            continue
        changed = b["players"][0]
        assert changed["position"][1] > 20
        assert (
            changed["identity_status"] == "ambiguous"
            and changed["position_source"] == "prior_only"
        )
        assert changed["uncertainty"]["radius_percent"] > 3
    first = deepcopy(routes)
    pace.apply(routes, None)
    assert routes == first


@pytest.mark.parametrize("barrier", ["group", "life", "cut", "displacement"])
def test_ordinary_bridge_respects_evidence_boundaries(barrier):
    routes = route_example()
    frame = routes["frames"][4]
    state = frame["players"][0]
    if barrier == "group":
        state.update(position_source="group_shared", group_evidence_ids=["group"])
        center = list(state["position"])
        pace.apply(routes, None)
        assert state["position"] == center and "motion_model" not in state
    else:
        if barrier == "life":
            state["life_segment_id"] = "new-life"
        elif barrier == "cut":
            frame["validity"] = {"cut": True}
        else:
            state["verified_displacement"] = {"ability": "teleport"}
        assert not pace.apply(routes, None)


def test_ambiguous_flow_can_only_supply_velocity_for_its_detector_root():
    frames = route_example()["frames"]
    states = [f["players"][0] for f in frames]
    times = [f["video_ms"] for f in frames]
    for s in states[:3]:
        s.update(
            position_source="tracked",
            identity_status="ambiguous",
            method="one_sided_native_flow",
            support=[{"observation_ids": ["seed"]}],
            observation_ids=[],
        )
    assert pace._route_edge(times, states, 2, 0, len(states), True)
    states[1]["support"][0]["observation_ids"] = ["different"]
    assert pace._route_edge(times, states, 2, 0, len(states), True) is None
