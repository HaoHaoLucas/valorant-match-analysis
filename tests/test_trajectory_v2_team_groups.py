import copy

import pytest

from src.vod_enrichment.trajectory_v2_team_groups import apply_team_groups


def example():
    roster = [
        dict(player_uid=u, team_uid="A" if u in ("a", "b") else "B")
        for u in ("a", "b", "c")
    ]
    frames, obs = [], []
    for i in range(9):
        t = i * 100
        boxes, players = [], []
        for member in roster:
            u = member["player_uid"]
            xy = [10 + i + (0.4 if u == "a" else 0), 15] if u != "c" else [80, 90]
            visible = u != "a" or i in (0, 8)
            did = f"{u}-{i}"
            if visible:
                boxes.append(
                    dict(
                        detection_id=did,
                        center_plot=xy,
                        visual_team_uid=member["team_uid"],
                    )
                )
            players.append(
                dict(
                    **member,
                    life_state="alive",
                    life_segment_id="s",
                    position=xy if visible else [80, 50],
                    position_source="observed" if visible else "prior_only",
                    identity_status="assigned" if visible else "ambiguous",
                    observation_ids=[did] if visible else [],
                )
            )
        frames.append(dict(video_ms=t, view_valid=True, validity={}, players=players))
        obs.append(dict(video_ms=t, view_valid=True, detections=boxes))
    return (
        dict(roster=roster, observations=obs),
        dict(frames=frames),
        dict(
            avatar_diameter_px=3,
            registration=dict(
                rect=[0, 0, 100, 100], homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            ),
        ),
    )


def test_moving_group_preserves_peer_and_both_original_measurements():
    raw, routes, src = example()
    before = copy.deepcopy(routes["frames"])
    assert apply_team_groups(raw, routes, src) == 7
    for i, frame in enumerate(routes["frames"]):
        a, b, c = frame["players"]
        assert [b, c] == before[i]["players"][1:]
        if i in (0, 8):
            assert a == before[i]["players"][0]
        else:
            assert a["position"] == b["position"]
            assert (a["position_source"], a["identity_status"]) == (
                "group_shared",
                "ambiguous",
            )
            assert a["identity_candidates"] == ["a", "b"]
            assert a["observation_ids"] == b["observation_ids"]
            assert a["uncertainty"]["radius_percent"] >= 3


def seedless_example():
    raw, routes, source = example()
    for i, (frame, tick) in enumerate(zip(routes["frames"], raw["observations"])):
        subject, peer, rival = frame["players"]
        subject.update(position=None, position_source=None, identity_status="unassigned", observation_ids=[])
        peer["position"] = [55, 60]
        tick["roi_px"] = [0, 0, 100, 100]
        tick["detections"] = [
            dict(detection_id=f"free-{i}", center_plot=[20, 30], center_px=[20, 30],
                 visual_team_uid="A", detector_score=0.92, visual_identity_scores={"b": 0.94}),
            *[dict(detection_id=p["observation_ids"][0], center_plot=p["position"], center_px=p["position"],
                   visual_team_uid=p["team_uid"], detector_score=0.95)
              for p in (peer, rival)],
        ]
        # Continuity can carry an identity, but only these two ticks can start it.
        if i not in (3, 4):
            peer["identity_status"] = "ambiguous"
    return raw, routes, source


def test_seedless_track_follows_actual_boxes_and_retains_its_witnesses():
    raw, routes, source = seedless_example()
    before = copy.deepcopy(routes)
    assert apply_team_groups(raw, routes, source) == 9
    for i, frame in enumerate(routes["frames"]):
        p = frame["players"][0]
        assert p["position"] == [20, 30]
        assert p["method"] == "v2_last_team_slot" and p["identity_status"] == "ambiguous"
        assert p["observation_ids"] == [f"free-{i}"]
        assert set(p["support_ids"]) == {"free-3", "b-3", "free-4", "b-4"}
        assert p["break_before"] == (i == 0)
        assert frame["players"][1:] == before["frames"][i]["players"][1:]


def test_peer_interpolation_splits_a_track_even_between_two_witness_pairs():
    raw, routes, source = seedless_example()
    for i, frame in enumerate(routes["frames"]):
        peer = frame["players"][1]
        peer["identity_status"] = "assigned"
        if i in (3, 4, 5):
            peer.update(position_source="interpolated", observation_ids=[])
    apply_team_groups(raw, routes, source)
    points = [f["players"][0] for f in routes["frames"]]
    assert [p["position"] is not None for p in points] == [True] * 3 + [False] * 3 + [True] * 3
    assert points[6]["break_before"]


def test_independently_reacquired_native_tracks_keep_a_break():
    raw, routes, source = seedless_example()
    for frame in routes["frames"]:
        frame["players"][1]["identity_status"] = "assigned"
    for tick in raw["observations"][5:]:
        tick["roi_px"] = [1, 0, 100, 100]
    for i in (4, 5):
        middle = copy.deepcopy(routes["frames"][i])
        middle["video_ms"] -= 50
        for p in middle["players"][1:]:
            p.update(position_source="interpolated", observation_ids=[])
        routes["frames"].append(middle)
    routes["frames"].sort(key=lambda f: f["video_ms"])
    apply_team_groups(raw, routes, source)
    points = {f["video_ms"]: f["players"][0] for f in routes["frames"]}
    assert points[350]["position_source"] == "interpolated"
    assert not points[350]["break_before"] and not points[400]["break_before"]
    assert points[450]["position"] is None
    assert points[500]["position"] == [20, 30] and points[500]["break_before"]
    assert not points[600]["break_before"]


@pytest.mark.parametrize("reason", ["one_tick", "other_box", "unknown_peer", "overlap", "decoy", "missing_yoru", "weak"])
def test_seedless_track_rejects_insufficient_or_competing_evidence(reason):
    raw, routes, source = seedless_example()
    for i, (frame, tick) in enumerate(zip(routes["frames"], raw["observations"])):
        if reason == "one_tick" and i == 4:
            frame["players"][1]["identity_status"] = "ambiguous"
        elif reason == "other_box":
            tick["detections"].append(dict(detection_id=f"extra-{i}", center_plot=[70, 20], center_px=[70, 20]))
        elif reason == "unknown_peer":
            frame["players"][1]["life_state"] = "unknown"
        elif reason == "overlap":
            frame["players"][1]["position"] = [21, 30]
            tick["detections"][1].update(center_plot=[21, 30], center_px=[21, 30])
        elif reason == "weak":
            tick["detections"][0]["detector_score"] = 0.3
    if reason in ("decoy", "missing_yoru"):
        raw["roster"][1 if reason == "decoy" else 0]["agent"] = "Yoru"
    apply_team_groups(raw, routes, source)
    assert all(f["players"][0]["position"] is None for f in routes["frames"])


@pytest.mark.parametrize("barrier", ["fork", "cut", "unknown", "death", "conflict", "transit"])
def test_seedless_identity_stops_at_barriers_even_between_detector_ticks(barrier):
    raw, routes, source = seedless_example()
    if barrier == "fork":
        raw["observations"][6]["detections"].append(dict(detection_id="fork", center_plot=[20.3, 30],
                                                        center_px=[20.3, 30]))
    else:
        middle = copy.deepcopy(routes["frames"][5])
        middle["video_ms"] = 550
        routes["frames"].insert(6, middle)
        if barrier == "cut":
            middle["validity"]["cut"] = True
        elif barrier in ("unknown", "death"):
            middle["players"][0]["life_state"] = "unknown" if barrier == "unknown" else "dead"
        elif barrier == "conflict":
            middle["players"][0]["identity_conflict"] = True
        else:
            raw["possible_visual_relocations"] = [dict(player_uid="a", previous_video_ms=500, video_ms=600)]
    apply_team_groups(raw, routes, source)
    for f in routes["frames"]:
        assert (f["players"][0]["position"] is not None) == (f["video_ms"] <= 500)


@pytest.mark.parametrize("barrier", ["dead", "replay", "cut", "relocation", "new_life"])
def test_no_group_can_seed_an_unanchored_island_across_barriers(barrier):
    raw, routes, src = example()
    for i in (2, 6):
        f = routes["frames"][i]
        if barrier == "dead":
            f["players"][0]["life_state"] = "dead"
        if barrier == "replay":
            f["validity"]["broadcast_replay"] = True
        if barrier == "cut":
            f["validity"]["cut"] = True
        if barrier == "relocation":
            f["players"][0]["verified_displacement"] = {"id": "event"}
        if barrier == "new_life":
            for later in routes["frames"][i:]:
                later["players"][0]["life_segment_id"] = str(i)
    apply_team_groups(raw, routes, src)
    assert routes["frames"][4]["players"][0]["position_source"] == "prior_only"


def test_last_missing_slot_can_use_an_unclaimed_box_but_not_a_fork_or_an_opponent():
    raw, routes, src = example()
    for i in range(9):
        routes["frames"][i]["players"][1]["position"] = [60, 70]
        raw["observations"][i]["detections"][-2]["center_plot"] = [60, 70]
        if 0 < i < 8:
            raw["observations"][i]["detections"].append(
                dict(
                    detection_id=f"x-{i}", center_plot=[10 + i, 15], visual_team_uid="A"
                )
            )
    raw["observations"][4]["detections"].append(
        dict(detection_id="fork", center_plot=[14, 14], visual_team_uid="A")
    )
    raw["observations"][5]["detections"][-1]["visual_team_uid"] = "B"
    for i in (4, 5):
        routes["frames"][i]["players"][0]["position"] = [10 + i, 15]
    apply_team_groups(raw, routes, src)
    a = routes["frames"][2]["players"][0]
    assert (a["position_source"], a["identity_status"], a["observation_ids"]) == (
        "tracked",
        "ambiguous",
        ["x-2"],
    )
    assert routes["frames"][4]["players"][0]["position_source"] == "prior_only"
    assert routes["frames"][5]["players"][0]["position_source"] == "prior_only"


def test_partial_group_cannot_jump_back_to_a_distant_fallback():
    raw, routes, src = example()
    raw["observations"][4]["detections"].clear()
    original = copy.deepcopy(routes)
    assert apply_team_groups(raw, routes, src) == 0
    assert routes == original


def test_shared_radius_covers_two_touching_peer_icons():
    raw, routes, src = example()
    raw["roster"][2]["team_uid"] = "A"
    for i, (frame, obs) in enumerate(zip(routes["frames"], raw["observations"])):
        c = frame["players"][2]
        c["team_uid"] = "A"
        c["position"] = [11 + i, 15]
        det = next(d for d in obs["detections"] if d["detection_id"] == f"c-{i}")
        det.update(visual_team_uid="A", center_plot=c["position"])
    apply_team_groups(raw, routes, src)
    a = routes["frames"][4]["players"][0]
    assert a["position"] == [14.5, 15]
    assert a["observation_ids"] == ["b-4", "c-4"]
    assert a["uncertainty"]["radius_percent"] == 3.5


def test_native_measurement_between_detector_ticks_survives():
    raw, routes, src = example()
    middle = routes["frames"][4]["players"][0]
    middle.update(
        position=[14, 16],
        position_source="observed",
        identity_status="assigned",
        observation_ids=["death-portrait"],
    )
    raw["observations"].pop(4)
    apply_team_groups(raw, routes, src)
    assert middle["observation_ids"] == ["death-portrait"]
    assert middle["position"] == [14, 16]


def test_subframe_join_is_interpolated_between_an_anchor_and_the_first_team_box():
    raw, routes, src = example()
    middle = copy.deepcopy(routes["frames"][1])
    middle["video_ms"] = 50
    for p in middle["players"]:
        p.update(position=[75, 20], position_source="prior_only", observation_ids=[])
    routes["frames"].insert(1, middle)
    apply_team_groups(raw, routes, src)
    estimate = middle["players"][0]
    assert estimate["position_source"] == "interpolated"
    assert estimate["position"] == pytest.approx([10.7, 15])
    assert estimate["identity_status"] == "ambiguous"
    assert set(estimate["support_ids"]) == {"a-0", "b-1"}


@pytest.mark.parametrize("barrier", ["replay", "identity_conflict"])
def test_long_bracket_uses_visible_team_path_and_respects_boundaries(barrier):
    raw, routes, src = example()
    for ob, f in zip(raw["observations"], routes["frames"]):
        ob["video_ms"] *= 2
        f["video_ms"] *= 2
    raw2, routes2 = copy.deepcopy((raw, routes))
    apply_team_groups(raw, routes, src)
    mid = routes["frames"][4]["players"][0]
    assert mid["method"] == "v2_bracketed_team_path"
    assert mid["position"] == [14, 15]
    assert mid["identity_status"] == "ambiguous"
    middle = routes2["frames"][4]
    if barrier == "replay":
        middle["validity"]["broadcast_replay"] = True
    else:
        middle["players"][0].update(identity_conflict=True, position=None, position_source=None)
        routes2["frames"][8]["players"][0]["break_before"] = True
        raw2["observations"].pop(4)
    apply_team_groups(raw2, routes2, src)
    assert all(p.get("method") != "v2_bracketed_team_path" for f in routes2["frames"] for p in f["players"])
    if barrier == "identity_conflict":
        assert middle["players"][0]["position"] is None
        assert routes2["frames"][8]["players"][0]["break_before"]


@pytest.mark.parametrize("variant", ["isolated", "named", "supported", "reachable", "replay"])
def test_isolated_bracket_requires_two_portraits_and_an_incompatible_singleton(variant):
    from src.vod_enrichment.trajectory_v2_team_groups import repair_isolated_brackets

    raw, routes, source = example()
    for i, (frame, tick) in enumerate(zip(routes["frames"], raw["observations"])):
        frame["video_ms"] = tick["video_ms"] = 200*i
        p = frame["players"][0]
        if 0 < i < 8:
            p.update(method="v2_bracket", position_source="interpolated")
    mid = routes["frames"][4]["players"][0]
    point = [14, 15] if variant == "reachable" else [34, 15]
    mid.update(method="v2_track_assignment", position=point,
               position_source="observed" if variant == "named" else "tracked",
               observation_ids=["solo"], identity_status="assigned",
               identity_support_ids=["solo", "second"] if variant == "supported" else ["solo"])
    raw["observations"][4]["detections"].append(dict(detection_id="solo", center_plot=point, visual_team_uid="A"))
    if variant == "replay":
        routes["frames"][3]["validity"]["broadcast_replay"] = True
    before = copy.deepcopy(routes)
    count = repair_isolated_brackets(raw, routes, source)
    if variant != "isolated":
        assert count == 0 and routes == before
    else:
        assert count == 7
        assert mid["position"] == [14, 15] and mid["identity_status"] == "ambiguous"
        assert routes["frames"][0] == before["frames"][0]
        assert routes["frames"][-1] == before["frames"][-1]


@pytest.mark.parametrize("variant", ["opponent", "genuine_overlap", "movement_boundary", "same_team"])
def test_contested_run_requires_a_contradictory_team_path_at_every_root(variant):
    from src.vod_enrichment.trajectory_v2_team_groups import repair_isolated_brackets

    raw, routes, source = example()
    for i, (frame, tick) in enumerate(zip(routes["frames"], raw["observations"])):
        frame["video_ms"] = tick["video_ms"] = 200 * i
        p = frame["players"][0]
        if i in (0, 8):
            p.update(position_source="tracked", identity_candidates=["a"])
        elif i in (3, 4):
            xy = [14, 15] if i == 4 and variant == "genuine_overlap" else [70, 15]
            p.update(method="v2_track_assignment", position=xy, position_source="group_shared",
                     identity_status="ambiguous", identity_candidates=["a", "b" if variant == "same_team" else "c"],
                     observation_ids=[f"disputed-{i}"])
            tick["detections"].append(dict(detection_id=f"disputed-{i}", center_plot=xy))
        else:
            p.update(method="v2_last_or_next_location")
    if variant == "movement_boundary":
        routes["frames"][5]["players"][0]["boundary_reason"] = "native_teleport_timing_unconfirmed"
    routes["frames"][4]["players"][0].update(break_before=True, boundary_reason="unsupported_prior_reacquisition")
    routes["frames"][3]["players"][0]["break_before"] = True
    before = copy.deepcopy(routes)
    count = repair_isolated_brackets(raw, routes, source)
    if variant == "opponent":
        assert count == 7
        assert not routes["frames"][4]["players"][0]["break_before"]
        assert "boundary_reason" not in routes["frames"][4]["players"][0]
        assert routes["frames"][3]["players"][0]["break_before"]
        for i in range(1, 8):
            frame = routes["frames"][i]
            assert frame["players"][0]["position"] == [10 + i, 15]
            assert frame["players"][1:] == before["frames"][i]["players"][1:]
        assert [routes["frames"][i] for i in (0, 8)] == [before["frames"][i] for i in (0, 8)]
    else:
        assert count == 0 and routes == before
