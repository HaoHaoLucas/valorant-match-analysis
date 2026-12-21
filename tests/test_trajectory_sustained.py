"""Synthetic full-observer rounds with an isolated stationary false detection."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_sustained import repair
from src.vod_enrichment.trajectory_hidden_teammate import repair as recover_hidden
from src.vod_enrichment.trajectory_overlap_chain import repair as recover_chain
from src.vod_enrichment.trajectory_overlap_recovery import repair as recover_overlap
from src.vod_enrichment.trajectory_reacquisition import repair as reacquire


class Floor:
    def distance_at(self, xy):
        return 0.0


def example():
    roster = [
        dict(player_uid=u, team_uid="B" if u == "opponent" else "A", agent=u)
        for u in ("target", "peer", "opponent")
    ]
    meta = dict(
        asset_id="v", map_uid="m", roster=roster, coordinate_space="plot_percent"
    )
    frames, obs = [], []
    for t in range(0, 4000, 100):
        players, detections = [], []
        for u in roster:
            uid = u["player_uid"]
            lost = uid == "target" and 1000 <= t < 3000
            xy = [75, 75] if lost else [20 + t / 1000, 30 + (uid == "peer")]
            oid = f"{uid}-{t}"
            p = dict(
                player_uid=uid,
                position=xy,
                life_state="alive",
                life_segment_id=1,
                identity_status="assigned",
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[oid],
            )
            if lost and t != 2000:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    observation_ids=[],
                    support_ids=["target-2000"],
                    identity_status="ambiguous",
                )
            else:
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=xy,
                        detector_score=0.4 if lost else 0.96,
                        visual_identity_scores={uid: 0.4 if lost else 0.98},
                        visual_team_uid=u["team_uid"],
                    )
                )
            players.append(p)
        frames.append(
            dict(round_uid="m-r001", video_ms=t, view_valid=True, players=players)
        )
        obs.append(dict(video_ms=t, view_valid=True, detections=detections))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="hash"),
    )
    route = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    source = dict(
        media_sha256="hash",
        roster=roster,
        avatar_diameter_px=18,
        map_id="m",
        registration=dict(rect=[0, 0, 400, 400]),
    )
    return raw, route, source


def test_detached_support_is_replaced_as_one_ambiguous_estimate():
    raw, route, source = example()
    before = deepcopy(route)
    result = repair(raw, route, source, surface=Floor())
    assert result["applied_cells"] == 20
    for i, (f, old) in enumerate(zip(route["frames"], before["frames"], strict=True)):
        if not 10 <= i < 30:
            assert f == old
            continue
        assert f["players"][1:] == old["players"][1:]
        p = f["players"][0]
        assert p["position"][0] < 25
        assert (
            p["position_source"] == "extrapolated"
            and p["identity_status"] == "ambiguous"
        )
        assert p["method"] == "detached_team_estimate"
        assert not p["observation_ids"] and "target-2000" not in p["support_ids"]
        assert p["life_segment_id"] == 1
    assert route["frames"][20]["players"][0]["rejected_observation_ids"] == [
        "target-2000"
    ]
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "digest",
        "cut",
        "death",
        "life",
        "break",
        "verified",
        "human",
        "vote",
        "excluded",
        "shared",
        "peer_gap",
        "rival",
        "alias",
        "named",
        "prior_only",
    ],
)
def test_no_partial_changes_on_disputed_evidence(case):
    raw, route, source = example()
    fs = route["frames"]
    target = fs[16]["players"][0]
    box = raw["observations"][20]["detections"][0]
    if case == "scope":
        route["minimap_team_uid"] = "A"
    elif case == "digest":
        source["media_sha256"] = "another"
    elif case == "cut":
        raw["frames"][19]["view_valid"] = False
    elif case == "death":
        target["life_state"] = "dead"
    elif case == "life":
        target["life_segment_id"] = 2
    elif case == "break":
        target["break_before"] = True
    elif case == "verified":
        target["verified_displacement"] = True
    elif case == "human":
        target["provenance"] = {"human_confirmed": True}
    elif case == "vote":
        box.update(detector_score=0.99, visual_identity_scores={"target": 0.99})
    elif case == "excluded":
        box["suppressed_uids"] = ["target"]
    elif case == "shared":
        box["shared_uids"] = ["target", "peer"]
    elif case == "peer_gap":
        fs[18]["players"][1]["life_state"] = "unknown"
    elif case == "rival":
        raw["observations"][16]["detections"].append(
            dict(
                box,
                detection_id="other",
                detector_score=0.95,
                visual_identity_scores={"target": 0.9},
            )
        )
    elif case == "alias":
        fs[4]["players"][1]["support_ids"] = ["target-2000"]
    elif case == "named":
        box["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "prior_only":
        for f in fs:
            p = f["players"][0]
            if p["position"][0] < 30:
                p.update(observation_ids=[], position_source="prior_only")
    before = deepcopy(route)
    assert repair(raw, route, source, surface=Floor())["applied_cells"] == 0
    assert route == before


def test_portraits_across_a_cut_cannot_rescue_an_isolated_prior():
    raw, route, source = example()
    for f in route["frames"][:10]:
        f["players"][0].update(position=None, observation_ids=[], position_source=None)
    raw["frames"][31]["view_valid"] = False
    route["frames"][30]["players"][0].update(
        break_before=True, boundary_reason="unsupported_prior_reacquisition"
    )
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]


def test_competing_teammates_diverge_in_the_middle():
    raw, route, source = example()
    route["roster"][2]["team_uid"] = "A"
    for i, tick in enumerate(raw["observations"]):
        det = tick["detections"][-1]
        det["visual_team_uid"] = "A"
        xy = [20 + i / 10, 30 + max(0, 10 - abs(i - 20))]
        det["center_plot"] = xy
        route["frames"][i]["players"][2]["position"] = xy
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]


def double_portrait():
    raw, route, source = example()
    route["roster"][0]["agent"] = "yoru"
    for i, (tick, frame) in enumerate(
        zip(raw["observations"], route["frames"], strict=True)
    ):
        if not 10 <= i < 30:
            continue
        t = tick["video_ms"]
        state = frame["players"][0]
        xy = [36, 30]
        oid = f"assigned-{t}"
        state.update(
            position=xy,
            observation_ids=[oid],
            support_ids=[],
            position_source="observed",
            method="v2_track_assignment",
        )
        tick["detections"] = [
            d for d in tick["detections"] if not d["detection_id"].startswith("target")
        ]
        for key, point in ((oid, xy), (f"free-{t}", [20 + i / 10, 30])):
            tick["detections"].append(
                dict(
                    detection_id=key,
                    center_plot=point,
                    detector_score=0.95,
                    visual_team_uid="A",
                    visual_identity_scores={"target": 0.98},
                )
            )
    return raw, route, source


def test_surviving_portrait_keeps_uncertainty_and_ownership():
    raw, route, source = double_portrait()
    before = deepcopy(route)
    report = reacquire(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 20
    assert report["windows"][0]["reason"] == "surviving_portrait"
    for i, frame in enumerate(route["frames"]):
        old = before["frames"][i]
        if not 10 <= i < 30:
            assert frame == old
            continue
        p = frame["players"][0]
        assert p["position"][0] < 25
        assert p["method"] == "surviving_portrait_estimate"
        assert p["identity_status"] == "ambiguous"
        assert p["position_source"] == "extrapolated"
        assert p["rejected_observation_ids"] == [f"assigned-{i * 100}"]
        assert not p["observation_ids"]
        assert any(oid.startswith("free-") for oid in p["support_ids"])
        assert old["players"][1:] == frame["players"][1:]


@pytest.mark.parametrize(
    "case",
    [
        "cut",
        "life",
        "relocation",
        "missing",
        "named",
        "claimed",
        "other_agent",
        "digest",
        "scope",
    ],
)
def test_duplicate_alone_cannot_trigger_reacquisition(case):
    raw, route, source = double_portrait()
    frames = route["frames"]
    if case == "cut":
        raw["frames"][30]["view_valid"] = False
    elif case == "life":
        frames[30]["players"][0]["life_state"] = "dead"
    elif case == "relocation":
        frames[30]["players"][0]["verified_displacement"] = True
    elif case == "missing":
        for tick in raw["observations"][30:]:
            tick["detections"].pop(0)
    elif case == "named":
        raw["observations"][22]["detections"][-2]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    elif case == "claimed":
        for f in frames[10:30]:
            f["players"][1]["observation_ids"] = [f"free-{f['video_ms']}"]
    elif case == "other_agent":
        route["roster"][0]["agent"] = "phoenix"
    elif case == "digest":
        source["media_sha256"] = "another"
    elif case == "scope":
        raw["minimap_team_uid"] = "A"
    before = deepcopy(route)
    assert not reacquire(raw, route, source, surface=Floor())["applied_cells"]
    assert route == before


def test_two_flanks_can_bracket_a_weak_location_without_a_peer():
    raw, route, source = example()
    raw["observations"][20]["detections"][0]["detector_score"] = 0.61
    for i in range(10, 30):
        route["frames"][i]["players"][1]["life_state"] = "dead"

    class OffMap(Floor):
        def distance_at(self, xy):
            return 5 if xy[0] > 50 else 0

    assert not reacquire(raw, route, source, surface=Floor())["applied_cells"]
    report = reacquire(raw, route, source, surface=OffMap())
    assert report["applied_cells"] == 20 and report["windows"][0]["bracket"]
    p = route["frames"][20]["players"][0]
    assert p["method"] == "reacquired_team_estimate"
    assert (
        p["identity_status"] == "ambiguous" and p["position_source"] == "extrapolated"
    )
    assert p["position"][0] == pytest.approx(22, abs=0.4)
    assert not reacquire(raw, route, source, surface=OffMap())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "cut",
        "relocation",
        "human",
        "shared",
        "strong",
        "rival",
        "foreign_reference",
        "wrong_pts",
    ],
)
def test_group_estimate_respects_protected_evidence(case):
    raw, route, source = example()
    state = route["frames"][20]["players"][0]
    box = raw["observations"][20]["detections"][0]
    if case == "cut":
        raw["frames"][17]["view_valid"] = False
    elif case == "relocation":
        state["verified_displacement"] = True
    elif case == "human":
        state["provenance"] = {"human_confirmed": True}
    elif case == "shared":
        box["shared_uids"] = ["target", "peer"]
    elif case == "strong":
        box.update(detector_score=0.97, visual_identity_scores={"target": 0.98})
    elif case == "rival":
        raw["observations"][22]["detections"].append(
            dict(
                box,
                detection_id="rival",
                detector_score=0.95,
                visual_identity_scores={"target": 0.92},
            )
        )
    elif case == "foreign_reference":
        route["frames"][1]["players"][1]["support_ids"] = ["target-2000"]
    elif case == "wrong_pts":
        raw["observations"][19]["detections"].append(
            raw["observations"][20]["detections"].pop(0)
        )
    before = deepcopy(route)
    assert not reacquire(raw, route, source, surface=Floor())["applied_cells"]
    assert route == before


def test_delayed_flank_requires_continuous_peer_and_leaves_missing_cells_empty():
    raw, route, source = example()
    for i in [*range(10), 30, 31, 32]:
        route["frames"][i]["players"][0].update(
            position=None, observation_ids=[], position_source=None
        )
        raw["observations"][i]["detections"].pop(0)
    with_gap = deepcopy(route)
    with_gap["frames"][31]["players"][1]["break_before"] = True
    assert not reacquire(raw, with_gap, source, surface=Floor())["applied_cells"]
    report = reacquire(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 20
    assert report["windows"][0]["delayed"]
    assert all(
        route["frames"][i]["players"][0]["position"] is None for i in [30, 31, 32]
    )


def test_converging_tracks_require_an_independent_third_center():
    from src.vod_enrichment.trajectory_observer_index import ObserverIndex
    from src.vod_enrichment.trajectory_reacquisition import _converging

    raw, route, source = example()
    scene = ObserverIndex(raw, route, source)
    paths = {
        uid: [
            ([20 + i / 10, 31 + sign * max(1, 7 - i * 0.3)], [f"{uid}-{i}"])
            for i in range(40)
        ]
        for uid, sign in (("a", 1), ("b", -1))
    }
    result = _converging(scene, Floor(), "target", scene.times, scene.ot, set(), paths)
    assert result[1] == ["a", "b", "peer"]
    assert len(result[2]) == 40
    assert not _converging(
        scene, Floor(), "target", scene.times, scene.ot, set(result[2]), paths
    )


def test_a_stationary_duplicate_needs_a_turning_competitor():
    from src.vod_enrichment.trajectory_surviving_portrait import _straight_stall

    primary = [(t, [min(10, t / 300), 0]) for t in range(0, 6100, 100)]
    straight = [(t, [0, t / 1000], [], 1) for t, _ in primary]
    turns = [(t, [min(t, 6000 - t) / 500, t / 1000], [], 1) for t, _ in primary]
    assert _straight_stall(primary, turns)
    assert not _straight_stall(primary, straight)
    assert not _straight_stall(primary[:45], turns)


def overlapping_boxes():
    raw, route, source = example()
    for i in range(10, 30):
        p = route["frames"][i]["players"][0]
        p.update(
            position=None,
            position_source=None,
            observation_ids=[],
            support_ids=[],
            identity_status="unassigned",
            method="expired_observer_prior",
            break_before=True,
            rejected_prior_id="old",
        )
        tick = raw["observations"][i]
        boxes = [
            d for d in tick["detections"] if not d["detection_id"].startswith("target")
        ]
        front = boxes[0]
        front["center_px"] = [80 + i * 0.4, 124]
        boxes.append(
            dict(
                front,
                detection_id=f"second-{i}",
                center_px=[80 + i * 0.4, 117],
                center_plot=[20 + i / 10, 29.25],
                visual_identity_scores={"peer": 0.91, "target": 0.04},
            )
        )
        tick["detections"] = boxes
    route["frames"][30]["players"][0]["break_before"] = True
    return raw, route, source


def test_persistent_secondary_center_recovers_only_missing_cells():
    raw, route, source = overlapping_boxes()
    original = deepcopy(route)
    before = deepcopy(raw)
    report = recover_overlap(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 20
    assert report["windows"][0]["native_pairs"] == 20
    assert raw == before
    for i, (old, f) in enumerate(zip(original["frames"], route["frames"], strict=True)):
        if not 10 <= i < 30:
            assert old == f
            continue
        assert f["players"][1:] == old["players"][1:]
        p = f["players"][0]
        assert p["position"][1] == pytest.approx(29.25)
        assert (
            p["identity_status"] == "ambiguous"
            and p["position_source"] == "extrapolated"
        )
        assert not p["observation_ids"] and p["break_before"]
        assert p["rejected_prior_id"] == "old" and "old" not in p["support_ids"]
        assert (
            f"second-{i}" in p["support_ids"] and f"peer-{i * 100}" in p["support_ids"]
        )
    assert not recover_overlap(raw, route, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "cut",
        "human",
        "death",
        "teleport",
        "return",
        "other_life",
        "withdrawn",
        "team",
        "digest",
        "named",
        "too_short",
        "too_close",
        "far",
        "already_used",
        "suppressed",
        "outside",
        "rival",
        "two_missing",
    ],
)
@pytest.mark.parametrize("recover", [recover_overlap, recover_chain])
def test_overlapping_centers_fail_closed(case, recover):
    raw, route, source = overlapping_boxes()
    fs = route["frames"]
    state = fs[20]["players"][0]
    floor = Floor()
    if case == "cut":
        raw["frames"][20]["validity"] = {"cut": True}
    elif case == "human":
        state["provenance"] = {"human_confirmed": True}
    elif case == "death":
        state["life_state"] = "dead"
    elif case == "teleport":
        state["method"] = "native_teleport_occluded"
    elif case == "return":
        state["verified_life_return"] = True
    elif case == "other_life":
        state["life_segment_id"] = 2
    elif case == "withdrawn":
        state["position_region"] = {"radius": 3}
    elif case == "team":
        source["minimap_team_uid"] = "A"
    elif case == "digest":
        source["media_sha256"] = "wrong"
    elif case == "named":
        raw["observations"][20]["detections"][-1]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    elif case == "outside":
        floor.distance_at = lambda pt: 2
    elif case == "two_missing":
        route["roster"][2]["team_uid"] = "A"
        for f in fs[10:30]:
            f["players"][2]["position"] = None
    for i in range(10, 30):
        boxes = raw["observations"][i]["detections"]
        if case == "too_short" and i >= 20:
            boxes.pop()
        elif case == "too_close":
            boxes[-1]["center_px"] = boxes[0]["center_px"]
        elif case == "far":
            boxes[-1]["center_px"] = [55, 21]
        elif case == "already_used":
            fs[i]["players"][2]["observation_ids"] = [boxes[-1]["detection_id"]]
        elif case == "suppressed":
            boxes[-1]["suppressed_uids"] = ["target"]
        elif case == "rival" and i == 20:
            boxes.append(
                dict(
                    boxes[-1],
                    detection_id="rival",
                    center_plot=[87, 53],
                    center_px=[348, 212],
                    visual_identity_scores={"target": 0.98},
                )
            )
    before = deepcopy(route)
    assert not recover(raw, route, source, surface=floor)["applied_cells"]
    assert route == before


def test_two_portrait_runs_need_continuous_native_cover():
    from src.vod_enrichment.trajectory_observer_index import ObserverIndex
    from src.vod_enrichment.trajectory_covered_survivor import _covered

    raw, route, source = double_portrait()
    left = [(i * 100, [20 + i / 10, 30], [], 1) for i in range(8)]
    right = [(i * 100, [20 + i / 10, 30], [], 1) for i in range(31, 36)]
    for i in range(10, 30):
        raw["observations"][i]["detections"].pop()
    s = ObserverIndex(raw, route, source)
    rows = _covered(s, Floor(), "target", left, right)
    assert rows and all(r[2] == [f"peer-{r[0]}"] for r in rows)
    raw["frames"][21]["view_valid"] = False
    assert not _covered(s, Floor(), "target", left, right)
    raw["frames"][21]["view_valid"] = True
    for f in route["frames"][15:24]:
        f["players"][1]["observation_ids"] = []
    assert not _covered(s, Floor(), "target", left, right)


def test_stationary_root_retired_with_its_conditional_opening_prior():
    raw, route, source = example()
    duplicate_raw, _, _ = overlapping_boxes()
    for i in range(10):
        p = route["frames"][i]["players"][0]
        p.update(
            position=[75, 75],
            position_source="prior_only",
            identity_status="ambiguous",
            observation_ids=[],
            support_ids=["target-2000"],
            method="v2_last_or_next_location",
        )
        raw["observations"][i]["detections"].pop(0)
        if i < 5:
            p.update(life_state="unknown", conditional_alive=True)
    for i in range(10, 30):
        target = [
            d
            for d in raw["observations"][i]["detections"]
            if d["detection_id"] == "target-2000"
        ]
        raw["observations"][i]["detections"] = (
            duplicate_raw["observations"][i]["detections"] + target
        )
    protected = deepcopy(route)
    protected["frames"][3]["players"][0]["verified_displacement"] = True
    assert not recover_overlap(raw, protected, source, surface=Floor())["applied_cells"]
    report = recover_overlap(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 30
    assert report["windows"][0]["reason"] == "persistent_second_center"
    assert report["windows"][0]["opening"] is True
    opening = route["frames"][0]["players"][0]
    assert opening["life_state"] == "unknown" and opening["conditional_alive"]
    assert opening["position"][0] < 25
    assert route["frames"][20]["players"][0]["rejected_observation_ids"] == [
        "target-2000"
    ]
    for f in route["frames"]:
        assert "target-2000" not in f["players"][0].get("support_ids", [])


def test_chain_switches_peer_without_reassigning_detections():
    raw, route, source = overlapping_boxes()
    route["roster"][2]["team_uid"] = "A"
    for i, tick in enumerate(raw["observations"]):
        for box in tick["detections"]:
            box["visual_team_uid"] = "A"
        if 20 <= i < 30:
            front, other, second = tick["detections"]
            other["center_px"] = front.pop("center_px")
            second["visual_identity_scores"] = {"opponent": 0.9}
    assert not recover_overlap(raw, route, source, surface=Floor())["applied_cells"]
    before, native = deepcopy(route), deepcopy(raw)
    report = recover_chain(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 20
    assert report["windows"][0]["reason"] == "switch"
    assert raw == native
    for i, f in enumerate(route["frames"]):
        assert f["players"][1:] == before["frames"][i]["players"][1:]
        if 10 <= i < 30:
            p = f["players"][0]
            assert p["break_before"] and p["identity_status"] == "ambiguous"
            assert p["position_source"] == "extrapolated" and not p["observation_ids"]
            assert set(p["identity_candidates"]) == {"target", "peer", "opponent"}
            assert f"second-{i}" in p["support_ids"]
    assert not recover_chain(raw, route, source, surface=Floor())["applied_cells"]


def test_chain_uses_native_pairs_through_completed_estimates_without_rewriting_them():
    raw, route, source = overlapping_boxes()
    for i in range(22, 30):
        raw["observations"][i]["detections"][0]["visual_identity_scores"]["peer"] = 0.55
    for i in range(22, 27):
        raw["observations"][i]["detections"].pop()
    assert recover_overlap(raw, route, source, surface=Floor())["applied_cells"] == 12
    before = deepcopy(route)
    report = recover_chain(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 8
    assert report["windows"][0]["native_pairs"] == 15
    assert route["frames"][:22] == before["frames"][:22]
    assert route["frames"][22]["players"][0]["method"] == "overlap_chain_estimate"
    assert "second-27" in route["frames"][22]["players"][0]["support_ids"]


@pytest.mark.parametrize(
    "case", ["before", "after", "weak", "break", "reserved", "isolated"]
)
def test_chain_requires_reachable_edges_and_independent_evidence(case):
    raw, route, source = overlapping_boxes()
    frames = route["frames"]
    if case in ("before", "after"):
        edge, far = (9, 8) if case == "before" else (30, 31)
        frames[edge]["players"][0].update(
            position=None, position_source=None, observation_ids=[]
        )
        frames[far]["players"][0]["position"] = [85, 75]
        raw["observations"][far]["detections"][0]["center_plot"] = [85, 75]
    elif case == "break":
        frames[20]["players"][1]["break_before"] = True
    else:
        for i in range(10, 30):
            dets = raw["observations"][i]["detections"]
            if case == "weak":
                dets[0]["visual_identity_scores"]["peer"] = 0.45
            elif case == "reserved":
                frames[i]["players"][1]["support_ids"] = [dets[-1]["detection_id"]]
            elif case == "isolated" and 14 <= i < 26:
                dets.pop()
    original = deepcopy(route)
    assert not recover_chain(raw, route, source, surface=Floor())["applied_cells"]
    assert original == route


@pytest.mark.parametrize("source_kind", ["tracked", "overlapping_center_estimate"])
def test_non_observed_position_across_a_blank_can_veto_a_jump(source_kind):
    raw, route, source = overlapping_boxes()
    frames = route["frames"]
    frames[9]["players"][0].update(
        position=None, position_source=None, observation_ids=[]
    )
    frames[8]["players"][0].update(
        position=[30, 31],
        position_source="tracked" if source_kind == "tracked" else "extrapolated",
        method=source_kind,
        observation_ids=[],
    )
    before = deepcopy(route)
    assert not recover_chain(raw, route, source, surface=Floor())["applied_cells"]
    assert before == route


def test_competing_chain_runs_keep_the_better_supported_side_of_a_jump():
    from types import SimpleNamespace

    from src.vod_enrichment.trajectory_overlap_chain import _consistent

    def run(i, x, pairs):
        return (
            dict(start=i * 100, end=i * 100, native_pairs=pairs, strong=10),
            {i: dict(position=[x, 20], life_segment_id=1, break_before=True)},
        )

    scene = SimpleNamespace(times=list(range(0, 3000, 100)))
    a, b, c = run(1, 20, 14), run(3, 26, 30), run(5, 27, 11)
    assert _consistent(scene, [a, b, c]) == [b, c]
    assert _consistent(scene, [c, b, a]) == [b, c]
    assert _consistent(scene, [a, run(16, 50, 11)]) == [a, run(16, 50, 11)]


def hidden_interval(first=22, last=30):
    raw, route, source = overlapping_boxes()
    for i in range(first, last):
        raw["observations"][i]["detections"].pop()
    return raw, route, source


@pytest.mark.parametrize(
    "first,last,reason", [(22, 30, "entry"), (10, 18, "departure")]
)
def test_hidden_teammate_uses_an_independently_measured_edge(first, last, reason):
    raw, route, source = hidden_interval(first, last)
    assert recover_overlap(raw, route, source, surface=Floor())["applied_cells"] == 12
    original = deepcopy(route)
    native = deepcopy(raw)
    receipt = recover_hidden(raw, route, source, surface=Floor())
    assert receipt["applied_cells"] == 8
    assert receipt["windows"][0]["reason"] == reason
    assert raw == native
    for i, frame in enumerate(route["frames"]):
        old = original["frames"][i]
        if not first <= i < last:
            assert frame == old
            continue
        assert frame["players"][1:] == old["players"][1:]
        q = frame["players"][0]
        assert q["method"] == "hidden_teammate_estimate" and q["break_before"]
        assert (
            q["identity_status"] == "ambiguous"
            and q["position_source"] == "extrapolated"
        )
        assert not q["observation_ids"]
        assert f"peer-{100 * i}" in q["support_ids"]
        assert ("second-21" if reason == "entry" else "second-18") in q["support_ids"]
    assert not recover_hidden(raw, route, source, surface=Floor())["applied_cells"]


def test_same_visible_group_at_both_ends_bounds_the_hidden_interval():
    raw, route, source = hidden_interval(10, 30)
    for i in (10, 29):
        player, peer = route["frames"][i]["players"][:2]
        player.update(
            method="v2_visible_team_group",
            identity_status="ambiguous",
            observation_ids=peer["observation_ids"],
            position=peer["position"],
            position_source="group_shared",
        )
    report = recover_hidden(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 18
    assert report["windows"][0]["reason"] == "bracket"
    p = route["frames"][20]["players"][0]
    assert {"peer-1000", "peer-2900"} <= set(p["support_ids"])


@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "unused",
        "peer_break",
        "cut",
        "life",
        "death",
        "human",
        "teleport",
        "rival",
        "named",
        "off_map",
        "scope",
        "digest",
        "weak_peer",
        "retired",
    ],
)
def test_hidden_teammate_needs_real_support_and_continuity(case):
    raw, route, source = hidden_interval()
    recover_overlap(raw, route, source, surface=Floor())
    floor = Floor()
    p = route["frames"][24]["players"][0]
    edge = route["frames"][21]["players"][0]
    if case == "absent":
        raw["observations"][21]["detections"].pop()
    elif case == "unused":
        edge["support_ids"] = ["peer-2100"]
    elif case == "peer_break":
        route["frames"][24]["players"][1]["break_before"] = True
    elif case == "cut":
        raw["frames"][24]["view_valid"] = False
    elif case == "life":
        p["life_segment_id"] = 4
    elif case == "death":
        p["life_state"] = "dead"
    elif case == "human":
        p["provenance"] = {"human_confirmed": True}
    elif case == "teleport":
        p["method"] = "native_teleport_occluded"
    elif case == "rival":
        raw["observations"][24]["detections"].append(
            dict(
                raw["observations"][24]["detections"][0],
                detection_id="rival",
                center_plot=[75, 75],
                visual_identity_scores={"target": 0.98},
            )
        )
    elif case == "named":
        raw["observations"][24]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    elif case == "off_map":
        floor.distance_at = lambda point: 5 if point[0] > 22.3 else 0
    elif case == "scope":
        raw["minimap_team_uid"] = "A"
    elif case == "digest":
        source["media_sha256"] = "different"
    elif case == "weak_peer":
        for tick in raw["observations"][22:30]:
            tick["detections"][0]["visual_identity_scores"]["peer"] = 0.2
    elif case == "retired":
        p["rejected_prior_id"] = "second-21"
    before = deepcopy(route)
    assert not recover_hidden(raw, route, source, surface=floor)["applied_cells"]
    assert before == route


@pytest.mark.parametrize(
    "case", ["valid", "wrong_map", "strong", "gap", "rival", "barrier"]
)
def test_off_surface_island_needs_a_measured_path_and_compatible_flanks(case):
    raw, route, source = example()
    floor = Floor()
    if case != "wrong_map":
        floor.distance_at = lambda point: 5 if point[0] > 50 else 0
    if case == "strong":
        raw["observations"][20]["detections"][0].update(
            detector_score=0.94, visual_identity_scores={"target": 0.99}
        )
    elif case == "gap":
        for tick in raw["observations"][14:20]:
            tick["detections"][0]["detector_score"] = 0.1
    elif case == "rival":
        raw["observations"][16]["detections"].append(
            dict(
                raw["observations"][16]["detections"][0],
                detection_id="rival",
                center_plot=[45, 20],
                visual_identity_scores={"target": 0.9},
            )
        )
    elif case == "barrier":
        route["frames"][18]["players"][0]["verified_displacement"] = True
    before = deepcopy(route)
    report = recover_hidden(raw, route, source, surface=floor)
    if case != "valid":
        assert not report["applied_cells"] and before == route
        return
    assert report["applied_cells"] == 20 and report["windows"][0]["reason"] == "reunion"
    p = route["frames"][20]["players"][0]
    assert p["rejected_observation_ids"] == ["target-2000"]
    assert {"target-900", "target-3000"} <= set(p["support_ids"])
    assert p["position"][0] == pytest.approx(22)
    assert not recover_hidden(raw, route, source, surface=floor)["applied_cells"]


@pytest.mark.parametrize(
    "case", ["paired", "foreign", "no_pair", "weak", "nearby_rival"]
)
def test_single_flank_needs_the_original_pair_and_dense_foreground(case):
    raw, route, source = example()
    floor = Floor()
    floor.distance_at = lambda point: 5 if point[0] > 50 else 0
    # The following life is unavailable. Only a measured entry can be used.
    route["frames"][30]["players"][0]["life_state"] = "unknown"
    target, front, _ = raw["observations"][9]["detections"]
    front["center_px"] = [84, 124]
    target.update(center_px=[84, 117], center_plot=[20.9, 29.25])
    route["frames"][9]["players"][0].update(
        position=[20.9, 29.25],
        position_source="extrapolated",
        identity_status="ambiguous",
        method="overlap_chain_estimate",
        observation_ids=[],
        support_ids=["target-900", "peer-900"],
    )
    if case == "foreign":
        target["suppressed_uids"] = ["target"]
    elif case == "no_pair":
        target.pop("center_px")
    elif case == "weak":
        for tick in raw["observations"][10:18]:
            tick["detections"][0]["visual_identity_scores"]["peer"] = 0.4
    elif case == "nearby_rival":
        raw["observations"][22]["detections"].append(
            dict(
                front,
                detection_id="different",
                center_plot=[40, 30],
                visual_identity_scores={"target": 0.95},
            )
        )
    before = deepcopy(route)
    receipt = recover_hidden(raw, route, source, surface=floor)
    if case == "paired":
        assert receipt["applied_cells"] == 20
        assert receipt["windows"][0]["reason"] == "paired_flank"
        assert route["frames"][30:] == before["frames"][30:]
    else:
        assert not receipt["applied_cells"] and route == before
