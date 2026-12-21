"""Regression tests for disputed anchors on a frozen observer route."""

from copy import deepcopy
import pytest
from test_trajectory_sustained import Floor, example
from src.vod_enrichment import trajectory_anchor_recovery as anchors


def detection(name, xy, uid="target", team="A", score=0.95, vote=0.98):
    return dict(
        detection_id=name,
        center_plot=xy,
        detector_score=score,
        visual_team_uid=team,
        visual_identity_scores={uid: vote},
    )


def apply(raw, route, src):
    return anchors.repair(raw, route, src, surface=Floor())


@pytest.mark.parametrize(
    "case",
    [
        "recover",
        "strong",
        "singular",
        "unrelated",
        "foreign",
        "scope",
        "digest",
        "human",
        "cut",
        "death",
        "named",
        "relocation",
    ],
)
def test_recurrence_needs_a_unique_cluster_and_independent_portraits(case):
    raw, route, src = example()
    route["roster"][2]["team_uid"] = "A"
    for i, tick in enumerate(raw["observations"]):
        for d in tick["detections"]:
            d["visual_team_uid"] = "A"
        if i in (1, 3, 6) and case != "singular":
            tick["detections"].append(detection(f"mark{i}", [75, 75], score=0.5))
        if i in (12, 16, 24):
            p = route["frames"][i]["players"][0]
            oid = f"bad{i}"
            p.update(
                observation_ids=[oid],
                support_ids=[],
                method="v2_track_assignment",
                position_source="tracked",
            )
            tick["detections"].append(detection(oid, [75, 75], score=0.5))
        if case == "unrelated" and 10 <= i < 30:
            route["frames"][i]["players"][2]["position"] = [20, 50]
    q = route["frames"][20]["players"][0]
    if case == "strong":
        raw["observations"][20]["detections"][0]["detector_score"] = 0.98
    if case == "foreign":
        route["frames"][11]["players"][1]["support_ids"] = ["target-2000"]
    if case == "scope":
        raw["minimap_team_uid"] = "A"
    if case == "digest":
        src["media_sha256"] = "wrong"
    if case == "human":
        q["provenance"] = {"human_confirmed": True}
    if case == "cut":
        raw["frames"][19]["view_valid"] = False
    if case == "death":
        q["life_state"] = "dead"
    if case == "named":
        raw["observations"][18]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    if case == "relocation":
        q["verified_displacement"] = True
    before, native = deepcopy(route), deepcopy(raw)
    report = apply(raw, route, src)
    assert raw == native
    if case != "recover":
        assert not report["applied_cells"] and route == before
        return
    assert (
        report["applied_cells"] == 20
        and report["windows"][0]["reason"] == "repeated_site"
    )
    shuffled, base, source = deepcopy((raw, before, src))
    base["roster"] = shuffled["roster"] = source["roster"] = list(
        reversed(base["roster"])
    )
    assert apply(shuffled, base, source) == report
    assert base["frames"] == route["frames"]
    for i, fr in enumerate(route["frames"]):
        assert fr["players"][1:] == before["frames"][i]["players"][1:]
        if 10 <= i < 30:
            p = fr["players"][0]
            assert p["position"][0] < 25 and p["identity_status"] == "ambiguous"
            assert "target-2000" not in p["support_ids"]
    assert not apply(raw, route, src)["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "recover",
        "verified",
        "human",
        "other_hold",
        "changed_life",
        "different_landing",
        "no_survivor",
        "cut",
        "arrival_cut",
        "wrong_event",
        "competing",
    ],
)
def test_tentative_boundary_revises_only_the_departing_copy(monkeypatch, case):
    raw, route, src = example()
    route["roster"][0]["agent"] = "yoru"
    frames = route["frames"]
    for i in range(30, 36):
        q = frames[i]["players"][0]
        raw["observations"][i]["detections"].pop(0)
        if i in (30, 31):
            q.update(
                position=[39, 30],
                method="v2_track_assignment",
                observation_ids=[f"assigned{i}"],
            )
            raw["observations"][i]["detections"].append(
                detection(f"assigned{i}", [39, 30])
            )
        else:
            q.update(
                position=None,
                position_source=None,
                observation_ids=[],
                method="native_teleport_occluded",
                identity_status="unassigned",
            )
        raw["observations"][i]["detections"].append(detection(f"turn{i}", [23, 30]))
    frames[32]["players"][0].update(
        position=[39, 30],
        method="native_teleport_portrait_boundary",
        position_source="tracked",
        support_ids=["assigned31"],
    )
    landing = frames[36]["players"][0]
    landing.update(
        break_before=True,
        method="native_teleport_portrait_boundary",
        support_ids=["target-3700"],
        observation_ids=[],
    )
    event = dict(
        kind="possible_visual_relocation",
        source="native_teleport_portrait_boundary",
        player_uid="target",
        asset_id=raw["asset_id"],
        round_uid=frames[0]["round_uid"],
        verified=False,
        previous_video_ms=3200,
        video_ms=3600,
        observation_ids=["assigned31", "target-3700"],
        evidence_id="candidate",
    )
    raw["possible_visual_relocations"] = [event]
    plan = dict(
        uid="target",
        kind="surviving_portrait_estimate",
        reason="straight_stall_and_turn",
        rejected_roots=["assigned30", "assigned31"],
        anchors=[],
        last_primary=3100,
        start=3000,
        end=3200,
        points=[(i * 100, [23, 30], [f"turn{i}"]) for i in range(30, 33)],
        radius=6,
    )
    monkeypatch.setattr(anchors, "proposals", lambda s: [plan])
    frames[30]["players"][0]["break_before"] = True
    if case == "verified":
        landing["verified_displacement"] = {"kind": "teleport"}
    if case == "human":
        frames[32]["players"][0]["provenance"] = {"human_confirmed": True}
    if case == "other_hold":
        frames[32]["players"][0]["support_ids"] = ["assigned30"]
    if case == "changed_life":
        frames[34]["players"][0]["life_segment_id"] = 2
    if case == "different_landing":
        landing["position"] = [54, 36]
    if case == "no_survivor":
        raw["observations"][35]["detections"].pop()
    if case == "cut":
        raw["frames"][33]["view_valid"] = False
    if case == "arrival_cut":
        raw["frames"][36]["cut"] = True
    if case == "wrong_event":
        event["previous_video_ms"] = 3100
    if case == "competing":
        raw["observations"][34]["detections"].append(detection("other", [39, 30]))
    before, native = deepcopy(route), deepcopy(raw)
    result = apply(raw, route, src)
    assert raw == native
    if case != "recover":
        assert not result["applied_cells"] and route == before
        return
    assert result["applied_cells"] == 3
    assert frames[33:] == before["frames"][33:]
    assert frames[32]["players"][0]["position"] == [23, 30]
    assert "assigned31" not in frames[32]["players"][0]["support_ids"]


@pytest.mark.parametrize(
    "case",
    [
        "recover",
        "no_landmark",
        "claimed",
        "verified",
        "wrong_team",
        "no_evidence",
        "blank",
        "blank_cut",
        "blank_life",
        "blank_no_restart",
    ],
)
def test_opening_requires_rejected_landmarks_and_unused_native_centers(case):
    raw, route, src = example()
    for i, (frame, tick) in enumerate(
        zip(route["frames"], raw["observations"], strict=True)
    ):
        p = frame["players"][0]
        tick["detections"] = [
            d for d in tick["detections"] if not d["detection_id"].startswith("target")
        ]
        tick["detections"].append(detection(f"disk{i}", [75, 75], score=0.42))
        if i < 30:
            p.update(
                position=[75, 75],
                method="v2_track_assignment",
                observation_ids=[f"disk{i}"],
                support_ids=[],
            )
            if case != "no_evidence":
                tick["detections"].append(
                    detection(
                        f"free{i}", [22, 30], team="B" if case == "wrong_team" else "A"
                    )
                )
            if case == "claimed":
                frame["players"][1]["support_ids"] = [f"free{i}"]
        else:
            p.update(
                position=[22, 30],
                method="landmark_portrait_bracket",
                observation_ids=[],
                rejected_observation_ids=[] if case == "no_landmark" else [f"disk{i}"],
            )
    if case.startswith("blank"):
        for i in range(30):
            t = 2950 if i == 29 else round(i * 2900 / 28)
            for rows in (route["frames"], raw["frames"], raw["observations"]):
                rows[i]["video_ms"] = t
        raw["observations"].pop(29)
        blank = route["frames"][29]
        blank["players"][0].update(
            position=None, position_source=None, observation_ids=[], method=None
        )
        blank["view_valid"] = raw["frames"][29]["view_valid"] = False
        blank["cut"] = case == "blank_cut"
        route["frames"][30]["players"][0].update(
            break_before=case != "blank_no_restart",
            life_segment_id=2 if case == "blank_life" else 1,
        )
    if case == "verified":
        route["frames"][12]["players"][0]["verified_life_return"] = True
    before = deepcopy(route)
    result = apply(raw, route, src)
    if case not in ("recover", "blank"):
        assert not result["applied_cells"] and route == before
        return
    n = 29 if case == "blank" else 30
    assert result["applied_cells"] == n
    assert route["frames"][n:] == before["frames"][n:]
    assert route["frames"][15]["players"][0]["position"] == [22, 30]


@pytest.mark.parametrize(
    "case",
    [
        "recover",
        "missing_flank",
        "no_return",
        "no_second",
        "wrong_team",
        "peer_cut",
        "human",
        "no_duplicate",
    ],
)
def test_shared_burst_requires_ownership_on_both_flanks_and_an_alternative(case):
    raw, route, src = example()
    frames = route["frames"]
    for i, (frame, tick) in enumerate(zip(frames, raw["observations"], strict=True)):
        p, peer, opponent = frame["players"]
        p.update(observation_ids=[], support_ids=[], identity_status="ambiguous")
        peer.update(position=[21, 31], observation_ids=[f"peer{i}"])
        opponent.update(position=[75, 75], observation_ids=[f"opp{i}"])
        ds = tick["detections"] = [
            detection(f"peer{i}", [21, 31], "peer"),
            detection(f"opp{i}", [75, 75], "opponent", "B"),
        ]
        if i < 2:
            p.update(
                position=None,
                position_source=None,
                method="unsupported_identity_prior",
                identity_status="unassigned",
            )
        elif i < 5:
            shared = i > 2 and case != "no_duplicate"
            oid = f"opp{i}" if shared else f"own{i}"
            if not shared:
                ds.append(detection(oid, [75, 75], score=0.42, vote=0.4))
            else:
                opponent.update(
                    position_source="group_shared", identity_status="ambiguous"
                )
            p.update(
                position=[75, 75],
                break_before=i == 2,
                observation_ids=[oid],
                position_source="group_shared" if shared else "observed",
            )
        elif i < 35:
            p.update(
                position=[75 - 54 * (i - 4) / 31, 75 - 45 * (i - 4) / 31],
                method="v2_bracket",
                position_source="interpolated",
                support_ids=["own4" if case == "no_duplicate" else "opp4", "return35"],
            )
            if case != "no_second":
                ds.append(
                    detection(
                        f"free{i}", [21, 30], team="B" if case == "wrong_team" else "A"
                    )
                )
        else:
            p.update(
                position=[21, 30],
                method="v2_track_assignment",
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"return{i}"],
            )
            ds.append(
                detection(
                    f"return{i}",
                    [21, 30],
                    score=0.2 if case == "no_return" and i > 35 else 0.95,
                )
            )
        if case == "missing_flank" and i < 3:
            ds[1]["detector_score"] = 0.25
    if case == "peer_cut":
        frames[18]["players"][1]["break_before"] = True
    if case == "human":
        frames[16]["players"][0]["provenance"] = {"human_confirmed": True}
    before, native = deepcopy(route), deepcopy(raw)
    result = apply(raw, route, src)
    assert raw == native
    if case != "recover":
        assert route == before and not result["applied_cells"]
        return
    assert result["applied_cells"] == 33
    assert frames[:2] == before["frames"][:2] and frames[35:] == before["frames"][35:]
    for i in range(2, 35):
        p = frames[i]["players"][0]
        assert frames[i]["players"][1:] == before["frames"][i]["players"][1:]
        assert p["position"][0] < 25 and p["identity_status"] == "ambiguous"
        assert not p["observation_ids"] and "opp4" not in p["support_ids"]
    assert not apply(raw, route, src)["applied_cells"]
