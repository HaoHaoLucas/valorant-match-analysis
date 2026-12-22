"""A short visible interval must supply all evidence for a mirror handoff."""

from copy import deepcopy

import pytest

from test_trajectory_sustained import Floor, example
from src.vod_enrichment.trajectory_track_outage import repair


def scene():
    raw, routes, src = example()
    routes["roster"][2]["agent"] = "target"
    for i, tick in enumerate(raw["observations"]):
        frame = routes["frames"][i]
        if i in (9, 30):
            frame["view_valid"] = tick["view_valid"] = False
            frame["validity"] = {"cut": True}
        if not 10 <= i < 30:
            continue
        t = i * 100
        target, peer, rival = frame["players"]
        tick["detections"] = [
            d for d in tick["detections"] if d["detection_id"] == f"peer-{t}"
        ]
        if i < 20:
            subject = target
            rival.update(position=None, observation_ids=[], position_source=None)
        else:
            subject = rival
            target.update(
                observation_ids=[],
                position_source="prior_only",
                method="v2_last_or_next_location",
                support_ids=["mirror-1900"],
            )
        oid = f"mirror-{t}"
        subject.update(
            position=[75, 75],
            observation_ids=[oid],
            method="v2_track_assignment",
            position_source="tracked",
        )
        subject.pop("support_ids", None)
        tick["detections"].append(
            dict(
                detection_id=oid,
                center_plot=[75, 75],
                detector_score=0.95,
                visual_identity_scores={
                    "target": 0.6 if i < 20 else 0.4,
                    "opponent": 0.4 if i < 20 else 0.6,
                },
                visual_team_uid=None,
            )
        )
        if 25 <= i < 28:
            tick["detections"].append(
                dict(
                    detection_id=f"emerging-{t}",
                    center_plot=[peer["position"][0], 29],
                    detector_score=0.95,
                    visual_identity_scores={"target": 0.75},
                    visual_team_uid="A",
                )
            )
    raw["frames"] = deepcopy(routes["frames"])
    routes["frames"][10]["players"][0]["break_before"] = True
    return raw, routes, src


def test_single_interval_keeps_the_rival_and_uses_only_local_evidence():
    raw, routes, src = scene()
    native, before = deepcopy((raw, routes))
    report = repair(raw, routes, src, surface=Floor())
    assert raw == native and report["applied_cells"] == 20
    (window,) = report["windows"]
    assert window["status"] == "accepted"
    assert window["anchors"] == ["emerging-2500", "emerging-2600", "emerging-2700"]
    for i, (old, new) in enumerate(
        zip(before["frames"], routes["frames"], strict=True)
    ):
        if not 10 <= i < 30:
            assert old == new
            continue
        assert old["players"][1:] == new["players"][1:]
        p = new["players"][0]
        assert p["identity_status"] == "ambiguous"
        assert p["position"][0] < 25 and not p["observation_ids"]
        assert set(window["anchors"]) <= set(p["support_ids"])
        assert all(1000 <= int(o.split("-")[1]) < 3000 for o in p["support_ids"])
        assert p.get("break_before", False) == (i == 10)
        assert p.get("rejected_observation_ids", []) == (
            [f"mirror-{i * 100}"] if i < 20 else []
        )
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "unregistered",
        "scope",
        "agent",
        "foreign",
        "named",
        "human",
        "life",
        "cut",
        "break",
        "displacement",
        "raw",
        "prior",
        "bounds",
        "no_conflict",
        "color",
        "no_handoff",
        "rival_cut",
        "weak",
        "occupied",
        "no_peer",
        "detached",
        "competing",
        "foreign_anchor",
        "end_break",
    ],
)
def test_uncorroborated_or_protected_windows_stay_unchanged(case):
    raw, routes, src = scene()
    f = routes["frames"]
    obs = raw["observations"]
    if case == "unregistered":
        src["media_sha256"] = "wrong"
    elif case == "scope":
        src["minimap_team_uid"] = "A"
    elif case == "agent":
        routes["roster"][2]["agent"] = "other"
    elif case == "foreign":
        f[15]["players"][1]["support_ids"] = ["mirror-1800"]
    elif case == "named":
        obs[17]["detections"][0]["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "human":
        raw["frames"][14]["players"][0]["provenance"] = {"human_confirmed": True}
    elif case == "life":
        f[15]["players"][0]["life_segment_id"] = 2
    elif case == "cut":
        f[15]["cut"] = True
    elif case == "break":
        f[15]["players"][0]["break_before"] = True
    elif case == "displacement":
        f[16]["players"][0]["verified_displacement"] = True
    elif case == "raw":
        raw["frames"][21]["cut"] = True
    elif case == "prior":
        f[20]["players"][0]["support_ids"].append("target-500")
    elif case == "bounds":
        f[9].pop("validity")
        f[9]["view_valid"] = True
    elif case == "no_conflict":
        obs[18]["detections"][1]["visual_identity_scores"] = {"target": 0.95}
    elif case == "color":
        obs[15]["detections"][1]["visual_team_uid"] = "A"
    elif case == "no_handoff":
        for i in range(20, 30):
            f[i]["players"][2]["observation_ids"] = []
    elif case == "rival_cut":
        f[24]["players"][2]["verified_life_return"] = True
    elif case == "weak":
        obs[26]["detections"][-1]["detector_score"] = 0.2
    elif case == "occupied":
        f[26]["players"][1]["support_ids"] = ["emerging-2600"]
    elif case == "no_peer":
        for tick in obs[13:19]:
            tick["detections"][0]["visual_team_uid"] = "B"
    elif case == "detached":
        obs[26]["detections"][-1]["center_plot"] = [40, 40]
    elif case == "competing":
        obs[26]["detections"].append(
            dict(obs[26]["detections"][-1], detection_id="extra")
        )
    elif case == "foreign_anchor":
        f[5]["players"][0]["identity_support_ids"] = ["target-500", "mirror-1100"]
    elif case == "end_break":
        f[28]["players"][1]["break_before"] = True
    before = deepcopy(routes)
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]
    assert routes == before


@pytest.mark.parametrize("timeline", ["raw", "routes"])
@pytest.mark.parametrize(
    "case", ["revive", "displacement", "segment", "dead", "boundary"]
)
def test_rival_must_be_continuous_before_the_handoff(timeline, case):
    raw, routes, src = scene()
    frames = (raw if timeline == "raw" else routes)["frames"]
    rival = frames[19]["players"][2]
    if case == "revive":
        for f in frames[10:19]:
            f["players"][2].update(life_state="dead", life_segment_id=0)
        rival.update(verified_life_return=True, break_before=True)
        for f in frames[19:]:
            f["players"][2]["life_segment_id"] = 1
    elif case == "displacement":
        rival["verified_displacement"] = True
    elif case == "segment":
        rival["life_segment_id"] = 99
    elif case == "dead":
        rival["life_state"] = "dead"
    elif case == "boundary":
        rival["boundary_reason"] = "teleport"
    before = deepcopy(routes)
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]
    assert routes == before
