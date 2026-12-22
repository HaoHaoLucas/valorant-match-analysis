"""An opposing portrait is a veto clue, never a replacement observation."""

from copy import deepcopy

import pytest

from test_trajectory_sustained import Floor, example
from src.vod_enrichment.trajectory_track_mirror import repair


def scene(*, tail=False):
    raw, routes, src = example()
    routes["roster"][2]["agent"] = "target"
    for i, tick in enumerate(raw["observations"]):
        players = routes["frames"][i]["players"]
        players[2]["position"] = [75, 75]
        tick["detections"][-1]["center_plot"] = [75, 75]
        if i == 20:
            tick["detections"][0].update(
                detector_score=0.96, visual_identity_scores={"target": 0.99}
            )
            if tail:
                tick["detections"][0]["visual_team_uid"] = None
                tick["detections"].pop()
                for p in (players[0], players[2]):
                    p.update(
                        position_source="group_shared", observation_ids=["target-2000"]
                    )
        if tail and i == 30:
            routes["frames"][i]["validity"] = {"cut": True}
            players[0].update(position=None, observation_ids=[])
    raw["frames"] = deepcopy(routes["frames"])
    return raw, routes, src


@pytest.mark.parametrize("tail", [False, True])
def test_isolated_mirror_retires_only_the_disputed_attribution(tail):
    raw, routes, src = scene(tail=tail)
    native, before = deepcopy((raw, routes))
    report = repair(raw, routes, src, surface=Floor())
    assert raw == native and report["applied_cells"] == 20
    (window,) = report["windows"]
    assert (window["uid"], window["start"], window["end"]) == ("target", 1000, 2900)
    assert window["status"] == "accepted"
    assert window["attribution_only_ids"] == (["target-2000"] if tail else [])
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
        assert p["support_ids"] and "target-2000" not in p["support_ids"]
        assert p.get("rejected_observation_ids", []) == (
            ["target-2000"] if i == 20 else []
        )
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "agent",
        "mirror_gap",
        "foreign",
        "contradiction",
        "peer_gap",
        "endpoint",
        "named",
        "human",
        "life",
        "cut",
        "displacement",
        "prior",
        "scope",
        "support",
        "no_cut",
        "unshared",
        "late_break",
    ],
)
def test_reject_uncorroborated_or_protected_windows(case):
    raw, routes, src = scene(tail=case in ("no_cut", "unshared", "late_break"))
    f = routes["frames"]
    obs = raw["observations"]
    if case == "agent":
        routes["roster"][2]["agent"] = "other"
    elif case == "mirror_gap":
        f[21]["players"][2]["break_before"] = True
    elif case == "foreign":
        f[15]["players"][1]["support_ids"] = ["target-2000"]
    elif case == "contradiction":
        obs[12]["detections"].append(
            dict(obs[20]["detections"][0], detection_id="separate")
        )
    elif case == "peer_gap":
        for tick in obs[13:19]:
            tick["detections"][0]["visual_team_uid"] = "B"
    elif case == "endpoint":
        obs[9]["detections"][0]["visual_team_uid"] = "B"
    elif case == "named":
        obs[20]["detections"][0]["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "human":
        raw["frames"][14]["players"][0]["provenance"] = {"human_confirmed": True}
    elif case == "life":
        f[15]["players"][0]["life_segment_id"] = 2
    elif case == "cut":
        raw["frames"][15]["cut"] = True
    elif case == "displacement":
        f[18]["players"][0]["verified_displacement"] = True
    elif case == "prior":
        f[17]["players"][0]["break_before"] = True
    elif case == "scope":
        src["minimap_team_uid"] = "A"
    elif case == "support":
        f[5]["players"][0]["identity_support_ids"] = ["target-2000", "target-500"]
    elif case == "no_cut":
        f[30].pop("validity")
    elif case == "unshared":
        f[20]["players"][2]["observation_ids"] = []
    elif case == "late_break":
        f[29]["players"][1]["break_before"] = True
    before = deepcopy(routes)
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]
    assert before == routes
