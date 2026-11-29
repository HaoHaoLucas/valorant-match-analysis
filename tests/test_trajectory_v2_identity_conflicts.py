from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_v2 import recover
from test_trajectory_v2 import clip


def native_clip(ticks):
    raw = clip([items + [(95, {"b": 1.})] for items in ticks])
    raw["avatar_diameter_px"] = 10
    raw["minimap_team_uid"] = "allies"
    for player in raw["roster"]:
        player["team_uid"] = "allies"
    for obs in raw["observations"]:
        for det in obs["detections"]:
            det["visual_team_uid"] = "allies"
            det["center_px"] = list(det["center_plot"])
            det["visual_identity_scores"] = det["identity_scores"].copy()
    return raw


@pytest.mark.parametrize("scoring", ["legacy", "weighted_sum"])
def test_distant_claims_stop_dense_route_until_a_repeated_native_portrait(scoring):
    raw = native_clip([[(11, {"a": 1})], [(12, {"a": .92}), (75, {"a": .97})],
                       [], [(75, {"a": .99})], [(12, {"a": .96})], [(13, {"a": .94})]])
    # The native frame between detector batches must also stay empty.
    raw["observations"].pop(2)
    original = deepcopy(raw)
    result = recover(raw, scoring=scoring, bridge_dropouts=True, speed_window=2000)
    assert raw == original
    players = [f["players"][0] for f in result["frames"]]
    assert players[0]["position"] == [11, 20]
    for p in players[1:5]:
        assert p["identity_conflict"] and p["position"] is None
        assert not p["observation_ids"] and p["life_state"] == "unknown"
    assert players[5]["position"] == [13, 20]
    assert players[5]["break_before"] and players[5]["observation_ids"] == ["5-0"]
    assert all(f["players"][1]["position"] == [95, 20] for f in result["frames"])


def test_unique_named_selection_releases_without_waiting_for_a_second_portrait():
    raw = native_clip([[(12, {"a": .92}), (75, {"a": .95})],
                       [(75, {"a": 1.}), (12, {"a": .999})]])
    obs = raw["observations"][1]
    obs["pov_nameplate"] = {"player_uid": "a"}
    obs["detections"][0]["named_pov_evidence"] = {"player_uid": "a"}
    frames = recover(raw)["frames"]
    assert frames[0]["players"][0]["position"] is None
    assert frames[1]["players"][0]["position"] == [75, 20]


@pytest.mark.parametrize("case", ["nearby", "mirror", "shared", "lookback", "soft", "prior"])
def test_only_distant_independent_portrait_votes_open_a_conflict(case):
    raw = native_clip([[(12, {"a": .95}), (75, {"a": .96})]])
    rival = raw["observations"][0]["detections"][1]
    if case == "nearby":
        rival.update(center_plot=[14, 20], center_px=[14, 20])
    elif case == "mirror":
        rival["mirror_candidate"] = {"uids": ["a", "b"]}
    elif case == "shared":
        rival["shared_uids"] = ["a", "b"]
    elif case == "lookback":
        rival["native_portrait_evidence"] = {"similarity": .96}
    elif case == "soft":
        rival["visual_identity_scores"]["a"] = .79
    else:
        del rival["visual_identity_scores"]
    assert not recover(raw)["frames"][0]["players"][0].get("identity_conflict")


def test_no_reacquisition_across_a_cut_or_new_life():
    raw = native_clip([[(12, {"a": .91}), (75, {"a": .92})], [(13, {"a": .95})],
                       [], [(14, {"a": .96})], [(15, {"a": .99})]])
    raw["frames"][2]["validity"] = {"cut": True}
    raw["frames"][2]["players"][0]["life_state"] = "dead"
    states = [f["players"][0] for f in recover(raw, bridge_dropouts=True)["frames"]]
    assert all(p["position"] is None for p in states[:4])
    assert states[2]["life_state"] == "dead"
    assert states[4]["position"] == [15, 20] and states[4]["break_before"]


def test_distant_runner_just_below_threshold_cannot_reopen_a_wrong_track():
    raw = native_clip([[(12, {"a": .92}), (75, {"a": .97})],
                       [(12, {"a": .79}), (75, {"a": .88})],
                       [(12, {"a": .74}), (75, {"a": .89})],
                       [(12, {"a": .95})], [(13, {"a": .93})]])
    states = [f["players"][0] for f in recover(raw)["frames"]]
    assert all(p.get("identity_conflict") and p["position"] is None for p in states[:4])
    assert states[-1]["position"] == [13, 20]


def test_two_team_observer_map_preserves_existing_assignment():
    raw = native_clip([[(12, {"a": .92}), (75, {"a": .97})]])
    del raw["minimap_team_uid"]
    state = recover(raw)["frames"][0]["players"][0]
    assert state["position"] is not None and not state.get("identity_conflict")
