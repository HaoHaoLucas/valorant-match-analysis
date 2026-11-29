from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_v2 import recover
from test_trajectory_v2_identity_conflicts import native_clip


def moving_clip():
    # Weak but visible portraits move for several seconds before and after a short run of named roots.
    raw = native_clip([[(10 + i / 2, {"a": 1. if 31 <= i <= 36 else .01})] for i in range(60)])
    for o in raw["observations"]:
        o["roi_px"] = [0, 0, 100, 100]
        for d in o["detections"]:
            d["detector_score"] = .95
    return raw


def route(raw):
    return [f["players"][0] for f in recover(raw, scoring="weighted_sum")["frames"]]


def test_weak_portraits_follow_measured_centers_backwards_and_forwards():
    raw = moving_clip()
    original = deepcopy(raw)
    states = route(raw)
    assert raw == original
    for i in (0, 12, 59):
        p = states[i]
        assert p["position"] == [10 + i / 2, 20]
        assert p["method"] == "allied_native_track"
        assert p["position_source"] == "tracked" and p["identity_status"] == "ambiguous"
        assert p["observation_ids"] == [f"{i}-0"]
        assert p["identity_support_ids"] == ["31-0", "32-0"]
    assert all(p["life_state"] == "unknown" for p in states)


@pytest.mark.parametrize("barrier", ["fork", "cut", "dead", "missing", "other_owner", "mirror", "excluded_neighbor"])
def test_physical_continuation_stops_at_evidence_boundaries(barrier):
    raw = moving_clip()
    obs = raw["observations"][14]
    d = obs["detections"][0]
    if barrier == "fork":
        twin = deepcopy(d)
        twin["detection_id"] = "second-nearby-center"
        obs["detections"].append(twin)
    elif barrier == "excluded_neighbor":
        obs["excluded_native_centers"] = [dict(detection_id="unbound-rival", center_px=d["center_px"])]
    elif barrier == "cut":
        raw["frames"][14]["validity"] = {"cut": True}
    elif barrier == "dead":
        raw["frames"][14]["players"][0]["life_state"] = "dead"
    elif barrier == "missing":
        obs["detections"].remove(d)
    elif barrier == "other_owner":
        obs["pov_nameplate"] = {"player_uid": "b"}
        d["named_pov_evidence"] = {"player_uid": "b"}
        d["identity_scores"] = d["visual_identity_scores"] = {"b": 1.}
    else:
        d["mirror_candidate"] = {"uids": ["a", "b"]}
    states = route(raw)
    assert states[0]["position"] is None
    assert states[20]["method"] == "allied_native_track"
    assert states[59]["position"] == [39.5, 20]


def test_one_positive_portrait_and_old_priors_cannot_name_a_long_path():
    raw = moving_clip()
    for i in range(31, 36):
        d = raw["observations"][i]["detections"][0]
        d["identity_scores"] = d["visual_identity_scores"] = {"a": .01}
    assert route(raw)[0]["position"] is None
    del raw["minimap_team_uid"]
    assert route(raw)[0]["position_source"] == "prior_only"


def test_interpolation_needs_two_linked_measurements():
    from src.vod_enrichment.trajectory_v2 import dense_state
    left = dict(position=[10, 20], native_neighbor_ids=["before", "next"], observation_ids=["a"],
                identity_status="ambiguous", identity_candidates=["a"])
    right = dict(position=[11, 20], observation_ids=["next"], identity_status="assigned",
                 identity_candidates=["a"])
    def middle():
        return dense_state(1, [0, 33, 66], {}, [0, 2], {0: left, 2: right}, 0, None)
    assert middle()["position"] == [10.5, 20.]
    right["observation_ids"] = ["from-another-track"]
    assert middle()["position"] is None

def test_group_fallback_cannot_upgrade_a_continuation_into_an_identity_anchor():
    from src.vod_enrichment.trajectory_v2_team_groups import apply_team_groups
    from test_trajectory_v2_team_groups import example
    raw, routes, src = example()
    for i in (0, 8):
        routes["frames"][i]["players"][0].update(
            position_source="tracked", identity_status="ambiguous",
            native_neighbor_ids=["measured-neighbor"], method="allied_native_track",
        )
    assert apply_team_groups(raw, routes, src) == 0
