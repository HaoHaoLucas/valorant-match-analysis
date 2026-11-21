from copy import deepcopy
import math

import pytest

from src.vod_enrichment import trajectory_route_prior_recheck as repair
from src.vod_enrichment.trajectory_routes import SPEED


def scene(opening=False, shared=False):
    frames, samples = [], []
    for i in range(31):
        observed = i == 30 or (not opening and i == 0)
        x = 24 if observed else 50 if opening else 24 + min(26, 1.7 * i, 1.7 * (30 - i))
        p = dict(
            player_uid="u",
            life_state="alive",
            position=[x, 30],
            identity_status="assigned" if observed else "ambiguous",
            position_source="observed" if observed else "prior_only",
            observation_ids=[f"icon-{i}"] if observed else [],
        )
        if shared and 9 <= i <= 19:
            p.update(position_source="group_shared", method="supported_shared_passage")
        frames.append(dict(round_uid="test", video_ms=100 * i, view_valid=True, players=[p]))
        samples.append(
            dict(video_ms=100 * i, detections=[dict(id=f"icon-{i}", color="red", position=[24, 30])])
        )
    return dict(frames=frames, roster=[dict(player_uid="u", team_uid="team")]), dict(
        frames=samples, team_colors={"red": "team", "teal": "other"}
    )


SOURCE = dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16)


@pytest.mark.parametrize("opening,shared", [(False, False), (True, False), (False, True)])
def test_named_endpoints_support_only_an_ambiguous_positional_prior(opening, shared):
    routes, centers = scene(opening, shared)
    before = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    states = [f["players"][0] for f in routes["frames"]]
    p = states[15]
    assert p["position"] == [24, 30] and p["method"] == "team_cluster_visual_prior"
    assert p["identity_status"] == "ambiguous" and p["position_source"] == "prior_only"
    assert p["observation_ids"] == [] and p["group_evidence_ids"]
    assert all(s["source"] == "observed" and s["observation_ids"] for s in p["support"])
    assert states[-1] == before["frames"][-1]["players"][0]
    if not opening:
        assert states[0] == before["frames"][0]["players"][0]
    recovered = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    assert routes == recovered
    assert all(
        math.dist(a["position"], b["position"]) <= SPEED * 100 + 1.0e-7
        for a, b in zip(states, states[1:])
    )


@pytest.mark.parametrize(
    "conflict",
    ["fork", "wrong_team", "no_named", "death", "cut", "human", "displacement", "unsupported"],
)
def test_conflicting_or_missing_evidence_preserves_the_estimate(conflict):
    routes, centers = scene()
    for f, row in zip(routes["frames"], centers["frames"]):
        i = round(f["video_ms"] / 100)
        p = f["players"][0]
        if conflict == "wrong_team":
            row["detections"][0]["color"] = "teal"
        if conflict == "no_named" and p["position_source"] == "observed":
            p["position_source"] = "tracked"
        if conflict == "human":
            p["provenance"] = {"human_confirmed": True}
        if conflict == "unsupported" and 5 <= i <= 25:
            row["detections"] = []
        if conflict == "fork" and i in (1, 29):
            row["detections"] = []
        if conflict == "fork" and i in (2, 28):
            row["detections"] = [
                dict(id=f"branch-{j}", color="red", position=[24 + j, 30]) for j in (-3, 3)
            ]
        if i == 15:
            if conflict == "death":
                p.update(life_state="dead", position=None)
            if conflict == "cut":
                f["view_valid"] = False
            if conflict == "displacement":
                p["verified_displacement"] = {"verified": True}
    original = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    assert routes == original


def test_small_deviations_do_not_trigger_and_direct_readings_are_preserved():
    routes, centers = scene()
    for f in routes["frames"]:
        p = f["players"][0]
        if p["position_source"] == "prior_only":
            p["position"] = [26, 30]
    original = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    assert routes == original


def test_backward_prior_restarts_at_a_missing_sample_inside_valid_video():
    routes, centers = scene(opening=True)
    missing = routes["frames"][5]["players"][0]
    missing.update(position=None, position_source=None)
    untouched = deepcopy(routes["frames"][:6])
    repair.apply(routes, SOURCE, centers)
    assert routes["frames"][:6] == untouched
    state = routes["frames"][20]["players"][0]
    assert state["position"] == [24, 30]
    assert state["identity_status"] == "ambiguous" and not state["observation_ids"]
