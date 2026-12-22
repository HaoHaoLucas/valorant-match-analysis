"""Ambiguous foreground boxes must not manufacture an independent identity."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_companion_gaps import repair as companion
from src.vod_enrichment.trajectory_hidden_teammate import repair as hidden
from src.vod_enrichment.trajectory_overlap_chain import repair as chain
from src.vod_enrichment.trajectory_overlap_recovery import repair as overlap
from test_trajectory_sustained import Floor, hidden_interval, overlapping_boxes


def unanchored():
    raw, route, src = overlapping_boxes()
    for tick in raw["observations"]:
        for box in tick["detections"]:
            if box["detection_id"].startswith("target"):
                box["visual_identity_scores"]["target"] = 0.2
    return raw, route, src


def withdraw(raw, route, *, xy=(75, 75), score=0.1):
    raw["observations"][0]["detections"].append(
        dict(
            detection_id="old",
            center_plot=list(xy),
            detector_score=0.95,
            visual_team_uid="A",
            visual_identity_scores={"target": score},
        )
    )
    assert route["frames"][10]["players"][0]["rejected_prior_id"] == "old"


@pytest.mark.parametrize("solver", [overlap, chain, companion])
def test_foreground_duplicates_cannot_revive_a_distant_weak_prior(solver):
    raw, route, src = unanchored()
    withdraw(raw, route)
    original = deepcopy(route)
    assert solver(raw, route, src, surface=Floor())["applied_cells"] == 0
    assert route == original


@pytest.mark.parametrize("solver", [overlap, chain, companion])
@pytest.mark.parametrize("case", ["moving", "stationary", "same_frame", "opponent"])
def test_competing_unassigned_portraits_need_motion_and_distinct_times(solver, case):
    raw, route, src = unanchored()
    for i in range(4):
        tick = raw["observations"][14 if case == "same_frame" else 14 + i]
        tick["detections"].append(
            dict(
                detection_id=f"rival-{i}",
                center_plot=[80 if case == "stationary" else 80 - i, 70],
                detector_score=0.9,
                visual_team_uid="B" if case == "opponent" else None,
                visual_identity_scores={"target": 0.2, "peer": 0.01},
            )
        )
    original = deepcopy(raw)
    result = solver(raw, route, src, surface=Floor())
    assert bool(result["applied_cells"]) == (case != "moving")
    assert raw == original


@pytest.mark.parametrize("anchor", ["measured", "behind_cut", "weak", "strong_prior"])
def test_reachable_identity_support_is_local_to_the_same_view(anchor):
    raw, route, src = unanchored()
    withdraw(raw, route, score=0.95 if anchor == "strong_prior" else 0.1)
    if anchor in ("measured", "behind_cut"):
        raw["observations"][7]["detections"][0]["visual_identity_scores"]["target"] = (
            0.99
        )
    if anchor == "behind_cut":
        raw["frames"][8]["view_valid"] = False
    result = overlap(raw, route, src, surface=Floor())
    assert bool(result["applied_cells"]) == (anchor in ("measured", "strong_prior"))


@pytest.mark.parametrize("votes", [False, True])
def test_third_teammate_requires_both_closer_geometry_and_portrait_votes(votes):
    raw, route, src = unanchored()
    withdraw(raw, route, xy=(33, 30))
    route["roster"][2]["team_uid"] = "A"
    for i in range(10, 30):
        tick = raw["observations"][i]
        box = tick["detections"][-1]
        box["visual_identity_scores"] = {
            "opponent": 0.45 if votes else 0.05,
            "peer": 0.4,
        }
        route["frames"][i]["players"][2]["position"] = box["center_plot"]
    result = overlap(raw, route, src, surface=Floor())
    assert bool(result["applied_cells"]) == (not votes)


@pytest.mark.parametrize("first,last", [(22, 30), (10, 18)])
def test_one_sided_weak_contact_only_extends_half_a_second(first, last):
    raw, route, src = hidden_interval(first, last)
    withdraw(raw, route)
    assert overlap(raw, route, src, surface=Floor())["applied_cells"] == 12
    report = hidden(raw, route, src, surface=Floor())
    assert report["applied_cells"] == 5
    (w,) = report["windows"]
    assert w["end"] - w["start"] == 400
    for i in range(first, last):
        p = route["frames"][i]["players"][0]
        assert bool(p["position"]) == (w["start"] <= i * 100 <= w["end"])
