from copy import deepcopy
import json

import numpy as np
import pytest

from src.vod_enrichment.trajectory_gap_regions import propose_gap_regions
from src.vod_enrichment.trajectory_route_surface import Surface


def clip(duration=11000, endpoints=((2, 2), (96, 2))):
    raw = dict(observations=[], roster=[dict(player_uid="p", team_uid="A")])
    routes = dict(frames=[])
    for t in range(0, duration + 1, 250):
        p = dict(player_uid="p", life_state="alive", life_segment_id="l")
        if t in (0, duration):
            did = "a" if t == 0 else "b"
            xy = list(endpoints[int(t > 0)])
            p.update(position=xy, observation_ids=[did], position_source="observed", identity_status="assigned")
            raw["observations"].append(dict(video_ms=t, view_valid=True, detections=[
                dict(detection_id=did, center_plot=xy, visual_identity_scores={"p": .9})]))
        else:
            p.update(position=[50, 2], position_source="interpolated", method="v2_bracket",
                     identity_status="ambiguous", observation_ids=[], support_ids=["a", "b"],
                     uncertainty={"radius_percent": 99.})
        routes["frames"].append(dict(round_uid="r", view_valid=True, video_ms=t, players=[p]))
    return raw, routes


def test_both_anchors_must_age_beyond_limit_and_outputs_are_separate():
    raw, routes = clip()
    original = deepcopy((raw, routes))
    result = propose_gap_regions(raw, routes)
    assert (raw, routes) == original
    assert [p["video_ms"] for p in result["proposals"]] == [5250, 5500, 5750]
    assert len({p["window_id"] for p in result["proposals"]}) == 1
    json.dumps(result, allow_nan=False)
    p = result["proposals"][1]["replacement"]
    assert p["life_state"] == "alive" and p["life_segment_id"] == "l"
    assert p["position"] is p["position_source"] is None and p["observation_ids"] == []
    assert "uncertainty" not in p and "break_before" not in p
    assert p["gap_evidence"]["ages_ms"] == [5500, 5500]
    runs = p["plausible_region"]["runs_y_x0_x1"]
    assert [2, 0, 100] in runs
    assert all(x0 > 0 and x1 < 100 for y, x0, x1 in runs if y == 100)
    assert sum(x1 - x0 + 1 for _, x0, x1 in runs) == p["plausible_region"]["cells"]


def test_conflicting_identity_cannot_refresh_and_ambiguous_anchor_cannot_bound():
    raw, routes = clip(duration=7500)
    assert not propose_gap_regions(raw, routes)["proposals"]
    routes["frames"][0]["players"][0]["identity_status"] = "ambiguous"
    assert not propose_gap_regions(raw, routes)["proposals"]
    raw["observations"][-1]["detections"][0]["visual_identity_scores"] = {"q": .9}
    proposals = propose_gap_regions(raw, routes)["proposals"]
    assert proposals[0]["video_ms"] == 5250
    p = proposals[0]["replacement"]
    assert p["method"] == "v3_bracket_abstain" and "plausible_region" not in p
    assert p["gap_evidence"]["endpoint_quality"] == ["ambiguous", "conflict"]


def test_disconnected_regions_and_corner_cuts():
    raw, routes = clip(endpoints=((2, 2), (96, 96)))
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    surface.walk[100:, :100] = surface.walk[:100, 100:] = False
    # The top-left and bottom-right regions meet only diagonally.
    before = surface.walk.copy()
    result = propose_gap_regions(raw, routes, surface=surface)
    assert result["summary"]["empty_intersection"] == 3
    assert np.array_equal(before, surface.walk)
    assert all("plausible_region" not in p["replacement"] for p in result["proposals"])


@pytest.mark.parametrize("mode", ["cut", "dead", "relocated", "new_life", "missing", "short"])
def test_boundary_no_proposal(mode):
    raw, routes = clip(duration=5000 if mode == "short" else 11000)
    frame = routes["frames"][2]
    player = frame["players"][0]
    if mode == "cut":
        frame["validity"] = {"cut": True}
    if mode == "dead":
        player["life_state"] = "dead"
    if mode == "relocated":
        player["verified_displacement"] = {"kind": "portal"}
    if mode == "new_life":
        player["life_segment_id"] = "new"
    if mode == "missing":
        raw["observations"].pop()
    assert not propose_gap_regions(raw, routes)["proposals"]


def test_never_overwrite_repaired_slot_or_supply_whole_map():
    raw, routes = clip(endpoints=((50, 50), (50, 50)))
    routes["frames"][22]["players"][0].update(method="occluded_peer_prediction")
    result = propose_gap_regions(raw, routes)
    assert [p["video_ms"] for p in result["proposals"]] == [5250, 5750]
    assert result["summary"]["uninformative"] == 2


@pytest.mark.parametrize("index", [0, 2, 22, 23, 44])
@pytest.mark.parametrize("case", ["cut", "reviewed", "return", "raw_cut"])
def test_entire_region_requires_uninterrupted_unprotected_evidence(index, case):
    raw, routes = clip()
    frame = routes["frames"][index]
    if case == "cut":
        frame["cut"] = True
    elif case == "reviewed":
        frame["players"][0]["provenance"] = {"human_confirmed": True}
    elif case == "return":
        frame["players"][0]["verified_life_return"] = {"evidence_id": "hud"}
    else:
        raw["frames"] = [dict(frame, cut=True)]
    assert not propose_gap_regions(raw, routes)["proposals"]


def test_suppressed_endpoint_cannot_refresh_or_bound_a_location():
    raw, routes = clip()
    raw["observations"][0]["detections"][0]["suppressed_uids"] = ["p"]
    rows = propose_gap_regions(raw, routes)["proposals"]
    assert rows[0]["video_ms"] == 250
    assert all(r["replacement"]["gap_evidence"]["endpoint_quality"] == ["conflict", "assigned"]
               for r in rows)


def test_repeated_live_endpoint_id_does_not_supply_a_region():
    raw, routes = clip()
    raw["observations"][0]["detections"].append(dict(detection_id="a"))
    assert not propose_gap_regions(raw, routes)["proposals"]
