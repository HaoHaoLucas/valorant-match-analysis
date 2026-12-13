from copy import deepcopy
from io import BytesIO
import json

import pytest

from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_pipeline import Audit
from src.vod_enrichment.trajectory_v2 import recover


def weak_round(count=6):
    roster = [dict(player_uid=u, team_uid="t") for u in ("x", "y")]
    frames = []
    observations = []
    for i in range(count):
        t = i * 100
        frames.append(dict(round_uid="r", video_ms=t, view_valid=True,
                           players=[dict(player_uid=u, life_state="alive") for u in ("x", "y")]))
        det = dict(detection_id=str(i), center_plot=[10, 10], center_px=[40, 40], quality_weight=.9,
                   visual_identity_scores=dict(x=.05, y=.001), visual_team_uid="t")
        observations.append(dict(video_ms=t, view_valid=True, detections=[det]))
    return dict(roster=roster, frames=frames, observations=observations, avatar_diameter_px=18,
                coordinate_space="plot_percent")


def test_temporal_votes_preserve_ambiguity_and_log_choice():
    raw = weak_round()
    original = deepcopy(raw)
    assert recover(raw, scoring="weighted_sum")["solver"]["assigned_tracklets"] == 0
    out = BytesIO()
    rt = recover(raw, scoring="weighted_sum", temporal_votes=True, audit=Audit(out))
    assert raw == original
    assert rt["solver"]["temporal_votes"]["accepted"] == 1
    assert all(f["players"][0]["identity_status"] == "ambiguous" for f in rt["frames"])
    decision = json.loads(out.getvalue())
    assert decision["owner"] == "x" and decision["rejected"]["y"] == "insufficient_evidence"
    assert len(decision["support"]["x"]) < len(raw["frames"])


@pytest.mark.parametrize("case", ["short", "cut", "life", "crowd", "conflict", "weak", "team", "missing"])
def test_no_weak_admission_without_consistent_independent_votes(case):
    raw = weak_round(3 if case == "short" else 6)
    if case == "cut":
        raw["observations"][3]["cut"] = True
    if case == "life":
        raw["frames"][3]["players"][0]["life_state"] = "dead"
    for i, obs in enumerate(raw["observations"]):
        d, = obs["detections"]
        if case in ("crowd", "conflict"):
            obs["detections"].append(dict(d, detection_id=f"r{i}", center_plot=[60, 60],
                                          center_px=[41, 40] if case == "crowd" else [240, 240],
                                          visual_identity_scores=dict(x=.98)))
        if case == "weak":
            d["visual_identity_scores"]["x"] = .009
        if case == "team":
            d["visual_team_uid"] = "other"
        if case == "missing":
            d.pop("center_px")
    base = recover(raw, scoring="weighted_sum")
    variant = recover(raw, scoring="weighted_sum", temporal_votes=True)
    assert base["frames"] == variant["frames"]
    assert not variant["solver"]["temporal_votes"]["accepted"]


def example():
    p = dict(player_uid="x", position=[1, 2], method="v2_bracket", position_source="interpolated",
             identity_status="ambiguous", life_state="alive", observation_ids=[])
    routes = dict(frames=[dict(video_ms=i, view_valid=True, players=[dict(p)]) for i in range(4)])
    replacement = dict(p, position=None, position_source=None, identity_status="unassigned")
    props = [dict(window_id="a", video_ms=i, player_uid="x", replacement=replacement) for i in (1, 2)]
    return routes, props


def test_abstention_marks_both_boundaries():
    routes, props = example()
    result = Decisions(routes, None).alternatives(dict(regions=dict(proposals=props)))
    assert result["applied_cells"] == 2
    assert [f["players"][0].get("break_before", False) for f in routes["frames"]] == [False, True, True, True]


def test_abstention_cannot_add_a_boundary_to_a_protected_neighbor():
    routes, props = example()
    routes["frames"][3]["players"][0]["provenance"] = {"human_confirmed": True}
    original = deepcopy(routes)
    result = Decisions(routes, None).alternatives(dict(regions=dict(proposals=props)))
    assert result["window_decisions"] == {"protected": 1}
    assert routes == original


def test_break_after_abstention_follows_uid_even_if_player_order_changes():
    routes, props = example()
    players = routes["frames"][3]["players"]
    players.insert(0, dict(players[0], player_uid="y"))
    result = Decisions(routes, None).alternatives(dict(regions=dict(proposals=props)))
    assert result["applied_cells"] == 2
    assert "break_before" not in players[0] and players[1]["break_before"] is True


@pytest.mark.parametrize("case", ["dead", "displacement", "assigned", "conflict", "unbalanced", "cut",
                                  "raw_cut", "human", "return"])
def test_window_rejection_is_atomic(case):
    routes, props = example()
    q = routes["frames"][2]["players"][0]
    providers = dict(regions=dict(proposals=props))
    if case == "assigned":
        q.update(method="v2_track_assignment", position_source="observed", identity_status="assigned")
    if case == "dead":
        q["life_state"] = "dead"
    if case == "displacement":
        q["verified_displacement"] = {"kind": "portal"}
    if case == "conflict":
        providers["overlap"] = dict(proposals=props[-1:])
    if case == "unbalanced":
        q["observation_ids"] = ["a"]
    if case == "cut":
        routes["frames"][2]["validity"] = dict(cut=True)
    if case == "raw_cut":
        routes["frames"][2]["cut"] = True
    if case == "human":
        q["provenance"] = {"human_confirmed": True}
    if case == "return":
        q["verified_life_return"] = {"evidence_id": "hud"}
    original = deepcopy(routes)
    assert Decisions(routes, None).alternatives(providers)["applied_cells"] == 0
    assert routes == original
