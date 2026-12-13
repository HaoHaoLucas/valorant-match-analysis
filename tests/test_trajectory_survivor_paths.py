"""Only a measured exit on the same side of the cut can close a dropout."""

from copy import deepcopy

import pytest
from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_survivor_paths import propose_survivors


class Surface:
    def distance_at(self, xy):
        return 0 if xy[1] < 60 else 10


def hidden():
    roster = [
        dict(player_uid=u, team_uid="left", agent=a)
        for u, a in (("x", "yoru"), ("y", "astra"))
    ]
    route = dict(frames=[], roster=roster)
    source = dict(
        registration=dict(
            rect=[0, 0, 400, 400], homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]]
        )
    )
    ticks = []
    for i in range(35):
        t = 100 * i
        x = 20 + max(0, min(3, (i - 10) * 0.2))
        peer = dict(
            player_uid="y",
            life_segment_id=1,
            life_state="alive",
            position=[x, 41],
            position_source="observed",
            identity_status="assigned",
            observation_ids=[f"y{i}"],
            method="v2_track_assignment",
            break_before=False,
        )
        p = dict(peer, player_uid="x", position=[20, 40], observation_ids=[f"x{i}"])
        det = dict(
            center_plot=peer["position"],
            detection_id=f"y{i}",
            detector_score=0.9,
            visual_team_uid="left",
            visual_identity_scores={"y": 0.97},
        )
        detections = [
            det,
            dict(
                det,
                detection_id=f"x{i}",
                center_plot=p["position"],
                visual_identity_scores={"x": 0.92},
            ),
        ]
        if i >= 5:
            p.update(
                position_source="prior_only",
                method="v2_last_or_next_location",
                support_ids=["x4"],
                identity_status="ambiguous",
                observation_ids=[],
            )
            detections.pop()
        if i >= 9:
            p.update(
                position=None,
                position_source=None,
                method="unsupported_identity_prior",
                break_before=True,
                support_ids=[],
                identity_status="unassigned",
            )
        route["frames"].append(
            dict(round_uid="r", video_ms=t, view_valid=True, players=[p, peer])
        )
        ticks.append(
            dict(video_ms=t, round_uid="r", view_valid=True, detections=detections)
        )
    raw = dict(
        roster=roster,
        frames=deepcopy(route["frames"]),
        observations=ticks,
        coordinate_space="plot_percent",
    )
    report = dict(
        kind="occluded_survivor",
        uid="x",
        end_ms=400,
        survivor_id="x4",
        suppressed_ids=["fake"],
        matches=[(t, 0.9, [80, 160], 0) for t in range(500, 1100, 100)],
        reappearance=[(t, 0.9, [92, 160], 3) for t in range(2500, 2800, 100)],
    )
    return raw, route, source, report


def test_unknown_positions_are_bracketed_by_two_measured_runs():
    raw, route, source, report = hidden()
    before = deepcopy(route)
    proposal = propose_survivors(
        raw, route, source, surface=Surface(), reviews=[report]
    )
    assert proposal["proposed"] == 1
    assert route == before
    decision = Decisions(route, None).alternatives({"survivor-paths": proposal})
    assert decision["applied_cells"] == 19
    for i, (a, b) in enumerate(zip(before["frames"], route["frames"])):
        assert a["players"][1] == b["players"][1]
        if not 9 <= i <= 27:
            assert a == b
            continue
        new = b["players"][0]
        assert new["position"] == pytest.approx(
            [20 + max(0, min(3, (i - 10) * 0.2)), 40]
        )
        assert new["identity_status"] == "ambiguous"
        assert new["position_source"] == "interpolated"
        assert new["break_before"] == (i == 9)
        assert not new["observation_ids"]
        assert new["support_ids"] == ["x4", f"y{i}"]
        lo, hi = new["partial_portrait_pts"]
        assert lo <= b["video_ms"] <= hi


@pytest.mark.parametrize(
    "case",
    [
        "no_exit",
        "one_exit",
        "far_exit",
        "wrong_root",
        "other_uid",
        "cut",
        "raw_cut",
        "dead",
        "displaced",
        "reborn",
        "conflict",
        "claimed",
        "other_method",
        "missing_peer",
        "weak_peer",
        "peer_break",
        "pov",
        "opposing_vote",
        "region",
        "scoped",
        "no_surface",
        "dropped_tick",
        "unbracketed",
        "reassign",
        "fake_measured",
        "new_life",
        "gap_in_window",
    ],
)
def test_cannot_resolve_missing_positions_from_one_sighting_or_peer_alone(case):
    raw, route, source, report = hidden()
    f = route["frames"][17]
    x, y = f["players"]
    if case == "no_exit":
        report["reappearance"] = []
    elif case == "one_exit":
        report["reappearance"] = report["reappearance"][:1]
    elif case == "far_exit":
        report["reappearance"][0][2][0] = 238
    elif case == "wrong_root":
        report["survivor_id"] = "other"
    elif case == "other_uid":
        raw["roster"][1]["team_uid"] = "right"
    elif case == "cut":
        f["validity"] = dict(cut=True)
    elif case == "raw_cut":
        raw["frames"][17]["cut"] = True
    elif case == "dead":
        x["life_state"] = "dead"
    elif case == "displaced":
        x["verified_displacement"] = True
    elif case == "reborn":
        x["life_segment_id"] = 2
    elif case == "conflict":
        x["identity_conflict"] = True
    elif case == "claimed":
        x.update(
            position=[20, 40], method="v2_track_assignment", observation_ids=["new"]
        )
    elif case == "other_method":
        x["method"] = "vacated_prior_site"
    elif case == "missing_peer":
        y.update(position=None, position_source=None)
    elif case == "weak_peer":
        for o in raw["observations"]:
            o["detections"][0]["visual_identity_scores"] = {"y": 0.15}
    elif case == "peer_break":
        y["break_before"] = True
    elif case == "pov":
        raw["observations"][17]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "x"
        }
    elif case == "opposing_vote":
        raw["observations"][17]["detections"].append(
            dict(center_plot=[60, 30], visual_identity_scores={"x": 0.91})
        )
    elif case == "region":
        x["position_region"] = {"center": [20, 40]}
    elif case == "scoped":
        raw["minimap_team_uid"] = "left"
    elif case == "dropped_tick":
        raw["observations"].pop(25)
    before = deepcopy(route)
    proposal = propose_survivors(
        raw,
        route,
        source,
        surface=None if case == "no_surface" else Surface(),
        reviews=[report],
    )
    if case in {
        "unbracketed",
        "reassign",
        "fake_measured",
        "new_life",
        "gap_in_window",
    }:
        assert proposal["proposed"] == 1
        p = proposal["proposals"][6]["replacement"]
        if case == "unbracketed":
            p.update(partial_portrait_pts=[0, 1])
        elif case == "reassign":
            p.update(observation_ids=["y15"])
        elif case == "fake_measured":
            p.update(position_source="observed")
        elif case == "new_life":
            p.update(life_segment_id=3)
        elif case == "gap_in_window":
            proposal["proposals"].pop(7)
    else:
        assert not proposal["proposals"]
    assert (
        Decisions(route, None).alternatives({"survivor-paths": proposal})[
            "applied_cells"
        ]
        == 0
    )
    assert route == before


@pytest.mark.parametrize(
    "case",
    ["direct", "prior", "future", "moved", "elapsed", "no_portrait", "wrong_time"],
)
def test_only_one_fresh_companion_frame_can_support_a_positive_portrait(case):
    from src.vod_enrichment.trajectory_survivor_paths import _supported_peer_edge

    old = dict(
        position=[12, 13],
        method="v2_track_assignment",
        position_source="observed",
        observation_ids=["p"],
    )
    prior = dict(
        position=[12, 13],
        method="v2_last_or_next_location",
        position_source="prior_only",
        support_ids=["p"],
    )
    if case == "direct":
        prior = old
    if case == "future":
        prior["support_ids"] = ["future"]
    if case == "moved":
        prior["position"] = [12.2, 13]
    assert _supported_peer_edge(
        [old, prior],
        [0, 50 if case == "elapsed" else 17],
        1,
        2 if case == "wrong_time" else 1,
        case != "no_portrait",
    ) == (case in ("direct", "prior"))
