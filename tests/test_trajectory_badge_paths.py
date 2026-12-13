"""Isolated off-map detections need independent carrier and path evidence."""

from copy import deepcopy
from math import dist

import pytest

from src.vod_enrichment.trajectory_badge_paths import propose_badge_paths
from src.vod_enrichment.trajectory_v2 import SPEED


class Surface:
    def distance_at(self, xy):
        return 4.0 if xy[1] > 60 else 0.0


def badge_gap(*, squad=False, opening=False):
    """Three spurious observations, a dependent hold, then two real fixes."""
    roster = [dict(player_uid=u, team_uid="blue") for u in "abcde"]
    frames, ticks, badges = [], [], {}
    for i in range(14):
        t = 100 * i
        x = 20 + i / 4
        players, detections = [], []
        for j, uid in enumerate("abcde"):
            off_map = uid == "a" and i < 12
            hold = off_map and i >= 3
            pos = [84, 75] if off_map else [x, 40 + j]
            if not squad and j > 1:
                pos = [70, 10 + j]
            oid = f"{uid}{i}"
            p = dict(
                player_uid=uid,
                life_state="unknown" if opening and off_map and i < 3 else "alive",
                life_segment_id=1,
                position=pos,
                position_source="tracked" if off_map else "observed",
                identity_status="ambiguous" if off_map else "assigned",
                method="v2_track_assignment",
                observation_ids=[oid],
                break_before=False,
            )
            if hold:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    support_ids=["a2"],
                    observation_ids=[],
                )
            else:
                p["identity_support_ids"] = [oid]
                detections.append(
                    dict(
                        detection_id=oid,
                        detector_score=0.5 if off_map else 0.95,
                        center_plot=pos,
                        visual_team_uid="blue",
                        visual_identity_scores={uid: 0.45 if off_map else 0.95},
                    )
                )
            players.append(p)
        if i == 12:
            players[0].update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
        frames.append(dict(round_uid="r", video_ms=t, view_valid=True, players=players))
        ticks.append(
            dict(round_uid="r", video_ms=t, view_valid=True, detections=detections)
        )
        if i < 12 and (not opening or i >= 3):
            badges[t] = dict(
                video_ms=t,
                method="named_hud_and_minimap_spike",
                player_uid="b" if squad else "a",
                center=[x, 43],
                hud_badge_score=0.9,
                radius_percent=4.5,
                evidence_ids=[f"hud-{i}", f"map-{i}"],
            )
    route = dict(roster=roster, frames=frames, coordinate_space="plot_percent")
    raw = dict(deepcopy(route), observations=ticks, spike_carrier_samples=badges)
    return raw, route


@pytest.mark.parametrize(
    "squad,opening", [(False, False), (False, True), (True, False)]
)
def test_badge_path_is_an_estimate_and_preserves_ownership(squad, opening):
    raw, route = badge_gap(squad=squad, opening=opening)
    old = deepcopy((raw, route))
    report = propose_badge_paths(raw, route, surface=Surface())
    assert (raw, route) == old
    changes = report["proposals"]
    start = 3 if opening else 0
    assert [c["video_ms"] for c in changes] == list(range(100 * start, 1200, 100))
    assert all(c["player_uid"] == "a" for c in changes)
    assert changes[0]["replacement"]["break_before"]
    for i, change in enumerate(changes, start):
        before = route["frames"][i]["players"][0]
        new = change["replacement"]
        assert new["life_state"] == before["life_state"] == "alive"
        assert new["life_segment_id"] == before["life_segment_id"]
        assert new["position_source"] == "extrapolated"
        assert new["identity_status"] == "ambiguous"
        assert not new["observation_ids"] and not new.get("identity_support_ids")
        assert new.get("rejected_observation_ids", []) == before["observation_ids"]
        assert not set(new["support_ids"]).intersection({"a0", "a1", "a2"})
        assert any(oid.startswith("b") for oid in new["support_ids"])
        assert new["position"] != raw["spike_carrier_samples"][100 * i]["center"]
    mid = next(c["replacement"] for c in changes if c["video_ms"] == 500)
    assert mid["position"] == pytest.approx([21.25, 42.5 if squad else 41])
    path = [c["replacement"]["position"] for c in changes]
    path.append(route["frames"][12]["players"][0]["position"])
    assert all(dist(a, b) <= 100 * SPEED for a, b in zip(path, path[1:]))


@pytest.mark.parametrize(
    "protection",
    [
        {"detector_score": 0.99},
        {"named_pov_evidence": {"player_uid": "a"}},
        {"native_arc_evidence": {"team_uid": "blue"}},
        {"shared_uids": ["a", "b"]},
        {"suppressed_uids": ["a"]},
    ],
)
def test_protected_middle_measurement_vetoes_the_whole_episode(protection):
    raw, route = badge_gap()
    raw["observations"][1]["detections"][0].update(protection)
    # A suffix starting at the third weak measurement would otherwise be long enough.
    assert not propose_badge_paths(raw, route, surface=Surface())["proposals"]


@pytest.mark.parametrize(
    "case",
    [
        "only_one_badge",
        "duplicate_evidence",
        "owner_changed",
        "no_nearby_peer",
        "opposing_peer",
        "missing_return",
        "view_cut",
        "new_life",
        "verified_motion",
        "other_owner",
        "split_squad",
    ],
)
def test_badge_path_rejects_conflicts_and_missing_support(case):
    raw, route = badge_gap(squad=case == "split_squad")
    badges = raw["spike_carrier_samples"]
    frames = route["frames"]
    player = frames[6]["players"][0]
    if case == "only_one_badge":
        raw["spike_carrier_samples"] = {0: badges[0]}
    elif case == "duplicate_evidence":
        badges[600]["evidence_ids"] = badges[500]["evidence_ids"]
    elif case == "owner_changed":
        badges[600]["player_uid"] = "c"
    elif case == "no_nearby_peer":
        for tick in raw["observations"]:
            tick["detections"] = [
                d for d in tick["detections"] if not d["detection_id"].startswith("b")
            ]
    elif case == "opposing_peer":
        for tick in raw["observations"]:
            for det in tick["detections"]:
                if det["detection_id"].startswith("b"):
                    det["visual_team_uid"] = "red"
    elif case == "missing_return":
        frames[12]["players"][0]["observation_ids"] = []
    elif case == "view_cut":
        raw["observations"][6]["cut"] = True
    elif case == "new_life":
        player["life_segment_id"] = 2
    elif case == "verified_motion":
        player["verified_displacement"] = "arrival"
    elif case == "other_owner":
        frames[1]["players"][1]["observation_ids"] = ["a1"]
    elif case == "split_squad":
        for f in frames:
            f["players"][4]["position"] = [50, 30]
    else:
        raise AssertionError(case)
    assert not propose_badge_paths(raw, route, surface=Surface())["proposals"]


@pytest.mark.parametrize(
    "issue",
    [
        "wrong_team",
        "suppressed",
        "owned",
        "false_position",
        "wrong_time",
        "shared",
        "human_prefix",
        "native",
        "pov",
        "strong",
        "forbidden_peer",
        "teleport",
        "peer_break",
    ],
)
def test_badge_requires_real_return_and_continuous_peer(issue):
    raw, route = badge_gap(opening=issue == "human_prefix")
    ticks = raw["observations"]
    right = ticks[12]["detections"][0]
    first = ticks[1]["detections"][0]
    if issue == "wrong_team":
        right["visual_team_uid"] = "red"
    elif issue == "suppressed":
        right["suppressed_uids"] = ["a"]
    elif issue == "owned":
        route["frames"][12]["players"][1]["observation_ids"] = ["a12"]
    elif issue == "false_position":
        right.update(center_plot=[50, 50])
    elif issue == "wrong_time":
        route["frames"][12]["players"][0]["observation_ids"] = ["a13"]
    elif issue == "shared":
        right["shared_uids"] = ["a", "b"]
    elif issue == "human_prefix":
        route["frames"][1]["players"][0]["provenance"] = {"human_confirmed": True}
    elif issue == "native":
        first["native_portrait_evidence"] = {"player_uid": "a"}
    elif issue == "pov":
        ticks[1]["pov_nameplate"] = {"player_uid": "a"}
    elif issue == "strong":
        first.update(detector_score=0.79, visual_identity_scores={"a": 0.99})
    elif issue == "forbidden_peer":
        for i, tick in enumerate(ticks):
            next(d for d in tick["detections"] if d["detection_id"] == f"b{i}")[
                "suppressed_uids"
            ] = ["b"]
    elif issue in ("teleport", "peer_break"):
        peer = route["frames"][6]["players"][1]
        peer["break_before"] = True
        if issue == "teleport":
            peer["boundary_reason"] = "native_teleport_timing_unconfirmed"
    assert not propose_badge_paths(raw, route, surface=Surface())["proposals"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_badge_cannot_pick_a_peer_by_lexical_tie_break(sign):
    raw, route = badge_gap()
    for i, tick in enumerate(raw["observations"]):
        for slot in (1, 2) if i < 12 else (0,):
            xy = [20 + i / 4 + sign * (0, 3, -3)[slot], 43]
            route["frames"][i]["players"][slot]["position"] = xy
            next(
                d
                for d in tick["detections"]
                if d["detection_id"] == "abc"[slot] + str(i)
            )["center_plot"] = xy
    assert not propose_badge_paths(raw, route, surface=Surface())["proposals"]


def test_group_median_cannot_override_visible_carrier():
    raw, route = badge_gap(squad=True)
    for i, tick in enumerate(raw["observations"][:12]):
        x = 20 + i / 4
        route["frames"][i]["players"][1]["position"] = [x, 37]
        next(d for d in tick["detections"] if d["detection_id"] == f"b{i}")[
            "center_plot"
        ] = [x, 37]
        raw["spike_carrier_samples"][i * 100].update(
            center=[x, 43.4], radius_percent=1.1
        )
    assert not propose_badge_paths(raw, route, surface=Surface())["proposals"]


@pytest.mark.parametrize(
    "change", ["clean", "point", "id", "partial", "duplicate_id", "cut"]
)
def test_badge_batch_is_rechecked_atomically(change):
    from src.vod_enrichment.trajectory_decisions import Decisions

    raw, route = badge_gap()
    before = deepcopy(route)
    report = propose_badge_paths(raw, route, surface=Surface())
    player = report["proposals"][4]["replacement"]
    if change == "point":
        player["position"] = [0, 0]
    elif change == "id":
        player["support_ids"] = ["foreign"]
    elif change == "partial":
        report["proposals"].pop()
    elif change == "duplicate_id":
        raw["observations"][4]["detections"].append(
            deepcopy(raw["observations"][4]["detections"][0])
        )
    elif change == "cut":
        raw["observations"][4]["cut"] = True
    result = Decisions(route, None).alternatives({"badge-paths": report}, native=raw)
    assert result["applied_cells"] == (12 if change == "clean" else 0)
    if change != "clean":
        assert route == before
