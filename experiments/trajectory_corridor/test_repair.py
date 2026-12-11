from copy import deepcopy
import math

import pytest
from .repair import repair, solve


def fixture():
    roster = [
        dict(player_uid="p", team_uid="A"),
        dict(player_uid="other", team_uid="A"),
    ]
    obs = []
    frames = []
    for i in range(71):
        t = i * 100
        outer = i <= 10 or i >= 60
        center = [20 + min(50, max(0, i - 10)) * 0.2, 15.0]
        positions = [center, [center[0] + 2, 15.0]]
        obs.append(
            dict(
                video_ms=t,
                view_valid=True,
                detections=[
                    dict(detection_id=f"{i}-{j}", center_plot=xy, visual_team_uid="A")
                    for j, xy in enumerate(positions)
                ],
            )
        )
        players = []
        for j, p in enumerate(roster):
            seen = outer or j == 1
            players.append(
                dict(
                    player_uid=p["player_uid"],
                    life_state="alive",
                    method="v2_track_assignment" if seen else "v2_bracket",
                    position=positions[j] if seen else [85, 90],
                    position_source="observed" if seen else "interpolated",
                    identity_status="assigned",
                    observation_ids=[f"{i}-{j}"] if seen else [],
                )
            )
        frames.append(dict(round_uid="r", video_ms=t, view_valid=True, players=players))
    route = dict(roster=roster, frames=frames)
    return dict(
        deepcopy(route), coordinate_space="plot_percent", observations=obs
    ), route


def test_paired_repair_is_ambiguous_and_does_not_assign_peer_observations():
    raw, route = fixture()
    before = deepcopy(route)
    raw_before = deepcopy(raw)
    result = repair(raw, route)
    assert raw == raw_before
    assert result[0]["status"] == "applied"
    for i, f in enumerate(route["frames"]):
        if i <= 10 or i >= 60:
            assert f == before["frames"][i]
            continue
        p, peer = f["players"]
        assert peer == before["frames"][i]["players"][1]
        assert p["position"] == pytest.approx([20 + (i - 10) * 0.2, 15])
        assert not p["observation_ids"] and p["identity_status"] == "ambiguous"
        assert len(p["support_ids"]) == 2 and p["method"] == "visual_team_corridor"


@pytest.mark.parametrize(
    "flag",
    [
        "cut",
        "dead",
        "unknown",
        "segment",
        "displacement",
        "allied",
        "pov",
        "gap",
        "strong",
        "map",
        "crowd",
        "duplicate",
    ],
)
def test_boundaries_never_modify_route(flag):
    raw, route = fixture()
    p = route["frames"][30]["players"][0]
    if flag == "cut":
        raw["observations"][30]["cut"] = True
    if flag in ("dead", "unknown"):
        p["life_state"] = flag
    if flag == "displacement":
        p["verified_displacement"] = {"kind": "return"}
    if flag == "segment":
        p["life_segment_id"] = "two"
        route["frames"][29]["players"][0]["life_segment_id"] = "one"
    if flag == "allied":
        raw["minimap_team_uid"] = "A"
    if flag == "gap":
        del raw["observations"][29:35]
    if flag == "map":
        route["frames"][30]["validity"] = dict(registration_valid=False)
    if flag == "crowd":
        for o in raw["observations"]:
            o["detections"].pop()
    if flag == "pov":
        for o in raw["observations"]:
            for d in o["detections"]:
                d["pov_uids"] = ["other"]
    if flag == "strong":
        for i in (29, 30):
            route["frames"][i]["players"][0].update(
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[f"{i}-0"],
            )
    if flag == "duplicate":
        for f in route["frames"]:
            a, b = f["players"]
            f["players"][1] = dict(a, player_uid=b["player_uid"])
    before = deepcopy(route)
    repair(raw, route)
    assert route == before


def test_fixed_endpoints_and_sampling_limit():
    def node(x):
        return ([x, 0], "id", None, False)

    assert not solve([(0, [node(0)]), (500, [node(2)])])
    assert not solve([(0, [node(0)]), (100, [node(10)])])
    path = solve([(0, [node(0)]), (100, [node(9)]), (200, [node(2)])])
    assert len(path) == 2 and math.dist(path[0][1], path[-1][1]) <= 0.018 * 200


def test_reject_misaligned_evidence():
    raw, route = fixture()
    raw["frames"][20]["video_ms"] += 1
    with pytest.raises(ValueError, match="grid"):
        repair(raw, route)
