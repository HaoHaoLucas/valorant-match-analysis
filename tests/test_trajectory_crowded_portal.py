from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_crowded_portals as portals


def scene():
    name, entry, exit_xy = portals.BIND_PORTALS[0]
    event = dict(
        kind="map_teleporter",
        portal=name,
        verified=True,
        native_evidence={"pixels": True},
        overview_sha256=portals.BIND_OVERVIEW,
        evidence_id="peer-event",
        player_uid="leader",
        video_ms=1400,
    )
    frames, centers, readings = [], [], []
    for i in range(41):
        t = 50 * i
        approach = [entry[0] + max(0.5, 5 - t / 280), entry[1]]
        destination = [exit_xy[0] - 1.5, exit_xy[1]]
        follower = dict(
            player_uid="follower",
            life_state="alive",
            life_segment_id="follower-life",
            position=[50, 50],
            position_source="prior_only",
            method="unresolved_map_path",
            navigation="disconnected",
            identity_status="ambiguous",
            observation_ids=[],
        )
        if i in (0, 2, 36, 39):
            follower.update(
                position=approach if i < 3 else destination,
                position_source="observed",
                method="native_portrait_detection",
                identity_status="assigned",
                observation_ids=[str(t)],
            )
            del follower["navigation"]
        leader = dict(player_uid="leader", life_state="alive")
        if i == 28:
            leader["verified_displacement"] = event
        frames.append(dict(view_valid=True, video_ms=t, players=[follower, leader]))
        if i % 4 == 0:
            centers.append(
                dict(
                    video_ms=t, detections=[dict(position=approach, color="teal", id=f"center-{i}")]
                )
            )
        if 32 <= i <= 36:
            readings.append(
                (
                    i,
                    [
                        {},
                        {
                            "follower": dict(
                                position=destination,
                                score=0.89,
                                margin=0.22,
                                observation_ids=["seed1", "seed2"],
                            )
                        },
                    ],
                )
            )
    route = dict(
        frames=frames, roster=[dict(player_uid=u, team_uid="team") for u in ("leader", "follower")]
    )
    return (
        route,
        dict(registration=dict(overview_sha256=portals.BIND_OVERVIEW)),
        dict(team_colors={"teal": "team"}, frames=centers),
        {name: readings},
    )


def test_delayed_arrival_keeps_group_approach_uncertain_and_breaks_the_drawn_line():
    route, source, centers, readings = scene()
    before = deepcopy(route)
    reports = portals.apply(route, source, centers, readings)
    assert len(reports) == 1 and reports[0]["latest_ms"] == 1600
    assert reports[0]["latest_ms"] != 1400
    states = [f["players"][0] for f in route["frames"]]
    assert (
        states[20]["identity_status"] == "ambiguous"
        and states[20]["position_source"] == "prior_only"
    )
    assert states[20]["uncertainty"]["radius_percent"] > 60
    assert states[20]["support"][-1]["alternative_exit"] == states[36]["position"]
    assert states[32]["break_before"] and states[32]["position_source"] == "tracked"
    assert states[32].get("verified_displacement") is None
    assert [states[i] for i in (0, 2, 36, 39)] == [
        before["frames"][i]["players"][0] for i in (0, 2, 36, 39)
    ]
    assert all(
        a["players"][1] == b["players"][1] for a, b in zip(route["frames"], before["frames"])
    )
    assert portals.apply(route, source, centers, readings) == []


@pytest.mark.parametrize(
    "barrier",
    [
        "video_cut",
        "human",
        "unrelated_break",
        "wrong_color",
        "same_portrait_both_sides",
        "weak_arrival",
        "foreign_team",
    ],
)
def test_insufficient_or_conflicting_evidence_preserves_the_route(barrier):
    route, source, centers, readings = scene()
    middle = route["frames"][14]
    if barrier == "video_cut":
        middle["validity"] = {"cut": True}
    if barrier == "human":
        middle["players"][0]["provenance"] = {"human_confirmed": True}
    if barrier == "unrelated_break":
        middle["players"][0].update(break_before=True, navigation="ordinary")
    if barrier == "wrong_color":
        centers["team_colors"] = {"red": "team"}
    if barrier == "foreign_team":
        route["roster"][0]["team_uid"] = "opponent"
    if barrier in ("weak_arrival", "same_portrait_both_sides"):
        for _, sites in next(iter(readings.values())):
            if barrier == "weak_arrival":
                sites[1]["follower"]["score"] = 0.68
            else:
                sites[0]["follower"] = sites[1]["follower"]
    original = deepcopy(route)
    assert portals.apply(route, source, centers, readings) == []
    assert route == original
