from copy import deepcopy

import pytest

from .end_reset import guard, reset_boundary


def fixture():
    team = dict(p="a", q="a", r="b")
    roster = [dict(player_uid=uid, team_uid=v, agent=uid) for uid, v in team.items()]
    frames = []
    obs = []

    def det(uid, i, xy, side=None):
        return dict(
            detection_id=uid + str(i),
            center_plot=xy,
            visual_team_uid=side or team[uid],
            detector_score=0.95,
            visual_identity_scores={uid: 0.91},
        )

    for i in range(35):
        t = 100 * i
        actors = []
        ds = []
        for uid, xy in [("p", [20, 40]), ("q", [22, 40]), ("r", [52, 52])]:
            reset = i >= 29
            if reset:
                xy = {"p": [50, 90], "q": [48, 91], "r": [51, 10]}[uid]
            p = dict(
                player_uid=uid,
                position=xy,
                life_state="unknown" if reset else "alive",
                life_segment_id=None,
                method="v2_track_assignment",
                position_source="observed",
                observation_ids=[uid + str(i)],
                break_before=False,
                identity_status="assigned",
            )
            if uid == "p" and 5 < i < 29:
                p.update(
                    position=[20 + i, 40 + i],
                    method="v2_bracket",
                    position_source="interpolated",
                    identity_status="ambiguous",
                    observation_ids=[],
                    support_ids=["p5", "p29"],
                )
            else:
                ds.append(det(uid, i, xy))
            actors.append(p)
        if i >= 29:
            ds.extend(
                [
                    det("a1", i, [54, 92], "a"),
                    det("b1", i, [48, 9], "b"),
                    det("b2", i, [54, 8], "b"),
                ]
            )
        frames.append(dict(video_ms=t, round_uid="r", view_valid=True, players=actors))
        obs.append(dict(video_ms=t, round_uid="r", view_valid=True, detections=ds))
    route = dict(
        frames=frames,
        roster=roster,
        asset_id="video",
        map_uid="map",
        coordinate_space="plot_percent",
        provenance=dict(upstream=dict(media_sha256="source")),
    )
    raw = dict(
        route,
        frames=deepcopy(frames),
        observations=obs,
        provenance=route["provenance"]["upstream"],
    )
    return raw, route


def test_stationary_merged_player_cannot_walk_to_the_next_round():
    raw, route = fixture()
    before = deepcopy(route)
    audit = guard(raw, route)
    assert audit["reset"]["video_ms"] == 2900
    (record,) = audit["windows"]
    assert record["cover"]["peer"] == "q" and record["cells"] == 23
    for i, (f, g) in enumerate(zip(before["frames"], route["frames"])):
        assert f["players"][1:] == g["players"][1:]
        p = g["players"][0]
        if 5 < i < 29:
            assert p["position"] == [20, 40] and p["position_source"] == "extrapolated"
            assert (
                p["identity_status"] == "ambiguous"
                and p["method"] == "stationary_overlap_before_reset"
            )
            assert "p29" not in p["support_ids"] and not p["observation_ids"]
        elif i == 29:
            assert p["break_before"] and p["life_state"] == "unknown"
        else:
            assert f == g
    saved = deepcopy(route)
    assert guard(raw, route)["windows"] == []
    assert route == saved


@pytest.mark.parametrize(
    "what",
    ["no_cover", "moving", "rival", "weak_anchor", "peer_dies", "assigned_elsewhere"],
)
def test_no_assignment_on_weak_or_conflicting_cover(what):
    raw, route = fixture()
    if what == "no_cover":
        for f in raw["observations"][6:18]:
            f["detections"] = f["detections"][1:]
    if what == "moving":
        route["frames"][14]["players"][1]["position"] = [58, 30]
    if what == "rival":
        raw["observations"][14]["detections"][1].update(
            visual_team_uid="a", visual_identity_scores={"p": 0.99}
        )
    if what == "weak_anchor":
        raw["observations"][3]["detections"][0]["detector_score"] = 0.3
    if what == "peer_dies":
        route["frames"][19]["players"][1]["life_state"] = "dead"
    if what == "assigned_elsewhere":
        for f in route["frames"][11:24]:
            f["players"][1]["observation_ids"] = []
    report = guard(raw, route)
    assert report["windows"][0]["action"] == "withdraw"
    for f in route["frames"][6:29]:
        p = f["players"][0]
        assert (
            p["position"] is None and p["break_before"] and p["life_state"] == "alive"
        )
        assert not p.get("support_ids")


@pytest.mark.parametrize(
    "what",
    [
        "invalid",
        "cut",
        "protected",
        "death",
        "shared",
        "live_destination",
        "new_segment",
        "other_observation",
    ],
)
def test_do_not_repair_an_incompatible_window(what):
    raw, route = fixture()
    p = route["frames"][14]["players"][0]
    if what == "invalid":
        raw["frames"][14]["view_valid"] = False
    if what == "cut":
        raw["observations"][14]["cut"] = True
    if what == "protected":
        p["verified_displacement"] = True
    if what == "death":
        p["life_state"] = "dead"
    if what == "shared":
        p["observation_ids"] = ["q14"]
    if what == "new_segment":
        p["life_segment_id"] = 1
    if what == "live_destination":
        route["frames"][29]["players"][0]["life_state"] = "alive"
    if what == "other_observation":
        raw["observations"][29]["detections"][0]["center_plot"] = [41, 90]
    before = deepcopy(route)
    guard(raw, route)
    assert route == before


@pytest.mark.parametrize(
    "what", ["still_present", "one_team", "transient", "replay", "not_opposite"]
)
def test_resets_need_two_new_separated_groups_in_multiple_adjacent_frames(what):
    raw, _ = fixture()
    obs = raw["observations"]
    if what == "still_present":
        for o in obs[26:29]:
            o["detections"][0]["center_plot"] = [50, 90]
    if what == "one_team":
        for o in obs[29:]:
            o["detections"] = o["detections"][:3]
    if what == "transient":
        for o in obs[31:]:
            o["detections"] = []
    if what == "replay":
        for o in obs[29:]:
            o["validity"] = dict(broadcast_replay=True)
    if what == "not_opposite":
        for o in obs[29:]:
            for d in o["detections"]:
                if d["visual_team_uid"] == "a":
                    d["center_plot"] = [d["center_plot"][0], 45]
    assert reset_boundary(obs, ["a", "b"]) is None
