"""Native-frame, ownership and shot restrictions on two-ended crowd gaps."""

from copy import deepcopy

import pytest

from .crowd_pair import proposals


def _scene():
    roster = [dict(player_uid=u, team_uid="home") for u in ("p", "ally", "other")]
    frames, ticks = [], []
    for i in range(21):
        header = dict(round_uid="round", video_ms=50 * i, view_valid=i != 4)
        players, detections = [], []
        for j, u in enumerate(("p", "ally", "other")):
            xy = [20 + i / 5, (30, 31, 40)[j]]
            p = dict(
                player_uid=u, position=None, observation_ids=[], life_state="alive"
            )
            players.append(p)
            if i == 4 or (not j and i not in (0, 20)):
                if not j and i in (1, 18, 19):
                    p.update(position=xy, method="v2_visible_team_group")
                continue
            oid = f"{u}-{i}"
            p.update(position=xy, method="v2_track_assignment", observation_ids=[oid])
            detections.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid="home",
                    detector_score=0.9,
                    visual_identity_scores={"p": 0.28, "ally": 0.33}
                    if i == j == 0
                    else {u: 0.9},
                )
            )
        frames.append(dict(header, players=players))
        ticks.append(dict(header, detections=detections))
    provenance = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        map_uid="map",
        roster=roster,
        frames=deepcopy(frames),
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        map_uid="map",
        roster=roster,
        frames=frames,
        provenance=dict(upstream=provenance),
    )
    return raw, route, dict(map_name="lotus", map_id="map", media_sha256="media")


def test_fill_missing_native_slots_only():
    args = _scene()
    original = deepcopy(args)
    (window,) = proposals(*args)
    assert args == original
    assert (window["player_uid"], window["guide"]) == ("p", "ally")
    assert [p["video_ms"] for p in window["points"]] == [
        i * 50 for i in range(2, 18) if i != 4
    ]
    for point in window["points"]:
        assert point["position"] == pytest.approx([20 + point["video_ms"] * 0.004, 30])


@pytest.mark.parametrize(
    "reason",
    [
        "bind",
        "partial",
        "cut",
        "detector_cut",
        "replay",
        "native_life",
        "life",
        "move",
        "protected",
        "review",
        "pov",
        "wrong_team",
        "same_box",
        "no_right",
        "denied",
        "arc",
        "shared",
        "other_guide",
        "competitor",
        "identity",
        "speed",
        "consecutive_invalid",
        "missing_ally",
        "unconfirmed",
        "detour",
        "gap_claim",
        "native_claim",
    ],
)
def test_reject_uncertain_contact(reason):
    raw, rt, source = _scene()
    fs, ticks = rt["frames"], raw["observations"]
    left = ticks[0]["detections"][0]
    guide = ticks[12]["detections"][0]
    if reason == "bind":
        source["map_name"] = "Bind"
    elif reason == "partial":
        raw["minimap_team_uid"] = "home"
    elif reason == "cut":
        fs[4]["cut"] = True
    elif reason == "detector_cut":
        ticks[9]["validity"] = {"cut": True}
    elif reason == "replay":
        raw["frames"][14]["broadcast_replay"] = True
    elif reason == "native_life":
        raw["frames"][10]["players"][1]["life_state"] = "dead"
    elif reason == "life":
        for i, f in enumerate(fs):
            f["players"][0]["life_segment_id"] = int(i > 6)
    elif reason == "move":
        raw["possible_visual_relocations"] = [
            dict(player_uid="ally", previous_video_ms=800, video_ms=1200)
        ]
    elif reason == "protected":
        raw["frames"][12]["players"][0]["verified_displacement"] = True
    elif reason == "review":
        fs[2]["players"][0]["provenance"] = {"human_confirmed": True}
    elif reason == "pov":
        ticks[10]["detections"][1]["named_pov_evidence"] = {"player_uid": "p"}
    elif reason == "wrong_team":
        guide["visual_team_uid"] = "away"
    elif reason == "same_box":
        fs[0]["players"][0]["observation_ids"] = ["ally-0"]
    elif reason == "no_right":
        fs[-1]["players"][0]["observation_ids"] = []
    elif reason == "denied":
        left["suppressed_uids"] = ["p"]
    elif reason == "arc":
        guide["native_arc_evidence"] = {"team_uid": "away"}
    elif reason == "shared":
        guide["shared_uids"] = ["p"]
    elif reason == "other_guide":
        for f in fs:
            if f["view_valid"]:
                f["players"][2]["position"][1] = 32
        left["visual_identity_scores"] = {"p": 0.7}
    elif reason == "competitor":
        ticks[12]["detections"].append(
            dict(
                left,
                detection_id="alt",
                center_plot=[40, 50],
                visual_identity_scores={"p": 0.9},
            )
        )
    elif reason == "identity":
        left["visual_identity_scores"]["other"] = 0.7
    elif reason == "speed":
        fs[18]["players"][0]["position"][0] = 35
    elif reason == "consecutive_invalid":
        fs[5]["view_valid"] = raw["frames"][5]["view_valid"] = False
    elif reason == "missing_ally":
        for f in fs[5:15]:
            f["players"][1]["observation_ids"] = []
    elif reason == "unconfirmed":
        ticks[-1]["detections"][0]["visual_identity_scores"] = {"p": 0.25}
    elif reason == "detour":
        guide["center_plot"][1] = 35
    elif reason == "native_claim":
        raw["frames"][12]["players"][0]["observation_ids"] = ["ally-12"]
    elif reason == "gap_claim":
        fs[12]["players"][0]["observation_ids"] = ["ally-12"]
    assert proposals(raw, rt, source) == []


@pytest.mark.parametrize("native", [True, False])
def test_leave_explicit_teleport_gaps_empty(native):
    raw, route, source = _scene()
    capture = raw if native else route
    capture["frames"][9]["players"][0]["method"] = "native_teleport_occluded"
    assert not proposals(raw, route, source)


def test_group_member_cannot_share_an_independent_witness():
    raw, route, source = _scene()
    for frame in (route["frames"][0], route["frames"][-1]):
        target, _, other = frame["players"]
        other.update(
            method="v2_visible_team_group",
            observation_ids=list(target["observation_ids"]),
        )
    assert not proposals(raw, route, source)


def test_shared_group_inside_the_gap_carries_no_identity_vote():
    raw, route, source = _scene()
    frames = route["frames"]

    def share(i):
        _, guide, other = frames[i]["players"]
        other.update(
            method="v2_visible_team_group",
            observation_ids=list(guide["observation_ids"]),
        )

    share(9)
    assert proposals(raw, route, source)
    for i in range(1, 19):
        if i != 4:
            share(i)
    assert not proposals(raw, route, source)
