"""An opposing mirror can capture more than one consecutive bracket."""

from copy import deepcopy
from math import dist

import pytest

from .split_interpolation import proposals


def recording():
    roster = [
        dict(player_uid=u, team_uid=team, agent=agent)
        for u, team, agent in (
            ("p", "a", "sova"),
            ("ally", "a", "sage"),
            ("mirror", "b", "sova"),
        )
    ]
    frames, ticks = [], []
    for i in range(48):
        stamp = dict(round_uid="r", video_ms=100 * i, view_valid=True)
        center, far = [20 + 0.1 * i, 30], [65, 35]
        cells, boxes = [], []
        for r in roster:
            u = r["player_uid"]
            xy = far if u == "mirror" or (u == "p" and 31 <= i <= 35) else center
            oid = f"{u}-{i}"
            state = dict(
                player_uid=u,
                life_state="alive",
                position=xy,
                method="v2_track_assignment",
                observation_ids=[oid],
                identity_status="assigned",
            )
            if u == "p" and 2 <= i <= 4:
                state.update(
                    method="v2_visible_team_group",
                    observation_ids=[f"ally-{i}"],
                    identity_status="ambiguous",
                    identity_candidates=["p", "ally"],
                )
            elif u == "p" and (6 <= i < 31 or 35 < i < 40):
                state.update(
                    method="v2_bracket", identity_status="ambiguous", observation_ids=[]
                )
            elif u == "p" and 31 <= i <= 35:
                state.update(identity_status="ambiguous")
            if state["observation_ids"] == [oid]:
                boxes.append(
                    dict(
                        detection_id=oid,
                        visual_team_uid=r["team_uid"],
                        detector_score=0.96,
                        center_plot=xy,
                        visual_identity_scores={u: 0.91},
                    )
                )
            cells.append(state)
        frames.append(dict(stamp, players=cells))
        ticks.append(dict(stamp, detections=boxes))
    raw = dict(frames=deepcopy(frames), roster=roster, observations=ticks)
    return raw, dict(frames=frames, roster=roster), dict(map_name="ascent")


def test_only_positions_inside_contact_change():
    args = recording()
    original = deepcopy(args)
    (plan,) = proposals(*args)
    assert args == original
    assert (plan["player_uid"], plan["guide"], plan["mirror"]) == (
        "p",
        "ally",
        "mirror",
    )
    assert [p["video_ms"] for p in plan["points"]] == list(range(600, 4000, 100))
    assert all(
        dist(p["position"], [20 + p["video_ms"] / 1000, 30]) < 1 for p in plan["points"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "no_contact",
        "no_mirror",
        "cut",
        "raw_cut",
        "dead",
        "returned",
        "relocation",
        "suppressed",
        "guide_missing",
        "unverified_return",
        "teleport",
        "human",
        "bind",
        "limited",
        "reachable",
        "missing_actor",
        "raw_death",
        "no_exit",
        "single_tip",
        "shared_suppressed",
        "entry_weak",
        "other_team",
    ],
)
def test_veto(fault):
    raw, route, source = recording()
    fs = route["frames"]
    ticks = raw["observations"]
    if fault == "no_contact":
        fs[3]["players"][0]["identity_candidates"] = []
    elif fault == "no_mirror":
        for tick in ticks[31:]:
            tick["detections"][-1]["visual_team_uid"] = "a"
    elif fault == "cut":
        fs[16]["cut"] = True
    elif fault == "raw_cut":
        raw["frames"][16]["validity"] = {"broadcast_replay": True}
    elif fault == "dead":
        fs[22]["players"][0]["life_state"] = "dead"
    elif fault == "returned":
        fs[24]["players"][1]["verified_life_return"] = True
    elif fault == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="ally", previous_video_ms=3200, video_ms=5800)
        ]
    elif fault == "suppressed":
        for tick in ticks[:31]:
            tick["detections"][-1]["suppressed_uids"] = ["mirror"]
    elif fault == "guide_missing":
        for frame in fs[13:23]:
            frame["players"][1]["observation_ids"] = []
    elif fault == "unverified_return":
        for tick in ticks[40:]:
            tick["detections"][0]["named_pov_evidence"] = {"player_uid": "ally"}
    elif fault == "teleport":
        route["roster"][0]["agent"] = route["roster"][2]["agent"] = "omen"
    elif fault == "human":
        fs[30]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "bind":
        source["map_name"] = "Bind"
    elif fault == "limited":
        raw["minimap_team_uid"] = "a"
    elif fault == "reachable":
        fs[31]["players"][0]["position"] = fs[31]["players"][2]["position"] = [32, 30]
    elif fault == "missing_actor":
        raw["frames"][22]["players"].pop()
    elif fault == "raw_death":
        raw["frames"][10]["players"][1]["life_state"] = "dead"
    elif fault == "no_exit":
        for frame in fs[40:]:
            frame["players"][0]["observation_ids"] = []
    elif fault == "single_tip":
        for frame in fs[32:36]:
            frame["players"][0]["observation_ids"] = []
    elif fault == "shared_suppressed":
        ticks[3]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "entry_weak":
        for tick in ticks[:6]:
            for box in tick["detections"]:
                box["visual_identity_scores"] = {}
    elif fault == "other_team":
        route["roster"][1]["team_uid"] = "b"
    assert not proposals(raw, route, source)
