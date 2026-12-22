"""Do not borrow status or transfer a teammate's ownership during a mirror split."""

from copy import deepcopy
import pytest

from test_trajectory_sustained import Floor
from src.vod_enrichment.trajectory_track_cover import repair


def _scene(shared):
    roster = [
        dict(
            player_uid=u,
            team_uid="B" if u == "rival" else "A",
            agent="pair" if u in ("target", "rival") else u,
        )
        for u in ("target", "rival", "peer", "group")
    ]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames = []
    obs = []
    for i in range(14):
        boxes = []
        players = []

        def add(oid, xy, team, identity):
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid=team,
                    detector_score=0.96,
                    visual_identity_scores=identity,
                )
            )

        mark = f"m{i}"
        add(
            mark,
            [70, 70],
            "B" if not shared or i >= 10 else None,
            dict(target=0.05, rival=0.95),
        )
        add(f"p{i}", [21, 22], "A", dict(peer=0.95))
        add(f"g{i}", [21, 25] if shared else [55, 34], "A", dict(group=0.99))
        if i >= 10:
            add(f"w{i}", [21, 24], "A", dict(target=0.4 if shared else 0.01))
        for entry in roster:
            u = entry["player_uid"]
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[mark],
                position=[70, 70],
                identity_status="assigned",
            )
            if shared and i < 4:
                p.update(life_state="unknown", conditional_alive=True)
            if u == "target" and shared and i >= 10:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    support_ids=["m9"],
                    observation_ids=[],
                    identity_status="ambiguous",
                )
            elif u == "rival" and not shared:
                p.update(position=None, observation_ids=[], position_source=None)
            elif u in ("target", "rival") and shared and i < 10:
                p.update(position_source="group_shared", identity_status="ambiguous")
            elif u == "peer":
                p.update(observation_ids=[f"p{i}"], position=[21, 22])
            elif u == "group":
                p.update(
                    observation_ids=[f"g{i}"], position=[21, 25] if shared else [55, 34]
                )
                if shared and i >= 10:
                    p.update(
                        position_source="group_shared",
                        observation_ids=[f"g{i}", f"w{i}"],
                    )
            players.append(p)
        frames.append(
            dict(video_ms=i * 100, players=players, view_valid=True, round_uid="m-r001")
        )
        obs.append(dict(video_ms=i * 100, detections=boxes, view_valid=True))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="h"),
    )
    frames[0]["players"][0]["break_before"] = True
    d = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    src = dict(
        map_id="m",
        media_sha256="h",
        avatar_diameter_px=18,
        roster=roster,
        registration=dict(rect=[0, 0, 400, 400]),
    )
    return raw, d, src


@pytest.mark.parametrize("shared", [False, True])
def test_mirror_recovery_is_local_and_keeps_every_other_owner(shared):
    raw, d, src = _scene(shared)
    frozen, before = deepcopy((raw, d))
    result = repair(raw, d, src, surface=Floor())
    assert result["applied_cells"] == 14
    assert raw == frozen
    (window,) = result["windows"]
    assert window["attribution_only_ids"] == (
        [f"m{i}" for i in range(10)] if shared else []
    )
    for i, f in enumerate(d["frames"]):
        old = before["frames"][i]["players"]
        assert f["players"][1:] == old[1:]
        p = f["players"][0]
        assert p["identity_status"] == "ambiguous" and not p["observation_ids"]
        assert p["life_state"] == old[0]["life_state"]
        assert p.get("break_before") == old[0].get("break_before")
        assert p["position"] == ([21, 24] if shared else [21, 22])
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "raw",
        "scope",
        "life",
        "human",
        "rival",
        "relocation",
        "wrong_agent",
        "missing",
        "early",
        "jump",
        "other",
        "pov",
        "center",
        "ambiguous",
        "break",
    ],
)
def test_reject_protected_or_unsubstantiated_window(shared, case):
    raw, d, src = _scene(shared)
    frames = d["frames"]
    obs = raw["observations"]
    p, v, peer, group = frames[6]["players"]
    if case == "raw":
        raw["frames"][2]["players"][0]["break_before"] = True
    elif case == "scope":
        src["minimap_team_uid"] = "A"
    elif case == "life":
        p["life_state"] = "dead"
    elif case == "human":
        p["provenance"] = {"human_confirmed": True}
    elif case == "rival":
        v["life_state"] = "dead"
    elif case == "relocation":
        v["verified_displacement"] = True
    elif case == "wrong_agent":
        d["roster"][1]["agent"] = "other"
    elif case == "missing":
        frames[6]["view_valid"] = False
    elif case == "early":
        frames[2]["players"][1]["life_state"] = "unknown"
        frames[2]["players"][1]["conditional_alive"] = False
    elif case == "jump":
        p["position"] = [52, 21]
    elif case == "other":
        peer["identity_support_ids"] = ["m5"]
    elif case == "pov":
        obs[4]["detections"][0]["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "center":
        for tick in obs[10:]:
            tick["detections"][-1]["detector_score"] = 0.3
    elif case == "ambiguous":
        if shared:
            for tick in obs[10:]:
                tick["detections"][-1]["visual_identity_scores"] = {"target": 0.1}
        else:
            for tick in obs:
                tick["detections"][0]["visual_team_uid"] = None
    elif case == "break":
        p["break_before"] = True
    old = deepcopy(d)
    assert repair(raw, d, src, surface=Floor())["applied_cells"] == 0
    assert d == old
