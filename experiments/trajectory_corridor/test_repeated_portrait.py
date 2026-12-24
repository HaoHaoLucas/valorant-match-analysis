"""Repeated portrait votes alone never justify rewriting a route."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import repeated_portrait as rule


def scene(monkeypatch, vertical=False):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    roster = [
        dict(player_uid="p", team_uid="A", agent="sova"),
        dict(player_uid="g", team_uid="A", agent="omen"),
    ]
    frames, ticks = [], []
    for i in range(41):
        header = dict(round_uid="r", video_ms=i * 100, view_valid=True)
        track = [25 + 0.2 * i, 40]
        guide = [track[0], 41]
        artifact = 14 <= i <= 19
        positions = [[10 + j * 4, 60] for j in range(4)] if artifact else [track]
        if vertical and artifact:
            positions = [p[::-1] for p in positions]
        dets = [
            dict(
                center_plot=xy,
                detection_id=f"{i}-p-{j}",
                visual_team_uid="A",
                detector_score=0.8,
                visual_identity_scores={"p": 0.9},
            )
            for j, xy in enumerate(positions)
        ]
        dets.append(
            dict(
                center_plot=guide,
                detection_id=f"{i}-g",
                visual_team_uid="A",
                detector_score=0.9,
                visual_identity_scores={"g": 0.96},
            )
        )
        ticks.append(dict(header, detections=dets))
        players = [
            dict(
                player_uid=uid,
                life_state="alive",
                position=d["center_plot"],
                position_source="observed",
                method="v2_track_assignment",
                identity_status="ambiguous" if artifact and uid == "p" else "assigned",
                observation_ids=[d["detection_id"]],
            )
            for uid, d in (("p", dets[0]), ("g", dets[-1]))
        ]
        frames.append(dict(header, players=players))
    origin = dict(matched_replay_positions_used=False, media_sha256="hash")
    raw = dict(
        roster=roster,
        map_uid="m",
        provenance=origin,
        frames=deepcopy(frames),
        observations=ticks,
    )
    route = dict(
        roster=roster, map_uid="m", provenance=dict(upstream=origin), frames=frames
    )
    return raw, route, dict(map_id="m", map_name="lotus", media_sha256="hash")


@pytest.mark.parametrize("vertical", [False, True])
def test_bridge_only_the_detour(monkeypatch, vertical):
    args = scene(monkeypatch, vertical)
    before = deepcopy(args)
    (w,) = rule.proposals(*args)
    assert before == args
    assert w["guide"] == "g"
    assert [p["video_ms"] for p in w["points"]] == list(range(1400, 2000, 100))
    assert all(
        p["position"] == pytest.approx([25 + 0.002 * p["video_ms"], 40])
        for p in w["points"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "no_guide",
        "no_face",
        "protected",
        "raw_death",
        "guide_death",
        "relocated",
        "teleporter",
        "bind",
        "restricted",
        "map",
        "replay",
        "cut",
        "pov",
        "partial",
        "spaced",
        "too_close",
        "missing_obs",
        "rival",
        "different_team",
        "suppressed",
        "one_tick",
        "shared_id",
        "occluded",
        "invalid_anchor",
        "confirmed",
        "wall",
    ],
)
def test_reject_false_stripes(monkeypatch, fault):
    raw, rt, s = scene(monkeypatch)
    ticks = raw["observations"]
    frames = rt["frames"]
    if fault == "no_guide":
        frames[17]["players"][1]["position"] = [77, 55]
    elif fault == "no_face":
        for t in ticks[:14]:
            t["detections"][0]["visual_identity_scores"] = {}
    elif fault == "protected":
        frames[14]["players"][0]["verified_displacement"] = True
    elif fault == "raw_death":
        raw["frames"][15]["players"][0]["life_state"] = "dead"
    elif fault == "guide_death":
        frames[18]["players"][1]["life_state"] = "dead"
    elif fault == "relocated":
        raw["possible_visual_relocations"] = [
            dict(player_uid="p", video_ms=2300, previous_video_ms=1450)
        ]
    elif fault == "teleporter":
        raw["roster"][0]["agent"] = "waylay"
    elif fault == "bind":
        s["map_name"] = "bind"
    elif fault == "restricted":
        raw["minimap_team_uid"] = "A"
    elif fault == "map":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "replay":
        ticks[18]["broadcast_replay"] = True
    elif fault == "cut":
        frames[15]["cut"] = True
    elif fault == "pov":
        ticks[14]["detections"][1]["named_pov_evidence"] = dict(player_uid="p")
    elif fault == "partial":
        for t in ticks[14:20]:
            t["detections"].pop(1)
    elif fault == "spaced":
        for t in ticks[14:20]:
            t["detections"][1]["center_plot"][1] += 2
    elif fault == "too_close":
        for t in ticks[14:20]:
            t["detections"][1]["center_plot"][0] = 10.3
    elif fault == "missing_obs":
        ticks[15]["detections"].pop(0)
    elif fault == "rival":
        for t in ticks[14:20]:
            t["detections"][1]["visual_identity_scores"]["g"] = 0.95
    elif fault == "different_team":
        for t in ticks[14:20]:
            t["detections"][1]["visual_team_uid"] = "B"
    elif fault == "suppressed":
        ticks[16]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "one_tick":
        for t in ticks[15:20]:
            t["detections"][1]["visual_identity_scores"] = {}
    elif fault == "shared_id":
        frames[16]["players"][1]["observation_ids"].append("16-p-0")
    elif fault == "occluded":
        frames[16]["view_valid"] = False
    elif fault == "invalid_anchor":
        ticks[13]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "confirmed":
        raw["frames"][16]["players"][0]["provenance"] = dict(human_confirmed=True)
    elif fault == "wall":
        surface = Surface(np.zeros((201, 201), dtype=np.uint8))
        monkeypatch.setattr(rule, "load", lambda *_: surface)
    assert not rule.proposals(raw, rt, s)
