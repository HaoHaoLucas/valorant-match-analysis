"""Checks for multi-marker detours, unowned votes and teammate support."""

from copy import deepcopy
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import surface_companion as rule


def capture(monkeypatch, *, guide=False):
    alpha = np.zeros((201, 201), dtype=np.uint8)
    alpha[30:60, 10:120] = 255
    surface = Surface(alpha)
    monkeypatch.setattr(rule, "load", lambda source, frames: surface)
    roster = [
        dict(player_uid=u, team_uid="A", agent=agent)
        for u, agent in (("p", "phoenix"), ("g", "sova"))
    ]
    frames, ticks = [], []
    for i in range(41):
        header = dict(round_uid="round", video_ms=100 * i, view_valid=True)
        outside = 5 <= i < 36
        center = [20 + 0.2 * i, 20]
        icon = [14, 80] if i < 21 else [52, 70]
        use_guide = guide and 12 <= i < 31
        det = dict(
            detection_id=f"vote-{i}",
            visual_team_uid="A",
            detector_score=0.95,
            center_plot=center,
            visual_identity_scores={"p": 0.12 if guide and outside else 0.92},
        )
        sprite = dict(
            detection_id=f"fake-{i}",
            visual_team_uid="A",
            detector_score=0.92,
            center_plot=icon,
            visual_identity_scores={"p": 0.99},
        )
        ticks.append(dict(header, detections=[det, sprite]))
        players = [
            dict(
                player_uid="p",
                life_state="alive",
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[
                    sprite["detection_id"] if outside else det["detection_id"]
                ],
                position=icon if outside else center,
            ),
            dict(
                player_uid="g",
                life_state="alive",
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[det["detection_id"]] if use_guide else [],
                position=center,
            ),
        ]
        frames.append(dict(header, players=players))
    origin = dict(media_sha256="hash", matched_replay_positions_used=False)
    raw = dict(
        provenance=origin,
        observations=ticks,
        frames=deepcopy(frames),
        map_uid="map",
        roster=roster,
    )
    rt = dict(
        provenance=dict(upstream=origin), frames=frames, roster=roster, map_uid="map"
    )
    return raw, rt, dict(map_name="breeze", map_id="map", media_sha256="hash")


@pytest.mark.parametrize("guide", [False, True])
def test_preserve_both_anchors_and_all_observations(monkeypatch, guide):
    args = capture(monkeypatch, guide=guide)
    old = deepcopy(args)
    (w,) = rule.proposals(*args)
    assert args == old
    assert w["guide"] == ("g" if guide else None)
    assert w["player_uid"] == "p"
    assert [p["video_ms"] for p in w["points"]] == list(range(500, 3600, 100))
    assert all(
        dist(p["position"], [20 + 0.002 * p["video_ms"], 20]) < 0.1 for p in w["points"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "surface",
        "bind",
        "partial",
        "short",
        "no_guide_votes",
        "wrong_team",
        "movement",
        "raw_life",
        "cut",
        "replay",
        "detector_cut",
        "protected",
        "named",
        "denied",
        "arc",
        "shared",
        "pov",
        "left",
        "right",
        "no_motion",
        "ambiguous",
        "anchor_excluded",
        "dead",
        "duplicate",
        "bad_guide",
        "missing_anchor",
    ],
)
def test_veto(monkeypatch, fault):
    raw, rt, src = capture(monkeypatch, guide=True)
    fs = rt["frames"]
    ticks = raw["observations"]
    if fault == "surface":
        monkeypatch.setattr(rule, "load", lambda source, frames: None)
    elif fault == "bind":
        src["map_name"] = "bind"
    elif fault == "partial":
        raw["minimap_team_uid"] = "A"
    elif fault == "short":
        for i in range(5, 28):
            fs[i]["players"][0]["position"] = [20, 20]
    elif fault == "movement":
        raw["possible_visual_relocations"] = [
            dict(player_uid="g", video_ms=4250, previous_video_ms=2980)
        ]
    elif fault == "raw_life":
        for i, f in enumerate(raw["frames"]):
            f["players"][0]["life_segment_id"] = int(i > 15)
    elif fault == "cut":
        fs[24]["cut"] = True
    elif fault == "replay":
        raw["frames"][23]["broadcast_replay"] = True
    elif fault == "detector_cut":
        ticks[16]["cut"] = True
    elif fault == "protected":
        fs[24]["players"][0]["provenance"] = dict(human_confirmed=True)
    elif fault == "named":
        ticks[7]["detections"][1]["named_pov_evidence"] = dict(player_uid="p")
    elif fault == "left":
        for t in ticks[:5]:
            t["detections"][0]["visual_identity_scores"] = {}
    elif fault == "right":
        for t in ticks[36:]:
            t["detections"][0]["visual_identity_scores"] = {}
    elif fault == "no_motion":
        fs[36]["players"][0]["position"] = [21, 20]
    elif fault == "ambiguous":
        for t in ticks[:5]:
            t["detections"][0]["visual_identity_scores"]["g"] = 0.92
    elif fault == "anchor_excluded":
        ticks[4]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "dead":
        raw["frames"][12]["players"][0]["life_state"] = "dead"
    elif fault == "missing_anchor":
        for i in range(36, 41):
            fs[i]["players"][0]["observation_ids"] = []
    else:
        for i in range(5, 36):
            det = ticks[i]["detections"][0]
            if fault == "wrong_team":
                det["visual_team_uid"] = "B"
            elif fault == "denied":
                det["suppressed_uids"] = ["p"]
            elif fault == "no_guide_votes":
                det["visual_identity_scores"] = {}
            elif fault == "shared":
                det["shared_uids"] = ["g"]
            elif fault == "pov":
                det["pov_uids"] = ["g"]
            elif fault == "arc":
                det["native_arc_evidence"] = dict(team_uid="B")
            elif fault == "duplicate":
                det["detection_id"] = "same"
            elif fault == "bad_guide":
                det["suppressed_uids"] = ["g"]
    assert not rule.proposals(raw, rt, src)


def test_unconfirmed_left_needs_multiple_direct_portraits(monkeypatch):
    for guide in (False, True):
        raw, rt, src = capture(monkeypatch, guide=guide)
        for t in raw["observations"][:5]:
            t["detections"][0]["visual_identity_scores"] = {"p": 0.44}
        assert bool(rule.proposals(raw, rt, src)) is not guide


def test_reject_wrong_capture(monkeypatch):
    raw, rt, src = capture(monkeypatch)
    src["media_sha256"] = "other"
    with pytest.raises(ValueError):
        rule.proposals(raw, rt, src)


@pytest.mark.parametrize(
    "scores,guide",
    [
        ({"p": 0.055, "g": 0.94}, True),
        ({"p": 0.6, "g": 0.6}, False),
        ({"p": 0.7, "g": 0.9}, False),
    ],
)
def test_competing_identity_cannot_confirm_the_path(monkeypatch, scores, guide):
    raw, rt, src = capture(monkeypatch, guide=guide)
    for tick in raw["observations"][5:36]:
        tick["detections"][0]["visual_identity_scores"] = scores
    assert not rule.proposals(raw, rt, src)


@pytest.mark.parametrize("fault", ["shared_id", "invalid_score", "null_map"])
def test_independent_witness_required(monkeypatch, fault):
    raw, rt, src = capture(monkeypatch)
    if fault == "null_map":
        src["map_name"] = None
    elif fault == "shared_id":
        for f in rt["frames"][:5]:
            p, g = f["players"]
            g["observation_ids"] = list(p["observation_ids"])
    else:
        for tick in raw["observations"][:5]:
            tick["detections"][0]["detector_score"] = 1.1
    assert not rule.proposals(raw, rt, src)
