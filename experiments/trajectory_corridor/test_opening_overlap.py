"""Do not infer the missing identity from a nearby ally alone."""

from copy import deepcopy
from math import dist

import numpy as np
import pytest
from src.vod_enrichment.trajectory_route_surface import Surface

from . import opening_overlap


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(opening_overlap, "load_surface", lambda *_: surface)


def _scene():
    roster = [
        dict(player_uid=u, agent=a, team_uid="A")
        for u, a in zip("pgcd", ("phoenix", "omen", "sova", "sage"))
    ]
    frames = []
    ticks = []
    for i in range(61):
        stamp = dict(video_ms=100 * i, view_valid=True, round_uid="round")
        players = [
            dict(
                player_uid="p",
                life_state="alive",
                identity_status="unassigned",
                position=None,
                observation_ids=[],
            )
        ]
        ds = []
        for u, x in (("g", 30.0), ("c", 70.0)):
            oid = f"{u}-{i}"
            pos = [x, 40.0]
            players.append(
                dict(
                    player_uid=u,
                    position=pos,
                    identity_status="assigned",
                    observation_ids=[oid],
                    method="v2_track_assignment",
                    life_state="alive",
                )
            )
            ds.append(
                dict(
                    detection_id=oid,
                    center_plot=pos,
                    detector_score=0.9,
                    visual_team_uid="A",
                    visual_identity_scores={u: 0.95},
                )
            )
        players.append(
            dict(
                player_uid="d",
                position=None,
                observation_ids=[],
                life_state="dead",
                life_source="named_opponent_killfeed",
                identity_status="unassigned",
            )
        )
        if i >= 30:
            x = 31 if i < 49 else 32 if i < 56 else 32 + (i - 56) / 4
            ds.append(
                dict(
                    detection_id=f"free-{i}",
                    center_plot=[x, 40.0],
                    detector_score=0.9 if i >= 56 else 0.5,
                    visual_team_uid="A",
                    visual_identity_scores={
                        "p": 0.06 if i in (49, 59) else 0.001,
                        "g": 0.0001,
                    },
                )
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, detections=ds))
    prov = dict(matched_replay_positions_used=False, media_sha256="m")
    raw = dict(
        frames=deepcopy(frames),
        observations=deepcopy(ticks),
        map_uid="map",
        roster=roster,
        provenance=prov,
    )
    route = dict(
        frames=frames, roster=roster, map_uid="map", provenance=dict(upstream=prov)
    )
    return raw, route, dict(map_name="haven", map_id="map", media_sha256="m")


def test_only_empty_opening_through_confirmed_split():
    raw, route, source = _scene()
    for fs in (raw["frames"], route["frames"]):
        fs.append(dict(fs[-1], cut=True, view_valid=False, video_ms=6100))
    original = deepcopy((raw, route))
    (w,) = opening_overlap.proposals(raw, route, source)
    assert (raw, route) == original
    assert w["player_uid"] == "p" and w["guide"] == "g"
    assert w["measured_ticks"] == 5
    points = w["points"]
    assert [p["video_ms"] for p in points] == list(range(0, 6100, 100))
    assert points[0]["position"] == [30, 40]
    assert points[-1]["position"] == [33, 40]
    assert all(
        dist(a["position"], b["position"]) <= 0.8 for a, b in zip(points, points[1:])
    )


@pytest.mark.parametrize(
    "fault",
    [
        "bind",
        "partial",
        "mirror",
        "short",
        "no_team",
        "missing_guide",
        "more_guides",
        "prior",
        "claim",
        "raw_claim",
        "not_empty",
        "life",
        "named",
        "guide_dead",
        "unknown",
        "relocation",
        "occluded",
        "revival",
        "protected",
        "raw_protected",
        "cut",
        "tick_cut",
        "raw_cut",
        "layout",
        "replay",
        "pov",
        "team",
        "suppressed",
        "shared",
        "arc",
        "duplicate",
        "competing",
        "weak_competing",
        "far",
        "no_vote",
        "tie",
        "approach",
        "stack",
        "stale",
        "no_split",
        "guide_break",
        "guide_jump",
        "surface",
    ],
)
def test_veto(fault, monkeypatch):
    raw, route, src = _scene()
    fs = route["frames"]
    orig = raw["frames"]
    ticks = raw["observations"]
    d = ticks[58]["detections"][-1]
    if fault == "bind":
        src["map_name"] = "Bind"
    elif fault == "partial":
        raw["minimap_team_uid"] = "A"
    elif fault == "mirror":
        raw["roster"][2]["agent"] = "Phoenix"
    elif fault == "short":
        for fs2 in (fs, orig, ticks):
            for i, f in enumerate(fs2):
                f["video_ms"] = 60 * i
    elif fault == "no_team":
        raw["roster"][0]["team_uid"] = None
    elif fault == "missing_guide":
        fs[58]["players"][2]["observation_ids"] = []
    elif fault == "more_guides":
        for i, f in enumerate(fs):
            f["players"][2]["position"] = [30, 41]
            ticks[i]["detections"][1]["center_plot"] = [30, 41]
    elif fault == "prior":
        fs[1]["players"][0]["position"] = [31, 40]
    elif fault == "claim":
        fs[58]["players"][2]["observation_ids"] = ["free-58"]
    elif fault == "raw_claim":
        orig[58]["players"][2]["observation_ids"] = ["free-58"]
    elif fault == "not_empty":
        orig[12]["players"][0]["position"] = [30, 40]
    elif fault == "life":
        orig[3]["players"][0]["life_state"] = "dead"
    elif fault == "named":
        orig[57]["players"][3].pop("life_source")
    elif fault == "guide_dead":
        fs[14]["players"][1]["life_state"] = "dead"
    elif fault == "unknown":
        fs[58]["players"][2]["life_state"] = "unknown"
    elif fault == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="g", previous_video_ms=5700, video_ms=6200)
        ]
    elif fault == "occluded":
        orig[5]["players"][1]["method"] = "native_teleport_occluded"
    elif fault == "revival":
        fs[5]["players"][0]["verified_life_return"] = True
    elif fault == "protected":
        fs[5]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "raw_protected":
        orig[5]["players"][1]["verified_displacement"] = True
    elif fault == "cut":
        fs[57]["cut"] = True
    elif fault == "tick_cut":
        ticks[15]["validity"] = {"cut": True}
    elif fault == "raw_cut":
        orig[12]["cut"] = True
    elif fault == "layout":
        fs[16]["view_valid"] = False
    elif fault == "replay":
        ticks[15]["broadcast_replay"] = True
    elif fault == "pov":
        ticks[15]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "team":
        d["visual_team_uid"] = "B"
    elif fault == "suppressed":
        d["suppressed_uids"] = ["p"]
    elif fault == "shared":
        d["shared_uids"] = ["g"]
    elif fault == "arc":
        d["native_arc_evidence"] = {"team_uid": "B"}
    elif fault == "duplicate":
        d["detection_id"] = "free-57"
    elif fault == "competing":
        ticks[58]["detections"].append(dict(d, detection_id="competitor"))
    elif fault == "weak_competing":
        ticks[58]["detections"].append(
            dict(
                d,
                detection_id="competitor",
                detector_score=0.5,
                visual_identity_scores={"p": 0.15},
            )
        )
    elif fault == "far":
        ticks[39]["detections"].append(
            dict(
                d,
                detection_id="other",
                center_plot=[58, 60],
                visual_identity_scores={"p": 0.7},
            )
        )
    elif fault == "no_vote":
        ticks[59]["detections"][-1]["visual_identity_scores"] = {"p": 0.02}
    elif fault == "tie":
        d["visual_identity_scores"]["g"] = 0.001
    elif fault == "approach":
        ticks[49]["detections"][-1]["visual_identity_scores"] = {}
    elif fault == "stack":
        for f in ticks[30:48]:
            f["detections"].pop()
    elif fault == "stale":
        for i in range(10, 20):
            fs[i]["players"][1]["observation_ids"] = []
    elif fault == "no_split":
        for f in ticks[56:]:
            f["detections"][-1]["center_plot"] = [31, 40]
    elif fault == "guide_break":
        fs[30]["players"][1]["break_before"] = True
    elif fault == "guide_jump":
        fs[30]["players"][1]["position"] = [50, 40]
    elif fault == "surface":
        monkeypatch.setattr(opening_overlap, "load_surface", lambda *_: None)
    assert not opening_overlap.proposals(raw, route, src)


def test_a_long_weak_run_must_not_delay_separation_until_an_isolated_winning_vote():
    raw, route, src = _scene()
    for i in range(50, 56):
        d = raw["observations"][i]["detections"][-1]
        d["detector_score"] = 0.9
        d["center_plot"] = [32.0, 40.0]
    for t in raw["observations"][56:60]:
        t["detections"][-1]["visual_identity_scores"] = {"p": 0.001}
    raw["observations"][60]["detections"][-1]["visual_identity_scores"] = {"p": 0.05}
    for f in (raw["frames"], route["frames"], raw["observations"]):
        f[60]["video_ms"] += 10
    assert not opening_overlap.proposals(raw, route, src)
