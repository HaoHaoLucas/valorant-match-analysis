"""Paired identities and synchronized camera changes during long occlusions."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import sustained_overlap as rule


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)


def _scene():
    roster = [
        dict(player_uid=u, team_uid="A", agent=agent)
        for u, agent in zip("pghij", ["sage", "omen", "viper", "sova", "jett"])
    ]
    frames, ticks = [], []
    for i in range(171):
        meta = dict(round_uid="r", video_ms=i * 40, view_valid=True)
        players, ds = [], []
        for n, u in enumerate("pghij"):
            p = dict(
                player_uid=u,
                life_state="alive",
                position=None,
                observation_ids=[],
                identity_status="unassigned",
            )
            players.append(p)
            if u == "p" and 2 <= i <= 168:
                continue
            xy = [20 + i * 0.05, 31 if u == "p" else 20 + 10 * n]
            oid = f"{u}-{i}"
            p.update(
                position=xy,
                identity_status="assigned",
                method="v2_track_assignment",
                position_source="observed",
                observation_ids=[oid],
            )
            ds.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid="A",
                    detector_score=0.9,
                    visual_identity_scores={u: 0.95},
                )
            )
        frames.append(dict(meta, players=players))
        ticks.append(dict(meta, detections=ds))
    origin = dict(matched_replay_positions_used=False, media_sha256="media")
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=deepcopy(frames),
        observations=ticks,
        provenance=origin,
    )
    for i in range(2, 6):
        p, g = frames[i]["players"][:2]
        p.update(
            method="v2_visible_team_group",
            position=list(g["position"]),
            identity_status="ambiguous",
            observation_ids=list(g["observation_ids"]),
        )
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=origin)
    )
    return raw, route, dict(map_id="m", map_name="lotus", media_sha256="media")


def _drop(raw, route):
    for group in (raw["frames"], route["frames"], raw["observations"]):
        group[35].update(view_valid=False, validity=dict(layout_valid=False))
        group[36].update(view_valid=False, validity=dict(cut=True))
        for i in (35, 36):
            for p in group[i].get("players", ()):
                p.update(position=None, observation_ids=[], life_state="unknown")
    raw["observations"][36]["cut"] = True
    for p in route["frames"][37]["players"]:
        p["break_before"] = True


@pytest.mark.parametrize("drop", [False, True])
def test_estimates_only_unoccupied_live_slots(drop):
    raw, route, src = _scene()
    if drop:
        _drop(raw, route)
    before = deepcopy((raw, route))
    (w,) = rule.proposals(raw, route, src)
    assert before == (raw, route)
    assert w["guide"] == "g" and w["player_uid"] == "p"
    pts = w["points"]
    assert [p["video_ms"] for p in pts] == [
        40 * i for i in range(6, 169) if not drop or i not in (35, 36)
    ]
    assert [p["video_ms"] for p in pts if p.get("break_before")] == (
        [1480] if drop else []
    )
    assert all(
        dist(p["position"], q["position"])
        <= 0.008 * (q["video_ms"] - p["video_ms"]) + 1e-8
        for p, q in pairwise(pts)
        if not q.get("break_before")
    )


@pytest.mark.parametrize(
    "fault",
    [
        "bind",
        "limited",
        "unsupported",
        "mirror",
        "relocated",
        "raw_death",
        "unknown",
        "guide_death",
        "verified",
        "life_change",
        "different_native_segment",
        "tick_cut",
        "cut",
        "replay",
        "duplicate",
        "native_observed",
        "position",
        "no_pair",
        "shared_denied",
        "no_exit",
        "no_entry",
        "third_player",
        "raw_shape",
        "blocked_guide",
        "guide_jump",
        "bad_team",
        "weak_ally",
        "pov",
        "conflict",
        "drop_too_long",
        "solo_cut",
        "unsynced",
        "hidden_replay",
        "gap_claim",
        "time_jump",
        "no_surface",
        "guide_break",
        "boundary",
    ],
)
def test_rejects_unsupported_or_discontinuous_evidence(fault, monkeypatch):
    raw, route, src = _scene()
    fs = route["frames"]
    nf = raw["frames"]
    ticks = raw["observations"]
    if fault == "bind":
        src["map_name"] = "Bind"
    elif fault == "limited":
        raw["minimap_team_uid"] = "A"
    elif fault == "unsupported":
        raw["roster"][0]["agent"] = "yoru"
    elif fault == "mirror":
        raw["roster"][2]["agent"] = "sage"
    elif fault == "relocated":
        raw["possible_visual_relocations"] = [
            dict(player_uid="g", previous_video_ms=3300, video_ms=8000)
        ]
    elif fault == "raw_death":
        nf[110]["players"][0]["life_state"] = "dead"
    elif fault == "unknown":
        fs[74]["players"][0]["life_state"] = "unknown"
    elif fault == "guide_death":
        fs[80]["players"][1]["life_state"] = "dead"
    elif fault == "verified":
        nf[20]["players"][0]["provenance"] = dict(human_confirmed=True)
    elif fault in ("life_change", "different_native_segment"):
        _drop(raw, route)
        frames = nf if fault == "different_native_segment" else fs
        for i in (33, 39):
            frames[i]["players"][0]["life_segment_id"] = i
    elif fault == "tick_cut":
        ticks[58]["cut"] = True
    elif fault == "cut":
        fs[60]["cut"] = True
    elif fault == "replay":
        nf[45]["broadcast_replay"] = True
    elif fault == "duplicate":
        ticks[1]["detections"][0]["detection_id"] = "p-0"
    elif fault == "native_observed":
        nf[85]["players"][0]["position"] = [31, 25]
    elif fault == "position":
        fs[80]["players"][0]["position"] = [30, 30]
    elif fault == "no_pair":
        for f in fs[2:6]:
            f["players"][0]["observation_ids"] = []
    elif fault == "shared_denied":
        ticks[3]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "no_exit":
        ticks[169]["detections"][0]["visual_identity_scores"] = {}
    elif fault == "no_entry":
        ticks[1]["detections"][1]["visual_identity_scores"] = {}
    elif fault == "third_player":
        fs[66]["players"][2]["position"] = [23, 31]
    elif fault == "raw_shape":
        nf[103]["players"].pop()
    elif fault == "blocked_guide":
        for tick in ticks[70:92]:
            tick["detections"][0]["suppressed_uids"] = ["g"]
    elif fault == "guide_jump":
        _drop(raw, route)
        fs[37]["players"][1]["position"] = [45, 63]
    elif fault == "bad_team":
        ticks[0]["detections"][0]["visual_team_uid"] = "B"
    elif fault == "weak_ally":
        for tick in ticks[6:30]:
            tick["detections"][2]["visual_identity_scores"] = {}
    elif fault == "pov":
        ticks[84]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "conflict":
        ticks[60]["detections"].append(
            dict(
                ticks[60]["detections"][0],
                detection_id="other",
                visual_identity_scores={"p": 0.95},
            )
        )
    elif fault in ("drop_too_long", "solo_cut", "unsynced", "hidden_replay"):
        _drop(raw, route)
        if fault == "drop_too_long":
            for group in (fs, nf, ticks):
                group[34].update(view_valid=False)
        elif fault == "solo_cut":
            for group in (fs, nf, ticks):
                group[35]["validity"] = {}
        elif fault == "unsynced":
            nf[36]["validity"] = {}
        else:
            nf[36]["broadcast_replay"] = True
    elif fault == "gap_claim":
        fs[87]["players"][0]["observation_ids"] = ["g-87"]
    elif fault == "time_jump":
        for group in (fs, nf, ticks):
            for f in group[66:]:
                f["video_ms"] += 1500
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "guide_break":
        fs[66]["players"][1]["break_before"] = True
    elif fault == "boundary":
        fs[66]["players"][0]["boundary_reason"] = "teleport"
    assert not rule.proposals(raw, route, src)


@pytest.mark.parametrize("upper", [True, False])
def test_offset_from_valid_positions_can_leave_the_map(upper):
    raw, route, src = _scene()
    for i, tick in enumerate(raw["observations"]):
        y = 97 + min(2.95, max(0, i - 5) * 0.3)
        for f in (raw["frames"][i], route["frames"][i]):
            target, guide = f["players"][:2]
            guide["position"][1] = y if upper else 100 - y
            if target["position"]:
                z = 98.4 if 2 <= i <= 5 else 99
                target["position"][1] = z if upper else 100 - z
        for d in tick["detections"]:
            if d["detection_id"].startswith("g-"):
                d["center_plot"][1] = y if upper else 100 - y
            elif d["detection_id"].startswith("p-"):
                d["center_plot"][1] = 99 if upper else 1
    assert not rule.proposals(raw, route, src)


def test_missing_guide_rejected_before_comparing_other_teammates():
    raw, route, src = _scene()
    for fs in (raw["frames"], route["frames"]):
        fs[90]["players"][1].update(
            position=None, observation_ids=[], identity_status="unassigned", method=None
        )
    raw["observations"][90]["detections"].pop(0)
    _, rows, times, _, _ = rule._grid(raw, route, src)
    assert not rule._visible_team(
        rows, times, list(range(len(rows))), "hijg", "g", rule.portrait_evidence(raw)
    )
    assert not rule.proposals(raw, route, src)
