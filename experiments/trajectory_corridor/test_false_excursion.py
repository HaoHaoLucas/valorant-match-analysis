"""Reject a false portrait cluster only with independent local support."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import false_excursion as rule


def _detection(name, uid, xy):
    return dict(
        detection_id=name,
        center_plot=xy,
        visual_team_uid="home",
        detector_score=0.9,
        visual_identity_scores={uid: 0.95},
    )


def scene(monkeypatch, *, outside=True, cut=False, gap=False, agent="sage"):
    alpha = np.full((201, 201), 255, np.uint8)
    if outside:
        alpha[60:100, 115:135] = 0
    surface = Surface(alpha)
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    roster = [
        dict(player_uid="p", team_uid="home", agent=agent),
        dict(player_uid="g", team_uid="home", agent="omen"),
    ]
    frames, ticks = [], []
    for i in range(29):
        meta = dict(round_uid="r", video_ms=i * 100, view_valid=True)
        if cut and i == 25:
            meta.update(view_valid=False, validity=dict(cut=True))
        players, ds = [], []
        for uid in ("p", "g"):
            xy = [10 + 0.1 * i, 40 if uid == "p" else 41]
            if uid == "p" and 5 <= i <= 24:
                xy = [62, 40]
            p = dict(
                player_uid=uid, life_state="alive", position=xy, observation_ids=[]
            )
            players.append(p)
            if not meta["view_valid"]:
                p.update(position=None, method="invalid")
                continue
            if uid == "p" and (1 <= i <= 4 or 11 <= i <= 24):
                if gap and 2 <= i <= 4:
                    p.update(
                        position=None,
                        method="unsupported_identity_prior",
                        identity_status="unassigned",
                    )
                else:
                    p.update(
                        position=[10, 40] if i <= 4 else xy,
                        method="v2_last_or_next_location",
                        position_source="prior_only",
                        identity_status="ambiguous",
                    )
                continue
            d = _detection(f"{uid}-{i}", uid, xy)
            ds.append(d)
            p.update(
                method="v2_track_assignment",
                position_source="observed",
                identity_status="assigned",
                observation_ids=[d["detection_id"]],
            )
        if i in (3, 5, 6, 7, 8, 9, 10, 17, 21, 23):
            ds.append(_detection(f"local-{i}", "p", [10 + 0.1 * i, 40]))
        ticks.append(dict(meta, detections=ds))
        frames.append(dict(meta, players=players))
    origin = dict(matched_replay_positions_used=False, media_sha256="sha")
    raw = dict(
        roster=roster,
        frames=deepcopy(frames),
        observations=ticks,
        map_uid="m",
        provenance=origin,
    )
    route = dict(
        roster=roster, frames=frames, map_uid="m", provenance=dict(upstream=origin)
    )
    return (
        raw,
        route,
        dict(media_sha256="sha", map_name="haven", map_id="m", roster=roster),
    )


@pytest.mark.parametrize(
    "options",
    [{}, {"outside": False}, {"cut": True}, {"gap": True}, {"agent": "chamber"}],
)
def test_replace_unreachable_cluster_and_its_prior(monkeypatch, options):
    args = scene(monkeypatch, **options)
    old = deepcopy(args)
    (w,) = rule.proposals(*args)
    assert args == old
    assert w["guide"] == "g" and w["player_uid"] == "p"
    start = 200 if options.get("gap") else 500
    pts = w["points"]
    assert [p["video_ms"] for p in pts] == list(range(start, 2500, 100))
    assert all(9 <= p["position"][0] <= 13 for p in pts)
    assert all(
        dist(a["position"], b["position"]) <= 0.8 + 1e-8 for a, b in pairwise(pts)
    )


@pytest.mark.parametrize(
    "fault",
    [
        "pov",
        "raw_protected",
        "review",
        "raw_life",
        "raw_cut",
        "guide_cut",
        "death",
        "relocation",
        "suppressed",
        "guide_missing",
        "wrong_team",
        "nonlive",
        "no_target",
        "no_anchor",
        "slot_taken",
        "moving_prior",
        "bind",
        "team_camera",
        "teleport_occluded",
        "camera",
        "teleport",
        "late_teleport",
        "no_surface",
        "duplicate",
        "insufficient_local",
        "break_life",
    ],
)
def test_require_independent_evidence_and_unchanged_segment(monkeypatch, fault):
    raw, route, source = scene(
        monkeypatch,
        outside=fault not in ("teleport", "camera", "insufficient_local"),
        cut=fault in ("camera", "late_teleport"),
        agent="chamber" if fault in ("teleport", "late_teleport") else "sage",
    )
    fs = route["frames"]
    originals = raw["frames"]
    ticks = raw["observations"]
    if fault == "pov":
        ticks[14]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "raw_protected":
        originals[10]["players"][1]["verified_displacement"] = True
    elif fault == "review":
        fs[9]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "raw_life":
        originals[9]["players"][0]["life_state"] = "unknown"
    elif fault == "raw_cut":
        originals[6]["cut"] = True
    elif fault == "guide_cut":
        fs[15]["players"][1]["break_before"] = True
    elif fault == "death":
        fs[12]["players"][0]["life_state"] = "dead"
    elif fault == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="g", previous_video_ms=2400, video_ms=2600)
        ]
    elif fault == "suppressed":
        ticks[6]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "guide_missing":
        for f in fs[6:12]:
            f["players"][1]["observation_ids"] = []
    elif fault == "wrong_team":
        for tick in ticks:
            for d in tick["detections"]:
                if d["detection_id"].startswith("local-"):
                    d["visual_team_uid"] = "away"
    elif fault == "nonlive":
        ticks[8]["broadcast_replay"] = True
    elif fault == "no_target":
        for tick in ticks:
            tick["detections"] = [
                d
                for d in tick["detections"]
                if not d["detection_id"].startswith("local-")
            ]
    elif fault == "no_anchor":
        fs[25]["players"][0]["observation_ids"] = []
    elif fault == "slot_taken":
        originals[7]["players"][1]["observation_ids"] = ["p-7"]
    elif fault == "moving_prior":
        fs[18]["players"][0]["position"] = [50, 40]
    elif fault == "bind":
        source["map_name"] = "Bind"
    elif fault == "team_camera":
        raw["minimap_team_uid"] = "home"
    elif fault == "teleport_occluded":
        fs[24]["players"][0]["method"] = "native_teleport_occluded"
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "duplicate":
        ticks[5]["detections"].append(_detection("other", "p", [10, 40]))
    elif fault == "insufficient_local":
        for tick in ticks[5:9]:
            tick["detections"].pop()
    elif fault == "break_life":
        for i, f in enumerate(fs):
            f["players"][0]["life_segment_id"] = int(i >= 10)
    assert rule.proposals(raw, route, source) == []


def test_final_guide_detection_cannot_be_suppressed(monkeypatch):
    raw, rt, s = scene(monkeypatch, cut=True)
    raw["observations"][24]["detections"][0]["suppressed_uids"] = ["g"]
    assert not rule.proposals(raw, rt, s)


def test_native_assignment_cannot_be_covered_by_a_stale_prior(monkeypatch):
    raw, rt, s = scene(monkeypatch)
    raw["observations"][14]["detections"].append(_detection("confirmed", "p", [32, 22]))
    raw["frames"][14]["players"][0].update(
        position=[32, 22],
        position_source="observed",
        identity_status="assigned",
        observation_ids=["confirmed"],
    )
    assert not rule.proposals(raw, rt, s)


@pytest.mark.parametrize("field", ["identity_conflict", "rejected_observation_ids"])
def test_conflicted_guide_is_not_evidence(monkeypatch, field):
    raw, rt, s = scene(monkeypatch)
    raw["frames"][7]["players"][1][field] = ["g-7"]
    assert not rule.proposals(raw, rt, s)
