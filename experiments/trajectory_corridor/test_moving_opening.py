"""Moving stacks need earlier arbitration, physical bounds and independent readings."""

from copy import deepcopy

import numpy as np
import pytest
from src.vod_enrichment.trajectory_route_surface import Surface

from . import moving_opening as rule
from .physical_paths import _bad


@pytest.fixture
def scene(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    roster = [
        dict(player_uid=q, team_uid="B", agent=a)
        for q, a in zip("ulgro", ("omen", "jett", "sage", "cypher", "fade"))
    ]
    fs, nf, ticks = [], [], []
    for i in range(248):
        stamp = dict(video_ms=i * 50, round_uid="round", view_valid=True)
        players, ds = [], []
        x = 20 + i * 0.05
        positions = {
            "u": [34, 30],
            "l": [x + 3 + max(0, i - 220) * 0.26, 30],
            "g": [x, 30],
            "r": [x - min(2.5, max(0, 42 - i, i - 180)), 30],
            "o": [10, 45],
        }
        for q, xy in positions.items():
            oid = f"{q}-{i}"
            p = dict(
                player_uid=q,
                life_state="alive",
                position=None,
                identity_status="unassigned",
                observation_ids=[],
            )
            if q == "u" and i < 240:
                p.update(method="unsupported_identity_prior")
            elif q == "u" and i < 243:
                p.update(
                    method="v2_last_or_next_location",
                    position=xy,
                    position_source="prior_only",
                    identity_status="ambiguous",
                )
            else:
                p.update(
                    method="v2_track_assignment",
                    position_source="observed",
                    position=xy,
                    identity_status="assigned",
                    observation_ids=[oid],
                )
                ds.append(
                    dict(
                        detection_id=oid,
                        center_plot=xy,
                        visual_team_uid="B",
                        visual_identity_scores={q: 0.94},
                        detector_score=0.9,
                    )
                )
            players.append(p)
        if i in (100, 102, 104, 106, 108, 220, 223, 226):
            ds.append(
                dict(
                    detection_id=f"contact-{i}",
                    center_plot=[x + 1.5, 30],
                    visual_team_uid="B",
                    visual_identity_scores={"u": 0.15},
                    detector_score=0.83,
                )
            )
        fs.append(dict(stamp, players=players))
        nf.append(deepcopy(fs[-1]))
        ticks.append(dict(stamp, detections=ds))
    prov = dict(matched_replay_positions_used=False, media_sha256="hash")
    raw = dict(
        map_uid="m", roster=roster, frames=nf, observations=ticks, provenance=prov
    )
    route = dict(map_uid="m", roster=roster, frames=fs, provenance=dict(upstream=prov))
    source = dict(map_id="m", map_name="ascent", media_sha256="hash")
    previous = dict(
        accepted=[
            dict(p, rule="weak_observation")
            for p in rule.weak.proposals(raw, route, source)
        ]
    )
    assert len(previous["accepted"]) == 1
    return raw, route, source, previous, surface


def test_fill_only_unreserved_slots_with_safe_joins(scene):
    raw, route, source, previous, surface = scene
    before = deepcopy((raw, route, previous))
    (w,) = rule.proposals(raw, route, source, previous=previous)
    assert before == (raw, route, previous)
    assert w["player_uid"] == "u" and w["guide"] == "g"
    path = {p["video_ms"]: p["position"] for p in w["points"]}
    known = {p["video_ms"]: p["position"] for p in previous["accepted"][0]["points"]}
    assert not path.keys() & known.keys()
    path.update(known)
    assert sorted(path) == list(range(0, 12000, 50))
    path[12000] = [34, 30]
    assert not _bad(surface, sorted(path), [path[t] for t in sorted(path)])


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "rejected",
        "other_rule",
        "truncated",
        "shift",
        "cross_end",
        "duplicate",
        "wrong_end",
        "wrong_start",
        "wrong_reason",
        "different",
        "reserved",
        "bind",
        "partial",
        "duplicate_agent",
        "cut",
        "raw_cut",
        "tick_cut",
        "replay",
        "relocation",
        "possible",
        "death",
        "guide_death",
        "raw_life",
        "segment",
        "teleport",
        "occupied",
        "claimed",
        "weak_exit",
        "late_claim",
        "late_vote",
        "suppressed",
        "lost_member",
        "split",
        "wall",
        "no_surface",
        "jump",
        "inconsistent",
        "third_claim",
        "boundary",
    ],
)
def test_reject_unverified_motion(scene, fault, monkeypatch):
    raw, route, source, previous, surface = scene
    fs, nf, ticks = route["frames"], raw["frames"], raw["observations"]
    w = previous["accepted"][0]
    points = w["points"]
    if fault == "missing":
        previous = None
    elif fault == "rejected":
        previous = dict(accepted=[], conflicts=[w])
    elif fault == "other_rule":
        w["rule"] = "other"
    elif fault == "truncated":
        points.pop()
    elif fault == "shift":
        points[0]["video_ms"] += 1
    elif fault == "cross_end":
        points.append(dict(video_ms=12000, position=[30, 30]))
    elif fault == "duplicate":
        points.insert(0, points[0])
    elif fault == "wrong_end":
        w["end_ms"] += 50
    elif fault == "wrong_start":
        w["start_ms"] -= 50
    elif fault == "wrong_reason":
        w["reason"] = "other"
    elif fault == "different":
        points[1]["position"] = [30, 30]
    elif fault == "reserved":
        previous["accepted"].append(
            dict(w, points=[dict(video_ms=10, position=[30, 30])])
        )
    elif fault == "bind":
        source["map_name"] = "bind"
    elif fault == "partial":
        raw["minimap_team_uid"] = "B"
    elif fault == "duplicate_agent":
        raw["roster"][1]["agent"] = "OMEN"
    elif fault == "cut":
        fs[54]["cut"] = True
    elif fault == "raw_cut":
        nf[130]["cut"] = True
    elif fault == "tick_cut":
        ticks[155]["cut"] = True
    elif fault == "replay":
        ticks[48]["validity"] = dict(broadcast_replay=True)
    elif fault in ("relocation", "possible"):
        raw[("possible_" if fault == "possible" else "") + "visual_relocations"] = [
            dict(player_uid="u", video_ms=12200, previous_video_ms=11000)
        ]
    elif fault == "death":
        fs[94]["players"][0]["life_state"] = "dead"
    elif fault == "guide_death":
        fs[233]["players"][2]["life_state"] = "dead"
    elif fault == "raw_life":
        nf[45]["players"][0]["life_state"] = "dead"
    elif fault == "segment":
        nf[48]["players"][0]["life_segment_id"] = 1
        nf[51]["players"][0]["life_segment_id"] = 2
    elif fault == "teleport":
        nf[44]["players"][0]["method"] = "native_teleport_occluded"
    elif fault == "occupied":
        fs[12]["players"][0]["position"] = [9, 9]
    elif fault == "claimed":
        nf[105]["players"][0]["observation_ids"] = ["o-105"]
    elif fault == "weak_exit":
        for i in range(243, 248):
            ticks[i]["detections"][0]["visual_identity_scores"] = {"u": 0.05}
    elif fault == "late_claim":
        nf[223]["players"][1]["observation_ids"] = ["contact-223"]
    elif fault == "late_vote":
        ticks[226]["detections"][-1]["visual_identity_scores"]["o"] = 0.14
    elif fault == "suppressed":
        ticks[223]["detections"][-1]["shared_uids"] = ["o"]
    elif fault == "lost_member":
        fs[100]["players"][3]["position"] = None
    elif fault == "split":
        for i in range(221, 240):
            fs[i]["players"][1]["position"] = [20 + i * 0.05 + 3, 30]
    elif fault == "wall":
        surface.walk[:, :] = 0
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "jump":
        fs[240]["players"][0]["position"] = [65, 70]
    elif fault == "inconsistent":
        nf[150]["players"][2]["position"] = [34, 12]
    elif fault == "third_claim":
        nf[245]["players"][1]["observation_ids"] = ["u-245"]
    elif fault == "boundary":
        nf[143]["players"][2]["boundary_reason"] = "cut"
    else:
        raise AssertionError(fault)
    assert not rule.proposals(raw, route, source, previous=previous)


@pytest.mark.parametrize(
    "fault",
    [
        "far_duplicate",
        "on_map",
        "weak_held",
        "group_lost",
        "native_exit",
        "off_grid",
        "raw_owner",
    ],
)
def test_ambiguous_or_conflicting_evidence(scene, fault):
    raw, route, source, previous, surface = scene
    ticks = raw["observations"]
    if fault in ("far_duplicate", "on_map"):
        surface.walk[155:, 155:] = 0
        for i in (60, 70):
            ticks[i]["detections"].append(
                dict(
                    detection_id=f"stray-{i}",
                    center_plot=[90, 90] if fault == "far_duplicate" else [24, 57],
                    detector_score=0.59,
                    visual_team_uid="B",
                    visual_identity_scores={"u": 0.21},
                )
            )
    elif fault == "weak_held":
        route["frames"][240]["players"][0]["identity_status"] = "assigned"
    elif fault == "group_lost":
        for i in range(45, 70):
            for d in ticks[i]["detections"]:
                if d["detection_id"][0] in "gr":
                    d["detector_score"] = 0.1
    elif fault == "native_exit":
        raw["frames"][241]["players"][0]["position"] = [67, 50]
    elif fault == "off_grid":
        previous["accepted"][0]["points"][2]["video_ms"] = 18000
    elif fault == "raw_owner":
        raw["frames"][106]["players"][1]["observation_ids"] = ["contact-106"]
    assert not rule.proposals(raw, route, source, previous=previous)


@pytest.mark.parametrize("fault", ["suppressed", "conflict", "rejected", "other_owner"])
def test_vetoes_also_apply_to_positions_used_in_the_median(scene, fault):
    raw, route, source, previous, _ = scene
    lead = next(p for p in route["frames"][70]["players"] if p["player_uid"] == "l")
    if fault == "suppressed":
        for tick in raw["observations"][50:180]:
            tick["detections"][0]["suppressed_uids"] = ["l"]
            tick["detections"][1]["suppressed_uids"] = ["g"]
    elif fault == "conflict":
        lead["identity_conflict"] = True
    elif fault == "rejected":
        lead["rejected_observation_ids"] = ["denied"]
    else:
        other = next(p for p in raw["frames"][70]["players"] if p["player_uid"] == "g")
        other["observation_ids"] = list(lead["observation_ids"])
    assert not rule.proposals(raw, route, source, previous=previous)
