"""Ambiguous positions may change. Owners, boundaries and reviews stay fixed."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import group_motion as rule
from .recovery_review import extend_review


@pytest.fixture(autouse=True)
def floor(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    return surface


def _det(oid, u, xy):
    return dict(
        detection_id=oid,
        center_plot=xy,
        visual_team_uid="A",
        detector_score=0.9,
        visual_identity_scores={u: 0.9},
    )


def _scene(*, isolated=False, tips=(0, 10)):
    roster = [
        dict(player_uid=u, team_uid="A", agent=agent, name=u)
        for u, agent in zip(
            "uvght", ("raze", "fade", "sova", "skye", "neon"), strict=True
        )
    ]
    frames = []
    native = []
    ticks = []
    rect = [10, 10, 300, 300]
    count = 47 if isolated else 11
    for i in range(count):
        stamp = dict(
            video_ms=i * 100 + (10 if i % 2 else 0),
            round_uid="round",
            view_valid=not isolated or 0 < i < count - 1,
        )
        players = []
        dets = []
        for who, xy in zip(
            roster,
            ([29 + i / 5, 40], [25, 45], [30, 42], [33, 42], [60, 60]),
            strict=True,
        ):
            u = who["player_uid"]
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position=None,
                position_source=None,
                identity_status="unassigned",
                observation_ids=[],
            )
            if u not in ("uv" if isolated else "u") or (not isolated and i in tips):
                oid = f"{u}{i}"
                p.update(
                    method="v2_track_assignment",
                    position_source="observed",
                    identity_status="assigned",
                    position=xy,
                    observation_ids=[oid],
                )
                dets.append(_det(oid, u, xy))
            players.append(p)
        native.append(dict(stamp, players=deepcopy(players)))
        if isolated:
            for p in players[:2]:
                p["break_before"] = True
            dets.append(_det(f"extra{i}", "g", [31.5, 42]))
        elif i not in tips:
            players[0].update(
                method="v2_visible_team_group",
                position_source="group_shared",
                identity_status="ambiguous",
                position=[30, 42],
                identity_candidates=["u", "g"],
                support_ids=[f"u{q}" for q in tips],
                observation_ids=[f"g{i}"],
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, roi_px=rect, detections=dets))
    provenance = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        frames=native,
        observations=ticks,
        roster=roster,
        map_uid="map",
        avatar_diameter_px=12,
        provenance=provenance,
    )
    route = dict(
        frames=frames,
        roster=roster,
        map_uid="map",
        provenance=dict(upstream=provenance),
    )
    source = dict(
        map_id="map",
        map_name="haven",
        media_sha256="media",
        avatar_diameter_px=12,
        registration=dict(rect=rect),
    )
    return raw, route, source


def _plans(scene, accepted=(), conflicts=()):
    return rule.proposals(*scene, previous=dict(accepted=accepted, conflicts=conflicts))


def test_isolated_group_guide_cannot_also_receive_a_transition():
    raw, route, _ = scene = _scene(isolated=True)
    for i in range(20, 25):
        raw_guide = raw["frames"][i]["players"][2]
        assert raw_guide["player_uid"] == "g"
        raw_guide.update(
            position=None,
            position_source=None,
            identity_status="unassigned",
            observation_ids=[],
        )
        tick = raw["observations"][i]
        tick["detections"] = [
            d for d in tick["detections"] if d["detection_id"] != f"g{i}"
        ]
        route["frames"][i]["players"][2].update(
            position=[33, 42],
            position_source="group_shared",
            identity_status="ambiguous",
            method="v2_visible_team_group",
            identity_candidates=["g", "h"],
            observation_ids=[f"h{i}"],
            support_ids=["g19", "g25"],
        )
    plans = _plans(scene)
    assert sorted(p["player_uid"] for p in plans) == ["u", "v"]
    assert all(p["guide_uids"] == ["g", "h"] for p in plans)


@pytest.mark.parametrize("tips", [(0, 10), (10,), (0,)])
def test_native_time_and_both_endpoints_remain_fixed(tips):
    scene = _scene(tips=tips)
    before = deepcopy(scene)
    (plan,) = _plans(scene)
    assert scene == before
    assert plan["reason"] == "group_transition" and plan["player_uid"] == "u"
    assert plan["anchor_ms"] == [100 * i for i in tips]
    assert plan["guide_uids"] == ["g"] and plan["guide_votes"] == 11 - len(tips)
    assert (
        plan["position_source"] == "group_estimate"
        and not plan["individual_identity_confirmed"]
    )
    assert (
        plan["identity_status"] == "ambiguous"
        and plan["uncertainty"]["radius_percent"] > 4
    )
    assert [p["video_ms"] for p in plan["points"]] == [
        f["video_ms"] for f in scene[1]["frames"][1:-1]
    ]
    assert all(set(p) == {"video_ms", "position"} for p in plan["points"])
    xy = [
        scene[1]["frames"][0]["players"][0]["position"],
        *(p["position"] for p in plan["points"]),
        scene[1]["frames"][-1]["players"][0]["position"],
    ]
    assert np.allclose(xy[1], np.add(xy[0], 0.11 * np.subtract(xy[-1], xy[0])))
    assert all(
        dist(a, b) <= 0.008 * (v["video_ms"] - u["video_ms"])
        for (a, b), (u, v) in zip(
            pairwise(xy), pairwise(scene[1]["frames"]), strict=True
        )
    )


def test_borrowed_interpolation_must_cite_both_neighbors():
    scene = _scene()
    del scene[0]["observations"][5]
    p = scene[1]["frames"][5]["players"][0]
    p.update(
        position_source="interpolated", observation_ids=[], support_ids=["g4", "g6"]
    )
    for stream in scene[:2]:
        stream["frames"][5]["players"][2].update(
            observation_ids=[], position_source="interpolated"
        )
    assert _plans(scene)
    p["support_ids"] = ["g4", "u10"]
    assert not _plans(scene)


def test_shared_missing_group_has_one_uncertain_location_and_no_new_owner():
    scene = _scene(isolated=True)
    before = deepcopy(scene)
    plans = _plans(scene)
    assert scene == before
    assert [q["player_uid"] for q in plans] == ["u", "v"]
    assert plans[0]["points"] == plans[1]["points"]
    for q in plans:
        assert q["reason"] == "isolated_group"
        assert q["group_members"] == ["u", "v"] and q["guide_uids"] == ["g", "h"]
        assert len(q["witness_ms"]) == q["group_ticks"] == 45
        assert (
            not q["individual_identity_confirmed"]
            and q["identity_status"] == "ambiguous"
        )
        assert len(q["points"]) == 45 and all(
            set(p) == {"video_ms", "position"} for p in q["points"]
        )
        assert all(np.allclose(p["position"], [31.5, 42]) for p in q["points"])
    assert (
        extend_review(scene[1], dict(accepted=[], conflicts=[]), plans)["accepted"]
        == plans
    )


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "field",
    [
        "cut",
        "replay",
        "boundary",
        "life",
        "dead",
        "confirmed",
        "relocated",
        "conflict",
        "candidate",
        "other_owner",
    ],
)
def test_no_evidence_across_life_shot_or_ownership_boundaries(isolated, side, field):
    scene = _scene(isolated=isolated)
    i = 22 if isolated else 5
    f = scene[side]["frames"][i]
    p = f["players"][0]
    if field == "cut":
        f["cut"] = True
    elif field == "replay":
        f["broadcast_replay"] = True
    elif field == "boundary":
        p["boundary_reason"] = "reset"
    elif field == "life":
        p["life_segment_id"] = 2
    elif field == "dead":
        p["life_state"] = "dead"
    elif field == "confirmed":
        p["provenance"] = dict(human_confirmed=True)
    elif field == "relocated":
        p["verified_displacement"] = True
    elif field == "conflict":
        p["identity_conflict"] = True
    elif field == "candidate":
        p["position_candidates"] = [[35, 40]]
    elif field == "other_owner":
        p["observation_ids"] = ["other"]
    assert not _plans(scene)


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("who", ["u", "g"])
@pytest.mark.parametrize("tier", ["accepted", "conflicts"])
def test_prior_review_and_prior_conflict_are_immutable(isolated, who, tier):
    scene = _scene(isolated=isolated)
    prior = dict(player_uid=who, points=[dict(video_ms=400, position=[30, 40])])
    assert not _plans(scene, **{tier: [prior]})


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "blocked",
        "pov",
        "timer",
        "duplicate",
        "layout",
        "relocation",
        "raw_break",
        "segment",
    ],
)
def test_detector_only_vetoes(isolated, field):
    scene = _scene(isolated=isolated)
    raw = scene[0]
    i = 22 if isolated else 5
    q = raw["observations"][i]
    if field == "blocked":
        q["cut"] = True
    elif field == "pov":
        q["detections"][0]["named_pov_evidence"] = {"player_uid": "u"}
    elif field == "timer":
        q["broadcast_replay"] = True
    elif field == "duplicate":
        q["detections"].append(deepcopy(q["detections"][1]))
    elif field == "layout":
        q["roi_px"] = [1, 1, 100, 100]
    elif field == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="u", video_ms=q["video_ms"])
        ]
    elif field == "raw_break":
        raw["frames"][i]["players"][0]["break_before"] = True
    elif field == "segment":
        q["segment_id"] = 2
    assert not _plans(scene)


@pytest.mark.parametrize(
    "field",
    [
        "owner",
        "guide",
        "unassigned",
        "ambiguous",
        "support",
        "competing",
        "same_team",
        "multiple",
        "no_guide",
        "weak_endpoint",
        "prior",
    ],
)
def test_only_single_owner_and_self_supported_transitions(field):
    raw, route, source = scene = _scene()
    people = route["frames"][5]["players"]
    if field == "owner":
        raw["frames"][5]["players"][1]["observation_ids"] = ["g5"]
    elif field == "guide":
        raw["frames"][5]["players"][2]["observation_ids"] = ["v5"]
    elif field == "unassigned":
        route["frames"][0]["players"][0]["identity_status"] = "ambiguous"
    elif field == "ambiguous":
        people[0]["identity_candidates"].append("v")
    elif field == "support":
        people[0]["support_ids"].append("u15")
    elif field == "competing":
        raw["observations"][5]["detections"].append(_det("competitor", "u", [55, 30]))
    elif field == "same_team":
        raw["roster"][2]["team_uid"] = "B"
    elif field == "multiple":
        people[1]["observation_ids"] = ["g5"]
    elif field == "no_guide":
        for tick in raw["observations"]:
            for det in tick["detections"]:
                if det["detection_id"].startswith("g"):
                    det["visual_identity_scores"] = {"v": 0.95}
    elif field == "weak_endpoint":
        raw["observations"][0]["detections"][0]["visual_identity_scores"] = {"u": 0.2}
    elif field == "prior":
        people[0]["position_source"] = "prior_only"
    assert not _plans(scene)


@pytest.mark.parametrize(
    "field",
    [
        "no_extra",
        "held",
        "split",
        "other",
        "individual",
        "missing",
        "no_boundary",
        "far",
        "guide_break",
        "duplicate_center",
        "prior_guide",
    ],
)
def test_isolated_group_requires_independent_compact_uncontested_evidence(field):
    raw, route, source = scene = _scene(isolated=True)
    if field == "no_extra":
        for tick in raw["observations"]:
            tick["detections"].pop()
    elif field == "held":
        route["frames"][1]["players"][3]["support_ids"] = [
            f"extra{i}" for i in range(47)
        ]
    elif field == "split":
        for frame in route["frames"]:
            frame["players"][3]["position"] = [40, 42]
    elif field == "other":
        for i, tick in enumerate(raw["observations"]):
            tick["detections"].append(_det(f"spare{i}", "g", [12, 12]))
    elif field == "individual":
        raw["observations"][22]["detections"][-1]["visual_identity_scores"] = {
            "u": 0.95
        }
    elif field == "missing":
        route["frames"][22]["players"][2]["position"] = None
    elif field == "no_boundary":
        route["frames"][0]["view_valid"] = True
    elif field == "far":
        for frame in route["frames"]:
            frame["players"][-1]["position"] = [32, 42]
    elif field == "guide_break":
        route["frames"][22]["players"][3]["break_before"] = True
    elif field == "duplicate_center":
        for tick in raw["observations"]:
            tick["detections"][-1]["center_plot"] = [30, 42]
    elif field == "prior_guide":
        for frame in raw["frames"]:
            frame["players"][2]["observation_ids"] = ["different"]
    assert not _plans(scene)


@pytest.mark.parametrize("isolated", [False, True])
def test_registered_surface_and_full_observer_only(floor, isolated):
    scene = _scene(isolated=isolated)
    scene[2]["map_name"] = "bind"
    assert not _plans(scene)
    scene[2]["map_name"] = "haven"
    scene[0]["minimap_team_uid"] = "A"
    assert not _plans(scene)
    scene[0]["minimap_team_uid"] = None
    floor.walk[:] = False
    assert not _plans(scene)


def test_disputed_source_tick_cannot_supply_group_evidence():
    scene = _scene(isolated=True)
    scene[0]["frames"][22]["players"][2]["observation_ids"] = ["different"]
    plans = _plans(scene)
    assert len(plans) == 2
    assert all(2200 not in w["witness_ms"] for w in plans)
    assert plans[0]["points"][0]["position"] is not plans[1]["points"][0]["position"]


def test_prior_evidence_cannot_be_reused():
    scene = _scene()
    prior = dict(
        player_uid="t",
        evidence_ids=["g4"],
        points=[dict(video_ms=400, position=[60, 60])],
    )
    assert not _plans(scene, accepted=[prior])


def test_no_change_to_feasible_copy():
    scene = _scene()
    for side in scene[:2]:
        for i in (0, 10):
            side["frames"][i]["players"][0]["position"] = [30, 41.4]
    for tick in (scene[0]["observations"][0], scene[0]["observations"][-1]):
        tick["detections"][0]["center_plot"] = [30, 41.4]
    assert not _plans(scene)


def _weak_exit():
    scene = _scene()
    tick = scene[0]["observations"][-1]
    next_tick = deepcopy(tick)
    next_tick["video_ms"] = 1100
    for d in next_tick["detections"]:
        d["detection_id"] = d["detection_id"] + "b"
    scene[0]["observations"].append(next_tick)
    for stream in scene[:2]:
        frame = deepcopy(stream["frames"][-1])
        frame["video_ms"] = 1100
        for p in frame["players"]:
            p["observation_ids"] = [p["observation_ids"][0] + "b"]
        stream["frames"].append(frame)
    tick["detections"][0]["visual_identity_scores"] = {"u": 0.1}
    return scene


@pytest.mark.parametrize("fault", ["review", "displaced", "dead", "conflict", "orphan"])
def test_extra_confirmation_must_be_independent_and_continuous(fault):
    scene = _weak_exit()
    (plan,) = _plans(scene)
    assert plan["anchor_ms"] == [0, 1000] and plan["witness_ms"] == [0, 1100]
    accepted = []
    if fault == "review":
        accepted = [
            dict(player_uid="u", points=[dict(video_ms=1100, position=[30, 40])])
        ]
    elif fault == "displaced":
        scene[0]["visual_relocations"] = [dict(video_ms=1100, player_uid="u")]
    elif fault == "dead":
        scene[0]["frames"][-1]["players"][0]["life_state"] = "dead"
    elif fault == "conflict":
        scene[0]["frames"][-1]["players"][1]["observation_ids"] = ["u10b"]
    elif fault == "orphan":
        scene[0]["observations"][-1]["detections"][0]["detection_id"] = "other"
    assert not _plans(scene, accepted=accepted)


@pytest.mark.parametrize(
    "fault", ["mismatch", "no_layout", "tiny", "invalid", "color", "casualty", "shared"]
)
def test_unverified_layout_or_unsupported_detector(fault):
    raw, _, source = scene = _scene()
    guide = raw["observations"][5]["detections"][1]
    if fault == "mismatch":
        raw["avatar_diameter_px"] = 8
    elif fault == "no_layout":
        del source["registration"]
    elif fault == "tiny":
        raw["avatar_diameter_px"] = source["avatar_diameter_px"] = 1
    elif fault == "invalid":
        guide["detector_score"] = float("nan")
    elif fault == "color":
        guide["visual_team_uid"] = "B"
    elif fault == "casualty":
        guide["casualty_evidence"] = True
    elif fault == "shared":
        guide["shared_uids"] = ["g", "u"]
    assert not _plans(scene)


def test_preserve_existing_uncertainty_extent():
    scene = _scene()
    prior = scene[1]["frames"][5]["players"][0]
    prior["uncertainty"] = {"radius_percent": 7.5}
    (plan,) = _plans(scene)
    displacement = dist(prior["position"], plan["points"][4]["position"])
    assert plan["uncertainty"]["radius_percent"] >= 7.5 + displacement
