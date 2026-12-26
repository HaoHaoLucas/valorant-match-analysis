"""Only independent, unclaimed portrait evidence may refine a bracket."""

from copy import deepcopy
from itertools import pairwise
from math import dist, pi, sin

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import portrait_bridge as rule


@pytest.fixture(autouse=True)
def surface(monkeypatch):
    floor = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: floor)
    return floor


def _scene(*, twin=False, reverse=False):
    roster = [
        dict(player_uid=uid, name="duplicate", team_uid=team, agent=agent)
        for uid, team, agent in (
            ("x", "A", "raze"),
            ("y", "A", "skye"),
            ("z", "B", "raze"),
        )
    ]
    frames, ticks = [], []
    for i in range(21):
        stamp = dict(video_ms=100 * i, view_valid=True, round_uid="round")
        u = (20 - i if reverse else i) / 20
        xy = [30 + 6 * u, 40]
        players = []
        detections = []
        for actor in roster:
            uid = actor["player_uid"]
            p = dict(player_uid=uid, life_state="alive", life_segment_id=1)
            hidden = uid == "x" or (uid == "y" and twin)
            pos = xy if hidden else [60, 20 if uid == "y" else 70]
            if 0 < i < 20 and hidden:
                p.update(
                    method="v2_bracket",
                    position_source="interpolated",
                    position=pos,
                    identity_status="ambiguous",
                    support_ids=[uid + "0", uid + "20"],
                    observation_ids=[],
                )
            else:
                oid = uid + str(i)
                p.update(
                    method="v2_track_assignment",
                    position_source="observed",
                    position=pos,
                    identity_status="assigned",
                    observation_ids=[oid],
                )
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=pos,
                        detector_score=0.95,
                        visual_team_uid=actor["team_uid"],
                        visual_identity_scores={uid: 0.9},
                    )
                )
            players.append(p)
        if 0 < i < 20:
            scores = {"x": 0.85, "y": 0.05}
            if twin:
                scores = {"x": 0.35, "y": 0.25} if i < 10 else {"x": 0.25, "y": 0.35}
            detections.append(
                dict(
                    detection_id=f"free{i}",
                    center_plot=[xy[0], 40 + 2 * sin(pi * u)],
                    detector_score=0.9,
                    visual_team_uid="A",
                    visual_identity_scores=scores,
                )
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, detections=detections))
    provenance = dict(media_sha256="test", matched_replay_positions_used=False)
    raw = dict(
        roster=roster,
        frames=deepcopy(frames),
        observations=ticks,
        map_uid="m",
        provenance=provenance,
    )
    route = dict(
        roster=roster, frames=frames, map_uid="m", provenance=dict(upstream=provenance)
    )
    return raw, route, dict(map_id="m", map_name="haven", media_sha256="test")


def plans(*scene, accepted=()):
    return rule.proposals(*scene, previous=dict(accepted=accepted))


@pytest.mark.parametrize("reverse", [False, True])
def test_pinned_ends_and_no_identity_changes(reverse):
    scene = _scene(reverse=reverse)
    original = deepcopy(scene)
    (plan,) = plans(*scene)
    assert scene == original
    assert plan["player_uid"] == "x" and plan["anchor_ms"] == [0, 2000]
    points = plan["points"]
    assert [p["video_ms"] for p in points] == list(range(100, 2000, 100))
    assert all(set(p) == {"video_ms", "position"} for p in points)
    path = [
        scene[1]["frames"][0]["players"][0]["position"],
        *[p["position"] for p in points],
        scene[1]["frames"][-1]["players"][0]["position"],
    ]
    assert 40.5 < path[10][1] <= 41
    assert all(dist(a, b) <= 0.8 + 1e-8 for a, b in pairwise(path))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "field",
    [
        "break_before",
        "boundary_reason",
        "identity_conflict",
        "verified_life_return",
        "verified_displacement",
        "human_confirmed",
        "dead",
        "life_segment",
        "measured",
        "cut",
        "replay",
    ],
)
def test_protected_or_broken_timeline(side, field):
    scene = _scene()
    frame = scene[side]["frames"][10]
    p = frame["players"][0]
    if field == "human_confirmed":
        p["provenance"] = {field: True}
    elif field == "dead":
        p["life_state"] = "dead"
    elif field == "life_segment":
        p["life_segment_id"] = 2
    elif field == "measured":
        p["observation_ids"] = ["free10"]
    elif field == "cut":
        frame["cut"] = True
    elif field == "replay":
        frame["broadcast_replay"] = True
    else:
        p[field] = True
    assert not plans(*scene)


@pytest.mark.parametrize("t", [0, 1300, 2000])
def test_reserved_endpoint_or_interior(t):
    prev = dict(player_uid="x", points=[dict(video_ms=t, position=[50, 50])])
    assert not plans(*_scene(), accepted=[prev])


def test_anchor_must_own_the_actual_support():
    raw, rt, s = _scene()
    rt["frames"][8]["players"][0]["support_ids"] = ["x0", "y20"]
    assert not plans(raw, rt, s)
    raw, rt, s = _scene()
    raw["frames"][0]["players"][1]["observation_ids"] = ["x0"]
    assert not plans(raw, rt, s)


@pytest.mark.parametrize("side", [0, 1])
def test_other_players_do_not_lose_claims(side):
    scene = _scene()
    for i, f in enumerate(scene[side]["frames"][1:-1], 1):
        f["players"][1]["observation_ids"].append(f"free{i}")
    assert not plans(*scene)


def test_one_chain_cannot_support_two_simultaneous_targets():
    assert not plans(*_scene(twin=True))


@pytest.mark.parametrize(
    "reason",
    [
        "weak",
        "one_witness",
        "only_two",
        "opponent",
        "rival",
        "suppressed",
        "casualty",
        "too_far",
        "bad_score",
        "duplicate",
        "pov",
        "cut",
    ],
)
def test_cues_need_independent_identity_and_motion_evidence(reason):
    raw, rt, s = _scene()
    for i, tick in enumerate(raw["observations"][1:-1], 1):
        d = tick["detections"][-1]
        if reason == "weak":
            d["visual_identity_scores"] = {"x": 0.1}
        elif reason == "one_witness" and i != 5:
            d["visual_identity_scores"] = {"x": 0.02}
        elif reason == "only_two" and i not in (5, 10):
            tick["detections"].pop()
        elif reason == "opponent":
            d["visual_team_uid"] = "B"
        elif reason == "rival":
            d["visual_identity_scores"] = {"x": 0.25, "y": 0.7}
        elif reason == "suppressed":
            d["suppressed_uids"] = ["x"]
        elif reason == "casualty":
            d["casualty_evidence"] = {"player_uid": "x"}
        elif reason == "too_far":
            d["center_plot"] = [80, 80]
        elif reason == "bad_score":
            d["detector_score"] = 0.2
        elif reason == "duplicate":
            d["detection_id"] = "duplicate"
        elif reason == "pov" and i == 7:
            d["named_pov_evidence"] = {"player_uid": "x"}
        elif reason == "cut" and i == 9:
            tick["cut"] = True
    assert not plans(raw, rt, s)


def test_detour_must_stay_on_registered_artwork(surface):
    surface.walk[:, 66] = False
    assert not plans(*_scene())


def test_missing_artwork_and_invalid_capture(monkeypatch):
    monkeypatch.setattr(rule, "load", lambda *_: None)
    assert not plans(*_scene())
    raw, rt, s = _scene()
    s["media_sha256"] = "other"
    with pytest.raises(ValueError, match="Mismatched"):
        plans(raw, rt, s)


def test_relocation_is_a_barrier():
    raw, rt, s = _scene()
    raw["possible_visual_relocations"] = [
        dict(player_uid="x", video_ms=2100, previous_video_ms=1900)
    ]
    assert not plans(raw, rt, s)


@pytest.mark.parametrize("field", ["support_ids", "identity_support_ids"])
def test_another_actors_indirect_support_is_reserved(field):
    raw, rt, s = _scene()
    rt["frames"][0]["players"][1][field] = [f"free{i}" for i in range(1, 20)]
    assert not plans(raw, rt, s)


@pytest.mark.parametrize(
    "reason", ["mirror", "shared", "bad_votes", "bad_quality", "foreign", "bifurcation"]
)
def test_ambiguous_or_malformed_portraits_do_not_resolve_a_gap(reason):
    raw, rt, s = _scene()
    for tick in raw["observations"][1:-1]:
        d = tick["detections"][-1]
        if reason == "mirror":
            d["mirror_candidate"] = {"uids": ["x", "z"]}
        if reason == "shared":
            d["shared_uids"] = ["x", "y"]
        if reason == "bad_votes":
            d["visual_identity_scores"]["x"] = True
        if reason == "bad_quality":
            d["detector_score"] = None
        if reason == "foreign":
            d["visual_identity_scores"] = None
    if reason == "bifurcation":
        tick = raw["observations"][10]
        other = dict(tick["detections"][-1], center_plot=[33, 38], detection_id="other")
        tick["detections"].append(other)
    assert not plans(raw, rt, s)


def test_cues_at_reviewed_times_do_not_count_as_fresh_evidence():
    reviewed = dict(
        player_uid="y",
        points=[dict(video_ms=t, position=[50, 50]) for t in range(100, 2000, 100)],
    )
    assert not plans(*_scene(), accepted=[reviewed])


def test_output_retains_distinct_native_evidence_without_claiming_it():
    (plan,) = plans(*_scene())
    assert plan["evidence_ids"] == [f"free{i}" for i in range(1, 20)]
    assert "observation_ids" not in plan


@pytest.mark.parametrize("reason", ["bind", "team", "missing_team"])
def test_inapplicable_sources(reason):
    raw, rt, s = _scene()
    if reason == "bind":
        s["map_name"] = "Bind"
    elif reason == "team":
        raw["minimap_team_uid"] = "A"
    else:
        raw["roster"][0]["team_uid"] = None
    assert not plans(raw, rt, s)
