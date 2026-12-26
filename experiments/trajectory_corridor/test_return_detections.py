"""Review only continuous, ambiguous returns supported by unclaimed detections."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import return_detections as rule


@pytest.fixture
def scene(monkeypatch):
    floor = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: floor)
    roster = [
        dict(player_uid="u", team_uid="A", agent="sova"),
        dict(player_uid="v", team_uid="A", agent="fade"),
    ]
    frames, ticks = [], []
    for i, t in enumerate([0, 70, 150, 250, 350, 440, 540, 640, 710]):
        stamp = dict(video_ms=t, round_uid="r", view_valid=True)
        players = []
        detections = []
        for uid in ("u", "v"):
            away = uid == "u" and 0 < i < 8
            pos = [25, 40] if away or uid == "v" else [20 + t / 1000, 40]
            oid = f"{uid}{i}"
            players.append(
                dict(
                    player_uid=uid,
                    life_state="alive",
                    life_segment_id=1,
                    position=pos,
                    identity_status="ambiguous" if away else "assigned",
                    method="v2_track_assignment",
                    position_source="tracked" if away else "observed",
                    observation_ids=[oid],
                )
            )
            detections.append(
                dict(
                    detection_id=oid,
                    center_plot=pos,
                    visual_team_uid="A",
                    visual_identity_scores={uid: 0.9},
                    detector_score=0.9,
                )
            )
        if 0 < i < 8:
            detections.append(
                dict(
                    detection_id=f"free{i}",
                    center_plot=[20.4, 40],
                    visual_team_uid="A",
                    visual_identity_scores={"u": 0.94},
                    detector_score=0.9,
                )
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, segment_id=1, detections=detections))
    native = deepcopy(frames)
    for f in native[1:-1]:
        f["players"][0] = dict(
            player_uid="u",
            life_state="alive",
            life_segment_id=1,
            identity_status="unassigned",
        )
    provenance = dict(media_sha256="pin", matched_replay_positions_used=False)
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=native,
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=provenance)
    )
    source = dict(map_id="m", media_sha256="pin", map_name="haven")
    return raw, route, source


def plans(scene, accepted=()):
    return rule.proposals(*scene, previous=dict(accepted=accepted))


def test_real_pts_and_ownership(scene):
    original = deepcopy(scene)
    (proposal,) = plans(scene)
    assert scene == original
    assert proposal["player_uid"] == "u"
    assert proposal["anchor_ms"] == [0, 710]
    assert proposal["evidence_ids"] == [f"free{i}" for i in range(1, 8)]
    for p, t in zip(
        proposal["points"], [70, 150, 250, 350, 440, 540, 640], strict=True
    ):
        assert set(p) == {"video_ms", "position"}
        assert p["video_ms"] == t
        assert p["position"] == pytest.approx([20 + t / 1000, 40])


@pytest.mark.parametrize(
    "field,value",
    [
        ("identity_status", "assigned"),
        ("position_source", "observed"),
        ("provenance", {"human_confirmed": True}),
        ("life_state", "dead"),
        ("life_segment_id", 2),
        ("break_before", True),
        ("verified_displacement", True),
        ("identity_conflict", True),
    ],
)
@pytest.mark.parametrize("stream", [0, 1])
def test_protected_frame(scene, field, value, stream):
    scene[stream]["frames"][3]["players"][0][field] = value
    assert not plans(scene)


@pytest.mark.parametrize(
    "field,value",
    [
        ("visual_identity_scores", {"v": 0.95}),
        ("visual_team_uid", "B"),
        ("shared_uids", ["u", "v"]),
        ("detector_score", 0.1),
        ("center_plot", [24, 40]),
        ("named_pov_evidence", dict(player_uid="v")),
    ],
)
def test_no_independent_portrait(scene, field, value):
    for tick in scene[0]["observations"][1:-1]:
        tick["detections"][-1][field] = value
    assert not plans(scene)


def test_claimed_evidence(scene):
    for f in scene[1]["frames"]:
        f["players"][1]["identity_support_ids"] = ["free3", "free4", "free5"]
    assert not plans(scene)


def test_early_review_and_anchor(scene):
    for t in (0, 350, 710):
        assert not plans(scene, [dict(player_uid="u", points=[dict(video_ms=t)])])


@pytest.mark.parametrize(
    "reason",
    [
        "cut",
        "portal",
        "relocation",
        "agent",
        "segment",
        "pov",
        "wall",
        "peer",
        "gap",
        "weak_anchor",
    ],
)
def test_window_boundaries(scene, reason, monkeypatch):
    raw, route, source = scene
    if reason == "cut":
        raw["observations"][3]["cut"] = True
    elif reason == "portal":
        source["map_name"] = "bind"
    elif reason == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="u", video_ms=820, previous_video_ms=610)
        ]
    elif reason == "agent":
        raw["roster"][0]["agent"] = "omen"
    elif reason == "segment":
        raw["observations"][3]["segment_id"] = 2
    elif reason == "pov":
        raw["observations"][3]["detections"][0]["named_pov_evidence"] = dict(
            player_uid="u"
        )
    elif reason == "wall":
        monkeypatch.setattr(
            rule, "load", lambda *_: Surface(np.zeros((201, 201), dtype=np.uint8))
        )
    elif reason == "peer":
        route["frames"][0]["players"][1]["identity_status"] = "ambiguous"
    elif reason == "gap":
        del raw["observations"][3:6]
    elif reason == "weak_anchor":
        raw["observations"][0]["detections"][0]["visual_identity_scores"] = {"u": 0.5}
    assert not plans(scene)


def test_no_independent_support_when_raw_native_is_measured(scene):
    scene[0]["frames"][4]["players"][0]["observation_ids"] = ["free4"]
    assert not plans(scene)


def test_protected_previous_evidence_from_another_player(scene):
    assert not plans(
        scene,
        [dict(player_uid="v", points=[], evidence_ids=["free2", "free3", "free4"])],
    )


def test_cut_in_route_only(scene):
    scene[1]["frames"][2]["cut"] = True
    assert not plans(scene)


def test_arrival_evidence_is_already_claimed(scene):
    assert not plans(
        scene,
        [
            dict(
                player_uid="v",
                rule="relocation_destination",
                points=[],
                evidence=dict(arrival_ids=["free2", "free3", "free4"]),
            )
        ],
    )


def test_invalid_frame_timing(scene):
    scene[1]["frames"][1]["video_ms"] = 71
    with pytest.raises(ValueError, match="Inconsistent route grid"):
        plans(scene)


def test_support_requires_single_nearby_detection(scene):
    for tick in scene[0]["observations"][1:-1]:
        d = tick["detections"][-1]
        tick["detections"].append(dict(d, detection_id=d["detection_id"] + "b"))
    assert not plans(scene)
