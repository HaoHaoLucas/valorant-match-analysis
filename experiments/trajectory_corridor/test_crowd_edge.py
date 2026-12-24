"""One-sided estimates cannot cross a shot, overwrite evidence or invent an ID."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from . import crowd_edge
from .test_opening_bootstrap import capture


@pytest.fixture(autouse=True)
def registered_map(monkeypatch):
    monkeypatch.setattr(
        crowd_edge, "load_surface", lambda *_: SimpleNamespace(distance_at=lambda xy: 0)
    )


def scene(edge="round"):
    raw, route, source = capture(two=edge == "round")
    frames = route["frames"]
    ticks = raw["observations"]
    for i, (f, tick) in enumerate(zip(frames, ticks)):
        target, peer, other = f["players"]
        if edge == "round":
            other["position"] = [peer["position"][0], 32]
            tick["detections"][1]["center_plot"] = other["position"]
        elif edge == "in":
            if i == 2:
                f.update(view_valid=False, cut=True)
        elif i < 3:
            target.update(
                position=[26, 31],
                identity_status="assigned",
                method="v2_track_assignment",
                observation_ids=[f"contact-{i}"],
            )
            tick["detections"].append(
                dict(
                    detection_id=f"contact-{i}",
                    center_plot=target["position"],
                    visual_team_uid="A",
                    detector_score=0.98,
                    visual_identity_scores={"target": 0.9},
                )
            )
        elif i == 10:
            if edge == "out":
                f.update(view_valid=False, cut=True)
            else:
                target.update(life_state="dead", life_source="named_opponent_killfeed")
        if i < 18:
            tick["detections"].append(
                dict(
                    detection_id=f"extra-{i}",
                    center_plot=[26, 31],
                    visual_team_uid="A",
                    detector_score=0.75,
                    visual_identity_scores={"target": 0.12, "peer": 0.01},
                )
            )
    if edge in ("death", "out"):
        del frames[11:]
        del ticks[11:]
    raw["frames"] = deepcopy(frames)
    return raw, route, source


@pytest.mark.parametrize(
    "edge,indices",
    [
        ("round", range(18)),
        ("in", range(3, 18)),
        ("out", range(3, 10)),
        ("death", range(3, 10)),
    ],
)
def test_only_empty_live_side_is_recovered(edge, indices):
    inputs = scene(edge)
    before = deepcopy(inputs)
    (w,) = crowd_edge.proposals(*inputs)
    assert inputs == before
    assert w["player_uid"] == "target"
    assert w["guides"] == (["peer", "other"] if edge == "round" else ["peer"])
    assert [p["video_ms"] for p in w["points"]] == [1000 + 50 * i for i in indices]
    if edge == "round":
        assert w["points"][0]["position"] == [25, 31]


@pytest.mark.parametrize(
    "veto",
    [
        "native",
        "protected",
        "cut",
        "pov",
        "life",
        "move",
        "claim",
        "identity",
        "far",
        "map",
        "shared",
        "segment",
        "eligible",
    ],
)
def test_abstain_on_conflicting_or_incomplete_evidence(veto, monkeypatch):
    raw, route, source = scene("in")
    ticks = raw["observations"]
    if veto == "native":
        raw["frames"][8]["players"][0]["position"] = [21, 36]
    elif veto == "protected":
        route["frames"][9]["players"][1]["verified_displacement"] = True
    elif veto == "cut":
        ticks[19]["cut"] = True
    elif veto == "pov":
        ticks[8]["detections"][0]["named_pov_evidence"] = {"player_uid": "target"}
    elif veto == "life":
        raw["frames"][6]["players"][0]["life_state"] = "dead"
    elif veto == "move":
        raw["possible_visual_relocations"] = [
            dict(player_uid="target", previous_video_ms=1250, video_ms=2400)
        ]
    elif veto == "claim":
        for i in range(3, 18):
            route["frames"][i]["players"][2]["observation_ids"] = [f"extra-{i}"]
    elif veto == "identity":
        for tick in ticks[:18]:
            tick["detections"][-1]["visual_identity_scores"] = {"peer": 0.9}
    elif veto == "far":
        ticks[9]["detections"][-1].update(
            center_plot=[80, 42], visual_identity_scores={"target": 0.88}
        )
    elif veto == "map":
        monkeypatch.setattr(crowd_edge, "load_surface", lambda *_: None)
    elif veto == "shared":
        for f in route["frames"][20:]:
            f["players"][1]["observation_ids"] = f["players"][0]["observation_ids"]
    elif veto == "segment":
        raw["frames"][17]["players"][0]["life_segment_id"] = 2
    elif veto == "eligible":
        for tick in ticks[:18]:
            tick["detections"][-1]["suppressed_uids"] = ["target"]
    assert not crowd_edge.proposals(raw, route, source)


def test_interior_gap_is_not_a_shot_boundary():
    raw, route, source = scene("out")
    for data in (route, raw):
        last = data["frames"][-1]
        last.update(view_valid=True, cut=False)
        last["players"][0]["position"] = [26, 31]
    assert not crowd_edge.proposals(raw, route, source)


def test_terminal_gap_needs_a_named_death():
    raw, route, source = scene("death")
    route["frames"][-1]["players"][0].pop("life_source")
    assert not crowd_edge.proposals(raw, route, source)


def test_large_jump_from_a_visible_position_is_rejected():
    raw, route, source = scene("death")
    for i in range(3, 10):
        route["frames"][i]["players"][1]["position"] = [34, 31]
        raw["observations"][i]["detections"][-1]["center_plot"] = [34, 31]
    assert not crowd_edge.proposals(raw, route, source)


@pytest.mark.parametrize("native", [True, False])
def test_preserve_explicit_teleport_occlusion(native):
    raw, route, source = scene("out")
    capture = raw if native else route
    capture["frames"][6]["players"][0]["method"] = "native_teleport_occluded"
    assert not crowd_edge.proposals(raw, route, source)


def test_two_previous_votes_cannot_override_excluded_contact():
    raw, route, source = scene("out")
    contact = next(
        d
        for d in raw["observations"][2]["detections"]
        if d["detection_id"] == "contact-2"
    )
    contact["suppressed_uids"] = ["target"]
    assert not crowd_edge.proposals(raw, route, source)
