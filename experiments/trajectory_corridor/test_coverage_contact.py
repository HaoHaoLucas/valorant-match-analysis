"""One-sided gaps retain native and previously reviewed evidence."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from src.vod_enrichment.trajectory_v2 import withhold_unsupported_priors

from . import coverage_contact as rule
from .test_companion_prior import _scene


@pytest.fixture(autouse=True)
def surface(monkeypatch):
    floor = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: floor)


def _capture(reverse=False):
    raw, route, source = _scene(reverse)
    for i, frame in enumerate(route["frames"]):
        j = len(route["frames"]) - i - 1 if reverse else i
        if j == 4:
            frame["players"][0].update(
                position_source="tracked", identity_support_ids=["p-4"]
            )
        if j > 4:
            raw["frames"][i]["players"][0] = dict(
                player_uid="p",
                life_state="alive",
                life_segment_id=1,
                identity_status="unassigned",
                position=None,
            )
    assert withhold_unsupported_priors(route) == 15
    return raw, route, source


def _plans(*scene, accepted=(), conflicts=()):
    return rule.proposals(*scene, previous=dict(accepted=accepted, conflicts=conflicts))


@pytest.mark.parametrize("reverse", [False, True])
def test_only_withheld_positions_join_the_unchanged_prior(reverse):
    scene = _capture(reverse)
    before = deepcopy(scene)
    (window,) = _plans(*scene)
    assert before == scene
    assert window["player_uid"] == "p"
    assert window["guide_uid"] == "g"
    assert window["anchor_ms"] == (1800 if reverse else 400)
    assert window["witness_ms"] == (1900 if reverse else 300)
    pts = window["points"]
    assert [p["video_ms"] for p in pts] == list(
        range(0 if reverse else 800, 1500 if reverse else 2300, 100)
    )
    assert pts[0].get("break_before", False) == reverse
    assert all(set(p) <= {"position", "video_ms", "break_before"} for p in pts)
    path = [[20, 30]] + [p["position"] for p in (pts[::-1] if reverse else pts)]
    assert all(dist(a, b) <= 0.8 + 1e-8 for a, b in pairwise(path))
    # The retained prior remains fixed; the estimate can move five units per second.
    assert path[-1] == pytest.approx([20 + 1.5 * 5, 30])


@pytest.mark.parametrize("group", ["accepted", "conflicts"])
@pytest.mark.parametrize(
    "uid,ms", [("p", 300), ("p", 700), ("p", 1100), ("a", 400), ("g", 1500)]
)
def test_do_not_depend_on_competing_or_replaced_evidence(group, uid, ms):
    window = dict(player_uid=uid, points=[dict(video_ms=ms, position=[27, 28])])
    assert not _plans(*_capture(), **{group: [window]})


@pytest.mark.parametrize(
    "field, value",
    [
        ("life_state", "dead"),
        ("life_segment_id", 2),
        ("observation_ids", ["g-10"]),
        ("position", [23, 30]),
        ("position_source", "observed"),
        ("identity_status", "assigned"),
        ("identity_conflict", True),
        ("rejected_observation_ids", ["denied"]),
        ("provenance", {"human_confirmed": True}),
        ("verified_displacement", True),
        ("boundary_reason", "reacquired"),
    ],
)
@pytest.mark.parametrize("grid", [0, 1])
def test_respect_both_player_timelines(grid, field, value):
    scene = _capture()
    scene[grid]["frames"][10]["players"][0][field] = value
    assert not _plans(*scene)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("actor", [0, 1])
def test_native_break_is_not_the_withheld_marker(reverse, actor):
    scene = _capture(reverse)
    scene[0]["frames"][10]["players"][actor]["break_before"] = True
    assert not _plans(*scene)


@pytest.mark.parametrize(
    "bad",
    [
        "guide_break",
        "other_guide",
        "other_anchor",
        "weak_anchor",
        "weak_witness",
        "wrong_prior",
        "detector_cut",
        "hidden_guide",
        "competing_portrait",
        "named_pov",
        "relocation",
        "guide_relocation",
        "other_method",
        "limited",
        "no_map",
        "bind",
    ],
)
def test_abstain_when_contact_is_not_unique_and_continuous(bad):
    raw, route, source = _capture()
    frames = route["frames"]
    ticks = raw["observations"]
    if bad == "guide_break":
        frames[11]["players"][1]["break_before"] = True
    elif bad == "other_guide":
        frames[4]["players"][2]["position"] = [20, 31]
    elif bad == "other_anchor":
        frames[4]["players"][0]["identity_support_ids"] = ["p-3"]
    elif bad == "weak_anchor":
        ticks[4]["detections"][0]["visual_identity_scores"] = {"p": 0.1}
    elif bad == "weak_witness":
        for tick in ticks[:4]:
            tick["detections"][0]["visual_identity_scores"] = {"p": 0.1}
    elif bad == "wrong_prior":
        frames[7]["players"][0]["support_ids"] = ["g-4"]
    elif bad == "detector_cut":
        ticks[12]["cut"] = True
    elif bad == "hidden_guide":
        ticks[10]["detections"][0]["suppressed_uids"] = ["g"]
    elif bad == "competing_portrait":
        ticks[10]["detections"].append(
            dict(
                detection_id="other",
                center_plot=[50, 30],
                visual_team_uid="A",
                visual_identity_scores={"p": 0.9},
                detector_score=0.9,
            )
        )
    elif bad == "named_pov":
        ticks[12]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif bad in ("relocation", "guide_relocation"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="p" if bad == "relocation" else "g",
                previous_video_ms=2100,
                video_ms=2500,
            )
        ]
    elif bad == "other_method":
        frames[-1]["players"][0]["method"] = "native_teleport_occluded"
    elif bad == "limited":
        raw["minimap_team_uid"] = "A"
    elif bad == "no_map":
        source.pop("map_name")
    elif bad == "bind":
        source["map_name"] = "Bind"
    assert not _plans(raw, route, source)


def test_never_follow_through_a_wall(monkeypatch):
    pixels = np.full((201, 201), 255, dtype=np.uint8)
    pixels[:, 44:48] = 0
    monkeypatch.setattr(rule, "load", lambda *_: Surface(pixels))
    assert not _plans(*_capture())


def test_cut_truncates_output_even_if_the_prior_extends_further():
    raw, route, source = _capture()
    for stream in (raw, route):
        stream["frames"][18]["validity"] = {"cut": True}
    (window,) = _plans(raw, route, source)
    assert window["end_ms"] == 1700
    assert all(p["video_ms"] < 1800 for p in window["points"])
