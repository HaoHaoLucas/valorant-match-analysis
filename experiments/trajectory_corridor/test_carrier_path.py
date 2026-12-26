"""Position-only estimates from independent side-card and marker observations."""

from copy import deepcopy
from dataclasses import replace
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import carrier_path as path
from .carrier_marker import CarrierEvidence


@pytest.fixture(autouse=True)
def floor(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(path, "load", lambda *_: surface)


def scene(prior=False):
    roster = [
        dict(player_uid=k, team_uid="A", agent=a)
        for k, a in (("p", "skye"), ("q", "sage"))
    ]
    frames, ticks = [], []
    for i in range(19):
        stamp = dict(video_ms=70 * i, round_uid="r", view_valid=True)
        player = dict(
            player_uid="p",
            life_state="alive",
            life_segment_id=1,
            position=None,
            identity_status="unassigned",
            method="unsupported_identity_prior",
            break_before=True,
        )
        if prior:
            player.update(
                position=[20, 30],
                position_source="prior_only",
                identity_status="ambiguous",
                method="v2_last_or_next_location",
                break_before=False,
            )
        frames.append(
            dict(stamp, players=[player, dict(player_uid="q", life_state="alive")])
        )
        ticks.append(dict(stamp, detections=[]))
    prov = dict(media_sha256="m", matched_replay_positions_used=False)
    raw = dict(
        roster=roster,
        map_uid="map",
        frames=deepcopy(frames),
        observations=ticks,
        provenance=prov,
    )
    route = dict(
        roster=roster, map_uid="map", frames=frames, provenance=dict(upstream=prov)
    )
    source = dict(
        roster=roster,
        map_id="map",
        media_sha256="m",
        hud_card_profile="name_over_hp",
        registration=dict(native_size=[1280, 720], rect=[30, 30, 276, 276]),
    )
    readings = tuple((210 * i, "p", [20 + i * 0.65, 30]) for i in range(7))
    evidence = CarrierEvidence(
        "r", "m", tuple(source["registration"]["rect"]), readings
    )
    return raw, route, source, evidence


def propose(raw, route, source, carrier, accepted=()):
    return path.proposals(
        raw, route, source, previous=dict(accepted=accepted), carrier=carrier
    )


@pytest.mark.parametrize("prior", [True, False])
def test_only_estimate_positions_on_original_frames(prior):
    args = scene(prior)
    original = deepcopy(args)
    (plan,) = propose(*args)
    assert args == original
    assert plan["rule"] == "carrier_path" and plan["player_uid"] == "p"
    assert plan["marker_ms"] == plan["named_ms"] == list(range(0, 1261, 210))
    points = plan["points"]
    assert [p["video_ms"] for p in points] == list(range(0, 1261, 70))
    assert all(p.keys() == {"position", "video_ms"} for p in points)
    assert points[9]["position"] == pytest.approx([21.95, 30])
    assert all(dist(a["position"], b["position"]) <= 0.56 for a, b in pairwise(points))


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "field",
    [
        dict(verified_displacement=True),
        dict(verified_life_return=True),
        dict(provenance=dict(human_confirmed=True)),
        dict(identity_conflict=True),
        dict(rejected_observation_ids=["x"]),
        dict(observation_ids=["x"]),
        dict(boundary_reason="cut"),
        dict(life_segment_id=2),
        dict(life_state="dead"),
        dict(identity_status="assigned"),
        dict(method="v2_track_assignment"),
    ],
)
def test_no_movement_across_guarded_slots_or_breaks(index, field):
    args = scene()
    args[index]["frames"][9]["players"][0].update(field)
    assert not propose(*args)


def test_keep_reserved_slot_even_if_unassigned():
    args = scene()
    prior = dict(player_uid="p", points=[dict(video_ms=630, position=[22, 30])])
    assert not propose(*args, accepted=[prior])


@pytest.mark.parametrize(
    "case",
    [
        "relocation",
        "camera",
        "pov",
        "cut",
        "map",
        "blackout",
        "switch",
        "jump",
        "fragment",
    ],
)
def test_require_continuous_track_and_independent_ownership(case, monkeypatch):
    raw, route, s, carrier = scene()
    r = list(carrier.readings)
    if case == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="p", previous_video_ms=400, video_ms=2000)
        ]
    elif case == "camera":
        raw["frames"][10]["broadcast_replay"] = True
    elif case == "pov":
        raw["observations"][9]["detections"].append(
            dict(detection_id="d", named_pov_evidence={"player_uid": "p"})
        )
    elif case == "cut":
        raw["observations"][10]["cut"] = True
        # The capture samples only valid ticks, so the cut is not itself a reading.
        r = [(t, "p", [20 + t * 0.003, 30]) for t in (0, 210, 420, 630, 910, 1120)]
    elif case == "map":
        monkeypatch.setattr(path, "load", lambda *_: None)
    elif case == "blackout":
        r = [(t, "p", None) for t, _, _ in r]
    elif case == "switch":
        r[3] = (630, "q", None)
    elif case == "jump":
        r[3] = (630, "p", [41, 30])
    else:
        r = [(t, "p" if i % 2 else None, xy) for i, (t, _, xy) in enumerate(r)]
    assert not propose(raw, route, s, replace(carrier, readings=tuple(r)))


def test_only_a_confirmed_holder_can_bridge_a_brief_marker_gap():
    raw, route, s, c = scene()
    readings = [(t, u, p if t < 420 or t > 840 else None) for t, u, p in c.readings]
    assert propose(raw, route, s, replace(c, readings=tuple(readings)))
    readings[3] = (630, None, None)
    assert not propose(raw, route, s, replace(c, readings=tuple(readings)))


@pytest.mark.parametrize(
    "case",
    [
        "round",
        "media",
        "crop",
        "roster",
        "missing",
        "layout",
        "position",
        "order",
        "holder",
    ],
)
def test_reject_stale_or_unusable_marker_inputs(case):
    raw, route, source, evidence = scene()
    r = list(evidence.readings)
    if case == "round":
        evidence = replace(evidence, round_uid="a")
    elif case == "media":
        evidence = replace(evidence, media_sha256="b")
    elif case == "crop":
        evidence = replace(evidence, rect=(0, 0, 276, 276))
    elif case == "roster":
        source["roster"] = []
    elif case == "layout":
        source["hud_card_profile"] = "standard"
    elif case == "position":
        r[1] = (210, "p", [-1, 30])
    elif case == "holder":
        r[1] = (210, "other", [22, 30])
    elif case == "missing":
        r.pop()
    else:
        r.reverse()
    with pytest.raises(ValueError):
        propose(raw, route, source, replace(evidence, readings=tuple(r)))


def test_distinguish_a_fleeting_competitor_from_a_repeated_or_clear_portrait():
    raw, route, source, evidence = scene()
    d = dict(
        detector_score=0.88,
        detection_id="first",
        visual_team_uid="A",
        center_plot=[36, 30],
        visual_identity_scores={"p": 0.8},
    )
    raw["observations"][8]["detections"] = [d]
    assert propose(raw, route, source, evidence)
    d["visual_identity_scores"]["p"] = 0.95
    assert not propose(raw, route, source, evidence)
    d["visual_identity_scores"]["p"] = 0.8
    raw["observations"][10]["detections"] = [dict(d, detection_id="second")]
    assert not propose(raw, route, source, evidence)


def test_overlapping_and_touching_fits_are_withheld_together():
    windows = [
        dict(player_uid=u, start_ms=a, end_ms=b)
        for u, a, b in (
            ("p", 0, 10),
            ("p", 2, 3),
            ("p", 6, 8),
            ("p", 11, 12),
            ("p", 14, 16),
            ("q", 2, 4),
        )
    ]
    assert path._independent(windows, list(range(17))) == windows[-2:]


@pytest.mark.parametrize("blanks", [1, 2, 3])
def test_holder_change_does_not_lend_an_unnamed_marker_to_either_side(blanks):
    raw, route, s, carrier = scene()
    names = ["p"] * 4 + [None] * blanks + ["q"] * 4
    for frames in (raw["frames"], route["frames"], raw["observations"]):
        for i in range(len(frames), 3 * (len(names) - 1) + 1):
            frames.append(dict(deepcopy(frames[-1]), video_ms=i * 70))
    for stream in (raw, route):
        for f in stream["frames"]:
            f["players"][1] = dict(f["players"][0], player_uid="q")
    readings = tuple((210 * i, uid, [20 + i * 0.65, 30]) for i, uid in enumerate(names))
    left, right = propose(raw, route, s, replace(carrier, readings=readings))
    assert left["player_uid"] == "p" and right["player_uid"] == "q"
    assert left["marker_ms"] == [t for t, u, _ in readings if u == "p"]
    assert right["marker_ms"] == [t for t, u, _ in readings if u == "q"]
    assert left["end_ms"] == 630 and right["start_ms"] == 210 * (4 + blanks)
    assert not path._independent(
        [dict(left, marker_ms=[840]), dict(right, marker_ms=[840])],
        [f["video_ms"] for f in route["frames"]],
    )


def test_single_holder_can_still_use_a_marker_when_one_card_is_unreadable():
    raw, route, s, carrier = scene()
    readings = list(carrier.readings)
    readings[3] = (630, None, readings[3][2])
    (result,) = propose(raw, route, s, replace(carrier, readings=tuple(readings)))
    assert 630 in result["marker_ms"] and 630 not in result["named_ms"]
