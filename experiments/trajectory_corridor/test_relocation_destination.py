"""Only a separately witnessed landing may replace a stale prior."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import relocation_destination as rule


@pytest.fixture
def scene(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    frames, native, ticks = [], [], []
    roster = [
        dict(player_uid=uid, agent=agent, team_uid=team)
        for uid, agent, team in [
            ("p", "omen", "red"),
            ("friend", "sage", "red"),
            ("mirror", "omen", "blue"),
        ]
    ]
    home = [22, 60]
    for i in range(20):
        stamp = dict(round_uid="round", video_ms=i * 100, view_valid=True)
        pos = home if i < 10 else [73 + 0.1 * (i - 10), 32]
        oid = f"portrait-{i}"
        hidden = 10 <= i < 15
        d = dict(
            detection_id=oid,
            center_plot=pos,
            detector_score=0.95,
            visual_team_uid=None if hidden else "red",
            visual_identity_scores={"p": 0.96},
        )
        ticks.append(dict(stamp, detections=[d]))
        p = dict(
            player_uid="p",
            life_state="alive",
            life_segment_id=1,
            position=pos,
            position_source="observed",
            identity_status="assigned",
            observation_ids=[oid],
        )
        peers = [
            dict(player_uid=v, position=point, life_state="alive", observation_ids=[])
            for v, point in (("friend", [36, 74]), ("mirror", [45, 10]))
        ]
        original = deepcopy(p)
        if hidden:
            original.update(
                position=None,
                position_source=None,
                identity_status="unassigned",
                observation_ids=[],
            )
        native.append(dict(stamp, players=[original, *deepcopy(peers)]))
        p["method"] = "v2_track_assignment"
        if 4 < i < 15:
            p.update(
                position=home,
                position_source="prior_only",
                method="v2_last_or_next_location",
                support_ids=["portrait-4"],
                identity_status="ambiguous",
                observation_ids=[],
            )
        if i == 15:
            p.update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
        frames.append(dict(stamp, players=[p, *peers]))
    provenance = dict(media_sha256="video", matched_replay_positions_used=False)
    raw = dict(
        map_uid="map",
        roster=roster,
        provenance=provenance,
        frames=native,
        observations=ticks,
    )
    route = dict(
        map_uid="map",
        roster=roster,
        provenance=dict(upstream=provenance),
        frames=frames,
    )
    return (
        raw,
        route,
        dict(map_name="Sunset", map_id="map", media_sha256="video"),
        dict(accepted=[], conflicts=[]),
    )


def _plans(scene):
    raw, route, source, previous = scene
    return rule.proposals(raw, route, source, previous=previous)


@pytest.mark.parametrize("arrival", ["uncolored", "direct", "conditional", "sparse"])
def test_stop_at_existing_anchor_and_mark_the_first_new_point(scene, arrival):
    raw, route, _, previous = scene
    if arrival == "direct":
        for i in range(10, 15):
            d = raw["observations"][i]["detections"][0]
            d["visual_team_uid"] = "red"
            raw["frames"][i]["players"][0].update(
                position=d["center_plot"],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[d["detection_id"]],
            )
    elif arrival == "conditional":
        for layer in (raw, route):
            for fs in layer["frames"]:
                fs["players"][0].update(life_state="unknown", conditional_alive=True)
    elif arrival == "sparse":
        # A native frame between detector ticks is interpolated locally.
        for fs in (raw["frames"], route["frames"]):
            fs.insert(11, dict(deepcopy(fs[10]), video_ms=1050))
    previous["accepted"].append(
        dict(player_uid="p", points=[dict(video_ms=0, position=[22, 60])])
    )
    original = deepcopy(scene)
    (plan,) = _plans(scene)
    assert scene == original
    assert plan["player_uid"] == "p"
    assert plan["reason"] == "visible_jump_arrival"
    assert plan["discontinuity"] == dict(
        last_origin_ms=900, first_destination_ms=1000, reacquired_ms=1500
    )
    pts = plan["points"]
    assert pts[0]["break_before"] is True
    assert all(set(p) == {"position", "video_ms"} for p in pts[1:])
    assert [p["video_ms"] for p in pts] == [
        f["video_ms"] for f in route["frames"] if 1000 <= f["video_ms"] < 1500
    ]
    assert dist(pts[0]["position"], [22, 60]) > 40
    assert all(dist(a["position"], b["position"]) <= 0.11 for a, b in pairwise(pts))
    if arrival == "sparse":
        assert pts[1]["position"] == pytest.approx([73.05, 32])
    evidence = plan["evidence"]
    assert evidence["arrival_ids"] == [f"portrait-{i}" for i in range(10, 15)]
    assert "portrait-9" in evidence["origin_ids"]
    assert set(evidence["native_ids"]) >= {"portrait-9", "portrait-15"}
    assert {"portrait-9", "portrait-15"} <= set(evidence["colored_ids"])
    if arrival == "direct":
        assert [p["position"] for p in pts] == [
            f["players"][0]["position"] for f in raw["frames"][10:15]
        ]


@pytest.mark.parametrize(
    "fault",
    [
        "single_team",
        "bind",
        "agent",
        "duplicate_agent",
        "surface",
        "mirror_old",
        "mirror_new",
        "mirror_review",
        "team",
        "shared",
        "suppress",
        "identity_conflict",
        "foreign_owner",
        "native_owner",
        "tie",
        "duplicate",
        "simultaneous",
        "other_site",
        "untrusted_origin",
        "origin_color",
        "no_last_origin",
        "denied_origin",
        "stale_arrival",
        "weak_arrival",
        "arrival_vote",
        "confirmed_color",
        "weak_reacquisition",
        "lost_confirmation",
        "confirmation_ownership",
        "native_position",
        "wrong_prior",
        "unsupported",
        "real_observation",
        "weak_boundary",
        "wrong_method",
        "existing",
        "conflict",
        "protected",
        "verified_shift",
        "event",
        "possible_event",
        "unknown",
        "dead",
        "segment",
        "return",
        "death_event",
        "teleport",
        "named_pov",
        "cut",
        "invalid",
        "replay",
        "nested_replay",
        "raw_replay",
        "source_replay",
        "clock_span",
        "tick_replay",
        "speed",
    ],
)
def test_veto_uncertain_identity_discontinuous_coverage_or_protected_state(
    scene, fault, monkeypatch
):
    raw, route, source, previous = scene
    rows = route["frames"]
    native = raw["frames"]
    ticks = raw["observations"]
    p = rows[11]["players"][0]
    n = native[11]["players"][0]
    anchor = rows[15]["players"][0]
    boxes = ticks[11]["detections"]
    d = boxes[0]
    edit = dict(player_uid="p", points=[dict(video_ms=1100, position=[73, 32])])
    if fault == "single_team":
        raw["minimap_team_uid"] = "red"
    elif fault == "bind":
        source["map_name"] = "Bind"
    elif fault == "agent":
        raw["roster"][0]["agent"] = "sova"
    elif fault == "duplicate_agent":
        raw["roster"][1]["agent"] = "omen"
    elif fault == "surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "mirror_old":
        rows[8]["players"][2]["position"] = [22, 60]
    elif fault == "mirror_new":
        native[13]["players"][2]["position"] = [73, 32]
    elif fault == "mirror_review":
        previous["accepted"] = [dict(edit, player_uid="mirror")]
    elif fault == "team":
        d["visual_team_uid"] = "blue"
    elif fault == "shared":
        d["shared_uids"] = ["p", "friend"]
    elif fault == "suppress":
        d["suppressed_uids"] = ["p"]
    elif fault == "identity_conflict":
        n["identity_conflict"] = True
    elif fault == "foreign_owner":
        rows[11]["players"][1]["observation_ids"] = [d["detection_id"]]
    elif fault == "native_owner":
        native[11]["players"][2]["observation_ids"] = [d["detection_id"]]
    elif fault == "tie":
        d["visual_identity_scores"] = {"p": 0.81, "mirror": 0.8}
    elif fault == "duplicate":
        boxes.append(dict(d, detection_id="other"))
    elif fault == "simultaneous":
        boxes.append(dict(d, detection_id="other", center_plot=[22, 60]))
    elif fault == "other_site":
        boxes.append(dict(d, detection_id="other", center_plot=[50, 50]))
    elif fault in ("untrusted_origin", "origin_color"):
        for tick in ticks[:10]:
            if fault == "origin_color":
                tick["detections"][0]["visual_team_uid"] = None
            else:
                tick["detections"][0]["visual_identity_scores"] = {"p": 0.28}
    elif fault == "no_last_origin":
        ticks[9]["detections"] = []
    elif fault == "denied_origin":
        ticks[9]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "stale_arrival":
        d["center_plot"] = [22, 60]
    elif fault == "weak_arrival":
        d["detector_score"] = 0.3
    elif fault == "arrival_vote":
        d["visual_identity_scores"] = {"mirror": 0.9}
    elif fault == "confirmed_color":
        for tick in ticks[15:]:
            tick["detections"][0]["visual_team_uid"] = None
    elif fault == "weak_reacquisition":
        anchor["identity_status"] = "ambiguous"
    elif fault == "lost_confirmation":
        rows[16]["players"][0]["break_before"] = True
    elif fault == "confirmation_ownership":
        rows[16]["players"][1]["observation_ids"] = ["portrait-16"]
    elif fault == "native_position":
        n["position"] = [17, 56]
    elif fault == "wrong_prior":
        p["position"] = [23, 58]
    elif fault == "unsupported":
        p["support_ids"] = ["portrait-3"]
    elif fault == "real_observation":
        p["observation_ids"] = ["portrait-11"]
    elif fault == "weak_boundary":
        anchor.pop("break_before")
    elif fault == "wrong_method":
        p["method"] = "v2_bracket"
    elif fault == "existing":
        previous["accepted"] = [edit]
    elif fault == "conflict":
        previous["conflicts"] = [edit]
    elif fault == "protected":
        n["provenance"] = dict(human_confirmed=True)
    elif fault == "verified_shift":
        p["verified_displacement"] = True
    elif fault in ("event", "possible_event"):
        raw[
            "visual_relocations" if fault == "event" else "possible_visual_relocations"
        ] = [dict(player_uid="p", previous_video_ms=500, video_ms=1800)]
    elif fault == "unknown":
        p["life_state"] = "unknown"
    elif fault == "dead":
        n["life_state"] = "dead"
    elif fault == "segment":
        p["life_segment_id"] = 2
    elif fault == "return":
        n["verified_life_return"] = True
    elif fault == "death_event":
        route["death_events"] = [
            dict(player_uid="p", dead_from_ms=1200, dead_through_ms=1800)
        ]
    elif fault == "teleport":
        n["method"] = "native_teleport_occluded"
    elif fault == "named_pov":
        d["named_pov_evidence"] = dict(player_uid="p")
    elif fault == "cut":
        rows[11]["cut"] = True
    elif fault == "invalid":
        native[13]["view_valid"] = False
    elif fault == "replay":
        native[11].update(validity=dict(broadcast_replay=False), broadcast_replay=True)
    elif fault == "nested_replay":
        ticks[11]["validity"] = dict(broadcast_replay=True)
    elif fault == "raw_replay":
        raw["broadcast_replay_intervals_ms"] = [[1100, 1200]]
    elif fault == "source_replay":
        source["broadcast_replay_intervals_ms"] = {"1": [[1100, 1200]]}
    elif fault == "clock_span":
        native[11]["clock_span_kind"] = "pause"
    elif fault == "tick_replay":
        ticks[11].update(validity=dict(broadcast_replay=False), broadcast_replay=True)
    elif fault == "speed":
        d["center_plot"] = [75.4, 32]
    assert not _plans(scene)
