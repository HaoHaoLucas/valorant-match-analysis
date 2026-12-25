"""Bound a pair estimate to a continuously visible, living pair."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import vacated_site as rule


@pytest.fixture
def scene(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    roster = [
        dict(player_uid=u, team_uid="a", agent=agent)
        for u, agent in zip(["u", "v", "w"], ["sage", "raze", "sova"])
    ]
    native = []
    frames = []
    ticks = []
    for i in range(20):
        stamp = dict(video_ms=i * 100, view_valid=True, round_uid="r")
        players = []
        boxes = []
        x = 40 - i * 0.3
        for u, pos in zip(["u", "v", "w"], [[x + 2, 40], [x, 40], [70, 60]]):
            oid = f"{u}{i}"
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=pos,
                    detector_score=0.8,
                    visual_team_uid="a",
                    visual_identity_scores={u: 0.9},
                )
            )
            players.append(
                dict(
                    player_uid=u,
                    life_state="alive",
                    life_segment_id=1,
                    position=pos,
                    position_source="observed",
                    identity_status="assigned",
                    method="v2_track_assignment",
                    observation_ids=[oid],
                )
            )
        p = players[0]
        if i == 2:
            p["position_source"] = "tracked"
            boxes[0]["visual_identity_scores"] = {"u": 0.08}
        if i > 2:
            p.update(
                position=None,
                position_source=None,
                identity_status="unassigned",
                method=None,
                observation_ids=[],
            )
            boxes[0]["visual_identity_scores"] = (
                {"u": 0.03} if i in (3, 11) else {"v": 0.4}
            )
            if i in (7, 8, 12) or i >= 16:
                boxes.pop(0)
        native.append(dict(stamp, players=deepcopy(players)))
        if 2 < i < 10:
            p.update(
                position=[41.4, 40],
                position_source="prior_only",
                identity_status="ambiguous",
                method="v2_last_or_next_location",
            )
        elif i >= 10:
            p.update(
                method="vacated_prior_site", rejected_prior_id="u2", break_before=True
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, detections=boxes))
    prov = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        roster=roster, map_uid="map", frames=native, observations=ticks, provenance=prov
    )
    route = dict(
        roster=roster, map_uid="map", frames=frames, provenance=dict(upstream=prov)
    )
    return raw, route, dict(map_name="Split", map_id="map", media_sha256="media")


def test_follow_the_separated_center_only_through_last_contact(scene):
    original = deepcopy(scene)
    (plan,) = rule.proposals(*scene)
    assert original == scene
    assert (plan["player_uid"], plan["guide"]) == ("u", "v")
    assert plan["reason"] == "vacated_pair_contact"
    assert [p["video_ms"] for p in plan["points"]] == list(range(300, 1600, 100))
    assert all(
        dist(p["position"], q["position"]) <= 0.8 for p, q in pairwise(plan["points"])
    )
    assert plan["points"][-1]["position"] == pytest.approx([37.5, 40])


@pytest.mark.parametrize(
    "fault",
    [
        "team_pov",
        "bind",
        "map",
        "same_agent",
        "native_life",
        "dead",
        "revival",
        "unknown",
        "shift",
        "guide_shift",
        "event",
        "native_event",
        "native_cut",
        "cut",
        "tick_cut",
        "replay",
        "native_pov",
        "native_assigned",
        "guide_claim",
        "denied",
        "native_teleport",
        "denied_guide",
        "duplicate",
        "tied",
        "different_team",
        "absent",
        "no_votes",
        "no_previous",
        "anchor_bad",
        "anchor_break",
        "anchor_id",
        "prior_source",
        "prior_break",
        "prior_stolen",
        "prior_assignment",
        "foreign_boundary",
        "human",
        "extra_guide",
        "guide_missing",
        "guide_far",
        "third",
        "opposed",
        "too_close",
        "unidentified",
        "shared",
    ],
)
def test_refuse_ambiguous_ownership_unsafe_motion_or_broken_continuity(
    scene, fault, monkeypatch
):
    raw, route, src = scene
    frames = route["frames"]
    ticks = raw["observations"]
    native = raw["frames"]
    p, v, w = frames[11]["players"]
    d = ticks[11]["detections"][0]
    if fault == "team_pov":
        raw["minimap_team_uid"] = "a"
    elif fault == "bind":
        src["map_name"] = "Bind"
    elif fault == "map":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "same_agent":
        raw["roster"][2]["agent"] = "Sage"
    elif fault == "native_life":
        native[10]["players"][1]["life_segment_id"] = 2
    elif fault == "dead":
        p["life_state"] = "dead"
    elif fault == "revival":
        v["verified_life_return"] = True
    elif fault == "unknown":
        native[10]["players"][0]["life_state"] = "unknown"
    elif fault == "shift":
        p["verified_displacement"] = True
    elif fault == "guide_shift":
        v["verified_displacement"] = True
    elif fault in ("event", "native_event"):
        raw[
            "possible_visual_relocations" if fault == "event" else "visual_relocations"
        ] = [
            dict(
                player_uid="u" if fault == "event" else "v",
                video_ms=1800,
                previous_video_ms=1100,
            )
        ]
    elif fault == "native_cut":
        native[9]["cut"] = True
    elif fault == "cut":
        frames[7]["cut"] = True
    elif fault == "tick_cut":
        ticks[7]["validity"] = dict(cut=True)
    elif fault == "replay":
        frames[10]["broadcast_replay"] = True
    elif fault == "native_pov":
        d["named_pov_evidence"] = dict(player_uid="u")
    elif fault == "native_assigned":
        native[10]["players"][0]["position"] = [60, 40]
    elif fault == "guide_claim":
        w["observation_ids"] = v["observation_ids"]
    elif fault == "denied":
        d["suppressed_uids"] = ["u"]
    elif fault == "native_teleport":
        native[11]["players"][0]["method"] = "native_teleport_occluded"
    elif fault == "denied_guide":
        ticks[11]["detections"][1]["suppressed_uids"] = ["v"]
    elif fault == "duplicate":
        ticks[11]["detections"].append(dict(d, detection_id="dupe"))
    elif fault == "tied":
        d["visual_identity_scores"] = {"u": 0.03, "v": 0.03}
    elif fault == "different_team":
        d["visual_team_uid"] = "b"
    elif fault == "absent":
        ticks[11]["detections"].pop(0)
    elif fault == "no_votes":
        d["visual_identity_scores"] = {}
    elif fault == "no_previous":
        ticks[3]["detections"][0]["visual_identity_scores"] = {}
    elif fault == "anchor_bad":
        for tick in ticks[:3]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif fault == "anchor_break":
        frames[2]["players"][0]["break_before"] = True
    elif fault == "anchor_id":
        frames[10]["players"][0]["rejected_prior_id"] = "wrong"
    elif fault == "prior_break":
        frames[4]["players"][0]["break_before"] = True
    elif fault == "prior_source":
        frames[4]["players"][0]["position_source"] = "observed"
    elif fault == "prior_stolen":
        frames[4]["players"][0]["position"] = [60, 40]
    elif fault == "prior_assignment":
        frames[4]["players"][0]["identity_status"] = "assigned"
    elif fault == "foreign_boundary":
        frames[4]["players"][0]["boundary_reason"] = "cut"
    elif fault == "human":
        p["provenance"] = dict(human_confirmed=True)
    elif fault == "extra_guide":
        frames[2]["players"][2]["position"] = [42, 40]
        ticks[2]["detections"][2]["center_plot"] = [42, 40]
    elif fault == "guide_missing":
        v["position"] = None
    elif fault == "guide_far":
        v["position"] = [24, 37]
    elif fault == "third":
        w["position"] = v["position"]
    elif fault == "opposed":
        ticks[11]["detections"].append(
            dict(
                d,
                detection_id="far",
                center_plot=[61, 22],
                visual_identity_scores={"u": 0.9},
            )
        )
    elif fault == "too_close":
        d["center_plot"] = v["position"]
    elif fault == "unidentified":
        for i in range(7, 12):
            ticks[i]["detections"][-2]["visual_identity_scores"] = {}
    elif fault == "shared":
        d["shared_uids"] = ["u", "v"]
    assert not rule.proposals(raw, route, src)


@pytest.mark.parametrize("separate", [True, False])
def test_reject_unreachable_exit_unless_a_new_segment_begins(scene, separate):
    for f in scene[1]["frames"][16:]:
        f["players"][0].update(
            position=[41.4, 40],
            position_source="prior_only",
            method="v2_last_or_next_location",
            identity_status="ambiguous",
            break_before=separate,
        )
    assert bool(rule.proposals(*scene)) is separate
