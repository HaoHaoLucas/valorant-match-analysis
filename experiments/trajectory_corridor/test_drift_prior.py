"""Only a supported, self-consistent replacement can displace a remote prior."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import drift_prior as rule

_REASON = "unsupported_prior_reacquisition"


@pytest.fixture(autouse=True)
def surface(monkeypatch):
    registered = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: registered)


def _scene(opening=True):
    roster = [
        dict(player_uid=q, team_uid=t, agent=agent)
        for q, t, agent in [
            ("p", "a", "sage"),
            ("g", "a", "neon"),
            ("h", "a", "fade"),
            ("o", "b", "raze"),
        ]
    ]
    frames, native, ticks = [], [], []
    marker = [80, 80]
    right = 30 if opening else 40
    for i in range(60):
        stamp = dict(video_ms=100 * i, view_valid=True, round_uid="round")
        ds = []
        players = {
            r["player_uid"]: dict(
                player_uid=r["player_uid"],
                position=None,
                position_source=None,
                identity_status="unassigned",
                life_state="alive",
                life_segment_id=1,
                observation_ids=[],
            )
            for r in roster
        }

        def det(key, xy, u, score=0.9, team="a"):
            oid = f"{key}-{i}"
            ds.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid=team,
                    detector_score=0.8,
                    visual_identity_scores={u: score},
                )
            )
            return oid

        def anchor(p, xy, score=0.9):
            oid = det(p["player_uid"], xy, p["player_uid"], score)
            p.update(
                position=xy,
                method="v2_track_assignment",
                identity_status="assigned",
                position_source="observed",
                observation_ids=[oid],
            )

        x = 20 + 0.2 * i
        anchor(players["g"], [x, 30])
        anchor(players["h"], [45, 17])
        p = players["p"]
        if i >= right or (not opening and i <= 14):
            anchor(p, [x, 31])
        if i == right:
            p.update(break_before=True, boundary_reason=_REASON)
        original = deepcopy(players)
        if opening:
            if 7 <= i <= 12:
                det("free", [x, 30.7], "p", 0.2)
            if i < right:
                p.update(method="unsupported_identity_prior")
            if 17 <= i <= 23:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    identity_status="ambiguous",
                    position=marker,
                )
            if i == 20:
                anchor(p, marker, 0.3)
                p.update(identity_status="ambiguous", position_source="tracked")
        else:
            if i < 14 or i > 42:
                det("background", marker, "p", team="b" if i < 14 else "a")
            if 14 < i < right:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    identity_status="ambiguous",
                    position=[22.8, 31] if i < 22 else marker,
                )
                if 22 <= i <= 26:
                    p.update(method="v2_bracket", position_source="interpolated")
                if i in (22, 24, 26):
                    anchor(p, marker)
                    original["p"] = deepcopy(p)
                    if i == 22:
                        p.update(break_before=True, boundary_reason=_REASON)
                if i in (16, 31):
                    anchor(original["p"], [x, 31])
        frames.append(dict(stamp, players=list(players.values())))
        native.append(dict(stamp, players=list(original.values())))
        ticks.append(dict(stamp, detections=ds))
    provenance = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        roster=roster,
        map_uid="map",
        frames=native,
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        roster=roster,
        map_uid="map",
        frames=frames,
        provenance=dict(upstream=provenance),
    )
    return raw, route, dict(map_name="Lotus", map_id="map", media_sha256="media")


@pytest.mark.parametrize("opening", [False, True])
def test_two_witnessed_recoveries(opening):
    raw, route, src = _scene(opening)
    before = deepcopy((raw, route))
    (w,) = rule.proposals(raw, route, src)
    assert (raw, route) == before
    assert w["player_uid"] == "p" and w["guide"] == "g"
    assert w["reason"] == (
        "isolated_opening_prior" if opening else "static_remote_prior"
    )
    pts = w["points"]
    assert [p["video_ms"] for p in pts] == [
        100 * i for i in (range(30) if opening else range(15, 40))
    ]
    assert all(
        29 <= p["position"][1] <= 32 and set(p) == {"video_ms", "position"} for p in pts
    )
    assert all(
        dist(p["position"], q["position"]) <= 0.8 + 1e-8 for p, q in pairwise(pts)
    )


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "bind",
        "no_surface",
        "mirror",
        "cut",
        "raw_cut",
        "tick_cut",
        "replay",
        "invalid",
        "dead",
        "life",
        "native_life",
        "verified",
        "human",
        "teleport",
        "event",
        "guide_event",
        "guide_break",
        "guide_disappears",
        "guide_conflict",
        "guide_denied",
        "guide_duplicate",
        "guide_drift",
        "return_duplicate",
        "native_duplicate",
        "many_guides",
        "pov",
        "contradiction",
        "raw_claim",
        "wrong_team",
        "foreign_marker",
        "marker_shared",
        "marker_arc",
        "marker_denied",
        "strong_elsewhere",
        "weak_return",
        "unreachable_exit",
        "missing_exit",
        "not_a_prior",
        "bad_prior",
        "boundary",
    ],
)
def test_no_override_of_protected_or_unconfirmed_positions(opening, fault, monkeypatch):
    raw, route, src = _scene(opening)
    fs = route["frames"]
    orig = raw["frames"]
    ticks = raw["observations"]
    end = 30 if opening else 40
    m = 20 if opening else 24
    d = ticks[m]["detections"][-1]
    if fault == "partial":
        raw["minimap_team_uid"] = "a"
    elif fault == "bind":
        src["map_name"] = "bind"
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "mirror":
        raw["roster"][2]["agent"] = "sage"
    elif fault == "cut":
        fs[19]["cut"] = True
    elif fault == "raw_cut":
        orig[19]["cut"] = True
    elif fault == "tick_cut":
        ticks[end + 1]["validity"] = dict(cut=True)
    elif fault == "replay":
        fs[19]["broadcast_replay"] = True
    elif fault == "invalid":
        fs[19]["view_valid"] = False
    elif fault == "dead":
        orig[19]["players"][0]["life_state"] = "dead"
    elif fault in ("life", "native_life"):
        (fs if fault == "life" else orig)[19]["players"][1]["life_segment_id"] = 2
    elif fault == "verified":
        fs[18]["players"][0]["verified_displacement"] = True
    elif fault == "human":
        orig[19]["players"][1]["provenance"] = dict(human_confirmed=True)
    elif fault == "teleport":
        orig[19]["players"][0]["method"] = "native_teleport_occluded"
    elif fault in ("event", "guide_event"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="p" if fault == "event" else "g",
                previous_video_ms=1500,
                video_ms=5000,
            )
        ]
    elif fault == "guide_break":
        fs[17]["players"][1]["break_before"] = True
    elif fault == "guide_disappears":
        fs[17]["players"][1]["position"] = None
    elif fault == "guide_conflict":
        orig[19]["players"][1]["identity_conflict"] = True
    elif fault == "guide_denied":
        ticks[19]["detections"][0]["suppressed_uids"] = ["g"]
    elif fault == "guide_duplicate":
        fs[19]["players"][2]["observation_ids"] = ["g-19"]
    elif fault == "guide_drift":
        ticks[19]["detections"][0]["center_plot"] = [68, 36]
    elif fault == "return_duplicate":
        fs[end]["players"][2]["observation_ids"] = [f"p-{end}"]
    elif fault == "native_duplicate":
        orig[19]["players"][2]["observation_ids"] = ["g-19"]
    elif fault == "many_guides":
        for f, t in zip(fs, ticks):
            g, h = f["players"][1:3]
            h["position"] = g["position"]
            t["detections"][1]["center_plot"] = g["position"]
    elif fault == "pov":
        ticks[16]["detections"][0]["named_pov_evidence"] = dict(player_uid="p")
    elif fault == "contradiction":
        orig[17]["players"][0]["position"] = [26, 70]
    elif fault == "raw_claim":
        orig[m]["players"][2]["observation_ids"] = [d["detection_id"]]
    elif fault == "wrong_team":
        d["visual_team_uid"] = "b"
    elif fault == "foreign_marker":
        fs[m]["players"][0]["position"] = [34, 42]
    elif fault == "marker_shared":
        fs[m]["players"][2]["observation_ids"] = [d["detection_id"]]
    elif fault == "marker_arc":
        d["native_arc_evidence"] = dict(team_uid="a")
    elif fault == "marker_denied":
        d["suppressed_uids"] = ["p"]
    elif fault == "strong_elsewhere":
        ticks[18]["detections"].append(
            dict(
                d,
                detection_id="alt",
                visual_identity_scores={"p": 0.8},
                center_plot=[15, 60],
            )
        )
    elif fault == "weak_return":
        for t in ticks[end : end + 6]:
            t["detections"][2]["visual_identity_scores"] = {}
    elif fault == "unreachable_exit":
        fs[end + 1]["players"][0]["position"] = [65, 55]
    elif fault == "missing_exit":
        fs[end]["players"][0].pop("break_before")
    elif fault == "not_a_prior":
        fs[19]["players"][0]["position_source"] = "observed"
    elif fault == "bad_prior":
        fs[19]["players"][0]["position"] = [30, 30]
    elif fault == "boundary":
        fs[17]["players"][0]["boundary_reason"] = "forced"
    assert rule.proposals(raw, route, src) == []


@pytest.mark.parametrize(
    "fault",
    [
        "no_split",
        "strong",
        "occupied",
        "tie",
        "short",
        "denied",
        "raw_observation",
        "duplicate",
        "same_center",
        "no_champion",
    ],
)
def test_opening_requires_a_weak_isolated_marker_and_distinct_contact(fault):
    raw, route, src = _scene()
    ticks = raw["observations"]
    if fault == "no_split":
        route["frames"][0]["players"][0]["method"] = None
    elif fault == "strong":
        ticks[20]["detections"][-1]["visual_identity_scores"] = {"p": 0.95}
    elif fault == "occupied":
        for i in (8, 9):
            raw["frames"][i]["players"][2]["observation_ids"] = [f"free-{i}"]
    elif fault == "tie":
        for tick in ticks[7:13]:
            tick["detections"][-1]["visual_identity_scores"] = {"p": 0.2, "g": 0.2}
    elif fault == "short":
        for tick in ticks[8:12]:
            tick["detections"].pop()
    elif fault == "denied":
        ticks[9]["detections"][-1]["suppressed_uids"] = ["p"]
    elif fault == "raw_observation":
        raw["frames"][15]["players"][0]["position"] = [23, 30]
    elif fault == "duplicate":
        boxes = ticks[10]["detections"]
        boxes.append(dict(boxes[-1], detection_id="dupe"))
    elif fault == "same_center":
        for tick in ticks[7:13]:
            tick["detections"][-1]["center_plot"] = tick["detections"][0]["center_plot"]
    elif fault == "no_champion":
        for tick in ticks[7:13]:
            tick["detections"][1]["visual_identity_scores"] = {}
    assert not rule.proposals(raw, route, src)


@pytest.mark.parametrize(
    "fault",
    [
        "monotone",
        "late",
        "early",
        "short",
        "denied",
        "wrong",
        "far",
        "missing",
        "shared",
    ],
)
def test_background_requires_two_sided_evidence(fault):
    raw, route, src = _scene(False)
    ticks = raw["observations"]
    if fault == "monotone":
        for tick in ticks[:14]:
            tick["detections"][-1]["visual_team_uid"] = "a"
    elif fault == "late":
        for tick in ticks[43:]:
            tick["detections"].pop()
    elif fault == "early":
        for tick in ticks[:14]:
            tick["detections"].pop()
    elif fault == "short":
        route["frames"][24]["players"][0]["method"] = None
    elif fault == "denied":
        ticks[31]["detections"][-1]["suppressed_uids"] = ["p"]
    elif fault == "wrong":
        ticks[16]["detections"][-1]["visual_identity_scores"] = {"g": 0.97}
    elif fault == "far":
        raw["frames"][16]["players"][0]["position"] = [40, 60]
    elif fault == "missing":
        raw["frames"][16]["players"][0].update(
            position=None, identity_status="unassigned", observation_ids=[]
        )
    elif fault == "shared":
        route["frames"][31]["players"][2]["observation_ids"] = ["p-31"]
    assert not rule.proposals(raw, route, src)


@pytest.mark.parametrize("claim", ["both", "one", "third"])
def test_only_explicit_pair_can_share_the_reacquisition_box(claim):
    raw, route, src = _scene(False)
    p, g, h = route["frames"][40]["players"][:3]
    for actor in raw["frames"][40]["players"][:2]:
        actor.update(position=None, observation_ids=[], identity_status="unassigned")
    for actor in [p, g] + ([h] if claim == "third" else []):
        actor.update(
            position=g["position"],
            observation_ids=["g-40"],
            position_source="group_shared",
            identity_status="ambiguous",
        )
    if claim == "one":
        p["position_source"] = "tracked"
    assert bool(rule.proposals(raw, route, src)) == (claim == "both")
