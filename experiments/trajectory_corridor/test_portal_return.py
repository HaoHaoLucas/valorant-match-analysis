"""A relocation starts on an eligible new portrait, never at the old location."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import pytest

from .portal_return import proposals


def _scene(*, overlap=True):
    roster = [
        dict(player_uid="p", team_uid="home", agent="yoru"),
        dict(player_uid="g", team_uid="home", agent="sage"),
    ]
    frames, ticks, originals = [], [], []
    for i in range(17):
        stamp = dict(video_ms=100 * i, view_valid=True, round_uid="round")
        players, detections = [], []
        for u in ("p", "g"):
            p = dict(
                player_uid=u, life_state="alive", position=None, observation_ids=[]
            )
            players.append(p)
            if u == "p" and (i == 1 or overlap and 9 <= i < 14):
                continue
            xy = [60 + i / 4, 31 if u == "g" else 30]
            if i == 0 and u == "p":
                xy = [10, 40]
            oid = f"{u}-{i}"
            p.update(
                position=xy,
                position_source="observed",
                identity_status="assigned",
                observation_ids=[oid],
                method="v2_track_assignment",
            )
            detections.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid="home",
                    detector_score=0.9,
                    visual_identity_scores={u: 0.1 if i == 14 and u == "p" else 0.95},
                )
            )
        originals.append(dict(stamp, players=deepcopy(players)))
        if 1 <= i < 14:
            players[0].update(
                position=[10, 40],
                position_source="prior_only",
                method="v2_last_or_next_location",
                identity_status="ambiguous",
                observation_ids=[],
            )
        if i == 14:
            players[0].update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, detections=detections))
    origin = dict(matched_replay_positions_used=False, media_sha256="media")
    raw = dict(
        roster=roster,
        map_uid="map",
        frames=originals,
        observations=ticks,
        provenance=origin,
    )
    route = dict(
        roster=roster, map_uid="map", frames=frames, provenance=dict(upstream=origin)
    )
    return raw, route, dict(map_name="lotus", map_id="map", media_sha256="media")


@pytest.mark.parametrize("overlap", [False, True])
def test_first_new_observation_starts_a_separate_segment(overlap):
    args = _scene(overlap=overlap)
    original = deepcopy(args)
    (window,) = proposals(*args)
    assert args == original
    assert window["guide"] == ("g" if overlap else None)
    assert window["measured_ticks"] == (7 if overlap else 12)
    points = window["points"]
    assert [p["video_ms"] for p in points] == list(range(200, 1400, 100))
    assert [p["video_ms"] for p in points if p.get("break_before")] == [200]
    assert all(p["position"][0] >= 60 for p in points)
    assert all(dist(p["position"], q["position"]) <= 0.8 for p, q in pairwise(points))
    for i, point in enumerate(points, 2):
        observed = args[0]["frames"][i]["players"][0]["position"]
        if observed is not None:
            assert point["position"] == observed


@pytest.mark.parametrize(
    "fault",
    [
        "agent",
        "bind",
        "partial",
        "cut",
        "tick_cut",
        "raw_cut",
        "invalid",
        "raw_life",
        "death",
        "replay",
        "review",
        "protected",
        "movement",
        "guide_moved",
        "guide_cut",
        "no_guide",
        "weak_old",
        "weak_exit",
        "late_cut",
        "late_jump",
        "weak_arrival",
        "new_prior",
        "no_boundary",
        "claimed",
        "raw_claim",
        "old_owner",
        "ambiguous",
        "suppressed",
        "shared",
        "arc",
        "pov",
        "guide_denied",
        "duplicate",
        "competing",
        "early",
        "raw_disagrees",
        "raw_missing",
        "wrong_team",
        "absent_tick",
        "extra_jump",
        "interior_anchor",
        "no_landing",
    ],
)
def test_reject_unsupported_or_protected_jump(fault):
    raw, rt, src = _scene()
    fs, orig, ticks = rt["frames"], raw["frames"], raw["observations"]
    arrival = ticks[4]["detections"][0]
    if fault == "agent":
        rt["roster"][0]["agent"] = "sage"
    elif fault == "bind":
        src["map_name"] = "Bind"
    elif fault == "partial":
        raw["minimap_team_uid"] = "home"
    elif fault == "cut":
        fs[1]["cut"] = True
    elif fault == "tick_cut":
        ticks[12]["validity"] = {"cut": True}
    elif fault == "raw_cut":
        orig[8]["cut"] = True
    elif fault == "invalid":
        fs[10]["view_valid"] = False
    elif fault == "raw_life":
        orig[8]["players"][0]["life_state"] = "dead"
    elif fault == "death":
        fs[9]["players"][1]["life_state"] = "dead"
    elif fault == "replay":
        ticks[10]["broadcast_replay"] = True
    elif fault == "review":
        fs[6]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "protected":
        orig[8]["players"][0]["verified_displacement"] = True
    elif fault in ("movement", "guide_moved"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="g" if fault == "guide_moved" else "p",
                previous_video_ms=1300,
                video_ms=1900,
            )
        ]
    elif fault == "guide_cut":
        fs[11]["players"][1]["break_before"] = True
    elif fault == "no_guide":
        for i in range(9, 13):
            fs[i]["players"][1]["observation_ids"] = []
    elif fault == "weak_old":
        ticks[0]["detections"][0]["visual_identity_scores"] = {}
    elif fault == "weak_exit":
        ticks[16]["detections"][0]["visual_identity_scores"] = {}
    elif fault == "late_cut":
        ticks[16]["cut"] = True
    elif fault == "late_jump":
        fs[15]["players"][0]["break_before"] = True
    elif fault == "weak_arrival":
        for tick in ticks[2:8]:
            tick["detections"][0]["visual_identity_scores"] = {"p": 0.55}
    elif fault == "new_prior":
        fs[6]["players"][0]["position"] = [30, 40]
    elif fault == "no_boundary":
        fs[14]["players"][0].pop("break_before")
    elif fault == "claimed":
        fs[4]["players"][1]["observation_ids"] = ["p-4"]
    elif fault == "raw_claim":
        orig[4]["players"][1]["observation_ids"] = ["p-4"]
    elif fault == "old_owner":
        ticks[0]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "ambiguous":
        arrival["visual_identity_scores"]["g"] = 0.95
    elif fault == "suppressed":
        arrival["suppressed_uids"] = ["p"]
    elif fault == "shared":
        arrival["shared_uids"] = ["g"]
    elif fault == "arc":
        arrival["native_arc_evidence"] = {"team_uid": "other"}
    elif fault == "pov":
        ticks[10]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "guide_denied":
        ticks[10]["detections"][0]["suppressed_uids"] = ["g"]
    elif fault == "duplicate":
        arrival["detection_id"] = "p-5"
    elif fault == "competing":
        ticks[4]["detections"].append(
            dict(arrival, detection_id="other", center_plot=[10, 40])
        )
    elif fault == "early":
        ticks[1]["detections"].append(
            dict(arrival, detection_id="early", center_plot=[10, 40])
        )
    elif fault == "raw_disagrees":
        orig[5]["players"][0]["position"] = [22, 54]
    elif fault == "raw_missing":
        for f in orig[2:9]:
            f["players"][0].update(position=None, observation_ids=[])
    elif fault == "wrong_team":
        arrival["visual_team_uid"] = "away"
    elif fault == "absent_tick":
        del ticks[5]
    elif fault == "extra_jump":
        fs[10]["players"][0]["break_before"] = True
    elif fault == "interior_anchor":
        fs[9]["players"][0]["observation_ids"] = ["another"]
    elif fault == "no_landing":
        del fs[16]
        del orig[16]
        del ticks[16]
    assert proposals(raw, rt, src) == []


def _bridge(raw, route):
    frames = route["frames"]
    for i, f in enumerate(frames[1:14], 1):
        f["players"][0].update(
            position=[10 + 53.5 * i / 14, 40 - 10 * i / 14],
            position_source="interpolated",
            method="v2_bracket",
        )
    right = frames[14]["players"][0]
    right.pop("break_before")
    right.pop("boundary_reason")


def test_replace_impossible_bridge_from_first_visible_arrival():
    raw, route, src = _scene()
    _bridge(raw, route)
    (w,) = proposals(raw, route, src)
    assert w["points"][0] == dict(video_ms=200, position=[60.5, 30], break_before=True)
    route["frames"][7]["players"][0]["observation_ids"] = ["conflict"]
    assert not proposals(raw, route, src)


def test_short_tail_after_long_direct_track_needs_no_companion():
    raw, route, src = _scene(overlap=False)
    _bridge(raw, route)
    for tick in raw["observations"]:
        tick["detections"][-1]["visual_identity_scores"] = {}
    # Insert three more interpolated frames just before reacquisition.
    for fs in (route["frames"], raw["frames"], raw["observations"]):
        for f in fs[14:]:
            f["video_ms"] += 300
        for i in range(14, 17):
            new = deepcopy(fs[13])
            if "detections" in new:
                new["detections"] = []
            elif fs is raw["frames"]:
                for p in new["players"]:
                    p.update(
                        position=None, observation_ids=[], identity_status="unassigned"
                    )
            new["video_ms"] = i * 100
            fs.insert(i, new)
    (w,) = proposals(raw, route, src)
    assert w["guide"] is None and w["measured_ticks"] == 12
    raw["observations"][13]["detections"][0]["visual_identity_scores"] = {"p": 0.55}
    assert not proposals(raw, route, src)


@pytest.mark.parametrize("fault", ["none", "far", "weak", "shared", "boundary"])
def test_group_departure_preserves_the_last_old_observation(fault):
    raw, route, src = _scene()
    f = route["frames"]
    f[14]["players"][0].pop("boundary_reason")
    f[1]["players"][0].update(method="v2_visible_team_group", position=[10.1, 40])
    d = raw["observations"][2]["detections"][0]
    d["center_plot"] = [10.25, 40]
    raw["frames"][2]["players"][0]["position"] = d["center_plot"]
    if fault == "far":
        f[1]["players"][0]["position"] = [33, 44]
    if fault == "weak":
        d["visual_identity_scores"] = {"p": 0.3}
    if fault == "shared":
        raw["frames"][2]["players"][1]["observation_ids"] = ["p-2"]
    if fault == "boundary":
        f[2]["players"][0]["break_before"] = True
    result = proposals(raw, route, src)
    if fault == "none":
        (w,) = result
        assert w["points"][0]["video_ms"] == 300
        assert w["points"][0]["break_before"]
    else:
        assert not result


def test_neutral_team_reading_needs_raw_assignment_and_repeated_team_evidence():
    raw, route, src = _scene()
    raw["observations"][5]["detections"][0]["visual_team_uid"] = None
    assert proposals(raw, route, src)
    raw["frames"][5]["players"][0]["identity_status"] = "ambiguous"
    assert not proposals(raw, route, src)
    raw["frames"][5]["players"][0]["identity_status"] = "assigned"
    for tick in raw["observations"][3:7]:
        tick["detections"][0]["visual_team_uid"] = None
    assert not proposals(raw, route, src)


def test_native_occlusion_vetoes_overlap():
    raw, route, src = _scene()
    raw["frames"][11]["players"][1]["method"] = "native_teleport_occluded"
    assert not proposals(raw, route, src)


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "no_break",
        "no_cut",
        "competing",
        "unowned",
        "weak",
        "moved",
        "protected",
        "weak_exit",
        "missing_tail",
        "late_cut",
        "different_prior",
    ],
)
def test_future_arrival_cannot_displace_a_visible_departure(fault):
    raw, route, src = _scene(overlap=False)
    frames = route["frames"]
    native = raw["frames"]
    ticks = raw["observations"]
    right = frames[14]["players"][0]
    right.pop("break_before")
    right.pop("boundary_reason")
    ticks[14]["detections"][0]["visual_identity_scores"] = {"p": 0.95}
    for fs in (frames, native, ticks):
        for i, f in enumerate(fs):
            f["video_ms"] = 60 * i
        fs[1]["view_valid"] = False
    for i in range(2, 14):
        frames[i]["players"][0]["position"] = right["position"]
        xy = [10 + i / 4, 40]
        native[i]["players"][0]["position"] = xy
        ticks[i]["detections"][0]["center_plot"] = xy
    frames[2]["players"][0]["break_before"] = True
    native[13]["players"][0].update(
        position=None, observation_ids=[], identity_status="unassigned"
    )
    ticks[13]["detections"].pop(0)
    if fault == "no_break":
        frames[2]["players"][0].pop("break_before")
    elif fault == "no_cut":
        frames[1]["view_valid"] = True
    elif fault == "competing":
        ticks[5]["detections"].append(
            dict(ticks[5]["detections"][0], detection_id="tie")
        )
    elif fault == "unowned":
        native[6]["players"][0].update(position=None, observation_ids=[])
    elif fault == "weak":
        ticks[7]["detections"][0]["visual_identity_scores"] = {"p": 0.6}
    elif fault == "moved":
        raw["visual_relocations"] = [dict(player_uid="p", video_ms=450)]
    elif fault == "protected":
        native[10]["players"][0]["verified_displacement"] = True
    elif fault == "weak_exit":
        ticks[14]["detections"][0]["visual_identity_scores"] = {"p": 0.2}
    elif fault == "missing_tail":
        native[12]["players"][0].update(position=None, observation_ids=[])
        ticks[12]["detections"].pop(0)
    elif fault == "late_cut":
        frames[10]["cut"] = True
    elif fault == "different_prior":
        frames[12]["players"][0]["position"] = [12, 33]
    result = proposals(raw, route, src)
    if fault != "none":
        assert not result
        return
    (w,) = result
    assert w["reason"] == "portal_future_prior"
    points = w["points"]
    assert [p["video_ms"] for p in points if p.get("break_before")] == [120, 780]
    assert [p["position"] for p in points[:-1]] == [
        f["players"][0]["position"] for f in native[2:13]
    ]
    assert points[-1]["position"] == right["position"]
