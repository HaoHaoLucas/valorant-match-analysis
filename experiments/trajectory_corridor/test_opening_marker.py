"""An off-map detection is insufficient evidence for any replacement path."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import opening_marker, recovery_review


@pytest.fixture(autouse=True)
def _surface(monkeypatch):
    alpha = np.full((201, 201), 255, dtype=np.uint8)
    alpha[:, :14] = 0
    monkeypatch.setattr(opening_marker, "load", lambda *args: Surface(alpha))


def _box(i, tag, xy, uid):
    return dict(
        detection_id=f"{i}-{tag}",
        center_plot=xy,
        visual_team_uid="blue",
        detector_score=0.9,
        visual_identity_scores={uid: 0.95},
    )


def _own(uid, box):
    return dict(
        player_uid=uid,
        life_state="alive",
        position=box["center_plot"],
        observation_ids=[box["detection_id"]],
        method="v2_track_assignment",
        position_source="observed",
        identity_status="assigned",
    )


def _scene(group):
    roster = [
        dict(player_uid=uid, team_uid="blue", agent=agent)
        for uid, agent in [
            ("x", "sage"),
            ("g", "jett"),
            ("h", "harbor"),
            ("y", "viper"),
        ]
    ]
    frames, raw_frames, ticks = [], [], []
    exit_frame = 66 if group else 32
    for i in range(exit_frame + 6):
        stamp = dict(video_ms=100 * i, round_uid="round", view_valid=True)
        guide = _box(i, "g", [61, 46], "g")
        other = _box(i, "h", [18, 25], "h")
        moving = _box(i, "y", [61 if i < 24 else 65, 46] if group else [80, 80], "y")
        marker = _box(i, "marker", [1, 80], "x")
        boxes = [guide, other, moving, marker]
        team = [_own("g", guide), _own("h", other), _own("y", moving)]
        if group and i < 24:
            team[2].update(
                method="v2_visible_team_group",
                identity_status="ambiguous",
                position_source="group_shared",
            )
        native = dict(
            player_uid="x",
            position=None,
            life_state="alive",
            observation_ids=[],
            identity_status="unassigned",
        )
        if i >= exit_frame:
            real = _box(i, "real", [67 if group else 62, 46], "x")
            boxes.append(real)
            if not group:
                boxes.remove(marker)
            player = _own("x", real)
            native = deepcopy(player)
            if i == exit_frame:
                player.update(
                    break_before=True, boundary_reason="unsupported_prior_reacquisition"
                )
        elif not group:
            player = _own("x", marker)
            player["position_source"] = "tracked"
            if i <= 8:
                real = _box(i, "raw", [62, 46.25], "x")
                native = _own("x", real)
                boxes.append(real)
        elif i < 18:
            player = _own("x", other)
            player.update(identity_status="ambiguous", position_source="group_shared")
            if i >= 10:
                player.update(
                    observation_ids=[],
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                )
            if i == 4:
                other["visual_identity_scores"] = {"x": 0.95}
                native = _own("x", other)
        else:
            player = _own("x", marker)
            native = deepcopy(player)
            if i == 18:
                player["break_before"] = True
        if group and 4 <= i <= 44:
            boxes.append(_box(i, "duplicate", [61.4, 46], "g"))
        if group and 55 <= i < exit_frame:
            boxes.append(
                _box(i, "emerging", [64 + (i - 54) / 4, 46], "y" if i < 64 else "x")
            )
        frames.append(dict(stamp, players=[player, *team]))
        raw_frames.append(dict(stamp, players=[native, *deepcopy(team)]))
        ticks.append(dict(stamp, detections=boxes))
    origin = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        map_uid="map",
        roster=roster,
        observations=ticks,
        frames=raw_frames,
        provenance=origin,
    )
    route = dict(
        map_uid="map", roster=roster, frames=frames, provenance=dict(upstream=origin)
    )
    return (
        raw,
        route,
        dict(map_id="map", map_name="lotus", media_sha256="media"),
        dict(accepted=[], conflicts=[]),
    )


def _run(raw, route, source, previous):
    return opening_marker.proposals(raw, route, source, previous=previous)


@pytest.mark.parametrize("group", [False, True])
def test_only_propose_positions_and_preserve_all_observations_and_breaks(group):
    args = _scene(group)
    before = deepcopy(args)
    (window,) = _run(*args)
    assert args == before
    raw, route, _, previous = args
    assert window["reason"] == (
        "opening_group_exit" if group else "opening_marker_stationary"
    )
    points = window["points"]
    assert [pt["video_ms"] for pt in points] == list(
        range(0, 6600 if group else 3200, 100)
    )
    assert [pt["video_ms"] for pt in points if pt.get("break_before")] == (
        [1800] if group else []
    )
    assert all(set(pt) <= {"video_ms", "position", "break_before"} for pt in points)
    assert all(60 <= pt["position"][0] <= 67 for pt in points)
    assert all(dist(p["position"], q["position"]) <= 0.8 for p, q in pairwise(points))
    if not group:
        assert all(
            pt["position"] == raw["frames"][i]["players"][0]["position"]
            for i, pt in enumerate(points[:9])
        )
    assert recovery_review.extend_review(route, previous, [window]) == dict(
        accepted=[window], conflicts=[]
    )


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "bind",
        "missing_map",
        "surface",
        "teleport",
        "moved",
        "guide_moved",
        "cut",
        "raw_cut",
        "detector_cut",
        "nonlive",
        "death",
        "raw_death",
        "confirmed",
        "raw_confirmed",
        "human_box",
        "verified_life",
        "guarded_guide",
        "pov",
        "reserved",
        "conflict",
        "reserved_guide",
        "no_break",
        "extra_break",
        "unknown_boundary",
        "bad_exit",
        "denied_exit",
        "bad_marker",
        "marker_moved",
        "duplicate",
        "denied",
        "competing",
        "native_gap",
    ],
)
def test_continuity_and_review_exclusions(group, fault, monkeypatch):
    raw, route, source, previous = _scene(group)
    frames = route["frames"]
    native = raw["frames"]
    ticks = raw["observations"]
    i = 25
    exit_frame = 66 if group else 32
    p = frames[i]["players"][0]
    marker = ticks[i]["detections"][3]
    if fault == "partial":
        raw["minimap_team_uid"] = "blue"
    elif fault == "bind":
        source["map_name"] = "bind"
    elif fault == "missing_map":
        source["map_name"] = None
    elif fault == "surface":
        monkeypatch.setattr(opening_marker, "load", lambda *args: None)
    elif fault == "teleport":
        raw["roster"][0]["agent"] = "yoru"
    elif fault in ("moved", "guide_moved"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="x" if fault == "moved" else "g",
                previous_video_ms=100,
                video_ms=8100,
            )
        ]
    elif fault == "cut":
        frames[i]["cut"] = True
    elif fault == "raw_cut":
        native[i]["cut"] = True
    elif fault == "detector_cut":
        ticks[i]["cut"] = True
    elif fault == "nonlive":
        frames[i]["view_valid"] = False
    elif fault == "death":
        p["life_state"] = "dead"
    elif fault == "raw_death":
        native[i]["players"][0]["life_state"] = "dead"
    elif fault == "confirmed":
        p["provenance"] = {"human_confirmed": True}
    elif fault == "raw_confirmed":
        native[i]["players"][0]["human_confirmed"] = True
    elif fault == "human_box":
        marker["human_confirmed"] = True
    elif fault == "verified_life":
        p["verified_life_return"] = True
    elif fault == "guarded_guide":
        frames[i]["players"][1]["verified_displacement"] = True
    elif fault == "pov":
        marker["named_pov_evidence"] = {"player_uid": "x"}
    elif fault in ("reserved", "conflict", "reserved_guide"):
        window = dict(
            player_uid="g" if fault == "reserved_guide" else "x",
            points=[dict(video_ms=2500, position=[33, 45])],
        )
        previous["conflicts" if fault == "conflict" else "accepted"].append(window)
    elif fault == "no_break":
        frames[exit_frame]["players"][0].pop("break_before")
    elif fault == "extra_break":
        p["break_before"] = True
    elif fault == "unknown_boundary":
        p["boundary_reason"] = "unknown"
    elif fault == "denied_exit":
        ticks[exit_frame]["detections"][-1]["suppressed_uids"] = ["x"]
    elif fault == "bad_exit":
        for tick in ticks[exit_frame:]:
            tick["detections"][-1]["visual_identity_scores"] = {"x": 0.15}
    elif fault == "bad_marker":
        marker["center_plot"] = [61, 46]
    elif fault == "marker_moved":
        p["position"] = marker["center_plot"] = [1, 75]
    elif fault == "duplicate":
        ticks[i]["detections"].append(deepcopy(marker))
    elif fault == "denied":
        marker["suppressed_uids"] = ["x"]
    elif fault == "competing":
        ticks[i]["detections"].append(_box(i, "competing", [20, 20], "x"))
    elif fault == "native_gap":
        native[i]["players"].pop(0)
    assert not _run(raw, route, source, previous)


@pytest.mark.parametrize(
    "fault",
    [
        "single_owner",
        "trusted_prefix",
        "no_group",
        "separated",
        "no_persistence",
        "no_duplicates",
        "no_exit",
        "weak_final",
        "claimed_support",
        "two_exits",
        "new_anchor",
    ],
)
def test_group_requires_positive_independent_evidence(fault):
    raw, route, source, previous = _scene(True)
    ticks = raw["observations"]
    frames = route["frames"]
    if fault == "single_owner":
        frames[4]["players"][2]["observation_ids"] = []
    elif fault == "trusted_prefix":
        frames[4]["players"][0].update(
            identity_status="assigned", position_source="observed"
        )
    elif fault == "separated":
        frames[12]["players"][3]["position"] = [64, 46]
    elif fault == "no_group":
        for frame in frames[:24]:
            frame["players"][3]["method"] = "v2_track_assignment"
    elif fault == "no_persistence":
        for t in ticks[66:]:
            t["detections"].pop(3)
    elif fault == "no_duplicates":
        for t in ticks[4:45]:
            t["detections"].pop()
    elif fault == "no_exit":
        for t in ticks[55:66]:
            t["detections"].pop()
    elif fault == "weak_final":
        ticks[65]["detections"][-1]["visual_identity_scores"] = {"x": 0.1}
    elif fault == "claimed_support":
        frames[60]["players"][1]["support_ids"] = ["65-emerging"]
    elif fault == "two_exits":
        ticks[60]["detections"].append(_box(60, "other", [65, 46], "x"))
    elif fault == "new_anchor":
        d = _box(25, "real", [30, 50], "x")
        ticks[25]["detections"].append(d)
        raw["frames"][25]["players"][0] = _own("x", d)
    assert not _run(raw, route, source, previous)


@pytest.mark.parametrize(
    "fault", ["no_start", "stolen_anchor", "moved", "no_guide", "observed_marker"]
)
def test_stationary_anchors_cannot_be_invented_or_borrowed(fault):
    raw, route, source, previous = _scene(False)
    first = raw["frames"][0]["players"][0]
    if fault == "no_start":
        first.update(position=None, observation_ids=[], identity_status="unassigned")
    elif fault == "stolen_anchor":
        route["frames"][0]["players"][2]["observation_ids"] = first["observation_ids"]
    elif fault == "moved":
        first["position"] = raw["observations"][0]["detections"][-1]["center_plot"] = [
            41,
            41,
        ]
    elif fault == "no_guide":
        route["frames"][18]["players"][1]["position"] = [50, 20]
    elif fault == "observed_marker":
        route["frames"][22]["players"][0]["position_source"] = "observed"
    assert not _run(raw, route, source, previous)
