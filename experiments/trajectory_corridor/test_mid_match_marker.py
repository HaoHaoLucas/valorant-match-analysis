"""A brief off-map track alone must never authorize a mid-round rewrite."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import mid_match_marker, recovery_review


def _detection(i, uid, xy, score=0.9):
    return dict(
        detection_id=f"{i}-{uid}",
        center_plot=xy,
        visual_team_uid="blue",
        detector_score=score,
        visual_identity_scores={uid: 0.95},
    )


def _portrait(uid, box):
    return dict(
        player_uid=uid,
        life_state="alive",
        position=box["center_plot"],
        observation_ids=[box["detection_id"]],
        method="v2_track_assignment",
        position_source="observed",
        identity_status="assigned",
    )


def _held(anchor):
    return dict(
        player_uid="x",
        life_state="alive",
        method="v2_last_or_next_location",
        position=anchor["position"],
        position_source="prior_only",
        identity_status="ambiguous",
        observation_ids=[],
        support_ids=anchor["observation_ids"],
    )


@pytest.fixture
def scene(monkeypatch):
    alpha = np.full((201, 201), 255, dtype=np.uint8)
    alpha[:, :14] = 0
    monkeypatch.setattr(mid_match_marker, "load", lambda *args: Surface(alpha))
    roster = [
        dict(player_uid=uid, team_uid="blue", agent=agent)
        for uid, agent in [
            ("x", "fade"),
            ("g", "sage"),
            ("h", "harbor"),
            ("y", "viper"),
        ]
    ]
    fs, native, ticks = [], [], []
    for i in range(62):
        stamp = dict(video_ms=100 * i, round_uid="round", view_valid=True)
        boxes = [
            _detection(i, "g", [40, 53]),
            _detection(i, "h", [45, 53]),
            _detection(i, "y", [43.5, 53.25]),
        ]
        guides = [_portrait("g", boxes[0]), _portrait("h", boxes[1])]
        empty = dict(
            position=None,
            life_state="alive",
            identity_status="unassigned",
            observation_ids=[],
        )
        other = dict(empty, player_uid="y")
        orig = dict(empty, player_uid="x")
        if i <= 7 or i >= 57:
            xy = [42, 51] if i <= 7 else [42.5 + (i - 58) * 0.05, 53]
            real = _detection(i, "x", xy)
            boxes.append(real)
            p = _portrait("x", real)
            orig = deepcopy(p)
            if i == 57:
                p.update(
                    break_before=True, boundary_reason="unsupported_prior_reacquisition"
                )
        elif i < 14:
            p = _held(fs[7]["players"][0])
        elif i == 28:
            marker = _detection(i, "x", [2, 20], 0.5)
            boxes.append(marker)
            p = _portrait("x", marker)
            p.update(
                position_source="tracked",
                break_before=True,
                boundary_reason="unsupported_prior_reacquisition",
                identity_support_ids=[marker["detection_id"]],
            )
        elif 28 < i < 32:
            p = _held(fs[28]["players"][0])
        else:
            p = dict(
                orig,
                break_before=True,
                method="expired_observer_prior"
                if i < 28
                else "unsupported_identity_prior",
            )
            if 32 <= i < 42:
                boxes.append(_detection(i, "x", [2, 20], 0.45))
        fs.append(dict(stamp, players=[deepcopy(p), *guides, other]))
        native.append(dict(stamp, players=[orig, *deepcopy(guides), deepcopy(other)]))
        ticks.append(dict(stamp, detections=boxes))
    origin = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        map_uid="map",
        roster=roster,
        observations=ticks,
        frames=native,
        provenance=origin,
    )
    route = dict(
        map_uid="map", roster=roster, frames=fs, provenance=dict(upstream=origin)
    )
    source = dict(map_id="map", media_sha256="media", map_name="pearl")
    return raw, route, source, dict(accepted=[], conflicts=[])


def _run(scene):
    raw, route, source, previous = scene
    return mid_match_marker.proposals(raw, route, source, previous=previous)


def test_only_confirmed_target_sets_position_and_all_breaks_survive(scene):
    _, route, _, previous = scene
    # A different player's prior estimate may coincide with an occluding
    # portrait. It supplies neither the target's identity nor its coordinates.
    previous["accepted"].append(
        dict(player_uid="y", points=[dict(video_ms=2800, position=[43.5, 53.25])])
    )
    before = deepcopy(scene)
    (w,) = _run(scene)
    assert w["player_uid"] == "x"
    assert w["corroborating_uids"] == ["g", "h"]
    assert w["witness_ms"] == [500, 600, 700, 5700, 5800, 5900]
    assert w["coverage_ticks"] == 43
    assert [p["video_ms"] for p in w["points"]] == list(range(1400, 5700, 100))
    for p in w["points"]:
        original = route["frames"][p["video_ms"] // 100]["players"][0]
        assert p["position"] == [42.5, 53]
        assert p.get("break_before") == original.get("break_before")
        assert p.keys() <= {"video_ms", "position", "break_before"}
    result = recovery_review.extend_review(
        route, previous, [dict(w, rule="mid_match_marker")]
    )
    assert len(result["accepted"]) == 2 and not result["conflicts"]
    assert scene == before


@pytest.mark.parametrize(
    ("stream", "index", "player", "change"),
    [
        ("route", 28, 0, dict(position_source="observed")),
        ("route", 28, 0, dict(identity_support_ids=["28-x", "27-x"])),
        ("route", 28, 0, dict(break_before=False)),
        ("route", 28, 0, dict(boundary_reason="shot_change")),
        ("route", 28, 1, dict(observation_ids=["28-x"])),
        ("route", 29, 0, dict(support_ids=["other"])),
        ("route", 30, 0, dict(break_before=True)),
        ("route", 30, 0, dict(identity_status="assigned")),
        ("route", 33, 0, dict(position=[42, 51])),
        ("route", 35, 0, dict(break_before=False)),
        ("route", 39, 0, dict(boundary_reason="teleport")),
        ("route", 57, 0, dict(break_before=False)),
        ("route", 58, 0, dict(break_before=True)),
        ("route", 5, 0, dict(provenance=dict(human_confirmed=True))),
        ("route", 10, 2, dict(verified_displacement=True)),
        ("route", 26, 1, dict(position=[42, 55])),
        ("route", 19, 1, dict(break_before=True)),
        ("route", 32, 2, dict(identity_conflict=True)),
        ("raw", 33, 0, dict(position=[42, 51])),
        ("raw", 28, 0, dict(observation_ids=["28-x"])),
        ("raw", 32, 0, dict(verified_life_return=True)),
        ("raw", 13, 0, dict(break_before=True)),
        ("raw", 34, 0, dict(life_state="dead")),
        ("raw", 35, 1, dict(life_segment_id=2, life_state="unknown")),
        ("raw", 29, 2, dict(human_confirmed=True)),
        ("raw", 31, 2, dict(rejected_observation_ids=["31-h"])),
        ("raw", 36, 3, dict(observation_ids=["36-y"])),
        ("raw", 59, 1, dict(human_confirmed=True)),
    ],
)
def test_protect_observations_anchors_and_discontinuities(
    scene, stream, index, player, change
):
    source = scene[0 if stream == "raw" else 1]
    source["frames"][index]["players"][player].update(change)
    assert not _run(scene)


@pytest.mark.parametrize(
    ("tick", "box", "change"),
    [
        (22, 2, dict(human_confirmed=True)),
        (28, 3, dict(detector_score=0.95)),
        (28, 3, dict(native_portrait_evidence={})),
        (28, 3, dict(named_pov_evidence=dict(player_uid="x"))),
        (28, 3, dict(visual_team_uid="red")),
        (33, 2, dict(center_plot=[55, 53])),
        (39, 2, dict(visual_team_uid="red")),
        (31, 2, dict(detection_id="32-y")),
        (25, 2, dict(pov_uids=["g"])),
    ],
)
def test_marker_and_group_exclusions(scene, tick, box, change):
    scene[0]["observations"][tick]["detections"][box].update(change)
    assert not _run(scene)


@pytest.mark.parametrize("which", ["raw", "route", "tick"])
def test_shot_changes(scene, which):
    raw, route, _, _ = scene
    stream = dict(raw=raw["frames"], route=route["frames"], tick=raw["observations"])[
        which
    ]
    stream[16]["cut"] = True
    assert not _run(scene)


@pytest.mark.parametrize("uid", ["x", "g", "h"])
@pytest.mark.parametrize("kind", ["accepted", "conflicts"])
def test_previous_windows_reserve_target_and_evidence(scene, uid, kind):
    scene[3][kind].append(dict(player_uid=uid, points=[dict(video_ms=2500)]))
    assert not _run(scene)


@pytest.mark.parametrize("agent", ["Omen", "Yoru", "Jett", "NEON", "Raze"])
def test_mobility(scene, agent):
    scene[0]["roster"][0]["agent"] = agent
    assert not _run(scene)


def test_possible_relocation(scene):
    scene[0]["possible_visual_relocations"] = [
        dict(player_uid="g", video_ms=6500, previous_video_ms=5200)
    ]
    assert not _run(scene)


def test_no_repeated_marker(scene):
    for t in scene[0]["observations"][32:42]:
        t["detections"].pop()
    assert not _run(scene)


def test_missing_native_target_confirmation(scene):
    for f in scene[0]["frames"][58:]:
        f["players"][0]["identity_status"] = "ambiguous"
    assert not _run(scene)


def test_no_stationary_guide_confirmations(scene):
    for f in scene[0]["frames"][30:40]:
        f["players"][1]["identity_status"] = "ambiguous"
    assert not _run(scene)


def test_rival_portrait_away_from_group(scene):
    scene[0]["observations"][21]["detections"].append(_detection(21, "x", [70, 70]))
    assert not _run(scene)


def test_reachable_marker(scene, monkeypatch):
    alpha = np.full((201, 201), 255, dtype=np.uint8)
    alpha[:, :50] = 0
    monkeypatch.setattr(mid_match_marker, "load", lambda *args: Surface(alpha))
    for t in scene[0]["observations"][28:42]:
        for d in t["detections"]:
            if d["detection_id"].endswith("-x"):
                d["center_plot"] = [20, 53]
    for f in scene[1]["frames"][28:32]:
        f["players"][0]["position"] = [20, 53]
    # An off-map position near a boundary cannot be ruled out by speed alone.
    assert not _run(scene)


def test_on_map_track(scene, monkeypatch):
    alpha = np.full((201, 201), 255, dtype=np.uint8)
    monkeypatch.setattr(mid_match_marker, "load", lambda *args: Surface(alpha))
    assert not _run(scene)


def test_native_disagrees_during_anchor_confirmation(scene):
    scene[0]["frames"][58]["players"][0]["position"] = [60, 40]
    assert not _run(scene)


def test_no_touching_native_support(scene):
    scene[0]["frames"][23]["players"][0]["support_ids"] = ["23-x"]
    assert not _run(scene)


def test_no_cross_map_portal(scene):
    scene[2]["map_name"] = "Bind"
    assert not _run(scene)


def test_estimates_never_run_on_replay_assisted_capture(scene):
    scene[0]["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="Mismatched capture"):
        _run(scene)
