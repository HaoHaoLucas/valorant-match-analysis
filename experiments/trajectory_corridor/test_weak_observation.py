"""Regression checks for review of unsupported positions only."""

from copy import deepcopy

import pytest

from .weak_observation import proposals


def capture(*, escort=False):
    roster = [
        dict(player_uid=u, team_uid="red", agent=agent)
        for u, agent in zip(("p", "q", "r"), ("sage", "sova", "brimstone"))
    ]
    frames, observations = [], []
    for i in range(9):
        tick = dict(video_ms=100 * i, round_uid="m-r001", view_valid=True)
        cells = [
            dict(
                player_uid=u,
                life_state="alive",
                position=[20 + i / 10, 20] if u == "q" else [45, 50],
                method="v2_track_assignment",
                observation_ids=[u + str(i)],
            )
            for u in ("p", "q", "r")
        ]
        if i in (0, 8):
            cells[0]["position"] = [21, 20] if escort else [40 + i / 10, 30]
        else:
            cells[0].update(position=None, method=None, observation_ids=[])
        det = dict(
            detection_id="d" + str(i),
            visual_team_uid="red",
            center_plot=[40 + i / 10, 30],
            detector_score=0.7,
            visual_identity_scores={"p": 0.07, "q": 0.01},
        )
        observations.append(dict(tick, detections=[] if escort or i == 4 else [det]))
        frames.append(dict(tick, players=cells))
    provenance = dict(media_sha256="video", matched_replay_positions_used=False)
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=provenance)
    )
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=deepcopy(frames),
        observations=observations,
        provenance=provenance,
    )
    source = dict(map_id="m", media_sha256="video", map_name="sunset")
    return raw, route, source


@pytest.mark.parametrize("escort", [False, True])
def test_fills_only_missing_positions(escort):
    inputs = capture(escort=escort)
    before = deepcopy(inputs)
    (proposal,) = proposals(*inputs)
    assert inputs == before
    assert proposal["guide"] == ("q" if escort else None)
    assert proposal["player_uid"] == "p"
    assert [p["video_ms"] for p in proposal["points"]] == list(range(100, 800, 100))
    assert proposal["points"][3]["position"] == pytest.approx(
        [20.4, 20] if escort else [40.4, 30]
    )


@pytest.mark.parametrize("escort", [False, True])
@pytest.mark.parametrize(
    "stop", ["cut", "dead", "life_segment", "replay", "relocation", "gap"]
)
def test_no_crossing_discontinuity(stop, escort):
    raw, route, source = capture(escort=escort)
    f = route["frames"][4]
    if stop == "cut":
        f["cut"] = True
    if stop == "dead":
        f["players"][0]["life_state"] = "dead"
    if stop == "life_segment":
        for i, f in enumerate(route["frames"]):
            f["players"][0]["life_segment_id"] = str(i >= 4)
    if stop == "replay":
        f["broadcast_replay"] = True
    if stop == "relocation":
        raw["possible_visual_relocations"] = [dict(player_uid="p", video_ms=400)]
    if stop == "gap":
        for seq in (route["frames"], raw["frames"], raw["observations"]):
            for f in seq[4:]:
                f["video_ms"] += 1000
    assert proposals(raw, route, source) == []


@pytest.mark.parametrize(
    "case",
    [
        "rival",
        "claimed",
        "uncertain",
        "too_weak",
        "duplicate",
        "jump",
        "no_color",
        "invalid",
    ],
)
def test_rejects_insufficient_portrait_evidence(case):
    raw, route, source = capture()
    for i, o in enumerate(raw["observations"]):
        for det in list(o["detections"]):
            if case == "rival":
                det["visual_team_uid"] = "blue"
            if case == "claimed":
                route["frames"][i]["players"][1]["observation_ids"] = [
                    det["detection_id"]
                ]
            if case == "uncertain":
                det["visual_identity_scores"]["q"] = 0.06
            if case == "too_weak":
                det["visual_identity_scores"]["p"] = 0.03
            if case == "duplicate" and i == 3:
                o["detections"].append(dict(det, detection_id="second"))
            if case == "jump" and i > 4:
                det["center_plot"] = [70, 70]
            if case == "no_color":
                det.pop("visual_team_uid")
            if case == "invalid":
                det["detector_score"] = float("nan")
    assert not proposals(raw, route, source)


@pytest.mark.parametrize("case", ["rival", "mixed", "one_side", "jump", "relocation"])
def test_cannot_infer_from_unreliable_companion(case):
    raw, route, source = capture(escort=True)
    if case == "rival":
        route["roster"][1]["team_uid"] = "blue"
    if case == "mixed":
        for f in route["frames"]:
            f["players"][2]["position"] = f["players"][1]["position"]
    if case == "one_side":
        route["frames"][0]["players"][0]["position"] = None
    if case == "jump":
        route["frames"][4]["players"][1]["position"] = [60, 60]
    if case == "relocation":
        raw["visual_relocations"] = [dict(player_uid="q", video_ms=800)]
    assert not proposals(raw, route, source)


@pytest.mark.parametrize(
    "case", ["grid", "roster", "timing", "truth", "media", "round"]
)
def test_provenance(case):
    raw, route, source = capture()
    if case == "grid":
        raw["frames"].pop()
    if case == "roster":
        route["frames"][0]["players"].append(route["frames"][0]["players"][0])
    if case == "timing":
        raw["observations"][0]["video_ms"] = 10
    if case == "truth":
        raw["provenance"]["matched_replay_positions_used"] = True
    if case == "media":
        source["media_sha256"] = "unknown"
    if case == "round":
        raw["observations"][0]["round_uid"] = "other"
    with pytest.raises(ValueError):
        proposals(raw, route, source)


@pytest.mark.parametrize("moving", [True, False])
def test_long_weak_interval_needs_stationary_centers(moving):
    raw, route, source = capture()
    sample = raw["observations"][1]["detections"][0]
    for i in range(9, 34):
        t = i * 100
        f = deepcopy(route["frames"][2])
        f["video_ms"] = t
        route["frames"].append(f)
        raw["frames"].append(deepcopy(f))
        xy = [40 + (i - 9) * 0.2 if moving else 40, 30]
        det = dict(
            sample,
            detection_id="long" + str(i),
            center_plot=xy,
            visual_identity_scores={
                "p": 0.08 if i in (9, 10, 33) else 0.005,
                "q": 0.001,
            },
        )
        raw["observations"].append(
            dict(video_ms=t, view_valid=True, round_uid="m-r001", detections=[det])
        )
    fills = proposals(raw, route, source)
    assert any(w["start_ms"] == 900 for w in fills) is not moving


def test_contradictory_portrait_prevents_group_only_recovery():
    raw, route, source = capture(escort=True)
    raw["observations"][3]["detections"] = [
        dict(
            detection_id="other",
            center_plot=[50, 50],
            visual_team_uid="red",
            detector_score=0.8,
            visual_identity_scores={"p": 0.8},
        )
    ]
    assert proposals(raw, route, source) == []


def test_no_bridge_across_existing_positions():
    raw, route, source = capture()
    route["frames"][4]["players"][0]["position"] = [41, 31]
    assert not proposals(raw, route, source)


def test_no_single_endpoint_escort():
    raw, route, source = capture(escort=True)
    route["frames"][-1]["players"][0]["position"] = [30, 40]
    assert not proposals(raw, route, source)


def test_route_replay_flag_vetoes_clean_capture():
    raw, route, source = capture()
    route["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="Mismatched capture"):
        proposals(raw, route, source)


def test_unsupported_map():
    raw, route, source = capture()
    assert not proposals(raw, route, dict(source, map_name="Bind"))
