"""The crowd path may replace only a supported, isolated detector error."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import anchor_outlier as rule


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)


def _scene():
    roster = [
        dict(player_uid=q, agent=agent, team_uid="home")
        for q, agent in zip("pgh", ("sage", "sova", "omen"))
    ]
    fs, native, ticks = [], [], []
    for i in range(51):
        meta = dict(round_uid="round", video_ms=i * 100, view_valid=True)
        players, ds = [], []
        for u, offset in (("p", 0), ("g", -1), ("h", 1)):
            player = dict(
                player_uid=u,
                life_state="alive",
                position=None,
                position_source=None,
                identity_status="unassigned",
                observation_ids=[],
            )
            players.append(player)
            if u == "p" and 2 < i < 45 and i != 34:
                continue
            isolated = u == "p" and i == 34
            pos = [70, 60] if isolated else [20 + i / 10, 30 + offset]
            oid = f"{u}-{i}"
            player.update(
                method="v2_track_assignment",
                position=pos,
                position_source="observed",
                observation_ids=[oid],
                identity_status="assigned",
            )
            ds.append(
                dict(
                    detection_id=oid,
                    detector_score=0.5 if isolated else 0.95,
                    center_plot=pos,
                    visual_team_uid="home",
                    visual_identity_scores={u: 0.97},
                )
            )
        native.append(dict(meta, players=deepcopy(players)))
        p = players[0]
        if 2 < i < 34:
            p.update(
                method="v2_bracket",
                identity_status="ambiguous",
                position_source="interpolated",
                position=[20.2 + (i - 2) * (70 - 20.2) / 32, 30 + (i - 2) * 30 / 32],
            )
        if 34 < i < 45:
            p.update(
                method="v2_last_or_next_location",
                identity_status="ambiguous",
                position_source="prior_only",
                position=[70, 60],
            )
        if i == 45:
            p.update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
        fs.append(dict(meta, players=players))
        ticks.append(dict(meta, detections=ds))
    origin = dict(matched_replay_positions_used=False, media_sha256="asset")
    raw = dict(
        map_uid="m", roster=roster, frames=native, observations=ticks, provenance=origin
    )
    route = dict(
        map_uid="m", roster=roster, frames=fs, provenance=dict(upstream=origin)
    )
    return raw, route, dict(map_id="m", map_name="ascent", media_sha256="asset")


def test_replaces_interpolation_false_anchor_and_prior_without_moving_edges():
    raw, route, source = _scene()
    before = deepcopy((raw, route, source))
    (w,) = rule.proposals(raw, route, source)
    assert before == (raw, route, source)
    assert w["player_uid"] == "p"
    assert [p["video_ms"] for p in w["points"]] == list(range(300, 4500, 100))
    assert all(set(p) == {"position", "video_ms"} for p in w["points"])
    assert all(
        dist(p["position"], [20 + p["video_ms"] / 1000, 30]) < 0.25 for p in w["points"]
    )
    fs = route["frames"]
    points = [fs[2]["players"][0], *w["points"], fs[45]["players"][0]]
    assert all(dist(p["position"], q["position"]) <= 0.8 for p, q in pairwise(points))


@pytest.fixture
def burst(monkeypatch):
    raw, route, source = _scene()
    fs, native, ticks = route["frames"], raw["frames"], raw["observations"]
    mask = np.full((201, 201), 255, dtype=np.uint8)
    mask[100:140, 120:160] = 0
    surface = Surface(mask)
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    for f in fs[3:33]:
        f["players"][0].update(
            method="v2_last_or_next_location",
            position_source="prior_only",
            position=[20.2, 30],
        )
    icon = ticks[34]["detections"].pop(0)
    for i in (33, 35):
        key = f"p-{i}"
        for frames in (fs, native):
            frames[i]["players"][0] = dict(
                frames[34]["players"][0], observation_ids=[key]
            )
        ticks[i]["detections"].append(dict(icon, detection_id=key))
    fs[33]["players"][0].update(
        break_before=True, boundary_reason="unsupported_prior_reacquisition"
    )
    fs[34]["players"][0].update(
        method="v2_bracket",
        position_source="interpolated",
        observation_ids=[],
        support_ids=["p-33", "p-35"],
    )
    native[34]["players"][0] = deepcopy(native[32]["players"][0])
    # One unassigned duplicate near the two weak detector readings.
    ticks[31]["detections"].append(dict(icon, detection_id="extra"))
    return raw, route, source


def test_two_off_map_anchors_between_frozen_priors(burst):
    before = deepcopy(burst)
    (w,) = rule.proposals(*burst)
    assert before == burst
    assert (w["player_uid"], w["start_ms"], w["end_ms"]) == ("p", 200, 4500)
    assert [p["video_ms"] for p in w["points"]] == list(range(300, 4500, 100))
    assert all(
        dist(p["position"], [20 + p["video_ms"] / 1000, 30]) < 0.25 for p in w["points"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "on_map",
        "no_break",
        "bad_prior",
        "strong_anchor",
        "shared_anchor",
        "wrong_support",
        "exit_break",
        "early_duplicate",
        "second_track",
        "confirmed",
        "cut",
        "life",
        "pov",
        "relocation",
        "displaced",
    ],
)
def test_reject_off_map_burst(burst, fault, monkeypatch):
    raw, route, source = burst
    fs, nf, ticks = route["frames"], raw["frames"], raw["observations"]
    if fault == "on_map":
        surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
        monkeypatch.setattr(rule, "load", lambda *_: surface)
    elif fault == "no_break":
        fs[33]["players"][0]["break_before"] = False
    elif fault == "bad_prior":
        fs[22]["players"][0]["position"] = [24, 30]
    elif fault == "strong_anchor":
        ticks[35]["detections"][-1]["detector_score"] = 0.95
    elif fault == "shared_anchor":
        nf[35]["players"][2]["observation_ids"] = ["p-35"]
    elif fault == "wrong_support":
        fs[34]["players"][0]["support_ids"].append("p-45")
    elif fault == "exit_break":
        fs[35]["players"][0]["break_before"] = True
    elif fault == "early_duplicate":
        ticks[25]["detections"].append(ticks[31]["detections"].pop())
    elif fault == "second_track":
        ticks[31]["detections"][-1]["center_plot"] = [23, 30]
    elif fault == "confirmed":
        fs[35]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "cut":
        ticks[34]["cut"] = True
    elif fault == "life":
        nf[35]["players"][0]["life_state"] = "dead"
    elif fault == "pov":
        ticks[31]["detections"][-1]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "relocation":
        raw["visual_relocations"] = [dict(player_uid="p", video_ms=3400)]
    elif fault == "displaced":
        fs[35]["players"][0]["position"] = [69, 59]
    assert not rule.proposals(raw, route, source)


@pytest.fixture
def background(monkeypatch):
    raw, route, source = _scene()
    mask = np.full((201, 201), 255, dtype=np.uint8)
    mask[120:160, :] = 0
    surface = Surface(mask)
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    fs, nf, ticks = [], [], []
    for i in range(148):
        remote = i in (25, 85, 86, 87)
        j = 34 if remote else 2 if i <= 2 or i >= 145 else 3
        frame = deepcopy(raw["frames"][j])
        tick = deepcopy(raw["observations"][j])
        frame["video_ms"] = tick["video_ms"] = i * 100
        people = {p["player_uid"]: p for p in frame["players"]}
        for d in tick["detections"]:
            u = d["detection_id"][0]
            key = f"{u}-{i}"
            xy = d["center_plot"].copy()
            xy[0] = 20 + i / 10
            if u == "p" and remote:
                xy = [80 if i == 25 else 10, 70]
            people[u].update(position=xy, observation_ids=[key])
            d.update(center_plot=xy, detection_id=key)
        nf.append(frame)
        ticks.append(tick)
        route_frame = deepcopy(frame)
        fs.append(route_frame)
        p = route_frame["players"][0]
        if j == 3:
            p.update(
                position=fs[-2]["players"][0]["position"],
                identity_status="ambiguous",
                method="v2_last_or_next_location",
                position_source="prior_only",
            )
        if i in (84, 144):
            p.update(
                method="expired_observer_prior",
                position=None,
                position_source=None,
                identity_status="unassigned",
            )
        if 85 <= i <= 87:
            p["identity_status"] = "ambiguous"
        if i in (85, 145):
            p.update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
    raw.update(frames=nf, observations=ticks)
    route.update(frames=fs)
    return raw, route, source


def test_two_expired_priors_ignore_only_the_single_invalid_timestamp(background):
    raw, route, source = background
    (w,) = rule.proposals(*background)
    assert len(w["points"]) == 142
    for stream in (raw["frames"], route["frames"], raw["observations"]):
        stream[14]["view_valid"] = False
        stream[14]["video_ms"] = 1350
        for f in stream[15:]:
            f["video_ms"] -= 100
    raw["observations"][14]["detections"] = []
    (w,) = rule.proposals(raw, route, source)
    assert [p["video_ms"] for p in w["points"]] == list(range(300, 14400, 100))
    raw["frames"][14]["cut"] = True
    assert not rule.proposals(*background)


def test_gap_witness_must_come_from_the_candidate_window(background):
    raw, route, _ = background
    # At 250 ms the first guide before the gap is at 200 ms. The earlier
    # 100 ms observation belongs only to the identity confirmation interval.
    for stream in (raw["frames"], route["frames"], raw["observations"]):
        stream[3].update(view_valid=False, video_ms=250)
        for f in stream[4:]:
            f["video_ms"] -= 100
    raw["observations"][3]["detections"] = []
    assert rule.proposals(*background)
    for ally in route["frames"][2]["players"][1:]:
        ally["identity_status"] = "ambiguous"
    assert not rule.proposals(*background)


@pytest.mark.parametrize(
    "fault",
    [
        "weak_exit",
        "denied",
        "wrong_color",
        "strong",
        "confirmed",
        "on_map",
        "cut",
        "replay",
        "life",
        "second_identity",
        "raw_conflict",
        "raw_only_claim",
        "unexplained_break",
        "prior",
        "pov",
        "other_break",
    ],
)
def test_reject_two_expired_priors(background, fault, monkeypatch):
    raw, route, source = background
    fs, nf, ticks = route["frames"], raw["frames"], raw["observations"]
    if fault == "weak_exit":
        ticks[145]["detections"][0]["visual_identity_scores"] = {"p": 0.7}
    elif fault == "denied":
        ticks[86]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "wrong_color":
        ticks[85]["detections"][0]["visual_team_uid"] = "away"
    elif fault == "strong":
        ticks[25]["detections"][0]["detector_score"] = 0.95
    elif fault == "confirmed":
        fs[25]["players"][0]["verified_displacement"] = True
    elif fault == "on_map":
        monkeypatch.setattr(
            rule, "load", lambda *_: Surface(np.full((201, 201), 255, dtype=np.uint8))
        )
    elif fault == "cut":
        nf[76]["cut"] = True
    elif fault == "replay":
        ticks[87]["broadcast_replay"] = True
    elif fault == "life":
        fs[11]["players"][0]["life_state"] = "dead"
    elif fault == "second_identity":
        ticks[62]["detections"].append(
            dict(ticks[25]["detections"][0], detection_id="other", center_plot=[40, 40])
        )
    elif fault == "raw_conflict":
        nf[86]["players"][2]["observation_ids"] = ["p-86"]
    elif fault == "raw_only_claim":
        nf[86]["players"][0] = deepcopy(nf[83]["players"][0])
        nf[86]["players"][2]["observation_ids"] = ["p-86"]
    elif fault == "unexplained_break":
        fs[60]["players"][0]["break_before"] = True
    elif fault == "prior":
        fs[84]["players"][0]["method"] = "other"
    elif fault == "pov":
        ticks[25]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "other_break":
        fs[85]["players"][0]["boundary_reason"] = "other"
    assert not rule.proposals(raw, route, source)


@pytest.mark.parametrize(
    "fault",
    [
        "bind",
        "restricted",
        "no_surface",
        "cut",
        "raw_cut",
        "tick_cut",
        "replay",
        "late_replay",
        "invalid",
        "native_invalid",
        "life",
        "raw_life",
        "ally_life",
        "review",
        "raw_review",
        "relocation",
        "ally_relocation",
        "teleport",
        "no_break",
        "wrong_break",
        "mid_break",
        "left_break",
        "bad_prior",
        "other_anchor",
        "claimed",
        "raw_conflict",
        "raw_occupied",
        "weak_start",
        "weak_end",
        "wrong_side",
        "strong_pivot",
        "only_prior",
        "weak_pivot",
        "extra_remote",
        "extra_local",
        "pov",
        "arc",
        "duplicate",
        "denied",
        "no_support",
        "no_guide",
        "single_detection",
        "blocked_surface",
        "missing_ticks",
        "long_pause",
        "wrong_roster",
    ],
)
def test_reject_unsupported_excursion(fault, monkeypatch):
    raw, route, src = _scene()
    fs, nf, ticks = route["frames"], raw["frames"], raw["observations"]
    pivot = ticks[34]["detections"][0]
    if fault == "bind":
        src["map_name"] = "Bind"
    elif fault == "restricted":
        raw["minimap_team_uid"] = "home"
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "blocked_surface":
        monkeypatch.setattr(
            rule, "load", lambda *_: Surface(np.zeros((201, 201), dtype=np.uint8))
        )
    elif fault == "cut":
        fs[11]["cut"] = True
    elif fault == "raw_cut":
        nf[39]["validity"] = {"cut": True}
    elif fault == "tick_cut":
        ticks[15]["cut"] = True
    elif fault == "replay":
        ticks[16]["broadcast_replay"] = True
    elif fault == "late_replay":
        ticks[46]["broadcast_replay"] = True
    elif fault == "invalid":
        fs[22]["view_valid"] = False
    elif fault == "native_invalid":
        nf[20]["view_valid"] = False
    elif fault == "life":
        fs[15]["players"][0]["life_state"] = "dead"
    elif fault == "raw_life":
        nf[41]["players"][0]["life_state"] = "dead"
    elif fault == "ally_life":
        nf[24]["players"][1]["life_state"] = "dead"
    elif fault == "review":
        fs[29]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "raw_review":
        nf[15]["players"][2]["verified_displacement"] = True
    elif fault in ("relocation", "ally_relocation"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="p" if fault == "relocation" else "h",
                previous_video_ms=4000,
                video_ms=7000,
            )
        ]
    elif fault == "teleport":
        nf[20]["players"][0]["method"] = "native_teleport_occluded"
    elif fault == "no_break":
        fs[45]["players"][0]["break_before"] = False
    elif fault == "wrong_break":
        fs[45]["players"][0]["boundary_reason"] = "other"
    elif fault == "mid_break":
        fs[27]["players"][0]["break_before"] = True
    elif fault == "left_break":
        fs[2]["players"][0]["break_before"] = True
    elif fault == "bad_prior":
        fs[39]["players"][0]["position"] = [23, 65]
    elif fault == "other_anchor":
        fs[26]["players"][0]["observation_ids"] = ["g-26"]
    elif fault == "claimed":
        fs[34]["players"][1]["observation_ids"] = ["p-34"]
    elif fault == "raw_conflict":
        nf[34]["players"][1]["observation_ids"] = ["p-34"]
    elif fault == "raw_occupied":
        nf[12]["players"][0]["position"] = [50, 40]
    elif fault == "weak_start":
        for tick in ticks[:3]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif fault == "weak_end":
        for tick in ticks[45:]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif fault == "wrong_side":
        pivot["visual_team_uid"] = "opponent"
    elif fault == "strong_pivot":
        pivot["detector_score"] = 0.96
    elif fault == "only_prior":
        nf[34]["players"][0]["position_source"] = "prior_only"
    elif fault == "weak_pivot":
        pivot["visual_identity_scores"] = {"p": 0.2}
    elif fault == "extra_remote":
        ticks[30]["detections"].append(
            dict(pivot, detection_id="dup", visual_identity_scores={})
        )
    elif fault == "extra_local":
        ticks[40]["detections"].append(
            dict(pivot, detection_id="local", center_plot=[24, 31])
        )
    elif fault == "pov":
        ticks[10]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "arc":
        pivot["native_arc_evidence"] = {"team_uid": "opponent"}
    elif fault == "duplicate":
        pivot["detection_id"] = "p-46"
    elif fault == "denied":
        pivot["suppressed_uids"] = ["p"]
    elif fault == "no_support":
        for tick in ticks[3:34]:
            for d in tick["detections"]:
                d["visual_identity_scores"] = {}
    elif fault == "no_guide":
        for tick in ticks[3:34]:
            for d in tick["detections"]:
                d["suppressed_uids"] = ["p"]
    elif fault == "single_detection":
        for tick in ticks[3:34]:
            tick["detections"].pop()
    elif fault == "missing_ticks":
        del ticks[10:30]
    elif fault == "long_pause":
        for group in (fs, nf, ticks):
            for f in group[31:]:
                f["video_ms"] += 2000
    elif fault == "wrong_roster":
        nf[37]["players"].pop()
    assert not rule.proposals(raw, route, src)
