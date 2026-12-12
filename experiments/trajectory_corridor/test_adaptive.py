"""Clocks use pre-assignment evidence and never depend on replay positions."""

from copy import deepcopy
from dataclasses import replace
import pytest

from src.vod_enrichment.trajectory_latency import (
    DelayEvidence,
    delay_evidence,
    source_delay,
)
from .adaptive import calibrate
from . import discontinuity


def capture():
    ticks = []
    for t in range(0, 1600, 100):
        ds = [dict(detector_score=0.9, visual_identity_scores={"other": 0.95})]
        if t <= 800:
            ds.append(dict(detector_score=0.9, visual_identity_scores={"player": 0.88}))
        ticks.append(
            dict(
                video_ms=t,
                view_valid=True,
                round_uid="r1",
                segment_id=int(t > 800),
                detections=ds,
            )
        )
    raw = dict(
        asset_id="vid",
        provenance=dict(media_sha256="m", matched_replay_positions_used=False),
        frames=deepcopy(ticks),
        observations=ticks,
    )
    feed = dict(
        round_uid="r1",
        asset_id="vid",
        events=[
            dict(player_uid="player", video_ms=1100, source="named_opponent_killfeed")
        ],
    )
    return raw, feed


def test_gap_is_measured_from_detector_ticks_across_a_death():
    raw, feed = capture()
    assert delay_evidence(raw, feed) == DelayEvidence("m", "r1", (250,))
    raw["frames"][8]["players"] = [dict(life_state="dead", position=[55, 33])]
    assert delay_evidence(raw, feed).gaps_ms == (250,)


@pytest.mark.parametrize(
    "error",
    ["replay", "cut", "lost", "duplicate", "unrelated", "missing", "native_cut"],
)
def test_ambiguous_gaps_have_no_vote(error):
    raw, feed = capture()
    if error == "replay":
        raw["observations"][8]["broadcast_replay"] = True
    if error == "cut":
        raw["observations"][9]["cut"] = True
    if error == "lost":
        raw["observations"][9]["detections"] = []
    if error == "duplicate":
        feed["events"] *= 2
    if error == "unrelated":
        feed["events"][0]["source"] = "inferred_death"
    if error == "missing":
        del raw["observations"][9]
    if error == "native_cut":
        raw["frames"][9]["validity"] = dict(cut=True)
    assert not delay_evidence(raw, feed).gaps_ms


def test_capture_integrity():
    raw, feed = capture()
    for bad in [
        dict(raw, asset_id="other"),
        dict(raw, observations=raw["observations"][::-1]),
        dict(
            raw, provenance=dict(media_sha256="m", matched_replay_positions_used=True)
        ),
    ]:
        with pytest.raises(ValueError):
            delay_evidence(bad, feed)


def test_calibration_isolated_by_video_with_explicit_fallback():
    a = DelayEvidence("a", "r1", (200, 250, 600))
    b = DelayEvidence("a", "r2", (250, 240))
    c = DelayEvidence("b", "r3", ())
    result = calibrate(dict(r1=a, r2=b, r3=c))
    assert result["a"].policy("a").latency_ms == 400
    assert result["b"].fallback == "insufficient_support"
    assert result["b"].latency_ms == 300
    assert (
        source_delay(
            [replace(a, gaps_ms=(0, 100, 300)), replace(b, gaps_ms=(600, 700))]
        ).fallback
        == "inconsistent_gaps"
    )
    with pytest.raises(ValueError):
        result["a"].policy("b")
    with pytest.raises(ValueError):
        source_delay([a, c])
    with pytest.raises(ValueError):
        source_delay([a, a])
    with pytest.raises(ValueError):
        calibrate(dict(r2=a))


def relocation(agent):
    prior = agent == "omen"
    frames = []
    ticks = []
    for i in range(11):
        direct = i in (0, 10)
        state = dict(
            player_uid="p",
            life_state="alive",
            identity_status="assigned" if direct else "ambiguous",
            position=[40 if i == 10 else (10 if prior else 10 + 3 * i), 25],
            position_source="observed"
            if direct
            else ("prior_only" if prior else "interpolated"),
            observation_ids=[str(i)] if direct else [],
            break_before=prior and i == 10,
            method="v2_track_assignment"
            if direct
            else ("v2_last_or_next_location" if prior else "v2_bracket"),
        )
        frames.append(
            dict(round_uid="r", video_ms=i * 100, players=[state], view_valid=True)
        )
        d = dict(
            detection_id=str(i),
            detector_score=0.9,
            visual_identity_scores=dict(p=0.95),
            center_plot=[40 if prior else 10, 25],
            visual_team_uid="A",
        )
        ticks.append(
            dict(
                video_ms=i * 100,
                detections=[d] if not prior or i >= 3 else [],
                view_valid=True,
            )
        )
    return dict(frames=deepcopy(frames), observations=ticks), dict(
        frames=frames, roster=[dict(player_uid="p", team_uid="A", agent=agent)]
    )


class Surface:
    def distance_at(self, point):
        return 0


@pytest.mark.parametrize("agent", ["omen", "phoenix"])
def test_visual_split_keeps_direct_assignments_and_tags_only_one_break(
    agent, monkeypatch
):
    monkeypatch.setattr(discontinuity, "registered_artwork", lambda _: Surface())
    raw, route = relocation(agent)
    audit = discontinuity.repair_discontinuities(raw, route, {})
    assert audit[0]["status"] == "applied"
    states = [f["players"][0] for f in route["frames"]]
    assert [i for i, p in enumerate(states) if p["break_before"]] == (
        [3] if agent == "omen" else [10]
    )
    assert states[5]["position"] == ([40, 25] if agent == "omen" else [10, 25])
    assert states[5]["identity_status"] == "ambiguous"
    assert states[0]["observation_ids"] == ["0"] and states[-1]["observation_ids"] == [
        "10"
    ]
    assert not any(p["observation_ids"] for p in states[1:-1])


@pytest.mark.parametrize(
    "cause", ["dead", "cut", "life", "owned", "ambiguous", "agent", "weak", "off_map"]
)
def test_protected_windows_are_unchanged(cause, monkeypatch):
    monkeypatch.setattr(
        discontinuity,
        "registered_artwork",
        lambda _: None if cause == "off_map" else Surface(),
    )
    raw, route = relocation("phoenix")
    if cause == "dead":
        route["frames"][4]["players"][0]["life_state"] = "dead"
    if cause == "cut":
        raw["observations"][3]["cut"] = True
    if cause == "life":
        route["frames"][2]["players"][0]["life_segment_id"] = "other"
    if cause == "agent":
        route["roster"][0]["agent"] = "viper"
    if cause == "owned":
        route["roster"].append(dict(player_uid="other", team_uid="B", agent="viper"))
    for f, o in zip(route["frames"], raw["observations"]):
        if cause == "owned":
            f["players"].append(
                dict(player_uid="other", observation_ids=[str(f["video_ms"] // 100)])
            )
        if cause == "ambiguous":
            o["detections"] *= 2
        if cause == "weak":
            o["detections"][0]["visual_identity_scores"]["p"] = 0.35
    previous = deepcopy(route)
    discontinuity.repair_discontinuities(raw, route, {})
    assert previous == route


@pytest.mark.parametrize(
    "failure", [None, "one_peer", "map", "no_break", "death", "carried", "reversed"]
)
def test_only_registered_direction_with_two_distinct_live_crossings(
    monkeypatch, failure
):
    raw, route = relocation("viper")
    reg = {
        "registration": {
            "overview_sha256": discontinuity.BIND_OVERVIEW
            if failure != "map"
            else "other"
        }
    }
    _, enter, leave = discontinuity.BIND_PORTALS[0]
    if failure == "reversed":
        enter, leave = leave, enter
    for i, f in enumerate(route["frames"]):
        p = f["players"][0]
        p["position"] = list(enter if not i else leave) if i in (0, 10) else [50, 45]
    for n, switch in enumerate((5, 8)):
        if failure == "one_peer" and n:
            continue
        uid = f"peer{n}"
        route["roster"].append(dict(player_uid=uid, agent="astra", team_uid="A"))
        for i, f in enumerate(route["frames"]):
            f["players"].append(
                dict(
                    player_uid=uid,
                    life_state="dead" if failure == "death" and i == 4 else "alive",
                    position_source="tracked" if failure == "carried" else "observed",
                    identity_status="assigned",
                    observation_ids=[uid + str(i)],
                    method="v2_track_assignment",
                    break_before=i == switch and failure != "no_break",
                    position=enter if i < 3 else (leave if i >= switch else [52, 50]),
                )
            )
    monkeypatch.setattr(discontinuity, "registered_artwork", lambda _: Surface())
    initial = deepcopy(route)
    audit = discontinuity.repair_discontinuities(raw, route, reg)
    if failure:
        assert route == initial
    else:
        assert audit[0]["break_ms"] == 800
        assert route["frames"][4]["players"][0]["position"] == list(enter)
        assert route["frames"][8]["players"][0]["position"] == list(leave)
        assert route["frames"][8]["players"][0]["break_before"]
        assert all(
            f["players"][1:] == g["players"][1:]
            for f, g in zip(initial["frames"], route["frames"])
        )
        assert all(
            f["players"][0]["identity_status"] == "ambiguous"
            for f in route["frames"][1:-1]
        )
