"""Paired portrait clocks use visual detections and actor times only."""

from dataclasses import replace

import pytest

from experiments.trajectory_corridor import adaptive
from src.vod_enrichment.trajectory_clock import ClockPolicy, fit_clock
from src.vod_enrichment.trajectory_latency import (
    DelayEvidence,
    PortraitGap,
    source_delay,
)
from src.vod_enrichment.trajectory_precision_clock import snapshot_timing
from src.vod_enrichment.trajectory_snapshot_phase import (
    portrait_timing,
    zero_reset_profile,
)


def fixture(first=0, *, number=2, deaths=(1500, 2600, 3900, 5300), reset=True):
    events = [dict(type="kill", targetId=i, t=t) for i, t in enumerate(deaths)]
    ticks = [first] + [t for t in range(400, 6500, 1000) if t > first]
    events.extend(
        dict(type="snapshot", t=t, actorId=str(i))
        for i, end in enumerate((1400, 2400, 3400, 4400, 6400, 6400))
        for t in ticks
        if t <= end
    )
    rnd = dict(roundNum=number, events=events, freezetimeEndT=10000, playerStates={})
    rep = dict(
        rounds=[rnd]
        + [
            dict(roundNum=i, events=[dict(type="snapshot", t=0)])
            for i in (3, 4, 5)
            if reset
        ]
    )
    feed = [
        dict(player_uid=f"map-{i}", video_ms=t + 300 + jitter)
        for i, (t, jitter) in enumerate(zip(deaths, (-80, 80, -60, 60)))
    ]
    gaps = [
        PortraitGap(v["player_uid"], v["video_ms"], v["video_ms"] - t - 150)
        for v, t in zip(feed, deaths)
    ]
    fit = fit_clock(events, feed, ClockPolicy(latency_ms=300))
    base = snapshot_timing(number, events, fit.sync(), latency_ms=300)
    return rep, rnd, fit, base, gaps


def test_map_profile_requires_repeated_distinct_resets():
    rep, *_ = fixture()
    rounds = rep["rounds"]
    assert zero_reset_profile(rounds)
    assert not zero_reset_profile(rounds[:2])
    assert not zero_reset_profile(rounds[:2] * 3)
    assert not zero_reset_profile(
        rounds
        + [
            dict(roundNum=i, events=[dict(type="snapshot", t=200)])
            for i in range(6, 16)
        ]
    )


def test_pairing_removes_per_victim_banner_polling_bias():
    rep, rnd, fit, base, gaps = fixture()
    result = portrait_timing(rep, rnd, fit, base, gaps[::-1])
    assert result.phase_ms == -20 and result.portrait_offset_ms == 150
    assert result.shift_ms == 145 and result.support == 4
    assert base.shift_ms == 0 and fit.clock.offset == 0
    assert portrait_timing(rep, rnd, fit, base, [gaps[0], gaps[3]]).shift_ms == 145
    outlier = replace(gaps[1], gap_ms=510)
    assert (
        portrait_timing(rep, rnd, fit, base, [gaps[0], outlier, *gaps[2:]]).support == 3
    )


def test_conflicting_short_repeated_and_unmatched_votes_abstain():
    rep, rnd, fit, base, gaps = fixture()
    a, b, c, d = gaps
    for votes in (
        [a, b],
        [a, a, d],
        [a, replace(d, gap_ms=d.gap_ms + 51)],
        [a, replace(d, video_ms=d.video_ms + 1)],
        [a, replace(d, player_uid="map-8")],
    ):
        assert (
            portrait_timing(rep, rnd, fit, base, votes).reason
            == "weak_portrait_support"
        )
    rejected = fit_clock(rnd["events"], [])
    assert (
        portrait_timing(
            rep, rnd, rejected, snapshot_timing(2, [], None, latency_ms=300), gaps
        ).reason
        == "unresolved"
    )
    with pytest.raises(ValueError):
        portrait_timing(rep, rnd, rejected, base, gaps)


def test_phase_must_have_one_unambiguous_explanation():
    assert portrait_timing(*fixture(325)).phase_ms == -20
    assert (
        portrait_timing(*fixture(325, deaths=(1500, 2600, 3900, 4800))).reason
        == "unconfirmed_phase"
    )
    assert portrait_timing(*fixture(550, number=1)).phase_ms == 95
    assert portrait_timing(*fixture(125, number=1)).shift_ms == 0
    assert portrait_timing(*fixture(0, reset=False)).shift_ms == 0
    assert (
        portrait_timing(
            *fixture(300, reset=False, deaths=(1240, 2600, 3900, 5050))
        ).shift_ms
        == -125
    )
    args = fixture(300, reset=False, deaths=(1240, 2600, 3900, 5050))
    assert portrait_timing(*args[:-1], args[-1][::2]).shift_ms == 0
    saved = fixture(350, reset=False, deaths=(1080, 2600, 3900, 4950))
    assert portrait_timing(*saved).shift_ms == saved[3].shift_ms < 0


@pytest.fixture
def capture(monkeypatch):
    rep, rnd, _, _, _ = fixture()
    key = "map-r002"
    ticks = []
    victims = rnd["events"][:4]
    for t in range(0, 7000, 100):
        detections = [
            dict(detector_score=1, visual_identity_scores={f"map-{i}": 1})
            for i, v in enumerate(victims)
            if t <= v["t"] + 100
        ]
        ticks.append(
            dict(
                round_uid=key,
                video_ms=t,
                view_valid=True,
                detections=detections + [{}],
                players=[],
            )
        )
    raw = dict(
        frames=ticks,
        observations=ticks,
        asset_id="asset",
        roster=[dict(player_uid=f"map-{i}") for i in range(4)],
        provenance=dict(media_sha256="video", matched_replay_positions_used=False),
    )
    feed = dict(
        round_uid=key,
        asset_id="asset",
        events=[
            dict(
                player_uid=f"map-{i}",
                video_ms=v["t"] + 300,
                source="named_opponent_killfeed",
            )
            for i, v in enumerate(victims)
        ],
    )
    route = dict(frames=ticks, provenance=dict(upstream=dict(media_sha256="video")))
    delay = source_delay([DelayEvidence("video", key, ())])
    monkeypatch.setattr(adaptive, "repair_discontinuities", lambda *_: [])
    return (rep, rnd, route, feed, delay), raw


def test_adaptive_portrait_arm_uses_raw_ticks_and_preserves_other_comparisons(capture):
    args, raw = capture
    record = adaptive.evaluate(*args, raw=raw, portrait_precision=True)
    counts = adaptive.summary([record])["portrait_comparison"]
    assert counts["reasons"] == {"zero_reset": 1}
    assert record.pop("portrait_comparison")["portrait_timing"]["shift_ms"] == 145
    assert record == adaptive.evaluate(*args, raw=raw)
    with pytest.raises(ValueError):
        adaptive.evaluate(*args, portrait_precision=True)
    with pytest.raises(ValueError):
        adaptive.evaluate(
            *args, raw=raw, portrait_precision=True, snapshot_precision=True
        )


def test_supplemental_portraits_need_an_existing_anchor_and_unique_roster(capture):
    args, raw = capture
    feed = args[3]
    feed["events"] = feed["events"][:2]
    feed["events"][1]["source"] = "unconfirmed"

    def compare():
        return adaptive.evaluate(*args, raw=raw, portrait_witnesses=True)

    result = compare()
    counts = adaptive.summary([result])["witness_comparison"]
    assert counts["reasons"] == {"portrait_witnesses": 1}
    receipt = result["witness_comparison"]
    assert receipt["portrait_timing"]["reason"] == "weak_portrait_support"
    assert receipt["witness_timing"]["shift_ms"] == 145
    assert receipt["witness_timing"]["support"] == 4
    assert receipt["timing"]["baseline"]["last"] == 2600
    feed["events"][0]["source"] = "unconfirmed"
    assert compare()["witness_comparison"]["witness_timing"]["shift_ms"] == 0
    raw["roster"].append(raw["roster"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        compare()


@pytest.mark.parametrize("case", ["cut", "outage", "return", "competitor"])
def test_supplemental_loss_rejects_ambiguous_transitions(capture, case):
    from src.vod_enrichment.trajectory_portrait_witnesses import _loss

    _, raw = capture
    ticks = raw["observations"]
    assert _loss(ticks, [], "map-0", 1800) == -150
    invalid = []
    if case == "cut":
        invalid = [1640]
    elif case == "outage":
        ticks[17]["detections"] = []
    elif case == "return":
        ticks[21]["detections"].append(ticks[16]["detections"][0])
    else:
        for tick in ticks[10:17]:
            tick["detections"][0]["visual_identity_scores"]["other"] = 0.9
    assert _loss(ticks, invalid, "map-0", 1800) is None


def test_scoring_uses_the_same_native_frames_and_unchanged_reference_keys(monkeypatch):
    from experiments.trajectory_corridor import clock_audit

    rep, rnd, fit, _, gaps = fixture()
    feed = [dict(player_uid=v.player_uid, video_ms=v.video_ms) for v in gaps]
    target = (10, 10)
    monkeypatch.setattr(
        clock_audit,
        "reference_samples",
        lambda *_: [("4", t, target, target, target) for t in (1400, 2400, 3400)],
    )
    frames = [
        dict(
            video_ms=t,
            view_valid=True,
            players=[
                dict(
                    player_uid="map-4",
                    life_state="alive",
                    identity_status="locked",
                    position_source="observed",
                    position=[15, 10] if t == 2400 else target,
                )
            ],
        )
        for t in range(0, 6100, 50)
    ]
    result = clock_audit.compare_snapshot_timing(
        rep, rnd, frames, feed, fit.policy, gaps=gaps
    )
    assert result["wide"]["prior"]["eligible"] == 3
    assert result["strict"]["updated"]["eligible"] == 2
    assert result["strict"]["updated"]["gain_accurate"] == 1
    for f in frames:
        f["players"][0]["position"] = [20, 20]
    other = clock_audit.compare_snapshot_timing(
        rep, rnd, frames, feed, fit.policy, gaps=gaps
    )
    assert other["portrait_timing"] == result["portrait_timing"]
    assert other["strict"]["updated"]["gain_accurate"] == 0
