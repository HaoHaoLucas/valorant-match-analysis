"""Contract tests for the RIB, killfeed and minimap clocks."""

import pytest

from src.vod_enrichment.trajectory_clock import (
    ClockPolicy,
    FrameIndex,
    RoundClock,
    align,
    fit_clock,
    inspect_round_order,
    shifted,
)
from experiments.trajectory_attribution import validation
from .clock_audit import compare_clocks, compare_delays


def anchors(*points):
    return (
        [dict(type="kill", t=t, targetId=i) for i, (t, v) in enumerate(points)],
        [dict(video_ms=v, player_uid=f"team-{i}") for i, (t, v) in enumerate(points)],
    )


def test_latency_and_diagnostic_shift_preserve_feed_fit():
    events, feed = anchors((1000, 5100), (3000, 7000))
    raw = align(events, feed)
    assert raw == dict(offset=4050, first=1000, last=3000, pairs=2, inliers=2)
    result = fit_clock(events, feed, ClockPolicy(latency_ms=300))
    assert result.audit()["max_residual_ms"] == 50
    assert result.audit()["feed_offset_ms"] == 4050
    assert result.clock.video_ms(1000) == 4750
    assert result.clock.rib_ms(4750) == 1000
    assert result.sync() == shifted(raw, -300)
    clock = RoundClock.from_sync(shifted(result.sync(), 100, first=0))
    assert clock.video_ms(0) == 3850
    assert clock.contains(0) and clock.contains(3000) and not clock.contains(3001)
    assert result.sync()["first"] == 1000 and raw["offset"] == 4050


def test_repeated_victims_do_not_anchor_either_side():
    events, feed = anchors((1000, 1100), (2000, 2100), (3000, 3100))
    result = fit_clock(events + events[:1], feed + feed[1:2])
    assert result.sync() is None and result.reason == "insufficient_unique_victims"
    assert result.pairs == ((3000, 3100),)
    assert result.audit()["max_residual_ms"] is None


def test_consensus_refits_inliers_only_and_is_order_independent():
    events, feed = anchors((1000, 2000), (2000, 3100), (3000, 4200), (4000, 9000))
    assert align(events, feed)["offset"] == 1150
    policy = ClockPolicy("consensus")
    fit = fit_clock(events, feed, policy)
    assert fit.sync() == dict(offset=1100, first=1000, last=3000, inliers=3, pairs=4)
    assert fit.sync() == fit_clock(events[::-1], feed[::-1], policy).sync()


@pytest.mark.parametrize(
    "pairs,reason",
    [
        ([(1000, 2000), (2000, 3600)], "ambiguous_offsets"),
        ([(1000, 1000), (2000, 2400), (3000, 3800)], "ambiguous_offsets"),
        ([(1000, 1100), (1000, 1150)], "insufficient_replay_span"),
        ([(1000, 1200), (1100, 1200)], "insufficient_video_span"),
        ([(1000, 1300), (1100, 1200)], "reversed_anchors"),
    ],
)
def test_consensus_rejections(pairs, reason):
    fit = fit_clock(*anchors(*pairs), ClockPolicy("consensus"))
    assert fit.reason == reason and fit.sync() is None


def frame(t, pos=None, cut=False):
    return dict(
        video_ms=t,
        view_valid=True,
        validity=dict(cut=cut),
        players=[
            dict(
                player_uid="p-8",
                position=pos,
                identity_status="assigned",
                life_state="alive",
            )
        ],
    )


def test_nearest_frame_limits_and_no_fallback_across_cut():
    a, b = frame(100), frame(250)
    index = FrameIndex([a, b])
    assert index.nearest(175) is b and index.nearest(25) is a
    assert index.nearest(325) is b and index.nearest(326) is None
    assert FrameIndex([a, frame(150, cut=True)]).nearest(140) is None
    assert FrameIndex([]).nearest(0) is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0"])
def test_time_must_be_finite(bad):
    with pytest.raises(ValueError):
        ClockPolicy(latency_ms=bad)
    with pytest.raises(ValueError):
        FrameIndex([frame(bad)])
    with pytest.raises(ValueError):
        fit_clock(*anchors((0, bad)))


def test_invalid_inputs():
    for a, b in [(2, 1), (2, 2)]:
        with pytest.raises(ValueError):
            FrameIndex([frame(a), frame(b)])
    with pytest.raises(ValueError):
        ClockPolicy(latency_ms=-1)
    with pytest.raises(ValueError):
        ClockPolicy("unknown")
    with pytest.raises(ValueError):
        compare_delays({}, {}, [], [], [100, 200])
    with pytest.raises(ValueError):
        compare_clocks(
            {}, {}, [], [], {0: ClockPolicy(), "0": ClockPolicy()}, baseline=0
        )


def test_matched_delays_and_independent_coverage(monkeypatch):
    monkeypatch.setattr(validation, "rib_to_broadcast_plot", lambda x, y, *args: (x, y))
    deaths, feed = anchors((1000, 2000), (3000, 4000))
    snaps = [
        dict(type="snapshot", actorId=8, t=t, pos=dict(x=10, y=10))
        for t in range(0, 4001, 1000)
    ]
    rnd = dict(
        freezetimeEndT=0,
        events=deaths + snaps,
        playerStates={"8": [dict(t=0, alive=True)]},
    )
    frames = [
        frame(1700, [10, 10]),
        frame(2000, [30, 30]),
        frame(2700),
        frame(3000, [10, 10]),
        frame(4000, [10, 10]),
    ]
    comparison = compare_delays(
        dict(bounds={}, map="test"), rnd, frames, feed, [0, 300]
    )
    assert comparison["coverage"][0]["eligible"] == 3
    assert comparison["coverage"][300]["eligible"] == 2
    base, trial = (comparison["common"][k] for k in ("0", "300"))
    assert base["eligible"] == trial["eligible"] == 2
    assert trial["paired"] == trial["loss_available"] == 1
    assert trial["gain_accurate"] == trial["loss_accurate"] == 1
    assert trial["loss_severe"] == 1


def regulation(winners, *, missing=0):
    rows = []
    for i, result in enumerate(winners[missing:], 1):
        rows.append(
            dict(
                roundNum=i,
                attackerTeam="B" if i + missing <= 12 else "A",
                winner=result,
                freezetimeEndT=28000,
            )
        )
    for _ in range(missing):
        rows.append(dict(roundNum=len(rows) + 1, winner=None, attackerTeam=None))
    return rows


def test_shifted_replay_requires_independent_score_and_new_video():
    wins = "BBABBBBBBAABAABAABBAB"
    rows = regulation(wins, missing=5)
    unverified = inspect_round_order(rows)
    assert unverified.reason == "inconsistent_regulation_sides"
    with pytest.raises(ValueError, match="Unbound"):
        unverified.video_round(1)
    proposed = inspect_round_order(rows, wins)
    assert proposed.reason == "requires_video_confirmation"
    assert proposed.video_round(1) == 6
    assert proposed.video_round(16) == 21
    assert proposed.missing == (17, 18, 19, 20, 21)
    with pytest.raises(ValueError, match="Unbound"):
        proposed.video_round(17)
    assert inspect_round_order(rows, wins[:-1] + "A").shift is None
    rows[3].pop("freezetimeEndT")
    assert inspect_round_order(rows, wins).shift is None


def test_overtime_sides_are_not_another_regulation_half():
    wins = "AB" * 13 + "AA"
    rows = regulation(wins)
    for r in rows[24:]:
        r["attackerTeam"] = "B" if r["roundNum"] % 2 else "A"
    assert inspect_round_order(rows, wins).video_round(28) == 28
    assert inspect_round_order(rows).shift == 0
    with pytest.raises(ValueError):
        inspect_round_order(rows, wins[:-1])
    with pytest.raises(ValueError):
        inspect_round_order(rows, wins[:-1] + "?")
    rows[1]["roundNum"] = 1
    with pytest.raises(ValueError, match="consecutive"):
        inspect_round_order(rows)
