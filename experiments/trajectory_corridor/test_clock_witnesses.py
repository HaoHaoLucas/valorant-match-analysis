"""Independent witnesses must not revise the primary route clock."""

from dataclasses import replace

import pytest

from src.vod_enrichment.trajectory_countdown import Transition
from src.vod_enrichment.trajectory_event_drift import (
    EventWindow,
    drift_windows,
    later_edges,
)
from src.vod_enrichment.trajectory_latency import PortraitGap
from .clock_recovery import observe_evidence, recover_clock, witnessed_events
from .test_clock_recovery import ORDER, banner_input, clock, kill


def scenario():
    feed, frames, images = banner_input()
    feed["events"].insert(0, dict(player_uid="9-m1-3", video_ms=107200))
    obs = clock(frames, feed)
    evidence = observe_evidence(obs, frames, feed, images=images)
    events = [kill(3, 37000), kill(9, 40000), kill(2, 44000)]
    gaps = (PortraitGap("9-m1-3", 107200, 200), PortraitGap("9-m1-2", 114200, 200))
    return evidence, events, gaps


def evaluate(evidence, events, gaps, opening=100000):
    result = recover_clock(evidence, 30000, events, ORDER, [], opening=opening)
    window = witnessed_events(
        evidence, 30000, events, ORDER, [], opening, result, gaps, ()
    )
    return result, window


def test_sparse_clock_is_only_available_between_independent_deaths():
    result, window = evaluate(*scenario())
    assert result.primary == result.decision
    assert result.primary.reason == "unconfirmed_sparse_feed"
    assert window.source == "portrait_countdown"
    assert window.video_ms(37000) == 106975
    assert window.video_ms(44000) == 113975
    assert window.video_ms(36999) is None
    assert window.video_ms(44001) is None


def test_sparse_recovery_rejects_missing_or_conflicting_evidence():
    evidence, events, gaps = scenario()
    trace = evidence.repeats[0]
    for invalid in (
        replace(evidence, repeats=()),
        replace(evidence, repeats=(replace(trace, support=trace.support[:2]),)),
        replace(evidence, nonlive=(110100,)),
        replace(
            evidence, original=replace(evidence.original, outages=((109000, 110500),))
        ),
    ):
        assert evaluate(invalid, events, gaps)[1] is None
    for votes in (gaps[:1], gaps[:1] * 2, (gaps[0], replace(gaps[1], gap_ms=500))):
        assert evaluate(evidence, events, votes)[1] is None
    assert evaluate(evidence, events, gaps, opening=100300)[1] is None
    assert evaluate(evidence, events, gaps, opening=None)[1] is None


def test_unconfirmed_repeated_victim_can_veto_but_cannot_vote():
    evidence, events, gaps = scenario()
    obs = evidence.original
    appearances = tuple(
        sorted(
            (*obs.appearances, ("9-m1-4", 112200), ("9-m1-4", 112800)),
            key=lambda p: p[1],
        )
    )
    evidence = replace(evidence, original=replace(obs, appearances=appearances))
    assert evaluate(evidence, events + [kill(4, 42000)], gaps)[1]
    assert evaluate(evidence, events + [kill(4, 41600)], gaps)[1] is None
    assert evaluate(evidence, events, gaps)[1] is None


def edge(second, delta=50, width=30):
    t = second * 1000 + delta
    return Transition(99 - second, t - width / 2, t + width / 2)


def test_local_shift_has_two_sided_support_and_never_extrapolates():
    edges = [edge(n) for n in [30, 31, 33, 34]]
    runs = drift_windows(edges, 0)
    assert len(runs) == 1 and runs[0].support == 4
    win = EventWindow("countdown", 0, 0, 0, 80000, runs)
    assert win.video_ms(30000) == 30000
    assert win.video_ms(30250) == 30275
    assert win.video_ms(32000) == 32050
    assert win.video_ms(34000) == 34000
    assert win.video_ms(50000) == 50000
    assert not drift_windows(edges, 0, outages=[(31000, 31200)])
    assert not drift_windows(edges, 0, nonlive=[32900])
    for unsafe in (
        edges[:3],
        edges[:3] + [edge(35)],
        edges[:3] + [edge(34, -40)],
        edges[:3] + [edge(34, 50, 60)],
    ):
        assert not drift_windows(unsafe, 0)


def test_later_edges_reject_duplicate_seconds_and_unordered_pts():
    rows = [(n * 1000 + j, 99 - n) for n in range(18, 24) for j in range(10, 1000, 20)]
    edges = later_edges(rows)
    assert [e.seconds for e in edges] == [80, 79, 78, 77, 76]
    repeated = rows + [(t + 7000, v) for t, v in rows]
    assert not later_edges(repeated)
    with pytest.raises(ValueError):
        later_edges(rows[::-1])
