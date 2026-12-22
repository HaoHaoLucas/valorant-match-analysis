"""No coordinates enter HUD edge fitting or the fallback decision."""

from dataclasses import replace

import pytest

from src.vod_enrichment.trajectory_clock import ClockPolicy
from src.vod_enrichment.trajectory_countdown import (
    check_clock,
    decide_clock,
    fit_countdown,
)


def readings(origin=2000, n=18):
    return [
        (origin + i * 1000 + j, 99 - i) for i in range(n) for j in range(25, 1000, 50)
    ]


def check(key="r1", deaths=(5000, 9500, 14000), shift=0, outage=False, invalid=False):
    base = {
        "a": 30000,
        "b": 60000,
        "ref": 30000,
        "other": 60000,
        "different": 90000,
        "peer": 60000,
    }.get(key, 0)
    mid = key.split("-r")[0] if "-r" in key else "m"
    frames = [
        dict(
            video_ms=t + base,
            round_uid=key,
            view_valid=not (outage and 12000 <= t < 18000),
        )
        for t in range(1600, 24000, 50)
    ]
    events = [
        dict(type="kill", targetId=str(i), t=30000 + t) for i, t in enumerate(deaths)
    ]
    feed = [
        dict(player_uid=f"{mid}-{i}", video_ms=base + 2000 + t - 100 + 300 + shift)
        for i, t in enumerate(deaths)
    ]
    if invalid:
        for i, row in enumerate(feed):
            row["video_ms"] = base + 18000 + 100 * i
    return check_clock(
        media_sha256="source",
        round_uid=key,
        action_ms=30000,
        start_ms=base + 1950,
        readings=readings(base + 2000),
        events=events,
        feed=feed,
        frames=frames,
        policy=ClockPolicy(latency_ms=300),
    )


def test_first_clock_appearance_and_short_glitches_are_not_edges():
    rows = readings()
    rows[:3] = [(1200, 0), (1300, 145), (1500, 145)]
    rows[103] = (rows[103][0], 95)
    rows[144] = (rows[144][0], None)
    result = fit_countdown(rows, 2060)
    assert result.origin_ms == 2000
    assert result.max_error_ms == 0
    assert result.transitions[0].last_old_ms == 2975
    assert result.transitions[0].first_new_ms == 3025
    assert result.transitions[0].seconds == 98


@pytest.mark.parametrize(
    "case", ["order", "nonfinite", "bad_second", "bool", "sparse", "duplicate"]
)
def test_reject_invalid_timer_or_insufficient_support(case):
    seq = readings()
    if case == "order":
        seq.reverse()
    elif case == "nonfinite":
        seq[24] = (float("nan"), 98)
    elif case == "bad_second":
        seq[24] = (seq[24][0], -1)
    elif case == "bool":
        seq[24] = (seq[24][0], True)
    elif case == "duplicate":
        seq[4] = seq[3]
    elif case == "sparse":
        assert fit_countdown(seq[::4], 2000).reason == "insufficient_edges"
        return
    with pytest.raises(ValueError):
        fit_countdown(seq, 2000)


def test_wrong_window_missing_first_edges_and_timer_pause():
    assert fit_countdown(readings(), 350).reason == "wrong_window"
    assert fit_countdown(readings()[80:], 2000).reason == "missing_opening_edges"
    seq = readings()
    stalled = [(t + (250 if i >= 170 else 0), s) for i, (t, s) in enumerate(seq)]
    assert fit_countdown(stalled, 2000).reason == "inconsistent_edges"
    reset = seq[:160] + [(t, 99 - i // 20) for i, (t, _) in enumerate(seq[160:])]
    assert fit_countdown(reset, 2000).reason == "non_monotonic_countdown"


def test_valid_unique_deaths_keep_the_original_clock():
    row = check()
    result = decide_clock(row, [])
    assert result.source == "feed"
    assert result.sync == row.feed_sync
    assert row.calibration_delta == 100
    assert result.sync["offset"] == -28100


def test_one_victim_requires_calibration_from_other_rounds_of_same_video():
    row = check("s", deaths=(10000,))
    ref = check("ref")
    other = check("other", shift=20)
    assert row.feed_sync is None
    assert decide_clock(row, [row, ref]).sync is None
    result = decide_clock(row, [row, other, ref])
    assert result.source == "countdown"
    assert result.supporting_rounds == ("other", "ref")
    assert result.delay_ms == 90
    assert result.sync == dict(
        offset=-28090, first=30000, last=47065, pairs=1, inliers=1
    )
    assert (
        decide_clock(row, [ref, check("different", shift=200)]).reason
        == "insufficient_peer_agreement"
    )
    with pytest.raises(ValueError):
        decide_clock(row, [ref, ref])
    with pytest.raises(ValueError):
        decide_clock(row, [ref, replace(other, media_sha256="another")])
    with pytest.raises(ValueError):
        decide_clock(row, [ref, replace(other, latency_ms=0)])


def test_restored_feed_cannot_time_a_long_invisible_interval():
    row = check("occluded", deaths=(12000, 12100, 12200), outage=True, invalid=True)
    assert row.feed_sync and row.feed_sync["inliers"] == 3
    assert row.blocked == row.pairs
    assert row.calibration_delta is None
    assert row.outages == ((12000, 18000),)
    result = decide_clock(row, [check("a"), check("b")])
    assert result.source == "countdown"
    assert result.sync["inliers"] == 0
    assert result.sync["offset"] + result.sync["last"] == 12000
    assert not decide_clock(row, [check("a")]).sync


@pytest.mark.parametrize(
    "case", ["wrong_origin", "no_pairs", "clean_conflict", "unexplained", "too_short"]
)
def test_ambiguous_clocks_remain_unavailable(case):
    row = check("suspect", deaths=(11000,))
    if case == "wrong_origin":
        row = replace(row, timer=fit_countdown([], 2000))
    elif case == "no_pairs":
        row = check("suspect", deaths=())
    elif case == "clean_conflict":
        row = check("suspect", deaths=(10000,), shift=1500)
    elif case == "unexplained":
        row = check("suspect", deaths=(6000,), outage=True, invalid=True)
    elif case == "too_short":
        row = replace(row, outages=((6000, 6700),))
    assert decide_clock(row, [check("a"), check("b")]).sync is None


def test_cross_round_capture_is_rejected():
    args = dict(
        media_sha256="s",
        round_uid="r",
        action_ms=1000,
        readings=readings(),
        start_ms=2000,
        events=[],
        feed=[],
        frames=[dict(video_ms=2000, round_uid="other")],
    )
    with pytest.raises(ValueError, match="round"):
        check_clock(**args)
    args["frames"][0]["round_uid"] = "r"
    args["feed"] = [dict(round_uid="other")]
    with pytest.raises(ValueError, match="feed"):
        check_clock(**args)


def test_unresolved_clock_counts_all_removed_feed_samples(tmp_path, monkeypatch):
    from dataclasses import asdict
    import orjson
    from experiments.trajectory_corridor import countdown_audit as audit

    key = "10-m1-r001"
    row = check(key, deaths=(12000, 12100, 12200), outage=True, invalid=True)
    result = decide_clock(row, [])
    assert row.feed_sync and result.sync is None
    route = dict(
        frames=[
            dict(
                video_ms=t,
                round_uid=key,
                view_valid=not (12000 <= t < 18000),
                players=[
                    dict(
                        player_uid="10-m1-1",
                        position=[50, 50],
                        life_state="alive",
                        identity_status="assigned",
                    )
                ],
            )
            for t in range(1600, 24000, 50)
        ]
    )
    rep = dict(
        map="haven", bounds=dict(min=dict(x=-6000, y=-6000), max=dict(x=6000, y=6000))
    )
    rnd = dict(
        freezetimeEndT=30000,
        events=[
            dict(type="snapshot", actorId="1", t=t, pos=dict(x=0, y=0))
            for t in range(30000, 44000, 1000)
        ],
        playerStates={"1": [dict(alive=True, t=0)]},
    )
    freeze, clocks, output = (tmp_path / name for name in ("pins", "clock", "audit"))
    freeze.write_bytes(orjson.dumps({key: {}}))
    clocks.write_bytes(
        orjson.dumps(
            dict(
                freeze=audit.sha(freeze.read_bytes()),
                rounds={key: dict(check=asdict(row), decision=asdict(result))},
            )
        )
    )
    monkeypatch.setattr(audit, "_load", lambda *_: (route, None, None, None))
    monkeypatch.setattr(audit, "frozen_candidate", lambda *args: args[-1])
    monkeypatch.setattr(audit, "_reference", lambda *_: (rep, rnd))
    monkeypatch.setattr(audit, "check_timeline", lambda *_: None)
    monkeypatch.setattr(audit, "retained", lambda *_: set())
    monkeypatch.setattr(audit, "expire", lambda *_: None)
    audit.evaluate(tmp_path, tmp_path, tmp_path, tmp_path, freeze, clocks, output)
    scored = orjson.loads(output.read_bytes())
    assert scored["counts"]["unresolved"] == 1
    assert scored["counts"]["removed"] == 6
    assert scored["counts"]["added"] == 0
    assert scored["rounds"][key]["clock_comparison"]["prior"]["considered"] == 6
    assert scored["rounds"][key]["clock_comparison"]["updated"]["considered"] == 0


@pytest.mark.parametrize("shift", [-5000, 5000])
def test_timer_vetoes_a_consistent_but_wrong_round(shift):
    row = check("shifted", deaths=(7300, 9200, 13600), shift=shift)
    assert row.feed_sync and not row.blocked
    assert row.calibration_delta is None
    result = decide_clock(row, [check("a"), check("b")])
    assert result.sync is None
    assert result.reason == "feed_timer_conflict"


def test_median_from_a_minority_cannot_become_its_own_calibration():
    row = check("minority")
    pairs = row.pairs + ((33500, 12900), (43500, 6200), (41200, 5100))
    row = replace(row, pairs=pairs, clean=pairs, detected_victims=6)
    assert row.calibration_delta is None
    assert decide_clock(row, []).reason == "minority_feed_support"


def test_two_victims_must_explain_the_visible_feed_and_agree_with_timer():
    row = check("two", deaths=(3000, 14000))
    assert decide_clock(row, []).source == "feed"
    for suspect in (
        replace(row, detected_victims=3),
        replace(row, timer=fit_countdown([], 2000)),
    ):
        assert decide_clock(suspect, []).reason == "unconfirmed_sparse_feed"
    row = replace(check("single", deaths=(5000,)), detected_victims=2)
    assert decide_clock(row, [check("a"), check("b")]).reason == "unmatched_victims"


@pytest.mark.parametrize(
    "deaths", [(12000,), (11000, 12000, 12100), (8000, 12000, 12100)]
)
def test_old_or_unrelated_banners_cannot_explain_a_whole_cut(deaths):
    row = check("cut", deaths=deaths, outage=True, invalid=True)
    assert row.pairs and row.blocked == row.pairs
    assert decide_clock(row, [check("a"), check("b")]).reason == "unexplained_feed_gap"


def test_post_cut_feed_needs_independent_clean_anchors():
    from src.vod_enrichment.trajectory_countdown import observe_clock

    # First banner is visible only on returning from the cut. Remaining
    # measurements cover the post-cut interval by themselves.
    obs = observe_clock(
        media_sha256="source",
        round_uid="post",
        readings=readings(),
        start_ms=1950,
        feed=[
            dict(player_uid=f"m-{i}", video_ms=t)
            for i, t in enumerate((18000, 19300, 20700, 22300))
        ],
        frames=[
            dict(video_ms=t, round_uid="post", view_valid=not (12000 <= t < 18000))
            for t in range(1600, 24000, 50)
        ],
        policy=ClockPolicy(latency_ms=300),
    )
    events = [
        dict(type="kill", targetId=str(i), t=t)
        for i, t in enumerate((42000, 47100, 48500, 50100))
    ]
    row = obs.match(30000, events)
    peers = [check("a"), check("b")]
    assert len(row.blocked) == 1 and len(row.clean) == 3
    assert row.calibration_delta is None
    kept = decide_clock(row, peers)
    assert kept.source == "feed" and kept.supporting_rounds == ("a", "b")
    assert kept.sync["first"] == 47100 and kept.sync["last"] == 50100
    assert decide_clock(row, []).sync is None
    # The same observation can be matched to a different set of kills without
    # changing its blocked time or accepting an unrelated delayed banner.
    events[0]["t"] -= 2000
    assert decide_clock(obs.match(30000, events), peers).sync is None
    assert decide_clock(obs.match(30000, events[1:]), peers).source == "feed"
    assert (
        decide_clock(replace(row, outages=((12000, 18000), (19900, 20800))), peers).sync
        is None
    )


def test_round_receipt_is_bound_to_video_and_scoreboard():
    from experiments.trajectory_corridor.countdown_audit import _bind

    key = "22-m2-r002"
    winners = "BAABAABAABBABABBBABAB"
    rows = [
        dict(
            roundNum=i,
            freezetimeEndT=500,
            attackerTeam="A" if i <= 8 else "B",
            winner=w,
        )
        for i, w in enumerate(winners[4:], 1)
    ]
    rows.extend(dict(roundNum=i) for i in range(18, 22))
    observed = check(key)
    order, number = _bind(key, rows, observed, {})
    assert order.shift is None and number is None
    link = dict(media_sha256="source", winners=winners, video_rounds={key: 6})
    order, number = _bind(key, rows, observed, {"22-m2": link})
    assert (order.shift, number) == (4, 6)
    for err in [
        dict(media_sha256="other"),
        dict(video_rounds={key: 2}),
        dict(video_rounds={key: True}),
        dict(video_rounds={key: 6, "22-m2-r2": 6}),
        dict(video_rounds={key: 6, "22-m2-r018": 6}),
        dict(video_rounds={key: 6, "22-m3-r001": 5}),
        dict(winners=winners[:-1] + "A"),
    ]:
        with pytest.raises(ValueError, match="receipt"):
            _bind(key, rows, observed, {"22-m2": {**link, **err}})


def test_challenge_does_not_use_the_true_round_as_a_calibration_peer():
    from experiments.trajectory_corridor.countdown_audit import _challenge
    from src.vod_enrichment.trajectory_clock import RoundOrder
    from src.vod_enrichment.trajectory_countdown import observe_clock

    observation = observe_clock(
        media_sha256="source",
        round_uid="target",
        readings=readings(),
        start_ms=1950,
        feed=[dict(player_uid="m-0", video_ms=7200)],
        frames=[
            dict(video_ms=t, round_uid="target", view_valid=True)
            for t in range(1600, 24000, 50)
        ],
        policy=ClockPolicy(latency_ms=300),
    )
    order = RoundOrder(0, (1, 2), (3,), None)
    other = dict(
        freezetimeEndT=30000, events=[dict(type="kill", t=35000, targetId="0")]
    )
    attempts = _challenge(
        [None, other, None], order, observation, 1, [check("target"), check("peer")]
    )
    assert set(attempts) == {"2"}
    assert attempts["2"]["source"] == "unresolved"
    assert attempts["2"]["reason"] == "insufficient_peer_agreement"


def test_placeholder_with_a_shift_may_remain_unbound():
    from experiments.trajectory_corridor.countdown_audit import _bind

    wins = "AB" * 10
    rows = [
        dict(
            roundNum=i, attackerTeam="A" if i <= 9 else "B", winner=w, freezetimeEndT=1
        )
        for i, w in enumerate(wins[3:], 1)
    ] + [dict(roundNum=i) for i in range(18, 21)]
    key = "10-m1-r018"
    link = dict(media_sha256="source", winners=wins, video_rounds={})
    _, number = _bind(key, rows, check(key), {"10-m1": link})
    assert number is None
    link["video_rounds"][key] = 8
    with pytest.raises(ValueError, match="receipt"):
        _bind(key, rows, check(key), {"10-m1": link})


def test_same_frames_are_not_independent_under_different_round_names():
    row = check("s", deaths=(10000,))
    with pytest.raises(ValueError, match="Overlapping"):
        decide_clock(row, [check("clone1"), check("clone2")])
    with pytest.raises(ValueError, match="Overlapping"):
        decide_clock(row, [check("a"), replace(check("a"), round_uid="copy")])


def test_timer_excludes_nonlive_and_out_of_window_readings():
    from src.vod_enrichment.trajectory_countdown import observe_clock

    key = "10-m1-r003"
    params = dict(
        media_sha256="source",
        round_uid=key,
        readings=readings(),
        start_ms=1950,
        feed=[dict(player_uid="10-m1-1", video_ms=4200)],
    )
    frames = [
        dict(video_ms=t, round_uid=key, view_valid=True) for t in range(1600, 22000, 50)
    ]
    assert observe_clock(**params, frames=frames[:85]).timer.origin_ms is None
    for frame in frames:
        frame["broadcast_replay"] = frame["video_ms"] < 11000
    assert observe_clock(**params, frames=frames).timer.origin_ms is None
    with pytest.raises(ValueError, match="player"):
        observe_clock(**params, frames=frames, roster=[dict(player_uid="10-m1-2")])
    params["feed"][0]["player_uid"] = "20-m2-1"
    with pytest.raises(ValueError, match="player"):
        observe_clock(**params, frames=frames)


def test_sparse_cut_anchor_cannot_explain_an_earlier_segment():
    row = check("s", deaths=(18000,), outage=True)
    assert row.clean and not row.blocked
    assert (
        decide_clock(row, [check("a"), check("b")]).reason
        == "no_continuous_death_anchor"
    )
    shifted = check("s", deaths=(4200, 8200, 18500), outage=True)
    samples = list(shifted.inliers)
    t, v = samples[-1]
    samples[-1] = t, v + 400
    shifted = replace(shifted, inliers=tuple(samples), clean=tuple(samples))
    assert shifted.calibration_delta is None
    assert decide_clock(shifted, []).reason == "inconsistent_cut_offsets"


@pytest.mark.parametrize("pts", [(7300, 7300, 7300), (7400, 7300, 7200)])
def test_unordered_or_simultaneous_banners_without_a_timer(pts):
    row = check_clock(
        media_sha256="source",
        round_uid="r",
        start_ms=1950,
        readings=[],
        action_ms=30000,
        frames=[
            dict(video_ms=t, round_uid="r", view_valid=True)
            for t in range(1600, 22000, 50)
        ],
        events=[
            dict(type="kill", targetId=str(i), t=35000 + 100 * i) for i in range(3)
        ],
        feed=[dict(player_uid=f"m-{i}", video_ms=t) for i, t in enumerate(pts)],
    )
    assert row.feed_sync and not decide_clock(row, []).sync


def test_scoreboard_checks_final_clock_and_calibration_peers():
    from experiments.trajectory_corridor.countdown_audit import (
        _compatible_origin,
        _decide,
    )
    from src.vod_enrichment.trajectory_clock import RoundOrder

    order = RoundOrder(0, (1,), (), None)
    reference = check("s")
    sync = reference.feed_sync
    opening = sync["offset"] + reference.action_ms
    assert _decide(reference, order, [], opening=opening).sync
    for error in (-15000, 1250):
        assert not _compatible_origin(reference, sync, opening + error)
        rejected = _decide(reference, order, [], opening=opening + error)
        assert not rejected.sync and rejected.reason == "scoreboard_time_conflict"


def test_event_precision_needs_clean_feed_and_reliable_transitions():
    from src.vod_enrichment.trajectory_precision_clock import event_timing

    row = check()
    decision = decide_clock(row, [])
    event = event_timing(row, decision)
    assert event.source == "countdown" and event.offset_ms == -28000
    assert decision.sync["offset"] == -28100
    for weak in (
        replace(row, timer=replace(row.timer, transitions=row.timer.transitions[:7])),
        replace(row, timer=replace(row.timer, mad_ms=21)),
        replace(row, timer=replace(row.timer, max_error_ms=76)),
        replace(row, blocked=row.pairs[:1]),
    ):
        fallback = event_timing(weak, decision)
        assert fallback.source == "baseline"
        assert fallback.offset_ms == decision.sync["offset"]
    rejected = check(shift=2000)
    invalid = event_timing(rejected, decide_clock(rejected, []))
    assert invalid.source == "unresolved" and invalid.offset_ms is None


def test_event_precision_rechecks_scoreboard_after_changing_offset():
    from experiments.trajectory_corridor.countdown_audit import _decide, _event_timing
    from src.vod_enrichment.trajectory_clock import RoundOrder

    row = check("s", shift=400)
    decision = _decide(row, RoundOrder(0, (1,), (), None), [], opening=3200)
    assert decision.sync["offset"] + row.action_ms == 2300
    assert _event_timing(row, decision, 3000).source == "countdown"
    fallback = _event_timing(row, decision, 3200)
    assert fallback.reason == "scoreboard_time_conflict"
    assert (
        fallback.source == "baseline" and fallback.offset_ms == decision.sync["offset"]
    )
