"""Clock recovery must keep every original veto and never move a raw event."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment.trajectory_clock import ClockPolicy
from src.vod_enrichment.trajectory_clock_repeats import STRIP, trace_repeats
from src.vod_enrichment.trajectory_clock_resume import observe_resumption
from src.vod_enrichment.trajectory_countdown import observe_clock
from .clock_recovery import observe_evidence, recover_clock
from .clock_recovery_audit import _evaluate
from .clock_recovery_capture import ClockReader, _banner_windows
from .countdown_audit import _decide

KEY = "9-m1-r003"
ORDER = SimpleNamespace(shift=0, usable=(1, 2, 3))


def peers():
    return [
        SimpleNamespace(
            round_uid=f"9-m1-r00{i}",
            latency_ms=300,
            media_sha256="hash",
            calibration_delta=100,
            video_window=(i * 20000, i * 20000 + 14000),
        )
        for i in (1, 2)
    ]


def clock(frames, feed):
    return observe_clock(
        media_sha256="hash",
        round_uid=KEY,
        frames=frames,
        feed=feed["events"],
        readings=[(t, 99 - (t - 100000) // 1000) for t in range(100000, 118001, 50)],
        start_ms=100000,
        policy=ClockPolicy(latency_ms=300),
    )


def kill(uid, t):
    return dict(type="kill", targetId=str(uid), t=t)


def banner_input():
    uid = "9-m1-9"

    def episode(start):
        return dict(
            source="named_opponent_killfeed",
            player_uid=uid,
            video_ms=start,
            last_seen_ms=start + 200,
            victim_status_badge=False,
            readings=[
                dict(
                    player_uid=uid,
                    color="red",
                    text="TEAM ABC",
                    ocr_score=0.95,
                    row=0,
                    victim_status_badge=False,
                    video_ms=start + lag,
                )
                for lag in (0, 150)
            ],
        )

    feed = dict(
        events=[
            episode(110200),
            episode(110800),
            dict(player_uid="9-m1-2", video_ms=114200),
        ],
        replay_banners=[],
        special_banners=[],
        round_uid=KEY,
        status="scanned",
        killfeed_layout=dict(rect=list(STRIP)),
    )
    one = np.array([1.0, 0.0])
    signature = (1, 80, one, one)
    frames = [
        dict(
            video_ms=t,
            round_uid=KEY,
            view_valid=t != 110600,
            validity=dict(cut=t == 110600),
        )
        for t in range(100000, 120001, 50)
    ]
    images = {t: {0: (signature, one, False)} for t in range(110200, 111051, 50)}
    return feed, frames, images


def test_same_banner_across_cut_remains_two_raw_observations():
    feed, frames, images = banner_input()
    before = deepcopy(feed)
    raw = clock(frames, feed)
    observed = observe_evidence(raw, frames, feed, images=images)
    (trace,) = observed.repeats
    assert trace.cuts == (110600,)
    assert trace.appearances == (110200, 110800)
    assert len(trace.support) == 16
    assert 110600 in _banner_windows(feed, frames)[0][2]
    result = recover_clock(
        observed,
        30000,
        [kill(9, 40000), kill(2, 44000)],
        ORDER,
        peers(),
        opening=100000,
    )
    assert result.primary.reason == "unmatched_victims"
    assert result.method == "continuous_banner"
    assert result.decision.source == "feed"
    assert result.decision.sync["first"] == 40000
    assert result.decision.sync["inliers"] == 2
    assert len(result.decision.supporting_rounds) == 2
    assert before == feed and len(raw.appearances) == 3


@pytest.mark.parametrize(
    "fault",
    [
        "replay",
        "special",
        "nonlive",
        "uid",
        "pts",
        "different_text",
        "weak_ocr",
        "ambiguous",
        "badge",
        "gap",
        "row_jump",
        "different_graphic",
        "too_late",
        "wrong_round",
        "reverse",
        "unwitnessed_cut",
        "wrong_row",
        "color",
        "layout",
        "aliased_pts",
        "overlap",
        "stale_ocr",
    ],
)
def test_unproven_banner_is_never_collapsed(fault):
    feed, frames, images = banner_input()
    second = feed["events"][1]
    reading = second["readings"][0]
    if fault == "replay":
        feed["replay_banners"] = [
            dict(video_ms=110450, last_seen_ms=110630, player_uid="9-m1-8")
        ]
    elif fault == "special":
        feed["special_banners"] = [second]
    elif fault == "nonlive":
        frames[211]["validity"]["broadcast_replay"] = True
    elif fault == "uid":
        reading["player_uid"] = "9-m1-8"
    elif fault == "pts":
        images[110575] = images[110550]
    elif fault == "different_text":
        reading["text"] = "OTHER"
    elif fault == "weak_ocr":
        reading["ocr_score"] = 0.6
    elif fault == "ambiguous":
        images[110550][1] = images[110550][0]
    elif fault == "badge":
        images[110800][0] = (*images[110800][0][:2], True)
    elif fault == "gap":
        images = {t: v for t, v in images.items() if not 110450 <= t <= 110750}
    elif fault == "row_jump":
        images[110550] = {3: images[110550][0]}
    elif fault == "different_graphic":
        for t, row in images.items():
            if t >= 110600:
                row[0] = (row[0][0], np.array([0.0, 1.0]), False)
    elif fault == "too_late":
        second["last_seen_ms"] = 115201
    elif fault == "wrong_round":
        frames[211]["round_uid"] = "9-m1-r002"
    elif fault == "reverse":
        frames[211], frames[212] = frames[212], frames[211]
    elif fault == "unwitnessed_cut":
        images = {t: v for t, v in images.items() if not 110550 <= t <= 110650}
    elif fault == "wrong_row":
        reading["row"] = 2
    elif fault == "color":
        reading["color"] = "teal"
    elif fault == "layout":
        feed["killfeed_layout"]["rect"][0] += 50
    elif fault == "aliased_pts":
        images[110550.0001] = images[110550]
    elif fault == "overlap":
        feed["events"][0]["last_seen_ms"] = 110800
    elif fault == "stale_ocr":
        reading["video_ms"] += 100
    assert not trace_repeats(feed, frames, images)


@pytest.mark.parametrize(
    "fault",
    ["repeated_victim", "late", "clock", "calibration", "order", "no_start", "support"],
)
def test_unexplained_new_anchor_and_mismatched_peers(fault):
    feed, frames, images = banner_input()
    raw = clock(frames, feed)
    proof = observe_evidence(raw, frames, feed, images=images)
    events = [kill(9, 40000), kill(2, 44000)]
    p = peers()
    order = ORDER
    opening = 100000
    if fault == "repeated_victim":
        events.append(kill(9, 40600))
    if fault == "late":
        events[0]["t"] += 1000
    if fault == "clock":
        opening += 2000
    if fault == "calibration":
        p[1].calibration_delta = 300
    if fault == "order":
        order = SimpleNamespace(shift=1)
    if fault == "no_start":
        opening = None
    if fault == "support":
        p = p[:1]
    result = recover_clock(proof, 30000, events, order, p, opening=opening)
    assert result.method == "original" and not result.decision.sync


def cut_input(change=131000):
    frames = [
        dict(
            round_uid=KEY, video_ms=t, view_valid=not 110000 <= t < 120000, validity={}
        )
        for t in range(100000, 145001, 50)
    ]
    feed = dict(
        round_uid=KEY,
        events=[
            dict(player_uid="9-m1-1", video_ms=119800),
            dict(player_uid="9-m1-2", video_ms=131200),
        ],
    )
    post = [
        (t, 99 - (t - 100000) // 1000 if t < change else 6 - (t - change) // 1000)
        for t in range(120500, 136501, 50)
    ]
    return frames, feed, post


def resumed():
    frames, feed, post = cut_input()
    return observe_evidence(clock(frames, feed), frames, feed, readings=post)


def test_late_banner_only_confirms_death_before_countdown_change():
    evidence = resumed()
    result = recover_clock(
        evidence,
        30000,
        [kill(1, 45000), kill(2, 61000)],
        ORDER,
        peers(),
        opening=100000,
    )
    assert result.primary.reason == "no_continuous_death_anchor"
    assert result.method == "resumed_countdown"
    assert result.decision.source == "countdown"
    sync = result.decision.sync
    assert sync["inliers"] == 1 and (sync["first"], sync["last"]) == (51000, 61000)
    assert sync["offset"] + sync["last"] <= evidence.resumption.last_action_ms < 131200


def test_wrong_round_satisfies_local_death_but_fails_global_check():
    proof = resumed()
    events = [kill(1, 31000), kill(2, 60700)]
    part = proof.resumption
    local = part.observed.match(30000 + part.phase_ms, events)
    assert _decide(local, ORDER, peers(), opening=100000 + part.phase_ms).sync
    result = recover_clock(proof, 30000, events, ORDER, peers(), opening=100000)
    assert result.decision.reason == "unexplained_feed_gap"
    assert result.method == "original"


def test_post_action_death_cannot_extend_support():
    result = recover_clock(
        resumed(),
        30000,
        [kill(1, 45000), kill(2, 61200)],
        ORDER,
        peers(),
        opening=100000,
    )
    assert not result.decision.sync


@pytest.mark.parametrize(
    "fault",
    [
        "pts",
        "duplicate",
        "jump",
        "short",
        "replay",
        "late_event",
        "wrong_start",
        "reset",
        "bool",
        "stale_tail",
    ],
)
def test_missing_resumption_evidence(fault):
    frames, feed, post = cut_input()
    t, d = post[60]
    if fault == "pts":
        post[60] = (t + 0.5, d)
    if fault == "duplicate":
        post[60] = post[59]
    if fault == "jump":
        del post[50:55]
    if fault == "short":
        post = post[:70]
    if fault == "replay":
        frames[480]["validity"]["broadcast_replay"] = True
    if fault == "late_event":
        feed["events"].append(dict(player_uid="9-m1-3", video_ms=133000))
    if fault == "wrong_start":
        post = post[10:]
    if fault == "reset":
        post = [(t, d if t < 124000 else 80) for t, d in post]
    if fault == "bool":
        post[60] = (t, True)
    if fault == "stale_tail":
        post = post[:-5]
    assert observe_resumption(clock(frames, feed), frames, post) is None


@pytest.mark.parametrize(
    "fault", ["origin", "identity", "latency", "start", "lost", "media", "phase"]
)
def test_saved_suffix_must_match_the_original(fault):
    e = resumed()
    s = e.resumption
    o = s.observed
    if fault == "origin":
        o = replace(o, timer=replace(o.timer, origin_ms=o.timer.origin_ms + 175))
    if fault == "identity":
        o = replace(o, round_uid="9-m1-r099")
    if fault == "latency":
        o = replace(o, policy=ClockPolicy(latency_ms=315))
    if fault == "start":
        s = replace(s, begin_ms=s.begin_ms + 1000)
    if fault == "lost":
        o = replace(o, appearances=())
    if fault == "media":
        o = replace(o, media_sha256="wrong")
    if fault == "phase":
        s = replace(s, phase_ms=s.phase_ms + 1000)
    proof = replace(e, resumption=replace(s, observed=o))
    assert not recover_clock(
        proof, 30000, [kill(1, 45000), kill(2, 61000)], ORDER, peers(), opening=100000
    ).decision.sync


def test_existing_fit_keeps_exact_decision():
    feed, frames, images = banner_input()
    feed["events"].pop(1)
    raw = clock(frames, feed)
    evidence = observe_evidence(raw, frames, feed, images=images)
    result = recover_clock(
        evidence,
        30000,
        [kill(9, 40000), kill(2, 44000)],
        ORDER,
        peers(),
        opening=100000,
    )
    assert result.method == "original" and result.primary is result.decision
    assert result.decision.source == "feed"


def test_bad_capture_cannot_change_decision():
    feed, frames, images = banner_input()
    raw = clock(frames, feed)
    feed["events"].pop()
    with pytest.raises(ValueError, match="different round"):
        observe_evidence(raw, frames, feed, images=images)
    reader = ClockReader(None, "wrong", "atlas", None, STRIP)
    with pytest.raises(ValueError, match="Mismatched clock media"):
        reader.observe(raw, frames, feed)


def test_incomplete_challenge_fails_before_recovery():
    with pytest.raises(ValueError, match="Incomplete mismatch"):
        _evaluate(resumed(), {}, [], ORDER, 100000, dict(mismatches={}))


@pytest.mark.parametrize("fault", ["blank", "stopped", "cut", "jump"])
def test_a_late_announcement_does_not_cover_a_missing_timer(fault):
    frames, feed, post = cut_input(change=180000)
    feed["events"][-1]["video_ms"] = 144200
    if fault == "cut":
        for frame in frames:
            if 126250 <= frame["video_ms"] < 126550:
                frame["validity"]["cut"] = True
    elif fault == "jump":
        post = [(t, d if t < 136400 else 6) for t, d in post]
    else:
        end = None if fault == "blank" else 70
        post = [(t, d if t < 129000 else end) for t, d in post]
    proof = observe_evidence(clock(frames, feed), frames, feed, readings=post)
    result = recover_clock(
        proof, 30000, [kill(1, 45000), kill(2, 74000)], ORDER, peers(), opening=100000
    )
    assert not result.decision.sync


@pytest.mark.parametrize(
    "fault", ["actor_life", "row_color", "foreign_portrait", "badge"]
)
def test_short_contradictions_near_a_cut_break_the_chain(fault):
    feed, frames, images = banner_input()
    if fault == "actor_life":
        for f in frames:
            f["players"] = [
                dict(player_uid="9-m1-9", life_segment_id=int(f["video_ms"] >= 110600))
            ]
    else:
        for t in (110450, 110500, 110550):
            (sign, width, name, portrait), graphic, _ = images[t][0]
            if fault == "row_color":
                sign = -sign
            if fault == "foreign_portrait":
                portrait = np.array([0.0, 1.0])
            images[t][0] = ((sign, width, name, portrait), graphic, fault == "badge")
    assert not trace_repeats(feed, frames, images)


@pytest.mark.parametrize("keep_seconds", [False, True])
def test_suffix_limit_is_bound_to_its_last_stable_native_reading(keep_seconds):
    proof = resumed()
    s = proof.resumption
    invalid = replace(
        s,
        last_action_ms=s.observed.video_window[-1],
        seconds=s.seconds if keep_seconds else (),
    )
    result = recover_clock(
        replace(proof, resumption=invalid),
        30000,
        [kill(1, 45000), kill(2, 61200)],
        ORDER,
        peers(),
        opening=100000,
    )
    assert not result.decision.sync
