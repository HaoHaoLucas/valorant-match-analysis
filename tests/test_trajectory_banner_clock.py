"""Native banner timing must not erase duplicate victims or manufacture anchors."""

from copy import deepcopy
from dataclasses import replace

import pytest

from src.vod_enrichment.trajectory_banner_clock import banner_evidence, fit_banner_clock
from src.vod_enrichment.trajectory_clock import ClockPolicy, fit_clock
from src.vod_enrichment.trajectory_countdown import observe_clock

POLICY = ClockPolicy(latency_ms=100)
ROUND = "12-m1-r004"
MEDIA = "a" * 64


def capture(rows=((1, 34000), (2, 36000)), *, lag=200):
    """Rows contain victim, RIB kill time, and an optional video delay error."""
    feed = dict(round_uid=ROUND, asset_id="vod", events=[])
    raw = dict(
        map_uid="12-m1",
        asset_id="vod",
        provenance=dict(media_sha256=MEDIA, matched_replay_positions_used=False),
        frames=[
            dict(round_uid=ROUND, video_ms=t, view_valid=True)
            for t in range(2000, 24001, 50)
        ],
        roster=[dict(player_uid=f"12-m1-{i}") for i in range(1, 11)],
        killfeed_evidence=feed,
    )
    kills, episodes = [], []
    for i, (pid, t, *delay) in enumerate(rows):
        uid = f"12-m1-{pid}"
        onset = t - 28000 + POLICY.latency_ms + sum(delay)
        first = onset + lag
        kills.append(dict(type="kill", actorId="8", targetId=pid, t=t))
        feed["events"].append(
            dict(
                player_uid=uid,
                source="named_opponent_killfeed",
                video_ms=first,
                last_seen_ms=first + 200,
                readings=[dict(video_ms=first), dict(video_ms=first + 100)],
            )
        )
        episodes.append(
            dict(
                player_uid=uid,
                event_indices=[i],
                original_ms=first,
                first_read_ms=first,
                onset_ms=onset,
                previous_ms=onset - 50,
                reason=None,
            )
        )
    return raw, episodes, kills


def observe(raw, evidence):
    return observe_clock(
        media_sha256=MEDIA,
        round_uid=ROUND,
        readings=[(t, 99 - (t - 2000) // 1000) for t in range(2025, 9000, 50)],
        start_ms=2000,
        feed=evidence.feed["events"],
        frames=raw["frames"],
        roster=raw["roster"],
        policy=POLICY,
    )


def test_onset_keeps_read_times_while_coalescing_ocr_fragments():
    raw, episodes, kills = capture()
    events = raw["killfeed_evidence"]["events"]
    events[0]["video_ms"] -= 100
    episodes[0]["original_ms"] -= 100
    events.append(
        dict(
            events[0],
            video_ms=7500,
            readings=[dict(video_ms=7500), dict(video_ms=7600)],
            last_seen_ms=7700,
        )
    )
    episodes[0]["event_indices"].append(2)
    original = deepcopy(raw)
    assert fit_clock(kills, events, POLICY).reason == "insufficient_unique_victims"
    evidence = banner_evidence(raw, episodes)
    first = evidence.episodes[0]
    assert (
        first.previous_ms,
        first.onset_ms,
        first.original_ms,
        first.first_read_ms,
    ) == (6050, 6100, 6200, 6300)
    assert first.event_indices == (0, 2)
    result = fit_banner_clock(kills, evidence, POLICY)
    assert result.fit.sync() == dict(
        first=34000, last=36000, offset=-28000, pairs=2, inliers=2
    )
    assert raw == original
    # Replacing the original feed would also retime life states.
    assert (
        len(evidence.feed["events"]) == 2
        and len(raw["killfeed_evidence"]["events"]) == 3
    )


def test_matched_revival_uses_order_not_event_array_index():
    raw, episodes, kills = capture(((1, 40000), (2, 36000), (1, 34000)))
    result = fit_banner_clock(kills, banner_evidence(raw, episodes), POLICY)
    revived = [m for m in result.matches if m.banner.player_uid == "12-m1-1"]
    assert [(m.t, m.banner.onset_ms) for m in revived] == [
        (34000, 6100),
        (40000, 12100),
    ]
    assert result.fit.sync()["pairs"] == 3
    assert result.rejected == ()
    mismatch = fit_banner_clock(kills[:-1], result.evidence, POLICY)
    assert mismatch.rejected == (("1", "unmatched_lifetimes"),)
    assert mismatch.fit.sync() is None
    raw["killfeed_evidence"]["events"][2]["last_seen_ms"] = 12100
    overlap = fit_banner_clock(kills, banner_evidence(raw, episodes), POLICY)
    assert overlap.rejected == (("1", "ambiguous_lifetimes"),)
    assert overlap.fit.sync() is None


def test_one_repeated_victim_does_not_establish_a_clock():
    raw, episodes, kills = capture(((1, 34000), (1, 40000)))
    result = fit_banner_clock(kills, banner_evidence(raw, episodes), POLICY)
    assert result.fit.reason == "insufficient_unique_victims"
    assert len(result.matches) == 2
    # A read with uncertain visibility cannot license a revival by elimination.
    episodes[1].update(reason="censored", onset_ms=None, previous_ms=None)
    unresolved = fit_banner_clock(kills, banner_evidence(raw, episodes), POLICY)
    assert unresolved.matches == () and unresolved.rejected == (
        ("1", "unresolved_onset"),
    )


def test_reversed_native_entries_cannot_be_rescued_by_a_good_median():
    raw, episodes, kills = capture(((1, 34000, 300), (2, 34100, -300)))
    evidence = banner_evidence(raw, episodes)
    result = fit_banner_clock(kills, evidence, POLICY)
    assert result.guarded_fit(30000, observe(raw, evidence)).reason == "reversed_anchors"


def test_simultaneous_kills_keep_both_victims_but_receive_one_time_vote():
    raw, episodes, kills = capture(
        ((1, 34000, 300), (2, 34000, 300), (3, 35000), (4, 36000))
    )
    result = fit_banner_clock(kills, banner_evidence(raw, episodes), POLICY)
    assert result.fit.sync()["offset"] == -28000
    assert result.fit.pairs.count((34000, 6400)) == 2
    assert [m.attacker for m in result.matches] == ["8"] * 4
    alone = fit_banner_clock(kills[:2], result.evidence, POLICY)
    assert len(alone.matches) == 2 and alone.fit.reason == "insufficient_replay_span"


def test_multikill_majority_cannot_mask_a_minority_of_event_times():
    raw, episodes, kills = capture(
        (
            (1, 34000),
            (2, 34000),
            (3, 34000),
            (4, 36000),
            (5, 38000, 1200),
            (6, 40000, -1200),
        )
    )
    fit = fit_banner_clock(kills, banner_evidence(raw, episodes), POLICY).fit
    assert len(fit.inliers) == 4 and len(fit.pairs) == 6
    assert fit.reason == "minority_feed_support"


def test_untrusted_or_interrupted_onsets_cannot_time_a_round():
    raw, episodes, kills = capture()
    next(f for f in raw["frames"] if f["video_ms"] == 6250)["validity"] = dict(
        broadcast_replay=True
    )
    evidence = banner_evidence(raw, episodes)
    assert evidence.episodes[0].reason == "interrupted_banner"
    assert [e["video_ms"] for e in evidence.feed["events"]] == [8100]
    result = fit_banner_clock(kills, evidence, POLICY)
    assert result.fit.sync() is None and len(result.fit.pairs) == 1


@pytest.mark.parametrize(
    "pts,flags,blocked",
    [
        (6050, dict(registration_valid=False), True),
        (6100, dict(layout_valid=False), True),
        (6250, dict(registration_valid=False), False),
        (6250, dict(layout_valid=False), False),
        (6250, dict(cut=True), True),
        (6250, dict(clock_span_kind="replay"), True),
    ],
)
def test_minimap_registration_and_video_continuity_have_different_scopes(
    pts, flags, blocked
):
    raw, episodes, _ = capture()
    next(f for f in raw["frames"] if f["video_ms"] == pts)["validity"] = flags
    evidence = banner_evidence(raw, episodes)
    assert evidence.episodes[0].reason == ("interrupted_banner" if blocked else None)


@pytest.mark.parametrize("barrier", ["missing_frame", "cut", "between_frames"])
@pytest.mark.parametrize("time,blocked", [(6350, True), (6500, False)])
def test_later_fragments_neither_repair_nor_erase_a_confirmation(
    barrier, time, blocked
):
    raw, episodes, _ = capture()
    events = raw["killfeed_evidence"]["events"]
    events.append(
        dict(
            events[0],
            video_ms=7500,
            readings=[dict(video_ms=7500), dict(video_ms=7600)],
            last_seen_ms=7700,
        )
    )
    episodes[0]["event_indices"].append(2)
    f = next(f for f in raw["frames"] if f["video_ms"] == time)
    if barrier == "cut":
        f["cut"] = True
    elif barrier == "between_frames":
        raw["broadcast_replay_intervals_ms"] = [(time + 1, time + 2)]
    else:
        raw["frames"].remove(f)
    early = banner_evidence(raw, episodes).episodes[0]
    assert early.reason == ("interrupted_banner" if blocked else None)
    assert early.anchor_index == 0 and early.confirmation_ms == 6400
    assert early.event_indices == (0, 2)


@pytest.mark.parametrize(
    "error",
    [
        "duplicate",
        "missing",
        "unknown",
        "mixed",
        "off_grid",
        "non_adjacent",
        "late",
        "foreign",
        "other_round",
        "time",
        "assisted",
        "bad_order",
        "empty_reads",
        "non_finite",
    ],
)
def test_evidence_fails_closed_on_mismatched_capture_or_partition(error):
    raw, episodes, _ = capture()
    if error == "duplicate":
        episodes.append(episodes[0])
    elif error == "missing":
        episodes.pop()
    elif error == "unknown":
        episodes[0]["event_indices"] = [-1]
    elif error == "mixed":
        episodes[0]["event_indices"].append(1)
    elif error == "off_grid":
        episodes[0]["onset_ms"] += 1
    elif error == "non_adjacent":
        episodes[0]["previous_ms"] -= 50
    elif error == "late":
        episodes[0].update(onset_ms=6350, previous_ms=6300)
    elif error == "foreign":
        raw["map_uid"] = "13-m1"
    elif error == "other_round":
        raw["frames"][1]["round_uid"] = "12-m1-r003"
    elif error == "time":
        episodes[0]["first_read_ms"] += 1
    elif error == "assisted":
        raw["provenance"]["matched_replay_positions_used"] = True
    elif error == "bad_order":
        raw["frames"][5]["video_ms"] = 2000
    elif error == "empty_reads":
        raw["killfeed_evidence"]["events"][0]["readings"].clear()
    elif error == "non_finite":
        episodes[0]["onset_ms"] = float("nan")
    with pytest.raises(ValueError):
        banner_evidence(raw, episodes)


def test_countdown_veto_preserves_inclusive_threshold_and_binding():
    raw, episodes, kills = capture()
    evidence = banner_evidence(raw, episodes)
    result = fit_banner_clock(kills, evidence, POLICY)
    obs = observe(raw, evidence)
    assert obs.timer.origin_ms == 2000
    for dt in (-500, 500):
        assert result.guarded_fit(30000 + dt, obs) == result.fit
    for dt in (-501, 501):
        assert result.guarded_fit(30000 + dt, obs).reason == "feed_timer_conflict"
    assert result.guarded_fit(None, obs).reason == "no_action_start"
    blocked = replace(obs, blocked_pts=frozenset([6100]))
    assert result.guarded_fit(30000, blocked).reason == "interrupted_banner"
    for change in [
        dict(media_sha256="other"),
        dict(round_uid="other"),
        dict(policy=ClockPolicy()),
        dict(appearances=()),
    ]:
        with pytest.raises(ValueError, match="disagree"):
            result.guarded_fit(30000, replace(obs, **change))
