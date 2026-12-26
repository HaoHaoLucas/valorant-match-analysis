"""Independent tail windows retain frozen PTS and cannot enlarge earlier scores."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.trajectory_attribution.validation import (
    reference_samples,
    score_samples,
)
from src.vod_enrichment.trajectory_clock import (
    MAX_FRAME_ERROR_MS,
    ClockPolicy,
    FrameIndex,
    RoundClock,
    fit_clock,
)
from src.vod_enrichment.trajectory_clock_repeats import BannerTrace

from .tail_clock import audit_tail, fit_tail
from .tail_clock_capture import TailEvidence, capture_tail, read_display

KEY = "12-m1-r003"
MEDIA = "f" * 64
OFFSET = 10_000


def _kill(t, pid):
    return dict(type="kill", t=t, targetId=str(pid))


def _banner(t, pid):
    return dict(player_uid=f"12-m1-{pid}", video_ms=OFFSET + t + 300)


def _scene(*, planted=False, expired=False):
    end = 101_000 if expired else 58_000 if planted else 21_000
    events = [_kill(3000, 1), _kill(7000, 2)]
    if planted:
        events.extend([dict(type="plant", t=13_000), dict(type="explode", t=end)])
    elif not expired:
        events.append(_kill(end, 3))
    rnd = dict(
        roundNum=3,
        freezetimeEndT=1000,
        durationMs=end + 6500,
        winType="timeExpired"
        if expired
        else "bombExploded"
        if planted
        else "opponentEliminated",
        events=events,
    )
    feed = dict(
        asset_id=MEDIA[:24],
        round_uid=KEY,
        events=[_banner(3000, 1), _banner(7000, 2)],
    )
    sync = fit_clock(events, feed["events"], ClockPolicy(latency_ms=300)).sync()
    frames, readings = [], []
    for t in range(1000, end + 6000, 25):
        pts = OFFSET + t
        frames.append(dict(video_ms=pts, view_valid=True, round_uid=KEY, players=[]))
        if t >= end:
            state = ("white", 6 - (t - end) // 1000)
        elif planted and t >= 13_000:
            state = ("spike" if t >= 14_000 else "blank", None)
        elif expired and t >= 86_000:
            state = ("red", None)
        else:
            state = ("white", 99 - (t - 1000) // 1000)
        readings.append((pts, *state))
    return (
        rnd,
        FrameIndex(frames),
        feed,
        sync,
        TailEvidence(KEY, MEDIA, tuple(readings)),
    )


def _in(tail, t):
    return tail.supported(t, t + OFFSET, 7000)


def test_tail_is_disjoint_and_original_scores_are_unchanged():
    rnd, index, feed, sync, ev = _scene()
    replay = dict(map="bind", bounds={})
    rnd["playerStates"] = {"9": [dict(t=0, alive=True)]}
    rnd["events"].extend(
        dict(t=t, type="snapshot", actorId="9", pos=dict(x=0, y=0))
        for t in range(1000, 27_000, 1000)
    )
    for f in index.frames:
        f["players"].append(
            dict(
                player_uid="12-m1-9",
                position=[57.6941, 96.7566],
                life_state="alive",
                identity_status="assigned",
                position_source="observed",
            )
        )
    before = deepcopy((rnd, feed, sync, index.frames))

    def earlier(first):
        return list(
            score_samples(
                reference_samples(replay, rnd),
                index,
                RoundClock.from_sync(sync, first=first),
            )
        )

    strict, wide = earlier(None), earlier(0)
    assert len(strict) == 5 and len(wide) == 6
    result = audit_tail(replay, rnd, index.frames, feed, sync, 100, evidence=ev)
    assert [r["rib_ms"] for r in result["action"]] == list(range(8000, 22_000, 1000))
    assert [r["rib_ms"] for r in result["post_round"]] == [
        22_000,
        23_000,
        24_000,
        25_000,
    ]
    assert all(
        r["accurate"] and r["pts"] == OFFSET + r["rib_ms"] + 100
        for r in result["action"] + result["post_round"]
    )
    assert earlier(None) == strict and earlier(0) == wide
    assert before == (rnd, feed, sync, index.frames)
    assert not audit_tail(replay, rnd, index.frames, feed, sync, 0)["action"]


@pytest.mark.parametrize(
    "failure", ["cut", "replay", "pause", "gap", "outage", "blank"]
)
def test_static_spike_needs_an_uninterrupted_independent_bracket(failure):
    rnd, index, feed, sync, ev = _scene(planted=True)
    assert _in(fit_tail(rnd, index, feed, sync, ev), 35_000)
    readings = []
    for f, row in zip(index.frames, ev.readings):
        if 35_000 <= row[0] < 36_000:
            if failure == "gap":
                continue
            if failure == "outage":
                f["view_valid"] = False
            elif failure == "blank":
                row = (row[0], "blank", None)
            else:
                f["validity"] = {
                    "cut": failure == "cut",
                    "broadcast_replay": failure == "replay",
                    "clock_span_kind": "pause" if failure == "pause" else "live",
                }
        readings.append(row)
    tail = fit_tail(rnd, index, feed, sync, replace(ev, readings=tuple(readings)))
    assert not _in(tail, 35_000)
    assert _in(tail, 10_000)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("extra", [0, 25])
def test_bracket_disagreement_is_bounded_by_one_frame_matching_tolerance(sign, extra):
    rnd, index, feed, sync, ev = _scene(planted=True)
    end_pts = OFFSET + 58_000
    shift = sign * (MAX_FRAME_ERROR_MS + extra)
    # Move all post-round transitions together. Their mutual agreement
    # remains intact. Only the span from the plant to the first edge changes.
    readings = tuple(
        (t, kind, 6 - max(0, (t - end_pts - shift) // 1000))
        if t >= end_pts
        else (t, kind, value)
        for t, kind, value in ev.readings
    )
    tail = fit_tail(rnd, index, feed, sync, replace(ev, readings=readings))
    assert _in(tail, 35_000) == (extra == 0)
    assert _in(tail, 60_500)


def test_omitted_single_cut_frame_cannot_be_skipped():
    rnd, index, feed, sync, ev = _scene(planted=True)
    index.frames[600]["cut"] = True
    ev = replace(ev, readings=ev.readings[:600] + ev.readings[601:])
    assert not _in(fit_tail(rnd, index, feed, sync, ev), 35_000)


def test_cuts_allow_only_local_reanchoring_and_no_extrapolation():
    rnd, index, feed, sync, ev = _scene()
    index.frames[460]["cut"] = True
    ev = replace(ev, readings=ev.readings[:590])
    tail = fit_tail(rnd, index, feed, sync, ev)
    assert _in(tail, 11_000)
    assert not _in(tail, 12_500)
    assert _in(tail, 14_000)
    assert not _in(tail, 16_000)


def test_red_timer_requires_an_observed_post_round_boundary():
    rnd, index, feed, sync, ev = _scene(expired=True)
    tail = fit_tail(rnd, index, feed, sync, ev)
    assert _in(tail, 98_000)
    assert tail.live_end_ms == 101_000
    ev = replace(ev, readings=ev.readings[:-300])
    assert not _in(fit_tail(rnd, index, feed, sync, ev), 98_000)


def test_snapshots_and_position_labels_cannot_define_windows():
    rnd, index, feed, sync, ev = _scene()
    first = fit_tail(rnd, index, feed, sync, ev)
    rnd["events"].extend([dict(type="snapshot"), dict(type="damage")])
    assert first == fit_tail(rnd, index, feed, sync, ev)


def test_feed_and_round_provenance_are_mandatory():
    rnd, index, feed, sync, ev = _scene()
    for wrong in (
        replace(ev, media_sha256="a" * 64),
        replace(ev, round_uid="12-m2-r003"),
        replace(ev, readings=tuple(reversed(ev.readings))),
        replace(ev, readings=((10001, "white", 99),)),
        replace(ev, readings=((11000, "white", True),)),
    ):
        with pytest.raises(ValueError):
            fit_tail(rnd, index, feed, sync, wrong)
    assert (
        fit_tail(rnd, index, feed, dict(sync, last=7100), ev).reason == "feed_mismatch"
    )
    feed["events"][0]["player_uid"] = "77-m1-1"
    with pytest.raises(ValueError):
        fit_tail(rnd, index, feed, sync, ev)


def test_frozen_clock_rejects_timer_drift_and_unverified_kills():
    rnd, index, feed, sync, ev = _scene()
    readings = tuple(
        (t, kind, v - 1 if v and t > 23_000 and v >= 15 else v)
        for t, kind, v in ev.readings
    )
    assert (
        fit_tail(rnd, index, feed, sync, replace(ev, readings=readings)).reason
        == "timer_conflict"
    )
    feed["events"].append(_banner(4000, 1))
    assert not fit_tail(rnd, index, feed, sync, ev).spans


def test_only_a_witnessed_split_banner_for_a_unique_victim_may_end_a_span():
    rnd, index, feed, sync, ev = _scene(planted=True)
    ev = replace(ev, readings=ev.readings[:-350])
    rnd["events"].append(_kill(33_000, 7))
    feed["events"].extend([_banner(33_000, 7), _banner(33_400, 7)])
    trace = BannerTrace(
        "12-m1-7", (43300, 43700), ((43300, 0), (43500, 0), (43700, 0), (43900, 0)), ()
    )
    assert not _in(fit_tail(rnd, index, feed, sync, ev), 24_000)
    ev = replace(ev, repeats=(trace,))
    assert _in(fit_tail(rnd, index, feed, sync, ev), 24_000)
    assert not _in(fit_tail(rnd, index, feed, sync, ev), 40_000)
    rnd["events"].append(_kill(33_400, 7))
    assert not _in(fit_tail(rnd, index, feed, sync, ev), 24_000)


def test_invalid_terminal_evidence_is_not_invented_from_duration():
    rnd, index, feed, sync, ev = _scene(planted=True)
    rnd["events"].append(dict(type="defuse", t=58_000))
    assert fit_tail(rnd, index, feed, sync, ev).reason == "unknown_terminal"


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("outcome", ["explode", "defuse"])
def test_non_spike_win_rejects_a_contradictory_spike_outcome(expired, outcome):
    rnd, index, feed, sync, ev = _scene(expired=expired)
    rnd["events"].append(dict(type=outcome, t=rnd["durationMs"] - 6500))
    result = fit_tail(rnd, index, feed, sync, ev)
    assert result.reason == "unknown_terminal" and not result.spans


def test_foreign_map_with_the_same_player_suffix_cannot_be_scored():
    rnd, index, feed, sync, ev = _scene()
    for frame in index.frames:
        frame["players"] = [dict(player_uid="12-m1-9")]
    assert fit_tail(rnd, index, feed, sync, ev).spans
    index.frames[320]["players"][0]["player_uid"] = "17-m3-9"
    with pytest.raises(ValueError, match="Mismatched"):
        fit_tail(rnd, index, feed, sync, ev)
    with pytest.raises(ValueError, match="Mismatched"):
        audit_tail({}, rnd, index.frames, feed, sync, 0, evidence=ev)


def test_preroll_digits_do_not_count_as_post_round_evidence():
    rnd, index, feed, sync, ev = _scene(planted=True)
    before = fit_tail(rnd, index, feed, sync, ev)
    times = range(OFFSET - 2000, OFFSET + 1000, 25)
    preroll = tuple((t, "white", (OFFSET + 999 - t) // 1000) for t in times)
    prefix = [dict(video_ms=t, view_valid=True, round_uid=KEY) for t in times]
    delayed = replace(ev, readings=preroll + ev.readings)
    after = fit_tail(rnd, FrameIndex(prefix + index.frames), feed, sync, delayed)
    assert after.reason == before.reason == "supported"
    assert after.countdown_edges == before.countdown_edges
    assert [(s.first, s.last) for s in after.spans] == [
        (s.first, s.last) for s in before.spans
    ]


def _append_buy(index, ev, transition):
    start = index.times[-1] + 25
    times = range(start, transition + 6000, 25)
    frames = [dict(video_ms=t, view_valid=True, round_uid=KEY) for t in times]
    suffix = tuple((t, "white", 28 - (t - transition) // 1000) for t in times)
    return FrameIndex(index.frames + frames), replace(ev, readings=ev.readings + suffix)


@pytest.mark.parametrize("scene", [{}, {"planted": True}, {"expired": True}])
def test_subsequent_buy_does_not_veto_supported_tail_or_add_evidence(scene):
    rnd, index, feed, sync, ev = _scene(**scene)
    before = fit_tail(rnd, index, feed, sync, ev)
    last = OFFSET + rnd["durationMs"] + 300
    index, ev = _append_buy(index, ev, last + 25)
    after = fit_tail(rnd, index, feed, sync, ev)
    assert after.reason == before.reason == "supported"
    assert after.countdown_edges == before.countdown_edges
    assert [(s.first, s.last) for s in after.spans] == [
        (s.first, s.last) for s in before.spans
    ]
    assert all(s.last_pts == last for s in after.spans)
    # A partial capture showing settlement and the next buy cannot supply
    # the five independent action-phase edges needed to open the gate.
    suffix = replace(ev, readings=tuple(r for r in ev.readings if r[0] > last - 2000))
    assert fit_tail(rnd, index, feed, sync, suffix).reason == "insufficient_timer"


def test_contradictory_clock_inside_the_latest_admissible_round_is_rejected():
    rnd, index, feed, sync, ev = _scene()
    # The final admissible frame is just enough to sustain the second digit.
    index, ev = _append_buy(index, ev, OFFSET + rnd["durationMs"] + 200)
    assert fit_tail(rnd, index, feed, sync, ev).reason == "timer_conflict"


def test_postroll_still_requires_valid_native_readings():
    rnd, index, feed, sync, ev = _scene()
    index, ev = _append_buy(index, ev, OFFSET + rnd["durationMs"] + 500)
    malformed = replace(ev, readings=ev.readings + (ev.readings[-1],))
    with pytest.raises(ValueError, match="ordered timer readings"):
        fit_tail(rnd, index, feed, sync, malformed)


def test_non_native_feed_and_wrong_round_must_not_extend_the_clock():
    rnd, index, feed, sync, ev = _scene()
    feed["events"][0]["video_ms"] += 1
    sync = fit_clock(rnd["events"], feed["events"], ClockPolicy(latency_ms=300)).sync()
    assert fit_tail(rnd, index, feed, sync, ev).reason == "ineligible_feed"
    with pytest.raises(ValueError):
        fit_tail(dict(rnd, roundNum=4), index, feed, sync, ev)


def test_feed_after_the_plant_needs_an_independent_later_clock_edge():
    rnd, index, feed, _, ev = _scene(planted=True)
    rnd["events"].append(_kill(22_000, 8))
    feed["events"].append(_banner(22_000, 8))
    sync = fit_clock(rnd["events"], feed["events"], ClockPolicy(latency_ms=300)).sync()
    # Only the opening and the later portion of the recording were decoded.
    windows = tuple(r for r in ev.readings if r[0] < 21_000 or r[0] > 29_000)
    tail = fit_tail(rnd, index, feed, sync, replace(ev, readings=windows))
    assert tail.supported(35_000, 45_000, sync["last"])
    assert tail.spans[0].first.reason == "feed"
    no_end = replace(ev, readings=windows[:-300])
    assert not fit_tail(rnd, index, feed, sync, no_end).spans


def test_an_untrusted_plant_cannot_extend_a_static_icon():
    rnd, index, feed, sync, ev = _scene(planted=True)
    rnd["events"].append(dict(type="plant", t=13_500))
    assert fit_tail(rnd, index, feed, sync, ev).reason == "disputed_plant"


def test_red_digits_triangle_and_wrong_source(tmp_path):
    atlas = SimpleNamespace(read=lambda crop: None)
    luma = np.zeros((98, 200), np.uint8)
    chroma = np.zeros((49, 100), np.uint8)
    assert read_display(atlas, luma, chroma)[0] == "blank"
    chroma[15:30, 37:63] = 180
    assert read_display(atlas, luma, chroma)[0] == "red"
    chroma.fill(0)
    chroma[14:22, 37:63] = 180
    chroma[21:36, 48:52] = 180
    assert read_display(atlas, luma, chroma)[0] == "spike"
    # The larger graphic starts lower and extends to the bottom of the banner.
    chroma.fill(0)
    chroma[15:23, 36:64] = 180
    chroma[23:43, 46:54] = 180
    assert read_display(atlas, luma, chroma)[0] == "spike"
    clip = tmp_path / "wrong.bin"
    clip.write_bytes(b"wrong media")
    with pytest.raises(ValueError, match="Unmatched"):
        capture_tail(clip, atlas, {"provenance": {"media_sha256": MEDIA}})
