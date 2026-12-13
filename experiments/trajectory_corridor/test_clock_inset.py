"""Clock-only evidence for an inset HUD and the return to the full frame."""

from dataclasses import replace

import numpy as np
import pytest

from src.vod_enrichment.trajectory_clock_inset import trace_inset, valid_inset
from src.vod_enrichment.trajectory_clock_repeats import STRIP, witnessed
from .clock_recovery import ClockEvidence, recover_clock
from .test_clock_recovery import KEY, ORDER, clock, kill, peers


def _image(name=0, side=1, issuer=0, badge=False):
    glyphs = np.eye(3)
    return (side, 80, glyphs[name], glyphs[name]), glyphs[issuer], badge


def _feed(key, uid, t, row):
    reads = [
        dict(
            video_ms=pts,
            player_uid=uid,
            row=row,
            color="red",
            text="Team Name",
            ocr_score=0.97,
            victim_status_badge=False,
        )
        for pts in (t, t + 200)
    ]
    return dict(
        round_uid=key,
        status="scanned",
        killfeed_layout=dict(rect=STRIP),
        special_banners=[],
        replay_banners=[],
        events=[
            dict(
                player_uid=uid,
                video_ms=t,
                last_seen_ms=t + 350,
                readings=reads,
                source="named_opponent_killfeed",
                victim_status_badge=False,
            )
        ],
    )


def _scene(*, local=False):
    frames = [
        dict(
            video_ms=t, round_uid=KEY, view_valid=not 110000 <= t < 118000, validity={}
        )
        for t in range(100000, 120001, 50)
    ]
    target = "9-m1-3"
    feed = _feed(KEY, "9-m1-2", 117900, 0)
    if local:
        feed["events"].extend(_feed(KEY, target, 117950, 1)["events"])
    original = clock(frames, feed)
    records = {KEY: (original, feed)}
    gallery = {}
    for i in (1, 2):
        k = f"9-m1-r00{i}"
        begin = i * 30000
        peer = replace(
            original,
            round_uid=k,
            video_window=(begin, begin + 10000),
            appearances=((target, begin + 500),),
            blocked_pts=frozenset(),
        )
        records[k] = (peer, _feed(k, target, begin + 500, 0))
        for t in (begin + 500, begin + 700):
            gallery[t] = {0: _image(issuer=i)}
    table = {}
    for t in range(113000, 118551, 50):
        rows = {0: _image(1)}
        if 114200 <= t <= 118150:
            rows[1] = _image()
        full = t >= 117950
        table[t] = (1920 if full else 1500, not full, rows)
        if full:
            gallery[t] = rows
    if not local:
        for t in range(117900, 118151, 50):
            table[t] = (1500, True, table[t][2])
    return original, frames, records, gallery, 1500, table


def _result(scene, proof, *, shift=0):
    events = [kill(3, 44000 + shift), kill(2, 47700)]
    return recover_clock(
        ClockEvidence(scene[0], inset=proof),
        30000,
        events,
        ORDER,
        peers(),
        opening=100000,
    )


def test_inset_adds_only_a_blocked_vote_to_a_capped_opening():
    scene = _scene()
    (trace,) = trace_inset(*scene)
    assert trace.dual == len(trace.support)
    assert not trace.earlier and valid_inset(trace, scene[0])
    result = _result(scene, (trace,))
    assert result.primary.reason == "unexplained_feed_gap"
    assert result.method == "inset_countdown"
    sync = result.decision.sync
    assert result.decision.source == "countdown" and sync["inliers"] == 0
    assert sync["last"] + sync["offset"] <= 110000
    assert scene[0].appearances == (("9-m1-2", 117900),)
    assert not _result(scene, (trace,), shift=800).decision.sync
    for wrong in (
        replace(trace, references=trace.references[:1]),
        replace(trace, media_sha256="unrelated"),
        replace(trace, dual=0),
        replace(trace, round_uid="9-m1-r001"),
    ):
        assert not _result(scene, (wrong,)).decision.sync


def test_zoom_confirmation_is_an_independent_veto_only():
    scene = _scene(local=True)
    (trace,) = trace_inset(*scene)
    assert trace.earlier
    baseline = _result(scene, ())
    assert baseline.primary.sync and not baseline.primary.sync["inliers"]
    assert _result(scene, (trace,)) == baseline
    bad = _result(scene, (trace,), shift=1000)
    assert bad.primary.sync and not bad.decision.sync
    assert bad.decision.reason == "inset_banner_conflict"


@pytest.mark.parametrize(
    "fault",
    [
        "weak",
        "overlay",
        "badge",
        "identity",
        "duplicate",
        "missed_frame",
        "overlap",
        "other_map",
        "cut",
        "unknown_width",
        "life",
        "slot_taken",
        "row_moves_down",
    ],
)
def test_gallery_and_native_frames_are_not_interchangeable(fault):
    original, frames, records, gallery, width, table = _scene()
    key = "9-m1-r001"
    obs, feed = records[key]
    rows = table[114550][2]
    if fault == "weak":
        feed["events"][0]["readings"][0]["ocr_score"] = 0.41
    elif fault == "overlay":
        rows[1] = _image(side=-1)
    elif fault == "badge":
        rows[1] = _image(badge=True)
    elif fault == "identity":
        rows[1] = _image(2)
    elif fault == "duplicate":
        rows[2] = _image()
    elif fault == "missed_frame":
        del table[114550]
    elif fault == "overlap":
        records[key] = (replace(obs, video_window=(30000, 110000)), feed)
    elif fault == "other_map":
        records[key] = (replace(obs, media_sha256="different"), feed)
        with pytest.raises(ValueError, match="inset reference"):
            trace_inset(original, frames, records, gallery, width, table)
        return
    elif fault == "cut":
        frames[291]["validity"]["cut"] = True
    elif fault == "unknown_width":
        table[114550] = (None, False, {})
    elif fault == "life":
        frames[291]["players"] = [dict(player_uid="9-m1-3", verified_life_return=True)]
    elif fault == "slot_taken":
        table[114050][2][1] = _image(2)
    elif fault == "row_moves_down":
        rows[2] = rows.pop(1)
    assert not trace_inset(original, frames, records, gallery, width, table)


@pytest.mark.parametrize(
    "middle", [_image(1), _image(side=-1), _image(issuer=1), _image(badge=True)]
)
def test_a_blank_crop_is_allowed_but_a_conflicting_picture_is_not(middle):
    support = [(100, 1), (200, 1)]
    rows = {100: {1: _image()}, 150: {}, 200: {1: _image()}}
    assert witnessed(support, rows)
    rows[150][1] = middle
    assert not witnessed(support, rows)
