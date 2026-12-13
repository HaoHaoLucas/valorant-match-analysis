"""A seventh row can advance the clock only after a witnessed stack append."""

from dataclasses import replace

import numpy as np
import pytest

from src.vod_enrichment.trajectory_clock_overflow import (
    coherent,
    overflow_windows,
    stack_frame,
    trace_overflow,
)
from .clock_recovery import observe_evidence, recover_clock
from .test_clock_recovery import ORDER, banner_input, clock, kill, peers


def _row(image, row, *, target):
    strip = image[90:380, 1470:]
    y = round(23 + 39.1 * row)
    red, teal = (30, 50, 180), (30, 180, 50)
    strip[y - 13 : y + 14, 110:270] = teal if target else red
    strip[y - 13 : y + 14, 270:425] = red if target else teal
    strip[y - 5 : y + 5, 160:260:7] = 160
    strip[y - 8 : y + 8, 280:355:5] = 160
    strip[y - 9 : y + 9, 385:418:3] = (240, 120, 30)


def stack_input():
    feed, frames, images = banner_input()

    def event(uid, t, row):
        item = dict(feed["events"][0], player_uid=uid, video_ms=t, last_seen_ms=t + 200)
        item["readings"] = [
            dict(r, video_ms=t + i * 150, row=row, player_uid=uid)
            for i, r in enumerate(item["readings"])
        ]
        return item

    sixth = event("9-m1-4", 105950, 5)
    target = event("9-m1-3", 109200, 3)
    target["last_seen_ms"] = 111100
    feed["events"][:0] = [sixth, target]
    episode, start, end = next(overflow_windows(feed))
    assert episode == target
    data = {}
    stack = np.zeros((1080, 1920, 3), np.uint8)
    for row in range(6):
        _row(stack, row, target=False)
    seen = {}
    for t in range(start, end + 1, 50):
        r = None if t < 106200 else max(3, 6 - (t - 106200) // 800)
        if r not in seen:
            frame = stack.copy()
            if r is not None:
                _row(frame, r, target=True)
            seen[r] = stack_frame(frame)
        data[t] = seen[r]
    return feed, frames, images, target, data


def _decision(evidence):
    events = [kill(4, 35750), kill(3, 36000), kill(9, 40000), kill(2, 44000)]
    return recover_clock(evidence, 30000, events, ORDER, peers(), opening=100000)


def test_append_witness_is_required_for_a_delayed_unique_ocr_vote():
    feed, frames, images, target, data = stack_input()
    proof = observe_evidence(clock(frames, feed), frames, feed, images=images)
    assert not _decision(proof).decision.sync
    trace = trace_overflow(feed, target, frames, data)
    assert coherent(trace) and trace.onset == 106200
    revised = _decision(replace(proof, overflow=(trace,)))
    assert revised.method == "continuous_banner"
    assert revised.decision.sync["inliers"] == 4
    assert revised.decision.sync["offset"] == 69900
    assert (target["player_uid"], 109200) in proof.original.appearances
    for bad in (
        replace(trace, support=trace.support[20:]),
        replace(trace, preceding=()),
        replace(trace, player_uid="9-m1-9"),
        replace(trace, last_seen_ms=111201),
        replace(trace, anchors=trace.anchors[:1]),
    ):
        assert not _decision(replace(proof, overflow=(bad,))).decision.sync


@pytest.mark.parametrize(
    "case",
    [
        "cut",
        "gap",
        "replay",
        "extra",
        "jump",
        "missed_start",
        "bad_stack",
        "bad_anchor",
        "opposite",
        "late",
        "return",
    ],
)
def test_disputed_overflow_never_changes_the_first_timestamp(case):
    feed, frames, images, target, data = stack_input()
    t = 106400
    frame = next(f for f in frames if f["video_ms"] == t)
    if case == "cut":
        frame["validity"]["cut"] = True
    elif case == "gap":
        del data[t]
    elif case == "replay":
        frame["validity"]["broadcast_replay"] = True
    elif case == "return":
        frame["players"] = [
            dict(player_uid=target["player_uid"], verified_life_return=True)
        ]
    elif case == "extra":
        strip, edges = data[t]
        strip = strip.copy()
        y = round(23 + 39.1 * 6)
        strip[10:37] = strip[y - 13 : y + 14]
        data[t] = strip, edges
    elif case == "jump":
        data[t] = data[109200]
    elif case == "missed_start":
        data = {s: row for s, row in data.items() if s >= 106150}
    elif case == "bad_stack":
        strip, edges = data[106150]
        data[106150] = strip, {i: x for i, x in edges.items() if i != 5}
    elif case == "bad_anchor":
        strip, edges = data[109200]
        data[109200] = strip, dict(edges) | {3: 271}
    elif case == "opposite":
        data[t] = data[106150]
    elif case == "late":
        target["last_seen_ms"] += 200
    assert not trace_overflow(feed, target, frames, data)


@pytest.mark.parametrize("shift", [501, 900, 5000, 15000])
def test_every_original_unique_vote_must_agree_even_outside_the_fit(shift):
    feed, frames, images = banner_input()
    feed["events"][:0] = [
        dict(player_uid="9-m1-3", video_ms=106200),
        dict(player_uid="9-m1-4", video_ms=108200),
    ]
    proof = observe_evidence(clock(frames, feed), frames, feed, images=images)
    events = [kill(3, 36000 + shift), kill(4, 38000), kill(9, 40000), kill(2, 44000)]
    result = recover_clock(
        proof,
        30000,
        sorted(events, key=lambda e: e["t"]),
        ORDER,
        peers(),
        opening=100000,
    )
    assert not result.decision.sync
