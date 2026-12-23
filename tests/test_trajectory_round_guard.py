"""Raw countdown evidence can veto but never retime a paired evaluation."""

import orjson
import pytest

from src.vod_enrichment.trajectory_clock import ClockPolicy, fit_clock
from src.vod_enrichment.trajectory_countdown import observe_clock
from experiments.trajectory_corridor import paired, summarize


KEY = "1-m1-r001"
MEDIA = "a" * 64
POLICY = ClockPolicy(latency_ms=300)


def capture(offsets=(0, 0)):
    # The route starts after the first stable timer plateau, while the
    # independent timer capture includes all six second transitions.
    ticks = [(t, 99 - (t - 2000) // 1000) for t in range(2025, 9000, 50)]
    frames = [
        dict(round_uid=KEY, video_ms=t, view_valid=True) for t in range(2925, 14000, 50)
    ]
    events, feed, roster = [], [], []
    for i, d in enumerate(offsets):
        uid = f"1-m1-{i}"
        t = 34000 + 1500 * i
        events.append(dict(type="kill", targetId=str(i), t=t))
        feed.append(dict(player_uid=uid, video_ms=t - 28000 + 300 + d))
        roster.append(dict(player_uid=uid))
    return dict(
        round_uid=KEY,
        media_sha256=MEDIA,
        readings=ticks,
        start_ms=2390,
        roster=roster,
        feed=feed,
        frames=frames,
        policy=POLICY,
    ), events


@pytest.mark.parametrize("shift", [-500, 0, 500])
def test_guard_retains_original_clock_and_inclusive_boundary(shift):
    kwargs, events = capture()
    obs = observe_clock(**kwargs, timer_preroll=True)
    baseline = fit_clock(events, kwargs["feed"], POLICY)
    assert obs.timer.origin_ms == 2000
    assert obs.guarded_fit(30000 + shift, events) == baseline
    assert obs.match(30000 + shift, events).feed_sync == baseline.sync()
    # Legacy observations keep their original limited timer window.
    assert observe_clock(**kwargs).timer.origin_ms is None


@pytest.mark.parametrize(
    "offsets,action,reason",
    [
        ((0, 0), 30501, "feed_timer_conflict"),
        ((0, 0), 29499, "feed_timer_conflict"),
        ((0, 0), None, "no_action_start"),
        ((0,), 30000, "insufficient_unique_victims"),
        ((-900, 0, 0, 900), 30000, "minority_feed_support"),
    ],
)
def test_veto_keeps_pair_evidence_and_returns_no_clock(offsets, action, reason):
    kwargs, events = capture(offsets)
    obs = observe_clock(**kwargs, timer_preroll=True)
    fit = obs.guarded_fit(action, events)
    assert fit.sync() is fit.clock is None
    assert fit.audit()["reason"] == reason
    assert fit.pairs == fit_clock(events, kwargs["feed"], POLICY).pairs


def test_same_crop_start_and_fitted_origin_are_not_interchangeable():
    kwargs, events = capture()
    kwargs.update(start_ms=2000, readings=[])
    obs = observe_clock(**kwargs, timer_preroll=True)
    assert obs.guarded_fit(30000, events).reason == "insufficient_edges"


def test_timer_with_replay_frames_does_not_qualify():
    kwargs, events = capture()
    for frame in kwargs["frames"]:
        frame["validity"] = dict(broadcast_replay=True)
    obs = observe_clock(**kwargs, timer_preroll=True)
    assert obs.guarded_fit(30000, events).sync() is None


def test_paired_recording_and_round_binding(tmp_path):
    kwargs, events = capture()
    record = dict(
        media_sha256=MEDIA,
        atlas_sha256="b" * 64,
        rounds={KEY: dict(start_ms=kwargs["start_ms"], readings=kwargs["readings"])},
    )
    tag = tmp_path / (MEDIA + ".json")
    route = dict(
        frames=kwargs["frames"],
        roster=kwargs["roster"],
        provenance=dict(upstream=dict(media_sha256=MEDIA)),
    )
    feed = dict(round_uid=KEY, events=kwargs["feed"])
    rnd = dict(freezetimeEndT=30000, events=events)
    args = (tmp_path, KEY, route, feed, rnd, POLICY)
    tag.write_bytes(orjson.dumps(record))
    fit, guard = paired.guarded_clock(*args)
    assert fit.sync()["offset"] == -28000
    assert guard["timer_edges"] == 6 and guard["timer_residual_ms"] == 0
    assert guard["timer_sha256"] == paired.sha(tag.read_bytes())
    for change in (dict(media_sha256="c" * 64), dict(rounds={}), dict(atlas_sha256="")):
        tag.write_bytes(orjson.dumps(dict(record, **change)))
        with pytest.raises(ValueError, match="No matching"):
            paired.guarded_clock(*args)


def test_summary_rejects_mixed_guard_settings():
    arm = dict(changes=[], counts={})
    scopes = dict(early=arm, main=arm)
    item = dict(
        pin=dict(key=KEY, replay="d", sync=None),
        scores={"0": dict(previous=scopes, current=scopes)},
    )
    guarded = dict(item, clock=dict(countdown_guard=True))
    assert summarize.aggregate([guarded])["clock"]["countdown_guard"]
    with pytest.raises(ValueError, match="Mixed clock"):
        summarize.aggregate([item, guarded])
