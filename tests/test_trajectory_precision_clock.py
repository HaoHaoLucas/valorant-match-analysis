"""Clock correction is conditional on independent evidence and continuous video."""

from copy import deepcopy

import pytest

from experiments.trajectory_attribution import validation
from experiments.trajectory_corridor.adaptive import evaluate, summary
from src.vod_enrichment.trajectory_clock import FrameIndex, RoundClock
from src.vod_enrichment.trajectory_latency import DelayEvidence, source_delay
from src.vod_enrichment.trajectory_precision_clock import (
    SnapshotClock,
    snapshot_boundaries,
    snapshot_timing,
)


SYNC = dict(offset=55249, first=1255, last=5150)


def events():
    kills = [
        dict(type="kill", targetId=i, t=t)
        for i, t in enumerate((1255, 2350, 3450, 5150))
    ]
    ticks = [550, 750, 1750, 2750, 3750, 4750, 5750]
    return kills + [
        dict(type="snapshot", actorId=str(uid), t=t)
        for uid, end in enumerate((1750, 2750, 3750, 4750, 5750, 5750))
        for t in ticks
        if t <= end
    ]


def test_intersection_uses_only_times_and_identities():
    sync = dict(SYNC)
    result = snapshot_timing(2, reversed(events()), sync, latency_ms=300)
    assert result.reason == "late_snapshots"
    assert (result.witnesses, result.lower_ms, result.upper_ms) == (4, 495, 600)
    assert result.shift_ms == -395
    assert result.baseline == sync == SYNC
    covered = snapshot_timing(2, events(), sync, latency_ms=700)
    assert covered.reason == "already_compensated" and not covered.shift_ms
    assert snapshot_timing(2, [], None, latency_ms=300).baseline is None
    with pytest.raises(ValueError):
        snapshot_timing(2, events(), sync, latency_ms=float("nan"))


def test_unsafe_or_weak_intersection_keeps_the_original_clock():
    rows = events()
    for n, sample, reason in [
        (1, rows, "opening_round"),
        (2, [r for r in rows if r["t"] != 750], "no_reset_pair"),
        (2, rows + [rows[0]], "insufficient_deaths"),
        (2, [r for r in rows if r["t"] != 5750], "insufficient_deaths"),
        (2, [dict(rows[0], t=1100), *rows[1:]], "inconsistent_bounds"),
        (
            2,
            [dict(r, t=250) if r["t"] == 550 else r for r in rows],
            "inconsistent_bounds",
        ),
        (
            2,
            [dict(r, t=r["t"] + 300) if r["type"] == "kill" else r for r in rows],
            "inconsistent_bounds",
        ),
    ]:
        timing = snapshot_timing(n, sample, SYNC, latency_ms=300)
        assert timing.reason == reason
        assert timing.baseline == SYNC and not timing.shift_ms


def frames():
    return [
        dict(
            video_ms=t,
            view_valid=True,
            players=[
                dict(
                    player_uid="a-4",
                    life_state="alive",
                    identity_status="locked",
                    position_source="observed",
                    position=[10, 10],
                )
            ],
        )
        for t in range(0, 6100, 50)
    ]


@pytest.mark.parametrize("edge", ["life", "missing", "cut", "gap", "break", "invalid"])
def test_no_crossing_or_reordering_around_discontinuities(edge):
    fs = frames()
    f = fs[60]
    p = f["players"][0]
    if edge == "life":
        p["life_segment_id"] = 2
    elif edge == "missing":
        p["position_source"] = None
    elif edge == "cut":
        f["cut"] = True
    elif edge == "gap":
        del fs[60:64]
    elif edge == "break":
        p["break_before"] = True
    else:
        f["validity"] = {"registration_valid": False}
    base = RoundClock(0, 0, 6000)
    clock = SnapshotClock(base, -395, snapshot_boundaries(FrameIndex(fs)))
    assert clock.video_ms(1500) == 1105
    assert clock.video_ms(2950) == 2950
    if edge == "gap":
        assert FrameIndex(fs).nearest(clock.video_ms(3040)) is None
        assert clock.video_ms(3200) == 3200
    else:
        assert clock.video_ms(3040) == 3040
    assert clock.video_ms(-100) == -100 and not clock.contains(-100)
    times = [clock.video_ms(t) for t in range(0, 6100, 10)]
    assert all(a < b for a, b in zip(times, times[1:]))


def test_adaptive_comparison_freezes_both_scopes_and_preserves_default(monkeypatch):
    monkeypatch.setattr(validation, "rib_to_broadcast_plot", lambda x, y, *args: (x, y))
    rows = events()
    for r in rows[4:]:
        r["pos"] = dict(x=10, y=10)
    feed = dict(
        events=[
            dict(player_uid=f"a-{r['targetId']}", video_ms=r["t"] + 300)
            for r in rows[:4]
        ]
    )
    rnd = dict(
        roundNum=2,
        freezetimeEndT=0,
        events=rows,
        playerStates={"4": [dict(t=0, alive=True)]},
    )
    route = dict(frames=frames(), provenance=dict(upstream=dict(media_sha256="video")))
    route["frames"][55]["players"][0]["position"] = [15, 10]
    delay = source_delay([DelayEvidence("video", "r2", ())])
    args = (dict(bounds={}, map="test"), rnd, route, feed, delay)
    orig = deepcopy(route)
    normal = evaluate(*args)
    precise = evaluate(*args, snapshot_precision=True)
    counts = summary([precise])["snapshot_comparison"]
    assert counts["reasons"] == {"late_snapshots": 1}
    assert counts["strict/updated"]["gain_accurate"] == 1
    assert counts["wide/updated"]["eligible"] == 5
    assert counts["strict/updated"]["eligible"] == 4
    assert precise.pop("snapshot_comparison")["timing"]["shift_ms"] == -395
    assert precise == normal and route == orig
