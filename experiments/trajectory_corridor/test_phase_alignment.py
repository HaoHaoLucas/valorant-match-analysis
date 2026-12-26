"""Synthetic clocks with no position data in either replay or video inputs."""

from copy import deepcopy
from dataclasses import replace

import pytest

from src.vod_enrichment.trajectory_clock import FrameIndex, RoundClock
from src.vod_enrichment.trajectory_countdown import CountdownFit, Transition
from src.vod_enrichment.trajectory_precision_clock import (
    SnapshotClock,
    snapshot_boundaries,
)
from .phase_alignment import align_phase, protected_times


def frames():
    players = [
        dict(
            player_uid=f"p-{i}",
            life_state="alive",
            position_source="observed",
            identity_status="assigned",
        )
        for i in range(5)
    ]
    return [
        dict(video_ms=t, view_valid=True, players=deepcopy(players))
        for t in range(0, 12001, 20)
    ]


def events(first=0, *, late=False, second=1000):
    data = []
    for i in range(5):
        last = 10000 if i == 4 else 3000 + 1000 * i
        for t in (first, second, *range(2000, last + 1, 1000)):
            data.append(dict(type="snapshot", t=t, actorId=i))
        if i < 4:
            dt = -250 if late and i == 0 else 200
            data.append(dict(type="kill", targetId=i, t=last + dt))
    return data


def timer(offset=100, *, half=20):
    edges = tuple(
        Transition(99 - k, k * 1000 + offset - half, k * 1000 + offset + half)
        for k in range(1, 9)
    )
    return CountdownFit(offset, edges, mad_ms=0, max_error_ms=0)


def clock(rows=None, *, shift=0, stress=0):
    ix = FrameIndex(frames() if rows is None else rows)
    base = RoundClock(300, 0, 10000, latency_ms=300, shift_ms=stress)
    return ix, SnapshotClock(base, shift, snapshot_boundaries(ix))


def align(ix, base, *, readings=None, sequence=None, number=2, **kw):
    return align_phase(
        ix,
        base,
        events=sequence if sequence is not None else events(),
        round_number=number,
        action_ms=0,
        countdown=readings,
        **kw,
    )


def test_native_ties_shared_clock_and_untouched_queries():
    ix, base = clock()
    source = events()
    original = deepcopy((ix.frames, source))
    result = align(ix, base, readings=timer(), sequence=source)
    assert result.baseline is base
    assert result.target_shift_ms == 100 and result.reason == "countdown"
    assert result.video_ms(2000) == 2060  # 2050 ms rounds to the later PTS
    assert result.video_ms(2001) == base.video_ms(2001)
    assert result.contains(10000) and not result.contains(10001)
    assert base.video_ms(2000) == 2000
    assert (ix.frames, source) == original
    assert result == align(ix, base, readings=timer(), sequence=source[::-1])


@pytest.mark.parametrize("stress", [-500, 0, 500])
def test_freeze_phase_before_stress_and_cap_the_actual_frame(stress):
    ix, base = clock(stress=stress)
    result = align(ix, base, readings=timer(400))
    assert result.target_shift_ms == 400
    for t in result.ticks:
        frame = ix.nearest(base.video_ms(t))
        assert abs(result.video_ms(t) - frame["video_ms"]) <= 75
        assert result.video_ms(t) in ix.times
    assert result.video_ms(3000) == 3000 + stress + 60


def test_late_reset_requires_a_short_tick_and_evidence_excluding_zero():
    ix, base = clock()
    good = events(first=300, late=True)
    assert align(ix, base, readings=timer(), sequence=good).target_shift_ms == -200
    for ev in [
        events(first=300),
        events(first=300, late=True, second=1400),
        [e for e in good if e.get("targetId") != 0],
    ]:
        assert align(ix, base, readings=timer(), sequence=ev).reason == "accepted_shift"


def test_opening_uses_the_existing_supported_opening_phase():
    ix, base = clock()
    result = align(ix, base, readings=timer(), sequence=events(550), number=1)
    assert result.target_shift_ms == 5
    assert align(ix, base, readings=timer(), number=1).reason == "accepted_shift"


def test_fallback_keeps_a_previously_accepted_shift_and_no_new_anchors():
    ix, base = clock(shift=100)
    result = align(ix, base)
    assert result.reason == "accepted_shift" and result.target_shift_ms == 100
    assert result.video_ms(2000) == base.video_ms(2000)
    assert align(ix, base, sequence=[]).ticks == ()


@pytest.mark.parametrize(
    "failure", ["weak", "short", "stale", "duplicate", "noise", "outlier"]
)
def test_uncertified_clock_does_not_replace_the_accepted_phase(failure):
    ix, base = clock()
    q = timer()
    transitions = list(q.transitions)
    if failure == "weak":
        q = replace(q, reason="missing_opening_edges")
    elif failure == "short":
        transitions.pop()
    elif failure == "stale":
        q = timer(700)
        transitions = q.transitions
    elif failure == "duplicate":
        transitions[-1] = transitions[-2]
    elif failure == "noise":
        q = replace(q, origin_ms=150)
    else:
        transitions[-1] = Transition(91, 8200, 8240)
    result = align(ix, base, readings=replace(q, transitions=tuple(transitions)))
    assert result.reason == "accepted_shift" and result.ticks == ()


@pytest.mark.parametrize(
    "mutation", ["cut", "replay", "break", "death", "absent", "uncertain", "prior"]
)
def test_boundary_and_support_are_shared_even_when_only_one_other_actor_changes(
    mutation,
):
    rows = frames()
    f = rows[101]
    p = f["players"][3]
    if mutation == "cut":
        f["cut"] = True
    elif mutation == "replay":
        f["broadcast_replay"] = True
    elif mutation == "break":
        p["break_before"] = True
    elif mutation == "death":
        p["life_state"] = "dead"
    elif mutation == "absent":
        p["position_source"] = None
    elif mutation == "uncertain":
        p["identity_status"] = "ambiguous"
    else:
        p["position_source"] = "prior_only"
    ix, base = clock(rows)
    assert align(ix, base, readings=timer()).video_ms(2000) == 2000


def test_protected_frames_are_barriers_in_both_directions():
    ix, base = clock()
    for shift in (100, -100):
        result = align(
            ix, base, readings=timer(shift), protected_pts=[2000, 2980, 3020]
        )
        assert result.video_ms(2000) == 2000
        assert result.video_ms(3000) == 3000
    with pytest.raises(ValueError, match="Protected"):
        align(ix, base, protected_pts=[2050])


def test_unavailable_samples_and_dense_neighbors_are_frozen():
    rows = frames()
    rows[100]["cut"] = True
    ix, base = clock(rows)
    sequence = events() + [dict(type="snapshot", actorId=2, t=3100)]
    result = align(ix, base, readings=timer(), sequence=sequence)
    assert ix.nearest(result.video_ms(2000)) is None
    assert result.video_ms(3000) == 3000 and result.video_ms(3100) == 3100


def test_reject_mismatched_or_missing_clock():
    ix, base = clock()
    with pytest.raises(ValueError, match="accepted"):
        align(ix, None)
    with pytest.raises(ValueError, match="boundaries"):
        align(ix, replace(base, boundaries=()))
    with pytest.raises(ValueError, match="round"):
        align(ix, base, number=0)


@pytest.mark.parametrize("other", ["12-m1-r003", "12-m2-r002", None])
def test_mixed_rounds_are_rejected_even_on_identical_native_grids(other):
    rows = frames()
    for i, row in enumerate(rows):
        row["round_uid"] = "12-m1-r002" if i < 101 else other
    ix, base = clock(rows)
    with pytest.raises(ValueError, match="round"):
        align(ix, base, readings=timer())
    prov = dict(matched_replay_positions_used=False)
    raw = dict(frames=deepcopy(rows), provenance=prov)
    route = dict(frames=rows, provenance=dict(upstream=prov))
    with pytest.raises(ValueError, match="round"):
        protected_times(raw, route)


@pytest.mark.parametrize("uid", ["12-m1-r002", "12-m1-r2"])
def test_recognizable_round_number_must_match_the_event_clock(uid):
    rows = frames()
    for row in rows:
        row["round_uid"] = uid
    ix, base = clock(rows)
    assert align(ix, base, readings=timer()).video_ms(2000) == 2060
    with pytest.raises(ValueError, match="round number"):
        align(ix, base, readings=timer(), number=3)


def test_verified_clock_still_uses_the_accepted_phase_without_a_countdown():
    ix, base = clock(shift=100)
    result = align(ix, base, sequence=events(first=200))
    # At 200 ms from a frozen start the old ramp retains 25 ms.
    assert base.video_ms(200) == 225
    assert result.video_ms(200) == 260
    assert result.video_ms(2000) == base.video_ms(2000)


@pytest.mark.parametrize("case", ["native", "mad", "maximum", "origin"])
def test_bad_timer_metadata_or_a_foreign_timeline_is_ignored(case):
    ix, base = clock()
    q = timer()
    if case == "native":
        q = timer(105)
    elif case == "mad":
        q = replace(q, mad_ms=21)
    elif case == "maximum":
        q = replace(q, max_error_ms=76)
    else:
        q = replace(q, origin_ms=110)
    assert align(ix, base, readings=q).reason == "accepted_shift"


def test_target_does_not_cross_a_native_gap():
    rows = frames()
    rows = [row for row in rows if not 2000 < row["video_ms"] < 2300]
    ix, base = clock(rows)
    result = align(ix, base, readings=timer(400))
    assert result.video_ms(2000) == 2000
    assert result.video_ms(3000) == 3060


def test_only_an_accepted_anchor_interval_can_change():
    ix, base = clock()
    base = replace(base, base=replace(base.base, first=2200, last=3200))
    result = align(ix, base, readings=timer())
    assert result.ticks == (3000,)
    assert result.video_ms(2000) == base.video_ms(2000)


def test_empty_input_neither_invents_positions_nor_extends_the_interval():
    ix, base = clock([])
    result = align(ix, base, readings=timer())
    assert result.ticks == () and result.native_ms == ()
    assert result.video_ms(2000) == base.video_ms(2000)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "flag",
    [
        {"provenance": {"human_confirmed": True}},
        {"verified_life_return": True},
        {"verified_displacement": True},
        {"identity_conflict": True},
        {"rejected_observation_ids": ["id"]},
    ],
)
def test_verified_and_disputed_slots_are_phase_barriers(native, flag):
    rows = frames()
    for frame in rows:
        frame["round_uid"] = "round"
    prov = dict(matched_replay_positions_used=False)
    raw = dict(frames=deepcopy(rows), provenance=prov)
    route = dict(frames=rows, provenance=dict(upstream=prov))
    (raw if native else route)["frames"][101]["players"][2].update(flag)
    review = dict(accepted=[dict(points=[dict(video_ms=3000)])])
    protected = protected_times(raw, route, previous=review)
    assert protected == {2020, 3000}
    ix, base = clock(rows)
    result = align(ix, base, readings=timer(), protected_pts=protected)
    assert result.video_ms(2000) == 2000 and result.video_ms(3000) == 3000
    assert result.video_ms(4000) == 4060
    if not native:
        assert align(ix, base, readings=timer()).video_ms(2000) == 2000
    raw["frames"][50]["round_uid"] = "other"
    with pytest.raises(ValueError, match="grid"):
        protected_times(raw, route)
