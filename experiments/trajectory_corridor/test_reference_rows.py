"""Only identities, chronology and the independently established round order can bind labels."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_clock import inspect_round_order
from .reference_rows import bind_snapshots, scoring_round


def _events(i, count, lag, offset=0):
    rows = []
    for pid in range(1, count + 1):
        t = 10000 + 5000 * (i - offset) + pid * 200
        for j in range(6):
            rows.append(
                dict(
                    type="snapshot",
                    actorId=str(pid),
                    t=t + lag - 1000 * j,
                    pos={"x": i, "y": j},
                )
            )
    return rows


def _rows(count=4, shift=0, lag=-250):
    rows = []
    for n in range(1, 13 + shift):
        snaps = _events(n, count, lag, shift) if n > shift else []
        r = dict(roundNum=n, events=snaps)
        if n <= 12:
            deaths = {str(i): 10000 + 5000 * n + i * 200 for i in range(1, count + 1)}
            r.update(
                freezetimeEndT=1500,
                attackerTeam="A" if n + shift <= 12 else "B",
                winner="A",
                playerStates={
                    k: [dict(alive=True, t=0), dict(alive=False, t=t)]
                    for k, t in deaths.items()
                },
            )
            r["events"].extend(
                dict(type="kill", targetId=k, t=t) for k, t in deaths.items()
            )
        rows.append(r)
    return rows


def _bind(rows):
    return bind_snapshots(rows, inspect_round_order(rows, "A" * len(rows)))


def test_linked_rows_require_both_absolute_time_and_an_independent_order():
    rows = _rows(shift=1)
    old = deepcopy(rows)
    bindings = _bind(rows)
    assert [bindings[i].snapshot_row for i in range(1, 14)] == [*range(2, 14), None]
    assert sum(q.raw_snapshots for q in bindings.values()) == 12 * 4 * 6
    assert sum(q.selected_snapshots for q in bindings.values()) == 12 * 4 * 6
    merged = scoring_round(rows, bindings[1])
    assert merged["playerStates"] == rows[0]["playerStates"]
    assert [r for r in merged["events"] if r["type"] == "kill"] == rows[0]["events"]
    assert sorted(
        (e["t"], e["actorId"]) for e in merged["events"] if e["type"] == "snapshot"
    ) == sorted(
        (e["t"], e["actorId"]) for e in rows[1]["events"] if e["type"] == "snapshot"
    )
    assert rows == old
    assert not any(
        b.snapshot_row for b in bind_snapshots(rows, inspect_round_order(rows)).values()
    )
    with pytest.raises(ValueError, match="verified"):
        scoring_round(rows, bindings[13])
    # A separate location is not a reason to move the clock or prefer another stream.
    for r in rows:
        for e in r["events"]:
            e["pos"] = object()
    assert _bind(rows) == bindings


def test_pre_action_duplicates_are_recorded_without_entering_the_score():
    rows = _rows()
    event = dict(type="snapshot", actorId="1", t=200)
    rows[0]["events"] += [event, event]
    q = _bind(rows)[1]
    assert q.snapshot_row == 1 and q.duplicates == 1 and not q.duplicate_action_samples
    rows[0]["events"].append(rows[0]["events"][0])
    q = _bind(rows)[1]
    assert q.snapshot_row is None and q.reason == "duplicate_action_snapshots"
    assert (
        q.duplicates == 2
        and q.duplicate_action_samples == 1
        and q.selected_snapshots == 0
    )


@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("lag", [1000, -1200, 15000])
def test_constant_time_error_cannot_be_absorbed_as_a_shift(shift, lag):
    assert not any(v.snapshot_row for v in _bind(_rows(shift=shift, lag=lag)).values())


def test_shift_is_not_a_license_to_correct_a_different_time_base():
    rows = _rows(shift=1)
    for event in rows[1]["events"]:
        if event["type"] == "snapshot":
            event["t"] += 560000
    bindings = _bind(rows)
    assert (
        bindings[1].reason == "no_unique_absolute_match"
        and bindings[1].snapshot_row is None
    )
    assert bindings[2].snapshot_row == 3


@pytest.mark.parametrize("count", [2, 3, 4])
def test_ambiguous_row_is_rejected_even_when_one_candidate_is_local(count):
    rows = _rows(count=count)
    rows[1] = dict(deepcopy(rows[0]), roundNum=2)
    bindings = _bind(rows)
    for n in (1, 2):
        assert bindings[n].snapshot_row is None and bindings[n].candidates == (1, 2)


def test_real_return_is_not_a_missing_death_anchor():
    rows = _rows()
    rows[0]["events"].append(dict(type="snapshot", actorId="1", t=78000))
    assert _bind(rows)[1].snapshot_row is None
    rows[0]["playerStates"]["1"].append(dict(alive=True, t=30000))
    q = _bind(rows)[1]
    assert q.snapshot_row == 1 and q.deaths == 3 and q.returned_players == ("1",)
    rows[0]["events"].append(dict(type="kill", targetId="1", t=78100))
    rows[0]["playerStates"]["1"].append(dict(alive=False, t=78100))
    q = _bind(rows)[1]
    assert q.snapshot_row == 1 and q.deaths == 4 and q.returned_players == ()


def test_duplicate_actions_cannot_corroborate_a_shift_across_halftime():
    rows = _rows(shift=1)
    # The last video round is the sole second-half witness.
    rows[-1]["events"].append(rows[-1]["events"][0])
    assert all(q.snapshot_row is None for q in _bind(rows).values())


def test_an_event_does_not_substitute_for_the_players_dead_state():
    rows = _rows()
    rows[0]["playerStates"]["1"][-1]["t"] += 800
    assert _bind(rows)[1].reason == "unconfirmed_death_timeline"
    rows[0]["events"] = list(
        filter(lambda e: e["type"] != "snapshot", rows[0]["events"])
    )
    assert _bind(rows)[1].reason == "no_snapshots"


@pytest.mark.parametrize("t", [-1, float("nan"), True])
def test_broken_timestamps_cannot_bind(t):
    rows = _rows()
    rows[0]["events"][0]["t"] = t
    with pytest.raises(ValueError, match="event time"):
        _bind(rows)
