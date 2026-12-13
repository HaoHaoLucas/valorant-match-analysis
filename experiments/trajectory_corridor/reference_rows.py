"""Bind the death and snapshot streams independently of player coordinates.

Some replay exports enumerate snapshots in broadcast order but compact the
other event types after missing rounds. A valid clock for an event row does
not establish that its snapshots belong to the same round.
"""

from collections import defaultdict
from dataclasses import dataclass
import math

from src.vod_enrichment.trajectory_clock import RoundOrder

# The last sample is usually the previous 1 Hz tick. Never use its residual
# to fit a sub-second offset or to move, replace or invent a position.
EARLY_MS = 1100
LATE_MS = 550
STATE_MS = 50


@dataclass(frozen=True)
class Chronology:
    deaths: dict[str, float]
    state_hits: int
    returns: tuple[str, ...]
    last: dict[str, float]
    snapshot_count: int
    repeated: tuple[float, ...]


@dataclass(frozen=True)
class SnapshotBinding:
    event_row: int
    snapshot_row: int | None
    reason: str
    deaths: int
    confirmed_deaths: int
    same_row_hits: int
    returned_players: tuple[str, ...]
    candidates: tuple[int, ...]
    raw_snapshots: int
    selected_snapshots: int
    duplicates: int
    duplicate_action_samples: int


def _time(row):
    value = row["t"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid replay event time")
    return value


def chronology(rnd):
    """One terminal observation per player. Repeated deaths are one witness."""
    deaths, last = {}, {}
    seen, repeated = set(), []
    for e in rnd.get("events", ()):
        if e.get("type") == "snapshot":
            actor = str(e["actorId"])
            t = _time(e)
            if (actor, t) in seen:
                repeated.append(t)
            seen.add((actor, t))
            last[actor] = max(last.get(actor, 0), t)
        elif e.get("type") == "kill" and e.get("targetId") is not None:
            victim = str(e["targetId"])
            deaths[victim] = max(deaths.get(victim, 0), _time(e))
    dead, alive = defaultdict(list), defaultdict(list)
    for pid, states in rnd.get("playerStates", {}).items():
        for state in states:
            if state.get("alive") is False:
                dead[str(pid)].append(_time(state))
            elif state.get("alive") is True:
                alive[str(pid)].append(_time(state))
    # A victim who is explicitly alive again is not a terminal witness.
    # Retain the original states and all of that player's samples for scoring.
    returned = tuple(
        sorted(
            pid
            for pid, t in deaths.items()
            if any(abs(t - s) <= STATE_MS for s in dead[pid])
            and any(s > t for s in alive[pid])
        )
    )
    terminal = {pid: t for pid, t in deaths.items() if pid not in returned}
    verified = sum(
        any(abs(t - s) <= STATE_MS for s in dead[pid]) for pid, t in terminal.items()
    )
    return Chronology(
        terminal, verified, returned, last, len(seen) + len(repeated), tuple(repeated)
    )


def _hits(row, other):
    return sum(
        pid in other.last and -EARLY_MS <= other.last[pid] - t <= LATE_MS
        for pid, t in row.deaths.items()
    )


def bind_snapshots(rounds, order: RoundOrder):
    """Verify same-row references or a separately established ordinal shift.

    For a nonzero shift, require a unique absolute match of at least four
    victims per row and corroboration on both sides of halftime. A metadata
    shift may also leave the snapshot stream aligned to its own event rows.
    Explicitly reject mixed conventions, ties and offset-only matches.
    """
    if any(r.get("roundNum") != i for i, r in enumerate(rounds, 1)):
        raise ValueError("Expected ordered replay rows")
    rows = {i: chronology(r) for i, r in enumerate(rounds, 1)}
    candidates = {}
    witnesses = {}
    for i in order.usable:
        row = rows[i]
        count = len(row.deaths)
        choices = tuple(
            j
            for j, other in rows.items()
            if count and row.state_hits == count and _hits(row, other) == count
        )
        candidates[i] = choices
        if (
            count >= 4
            and len(choices) == 1
            and not any(
                t >= rounds[i - 1]["freezetimeEndT"] for t in rows[choices[0]].repeated
            )
        ):
            witnesses[i] = choices[0] - i
    offsets = set(witnesses.values())
    shifted = (
        bool(order.shift)
        and len(witnesses) >= 3
        and offsets == {order.shift}
        and min(order.video_round(i) for i in witnesses)
        <= 12
        < max(order.video_round(i) for i in witnesses)
    )
    result = {}
    for i, row in rows.items():
        count = len(row.deaths)
        local = _hits(row, row)
        options = candidates.get(i, ())
        chosen = None
        if order.shift is None or i not in order.usable:
            reason = "unbound_event_row"
        elif shifted:
            if count >= 4 and options == (order.video_round(i),):
                chosen = options[0]
                reason = "confirmed_snapshot_shift"
            else:
                reason = "no_unique_absolute_match"
        elif order.shift and offsets != {0}:
            reason = "unconfirmed_snapshot_order"
        elif not row.last:
            reason = "no_snapshots"
        elif not count or row.state_hits != count:
            reason = "unconfirmed_death_timeline"
        elif options != (i,):
            reason = "conflicting_snapshot_timeline"
        else:
            chosen = i
            reason = "same_row"
        snapshot = rows[chosen] if chosen is not None else row
        start = rounds[i - 1].get("freezetimeEndT")
        repeated = (
            sum(t >= start for t in snapshot.repeated) if start is not None else 0
        )
        if chosen is not None and repeated:
            reason = "duplicate_action_snapshots"
            chosen = None
        result[i] = SnapshotBinding(
            i,
            chosen,
            reason,
            count,
            row.state_hits,
            local,
            row.returns,
            options,
            row.snapshot_count,
            snapshot.snapshot_count if chosen is not None else 0,
            len(row.repeated),
            repeated,
        )
    return result


def scoring_round(rounds, binding):
    """Leave source dictionaries and all real timestamps untouched."""
    index = binding.snapshot_row
    if index is None:
        raise ValueError("No verified snapshot timeline")
    row = rounds[binding.event_row - 1]
    if index == binding.event_row:
        return row
    events = [e for e in row["events"] if e["type"] != "snapshot"]
    events.extend(e for e in rounds[index - 1]["events"] if e["type"] == "snapshot")
    return dict(row, events=sorted(events, key=lambda e: e["t"]))
