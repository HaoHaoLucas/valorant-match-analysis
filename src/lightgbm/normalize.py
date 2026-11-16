from __future__ import annotations

from typing import Any

from .constants import TARGET_FREEZE_MS
from .players import active_player_ids

MOVE_EPS = 20.0
MIN_IDLE_MS = 2_000
TICK_MS = 1_000


def _xy(pos: Any) -> tuple[float, float] | None:
    if not isinstance(pos, dict):
        return None
    try:
        return float(pos["x"]), float(pos["y"])
    except (KeyError, TypeError, ValueError):
        return None


def _snapshot_ticks(
    events: list[dict[str, Any]], active: set[str]
) -> dict[int, dict[str, tuple[float, float]]]:
    ticks: dict[int, dict[str, tuple[float, float]]] = {}
    for event in events:
        if event.get("type") != "snapshot" or "t" not in event:
            continue
        pid = str(event.get("actorId") or "")
        if pid not in active:
            continue
        xy = _xy(event.get("pos"))
        if xy is None:
            continue
        tick = int(round(float(event["t"]) / TICK_MS) * TICK_MS)
        ticks.setdefault(tick, {})[pid] = xy
    return ticks


def _max_disp(prev: dict[str, tuple[float, float]], cur: dict[str, tuple[float, float]]) -> float:
    moved = 0.0
    for pid, xy in cur.items():
        old = prev.get(pid)
        if old is None:
            continue
        d = ((xy[0] - old[0]) ** 2 + (xy[1] - old[1]) ** 2) ** 0.5
        if d > moved:
            moved = d
    return moved


def idle_intervals_before_freeze(
    events: list[dict[str, Any]],
    active: set[str],
    freeze_ms: float,
) -> list[tuple[float, float]]:
    """Contiguous pre-round stretches where nobody on either side moved."""
    ticks = _snapshot_ticks(events, active)
    times = sorted(t for t in ticks if t <= freeze_ms + TICK_MS)
    if len(times) < 2:
        return []
    raw: list[tuple[float, float]] = []
    run_s: float | None = None
    for a, b in zip(times, times[1:]):
        if a > freeze_ms:
            break
        idle = _max_disp(ticks[a], ticks[b]) < MOVE_EPS
        if idle:
            if run_s is None:
                run_s = float(a)
        elif run_s is not None:
            end = min(float(a), freeze_ms)
            if end - run_s >= MIN_IDLE_MS:
                raw.append((run_s, end))
            run_s = None
    if run_s is not None:
        end = min(float(times[-1]), freeze_ms)
        if end - run_s >= MIN_IDLE_MS:
            raw.append((run_s, end))
    return raw


def _shift_fn(removed: list[tuple[float, float]]):
    def shift(t: float) -> float:
        cut = 0.0
        for start, end in removed:
            if t >= end:
                cut += end - start
            elif t > start:
                cut += t - start
                break
            else:
                break
        return t - cut

    return shift


def _in_open_removed(t: float, removed: list[tuple[float, float]]) -> bool:
    for start, end in removed:
        if start < t < end:
            return True
    return False


def normalize_round_clock(rnd: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    """Drop motionless pre-round pause, then snap freeze down to 45s if still long.

    Native buy/freeze in this dump is ~28.5s. We never pad a short freeze up to 45s.
    Mid-round idle after freeze is left untouched.
    """
    freeze = float(rnd["freezetimeEndT"])
    events = list(rnd.get("events") or [])
    active = set(active_player_ids(replay))
    removed = idle_intervals_before_freeze(events, active, freeze)
    shift = _shift_fn(removed)
    freeze_after_idle = shift(freeze)

    extra = 0.0
    if freeze_after_idle > TARGET_FREEZE_MS:
        extra = freeze_after_idle - TARGET_FREEZE_MS

        def shift2(t: float) -> float:
            s = shift(t)
            if s >= freeze_after_idle:
                return s - extra
            if s > TARGET_FREEZE_MS:
                return float(TARGET_FREEZE_MS)
            return s

    else:
        shift2 = shift

    pause_ms = sum(e - s for s, e in removed) + extra
    if pause_ms <= 0 and freeze <= TARGET_FREEZE_MS:
        out = dict(rnd)
        out["_pause_ms_removed"] = 0.0
        out["_freeze_ms_original"] = freeze
        return out

    new_events = []
    for event in events:
        if "t" not in event:
            new_events.append(event)
            continue
        t = float(event["t"])
        if _in_open_removed(t, removed) and event.get("type") == "snapshot":
            continue
        if extra and TARGET_FREEZE_MS < shift(t) < freeze_after_idle:
            if event.get("type") == "snapshot":
                continue
        item = dict(event)
        item["t"] = shift2(t)
        new_events.append(item)

    new_states: dict[str, list[dict[str, Any]]] = {}
    for pid, states in (rnd.get("playerStates") or {}).items():
        kept: list[dict[str, Any]] = []
        if not isinstance(states, list):
            new_states[pid] = states
            continue
        for st in states:
            if not isinstance(st, dict) or "t" not in st:
                kept.append(st)
                continue
            t = float(st["t"])
            item = dict(st)
            # Preserve state changes made during a removed pause. ``shift2`` maps
            # them onto its compressed boundary; collapse_player_states will merge
            # concurrent partial updates field by field.
            item["t"] = shift2(t)
            kept.append(item)
        new_states[pid] = kept

    out = dict(rnd)
    out["events"] = new_events
    out["playerStates"] = new_states
    out["freezetimeEndT"] = shift2(freeze)
    if rnd.get("durationMs") is not None:
        out["durationMs"] = shift2(float(rnd["durationMs"]))
    out["_pause_ms_removed"] = pause_ms
    out["_freeze_ms_original"] = freeze
    return out
