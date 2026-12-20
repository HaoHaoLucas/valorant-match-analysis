from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from .constants import ATTACK_CLOCK_HINT_MS, EVENT_SAMPLE_TYPES, GRID_MS
    from .players import active_player_ids, player_teams
    from .protocol import grid_mask
except ImportError:
    from constants import ATTACK_CLOCK_HINT_MS, EVENT_SAMPLE_TYPES, GRID_MS
    from players import active_player_ids, player_teams
    from protocol import grid_mask


def _event_t(events: list[dict[str, Any]], event_type: str) -> float | None:
    for event in events:
        if event.get("type") == event_type and "t" in event:
            return float(event["t"])
    return None


def last_event_t(events: list[dict[str, Any]]) -> float | None:
    times = [float(e["t"]) for e in events if "t" in e]
    return max(times) if times else None


def attack_clock_end_t(rnd: dict[str, Any]) -> float:
    return float(rnd["freezetimeEndT"]) + float(ATTACK_CLOCK_HINT_MS)


def first_zero_alive_kill_t(
    events: list[dict[str, Any]],
    replay: dict[str, Any],
    attacker: str,
    freeze_ms: float | None = None,
    player_states: dict[str, Any] | None = None,
) -> float | None:
    """First action-phase kill that leaves a side with zero alive players.

    Kills before freeze are ignored: they are dump artifacts and would otherwise
    mark the round finished before any main-eval grid point exists.
    """
    active = set(active_player_ids(replay))
    teams = player_teams(replay)
    alive = {pid: True for pid in active}
    freeze = float(freeze_ms) if freeze_ms is not None else float("-inf")
    timeline: list[tuple[float, int, str, str]] = []
    for event in events:
        if event.get("type") == "kill" and "t" in event:
            timeline.append((float(event["t"]), 1, "kill", str(event.get("targetId") or "")))
    for pid, states in (player_states or {}).items():
        if not isinstance(states, list):
            continue
        for state in states:
            if isinstance(state, dict) and state.get("alive") is True and "t" in state:
                timeline.append((float(state["t"]), 0, "revive", str(pid)))

    candidate: float | None = None
    candidate_side: str | None = None
    for t, _order, kind, pid in sorted(timeline):
        if t < freeze - 1e-6 or pid not in alive:
            continue
        if kind == "revive":
            if not alive[pid]:
                alive[pid] = True
                # A true later revival means an earlier apparent wipe was not
                # terminal. A same-time revive sorts before the kill and cannot
                # undo that kill.
                if candidate is not None and teams.get(pid) == candidate_side:
                    candidate = None
                    candidate_side = None
            continue
        target = pid
        if not alive[target]:
            continue
        alive[target] = False
        atk = sum(1 for pid, ok in alive.items() if ok and teams.get(pid) == attacker)
        dfn = sum(1 for pid, ok in alive.items() if ok and teams.get(pid) and teams.get(pid) != attacker)
        if candidate is None and (atk == 0 or dfn == 0):
            candidate = t
            candidate_side = attacker if atk == 0 else ("B" if attacker == "A" else "A")
    return candidate


def terminal_event_t(rnd: dict[str, Any], replay: dict[str, Any]) -> float | None:
    """First moment the round result is effectively public.

    durationMs is only a fallback end sentinel, never a feature.
    timeExpired uses the 100s attack clock, not the last replay event.
    """
    events = rnd.get("events") or []
    win_type = rnd.get("winType")
    attacker = rnd.get("attackerTeam")
    freeze = float(rnd["freezetimeEndT"])
    defuse_t = _event_t(events, "defuse")
    explode_t = _event_t(events, "explode")
    wipe_t = (
        first_zero_alive_kill_t(events, replay, str(attacker), freeze, rnd.get("playerStates")) if attacker else None
    )

    if win_type == "bombDefused" and defuse_t is not None:
        return defuse_t
    if win_type == "bombExploded" and explode_t is not None:
        return explode_t
    if win_type == "opponentEliminated" and wipe_t is not None:
        return wipe_t
    if win_type == "timeExpired":
        return attack_clock_end_t(rnd)

    candidates = [t for t in (defuse_t, explode_t, wipe_t) if t is not None]
    if candidates:
        return min(candidates)
    return last_event_t(events)


def _assign_round_weights(rows: list[dict[str, Any]]) -> None:
    def eligible(row):
        return (row["is_main_eval"] and not row["is_terminal"]
                and row["sample_kind"] in {"grid", "grid_and_event"})

    n = sum(eligible(row) for row in rows)
    weight = (1.0 / n) if n else 0.0
    for row in rows:
        if eligible(row):
            row["train_weight"] = weight
        else:
            row["train_weight"] = 0.0


def sample_times(rnd: dict[str, Any], replay: dict[str, Any]) -> list[dict[str, Any]]:
    freeze = float(rnd["freezetimeEndT"])
    events = rnd.get("events") or []
    terminal = terminal_event_t(rnd, replay)
    last_t = last_event_t(events)
    clock_end = attack_clock_end_t(rnd)
    index_plant_t = _event_t(events, "plant")
    # durationMs must not extend the grid; it can include pauses.
    end = last_t if last_t is not None and last_t >= freeze else freeze
    # Once the spike is legally planted, the attack clock no longer bounds the
    # replay. Continue through the post-plant resolution (with a defensive
    # three-minute replay cap for malformed files).
    legal_plant = (
        index_plant_t is not None
        and index_plant_t >= freeze - 1e-6
        and index_plant_t <= clock_end + 1e-6
    )
    end = min(end, freeze + 180_000)
    if not legal_plant:
        end = min(end, clock_end)
    if terminal is not None:
        end = min(end, terminal)

    grid: dict[int, dict[str, Any]] = {}
    t = freeze
    while t <= end + 1e-6:
        key = int(round(t))
        grid[key] = {
            "t": float(key),
            "sample_kind": "grid",
            "is_event": False,
            "event_type": None,
        }
        t += GRID_MS

    for event in events:
        etype = event.get("type")
        if etype not in EVENT_SAMPLE_TYPES or "t" not in event:
            continue
        key = int(round(float(event["t"])))
        if key < int(round(freeze)):
            continue
        if key > int(round(end)) + 1:
            continue
        if terminal is not None and key > int(round(terminal)) + 1:
            continue
        existing = grid.get(key)
        if existing is None:
            grid[key] = {
                "t": float(key),
                "sample_kind": "event",
                "is_event": True,
                "event_type": etype,
            }
        else:
            existing["is_event"] = True
            existing["event_type"] = etype
            if existing["sample_kind"] == "grid":
                existing["sample_kind"] = "grid_and_event"

    rows = []
    for key in sorted(grid):
        row = grid[key]
        tval = row["t"]
        row["terminal_t"] = terminal
        row["is_terminal"] = terminal is not None and key == int(round(terminal))
        row["is_main_eval"] = bool(not row["is_terminal"] and (terminal is None or tval < terminal))
        rows.append(row)
    _assign_round_weights(rows)
    return rows


def service_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Grid points before terminal, plus the terminal event itself.

    Post-terminal rows are dropped. Callers must overwrite p at is_terminal with 0/1.
    """
    if frame.empty:
        return frame
    main = grid_mask(frame)
    keep = main | frame["is_terminal"]
    return frame.loc[keep].sort_values("t")


def apply_service_probabilities(frame: pd.DataFrame, p_model: object) -> np.ndarray:
    """Serving contract: model p until terminal, y (0/1) at terminal.

    ``service_frame`` must already have dropped post-terminal rows.
    """
    p = np.asarray(p_model, dtype=float).copy()
    if len(p) != len(frame):
        raise ValueError("p_model length must match frame")
    if "is_terminal" in frame.columns and "y" in frame.columns:
        term = np.asarray(frame["is_terminal"].to_numpy(), dtype=bool)
        p[term] = frame["y"].to_numpy(dtype=float)[term]
    return p
