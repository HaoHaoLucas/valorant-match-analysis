"""Key round events from replay JSON (model-agnostic)."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from .catalog_index import catalog_by_map, resolve_map_path
from .local_lightgbm import local_lightgbm_module

invalid_round_reasons = local_lightgbm_module("labels").invalid_round_reasons
normalize_round_clock = local_lightgbm_module("normalize").normalize_round_clock
terminal_event_t = local_lightgbm_module("sample").terminal_event_t

from .models.base import TERMINAL_SLACK_MS

KEY_TYPES = frozenset({"kill", "plant", "defuse", "explode"})


def _player(replay: dict[str, Any], pid: Any) -> dict[str, str | None]:
    key = str(pid or "")
    roster = replay.get("roster") or {}
    agents = replay.get("agents") or {}
    info = roster.get(key) or roster.get(pid) or {}
    if not isinstance(info, dict):
        info = {}
    agent = agents.get(key) or agents.get(pid)
    return {
        "id": key or None,
        "name": info.get("name"),
        "team": info.get("team"),
        "agent": str(agent).lower() if agent else None,
    }


@lru_cache(maxsize=16)
def _load_replay(map_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    row = catalog_by_map().get(str(map_id))
    if row is None:
        return None
    path = resolve_map_path(row)
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    replay = payload.get("replayData") if isinstance(payload, dict) else None
    if not isinstance(replay, dict):
        return None
    return row, replay


def clip_events_to_terminal(
    events: list[dict[str, Any]],
    terminal_t: float | None,
    *,
    slack_ms: float = TERMINAL_SLACK_MS,
) -> list[dict[str, Any]]:
    """Drop overlay events after the curve terminal (e.g. explode after a wipe)."""
    if terminal_t is None:
        return events
    cutoff = float(terminal_t) + slack_ms
    return [event for event in events if float(event["t_ms"]) <= cutoff]


def key_events_from_round(rnd: dict[str, Any], replay: dict[str, Any]) -> list[dict[str, Any]]:
    if invalid_round_reasons(rnd):
        return []
    rnd = normalize_round_clock(rnd, replay)
    freeze = float(rnd.get("freezetimeEndT") or 0)
    terminal = terminal_event_t(rnd, replay)
    rows: list[dict[str, Any]] = []
    for event in rnd.get("events") or []:
        etype = event.get("type")
        if etype not in KEY_TYPES or "t" not in event:
            continue
        t = float(event["t"])
        actor = _player(replay, event.get("actorId"))
        target = _player(replay, event.get("targetId")) if event.get("targetId") is not None else None
        rows.append(
            {
                "t_ms": t,
                "action_s": (t - freeze) / 1000.0,
                "type": etype,
                "actor": actor,
                "target": target,
                "weapon": event.get("weapon"),
            }
        )
    rows.sort(key=lambda r: r["t_ms"])
    return clip_events_to_terminal(rows, terminal)


def round_events(map_id: str, round_num: int) -> list[dict[str, Any]] | None:
    loaded = _load_replay(str(map_id))
    if loaded is None:
        return None
    _, replay = loaded
    found = None
    for rnd in replay.get("rounds") or []:
        if int(rnd.get("roundNum") or 0) == int(round_num):
            found = rnd
            break
    if found is None:
        return None
    return key_events_from_round(found, replay)
