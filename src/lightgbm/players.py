from __future__ import annotations

from typing import Any

from .labels import as_side


def active_player_ids(replay: dict[str, Any]) -> list[str]:
    """On-field players are agents.keys(), never the full roster/playerStates."""
    agents = replay.get("agents") or {}
    if not isinstance(agents, dict):
        return []
    return [str(pid) for pid in agents.keys()]


def player_teams(replay: dict[str, Any]) -> dict[str, str]:
    roster = replay.get("roster") or {}
    teams: dict[str, str] = {}
    if isinstance(roster, dict):
        for pid, info in roster.items():
            if not isinstance(info, dict):
                continue
            side = as_side(info.get("team"))
            if side:
                teams[str(pid)] = side
    return teams


def active_by_side(replay: dict[str, Any]) -> dict[str, list[str]]:
    teams = player_teams(replay)
    out: dict[str, list[str]] = {"A": [], "B": []}
    for pid in active_player_ids(replay):
        side = teams.get(pid)
        if side in out:
            out[side].append(pid)
    return out
