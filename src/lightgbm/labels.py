from __future__ import annotations

from typing import Any

from .constants import VALID_SIDES, VALID_WIN_TYPES


def as_side(value: Any) -> str | None:
    if value in VALID_SIDES:
        return str(value)
    return None


def invalid_round_reasons(rnd: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if as_side(rnd.get("winner")) is None:
        reasons.append("winner_not_ab")
    if as_side(rnd.get("attackerTeam")) is None:
        reasons.append("attacker_not_ab")
    if rnd.get("freezetimeEndT") is None:
        reasons.append("missing_freezetimeEndT")
    win_type = rnd.get("winType")
    if win_type is None:
        reasons.append("winType_null")
    elif win_type not in VALID_WIN_TYPES:
        reasons.append(f"winType_unknown:{win_type}")
    return reasons


def is_usable_round(rnd: dict[str, Any]) -> bool:
    return not invalid_round_reasons(rnd)


def attacker_won(rnd: dict[str, Any]) -> int:
    return int(rnd.get("winner") == rnd.get("attackerTeam"))
