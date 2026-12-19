"""Per-round facts for the team map analysis page.

First kill is the first post-freeze `kill` event. That is not the LightGBM
`first_contact` feature, which also counts `damage`.
"""

from __future__ import annotations

import math
from typing import Any

from .deep_facts import deep_facts, validated_kills
from lightgbm.index import RoundIndex
from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock
from lightgbm.players import active_by_side, active_player_ids, player_teams
from lightgbm.sample import attack_clock_end_t

POSITION_OFFSETS_S = (15, 30, 45)
MAX_ACTION_S = 90
FAST_CONTACT_MS = 25_000
MID_CONTACT_MS = 50_000
EVEN_ALIVE = (3, 2, 1)


def _xy(pos: Any) -> tuple[float, float] | None:
    if not isinstance(pos, dict):
        return None
    try:
        return float(pos["x"]), float(pos["y"])
    except (KeyError, TypeError, ValueError):
        return None


def tempo_bucket(first_contact_action_ms: float | None) -> str | None:
    """System label, not a real tactic. None if the round never made contact."""
    if first_contact_action_ms is None or first_contact_action_ms < 0:
        return None
    if first_contact_action_ms < FAST_CONTACT_MS:
        return "fast"
    if first_contact_action_ms <= MID_CONTACT_MS:
        return "mid"
    return "slow"


def _action_ms(t: float | None, freeze: float) -> float | None:
    if t is None:
        return None
    return float(t) - freeze


def extract_round_facts(
    rnd: dict[str, Any],
    replay: dict[str, Any],
    *,
    normalized: bool = False,
) -> dict[str, Any] | None:
    if invalid_round_reasons(rnd):
        return None
    if not normalized:
        rnd = normalize_round_clock(rnd, replay)
    freeze = float(rnd["freezetimeEndT"])
    attacker = str(rnd["attackerTeam"])
    winner = str(rnd["winner"])
    round_num = int(rnd.get("roundNum") or 0)
    duration = rnd.get("durationMs")
    duration_ms = float(duration) if duration is not None else None
    teams = player_teams(replay)
    events = sorted(rnd.get("events") or [], key=lambda e: e.get("t", 0))

    timeline = list(validated_kills(rnd, replay, events))
    valid = {id(observation.event) for observation in timeline if observation.credited}
    first_damage_t: float | None = None
    first_kill_t: float | None = None
    first_kill_side: str | None = None
    first_kill_player: str | None = None
    plant_t: float | None = None
    plant_xy: tuple[float, float] | None = None
    by_side = active_by_side(replay)
    even_ms = {}
    plant_cutoff = None
    if rnd.get("winType") == "timeExpired":
        plant_cutoff = attack_clock_end_t(rnd)
    elif rnd.get("winType") == "opponentEliminated":
        losing_side = "B" if winner == "A" else "A"
        losers = set(by_side[losing_side])
        # Establish the terminal elimination from the defeated roster. A
        # revived player can have a later death in the same round.
        if timeline and losers and losers <= timeline[-1].killed_this_life:
            plant_cutoff = max(o.event["t"] for o in timeline if str(o.event["targetId"]) in losers)
    for observation in timeline:
        # Count exchanges from credited deaths. RIB can flag other players
        # dead while they still have subsequent kills or a plant.
        a, b = (sum(pid not in observation.killed_this_life for pid in by_side[side])
                for side in ("A", "B"))
        if a == b and a in EVEN_ALIVE:
            even_ms.setdefault(a, observation.event["t"] - freeze)

    for event in events:
        if "t" not in event:
            continue
        t = float(event["t"])
        etype = str(event.get("type") or "")
        if t < freeze - 1e-6:
            continue
        if etype == "damage" and first_damage_t is None:
            first_damage_t = t
        elif etype == "kill" and id(event) in valid:
            actor = str(event.get("actorId") or "")
            side = teams.get(actor)
            if first_kill_t is None and side and side != teams.get(str(event.get("targetId"))):
                first_kill_t = t
                first_kill_side = side
                first_kill_player = actor or None
        elif etype == "plant" and plant_t is None:
            if plant_cutoff is not None and t > plant_cutoff + 1e-6:
                continue
            if duration_ms is not None and t > duration_ms + 1e-6:
                continue
            plant_t = t
            plant_xy = _xy(event.get("pos"))

    contact_t = first_damage_t
    if first_kill_t is not None and (contact_t is None or first_kill_t < contact_t):
        contact_t = first_kill_t

    first_damage_action = _action_ms(first_damage_t, freeze)
    first_kill_action = _action_ms(first_kill_t, freeze)
    first_contact_action = _action_ms(contact_t, freeze)
    plant_action = _action_ms(plant_t, freeze)
    round_end_action = _action_ms(duration_ms, freeze) if duration_ms is not None else None

    return {
        "round_num": round_num,
        **deep_facts(rnd, replay, events, teams, plant_xy, timeline),
        "attacker": attacker,
        "winner": winner,
        "win_type": str(rnd.get("winType") or ""),
        "freeze_ms": freeze,
        "duration_ms": duration_ms if duration_ms is not None else float("nan"),
        "is_pistol": int(round_num in {1, 13}),
        "first_damage_action_ms": first_damage_action if first_damage_action is not None else float("nan"),
        "first_kill_action_ms": first_kill_action if first_kill_action is not None else float("nan"),
        "first_kill_side": first_kill_side or "",
        "first_kill_player": first_kill_player or "",
        "first_contact_action_ms": first_contact_action if first_contact_action is not None else float("nan"),
        "tempo": tempo_bucket(first_contact_action) or "",
        "planted": int(plant_t is not None),
        "plant_action_ms": plant_action if plant_action is not None else float("nan"),
        "plant_x": float(plant_xy[0]) if plant_xy else float("nan"),
        "plant_y": float(plant_xy[1]) if plant_xy else float("nan"),
        "even_3v3_action_ms": even_ms.get(3, float("nan")),
        "even_2v2_action_ms": even_ms.get(2, float("nan")),
        "even_1v1_action_ms": even_ms.get(1, float("nan")),
        "round_end_action_ms": round_end_action if round_end_action is not None else float("nan"),
    }


def action_offsets_s(rnd: dict[str, Any], *, max_s: int = MAX_ACTION_S) -> tuple[int, ...]:
    """Action-phase seconds: 0 .. min(floor(duration - freeze), max_s)."""
    freeze = float(rnd["freezetimeEndT"])
    duration = rnd.get("durationMs")
    if duration is None:
        end_s = int(max_s)
    else:
        end_s = int(math.floor((float(duration) - freeze) / 1000.0))
    end_s = max(0, min(int(end_s), int(max_s)))
    return tuple(range(0, end_s + 1))


def _lookup(mapping: Any, pid: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    if pid in mapping:
        return mapping[pid]
    if pid.isdigit():
        keyed = mapping.get(int(pid))
        if keyed is not None:
            return keyed
    return mapping.get(pid)


def _player_name(replay: dict[str, Any], pid: str) -> str:
    info = _lookup(replay.get("roster"), pid)
    if not isinstance(info, dict):
        return ""
    name = info.get("name")
    return str(name) if name else ""


def extract_positions(
    rnd: dict[str, Any],
    replay: dict[str, Any],
    offsets_s: tuple[int, ...] | None = None,
    *,
    normalized: bool = False,
) -> list[dict[str, Any]]:
    if invalid_round_reasons(rnd):
        return []
    if not normalized:
        rnd = normalize_round_clock(rnd, replay)
    freeze = float(rnd["freezetimeEndT"])
    if offsets_s is None:
        offsets_s = action_offsets_s(rnd)
    if not offsets_s:
        return []
    duration = rnd.get("durationMs")
    end_t = float(duration) if duration is not None else freeze + max(offsets_s) * 1000 + 1
    teams = player_teams(replay)
    agents = replay.get("agents") or {}
    index = RoundIndex(list(rnd.get("events") or []), replay, freeze_ms=freeze, attacker=str(rnd.get("attackerTeam")))
    by_offset: dict[int, dict[str, tuple[float, float]]] = {int(s): {} for s in offsets_s}
    cutoff = {int(s): freeze + int(s) * 1000.0 for s in offsets_s}
    ordered_s = sorted(int(s) for s in offsets_s)

    events = sorted(
        (e for e in (rnd.get("events") or []) if e.get("type") == "snapshot" and "t" in e),
        key=lambda e: float(e["t"]),
    )
    for event in events:
        t = float(event["t"])
        pid = str(event.get("actorId") or "")
        if not pid:
            continue
        xy = _xy(event.get("pos"))
        if xy is None:
            continue
        for s in ordered_s:
            if t <= cutoff[s] + 1e-6:
                by_offset[s][pid] = xy

    rows: list[dict[str, Any]] = []
    active = set(active_player_ids(replay))
    for s in ordered_s:
        t = cutoff[s]
        if t > end_t + 1e-6:
            continue
        for pid in active:
            if index.killed_by(pid, t) is not None:
                continue
            xy = by_offset[s].get(pid)
            if xy is None:
                continue
            agent = _lookup(agents, pid)
            rows.append(
                {
                    "round_num": int(rnd.get("roundNum") or 0),
                    "action_s": s,
                    "player_id": pid,
                    "player_name": _player_name(replay, pid),
                    "side": teams.get(pid) or "",
                    "agent": str(agent).lower() if agent else "",
                    "x": xy[0],
                    "y": xy[1],
                }
            )
    return rows


def extract_kills(
    rnd: dict[str, Any],
    replay: dict[str, Any],
    *,
    normalized: bool = False,
) -> list[dict[str, Any]]:
    """Post-freeze `kill` events with killer and victim coordinates.

    Pre-freeze rows are dropped. A second kill of an already-dead target is
    ignored, and a dead actor cannot score another kill. `death_*` uses
    `targetPos` when present, otherwise the event `pos`.
    """
    if invalid_round_reasons(rnd):
        return []
    if not normalized:
        rnd = normalize_round_clock(rnd, replay)
    freeze = float(rnd["freezetimeEndT"])
    teams = player_teams(replay)
    events = [
        event
        for event in (rnd.get("events") or [])
        if isinstance(event, dict) and str(event.get("type") or "") == "kill" and "t" in event
    ]
    events.sort(key=lambda event: float(event["t"]))
    rows = []
    for observation in validated_kills(rnd, replay, events):
        if not observation.credited:
            continue
        event = observation.event
        t = event["t"]
        actor, target = str(event["actorId"]), str(event["targetId"])
        kill_xy = _xy(event.get("pos"))
        death_xy = _xy(event.get("targetPos")) or kill_xy
        rows.append(
            {
                "action_s": int((t - freeze) // 1000.0),
                "actor_id": actor,
                "target_id": target,
                "actor_side": teams.get(actor) or "",
                "target_side": teams.get(target) or "",
                "kill_x": kill_xy[0] if kill_xy else None,
                "kill_y": kill_xy[1] if kill_xy else None,
                "death_x": death_xy[0] if death_xy else None,
                "death_y": death_xy[1] if death_xy else None,
            }
        )
    return rows
