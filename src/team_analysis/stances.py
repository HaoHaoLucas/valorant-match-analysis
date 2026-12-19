"""On-demand 1 Hz living-player positions for the current analysis sample."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any, Callable

import pandas as pd

from lightgbm.catalog import load_catalog_rows, resolve_map_path
from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock
from lightgbm.players import active_by_side, active_player_ids, player_teams

from .metrics import filter_context
from .occupancy import OCCUPANCY_NOTE, geometry_payload, occupancy_for

ReplayLoader = Callable[[str], dict[str, Any] | None]
POSITION_MAX_AGE_MS = 2_000
MAX_STANCE_SECONDS = 180


def lineup_fingerprint(members: list[tuple[str, str]]) -> str:
    """Stable id for a 5×(player_id, agent) lock. Order-independent."""
    parts = [f"{pid}:{agent.lower()}" for pid, agent in members]
    parts.sort()
    return "|".join(parts)


@lru_cache(maxsize=1)
def _catalog_by_map() -> dict[str, dict[str, Any]]:
    return {str(row.get("map_id") or ""): row for row in load_catalog_rows() if row.get("map_id")}


@lru_cache(maxsize=2)
def load_replay(map_id: str) -> dict[str, Any] | None:
    row = _catalog_by_map().get(str(map_id))
    if row is None:
        return None
    path = resolve_map_path(row)
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    replay = payload.get("replayData") if isinstance(payload, dict) else None
    return replay if isinstance(replay, dict) else None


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


def _side_members(replay: dict[str, Any], side: str) -> list[dict[str, str]]:
    agents = replay.get("agents") or {}
    roster = replay.get("roster") or {}
    members: list[dict[str, str]] = []
    for pid in active_by_side(replay).get(side) or []:
        info = _lookup(roster, pid)
        if not isinstance(info, dict):
            info = {}
        agent = _lookup(agents, pid)
        name = info.get("name")
        members.append(
            {
                "player_id": str(pid),
                "name": str(name) if name else str(pid),
                "agent": str(agent).lower() if agent else "",
            }
        )
    members.sort(key=lambda row: row["player_id"])
    return members


def _empty_payload(map_name: str) -> dict[str, Any]:
    geometry = geometry_payload(map_name)
    return {
        "players": [],
        "lineups": [],
        "rounds": [],
        "rows": [],
        "kills": [],
        "deaths": [],
        "life_states": [],
        "position_max_age_ms": POSITION_MAX_AGE_MS,
        "geometry": geometry,
        "default_lineup_id": None,
        "t_max": 0,
        "note": OCCUPANCY_NOTE,
    }


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _round_meta(rec: Any) -> dict[str, Any]:
    fk = getattr(rec, "first_kill_action_ms", None)
    plant = getattr(rec, "plant_action_ms", None)
    score_a = getattr(rec, "score_a", None)
    score_b = getattr(rec, "score_b", None)
    focal_side = str(getattr(rec, "focal_side", "") or "")
    if focal_side == "A":
        score = f"{int(score_a) if _finite(score_a) else '?'}–{int(score_b) if _finite(score_b) else '?'}"
    else:
        score = f"{int(score_b) if _finite(score_b) else '?'}–{int(score_a) if _finite(score_a) else '?'}"
    won = bool(getattr(rec, "won", False))
    start = getattr(rec, "start_date", None)
    return {
        "map_name": str(getattr(rec, "map_name", "") or ""),
        "start_date": str(start) if start not in (None, "") else None,
        "match_name": str(getattr(rec, "match_name", "") or ""),
        "event_name": str(getattr(rec, "event_name", "") or ""),
        "opponent": str(getattr(rec, "opponent", "") or ""),
        "score": score,
        "side": "atk" if bool(getattr(rec, "is_atk", True)) else "def",
        "first_kill_s": float(fk) / 1000.0 if _finite(fk) else None,
        "plant_s": float(plant) / 1000.0 if _finite(plant) else None,
        "won": won,
        "result": "获胜" if won else "丢局",
    }


def _round_by_num(replay: dict[str, Any]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for rnd in replay.get("rounds") or []:
        if not isinstance(rnd, dict):
            continue
        out[int(rnd.get("roundNum") or 0)] = rnd
    return out


def _xy(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, dict) or not _finite(value.get("x")) or not _finite(value.get("y")):
        return None
    return float(value["x"]), float(value["y"])


def _sample_round(raw: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    """Walk events once; sparse life changes are separate from position coverage.

    An explicit later alive state can revive a player. Kills win simultaneous
    state updates, and snapshots from a previous life cannot be reused.
    """
    rnd = normalize_round_clock(raw, replay)
    freeze = float(rnd["freezetimeEndT"])
    duration = rnd.get("durationMs")
    end_t = freeze + MAX_STANCE_SECONDS * 1000
    if _finite(duration):
        end_t = min(end_t, float(duration))
    active = sorted(active_player_ids(replay))
    teams = player_teams(replay)
    timeline: list[tuple[float, int, str, Any]] = []
    for pid in active:
        for state in _lookup(rnd.get("playerStates"), pid) or []:
            if isinstance(state, dict) and isinstance(state.get("alive"), bool) and _finite(state.get("t")):
                timeline.append((float(state["t"]), 0, pid, state["alive"]))
    terminal_types = {"defuse", "explode"}
    for event in rnd.get("events") or []:
        if not isinstance(event, dict) or not _finite(event.get("t")):
            continue
        t = float(event["t"])
        kind = event.get("type")
        if kind in terminal_types and t >= freeze:
            end_t = min(end_t, t)
        elif kind == "kill" and t >= freeze:
            timeline.append((t, 1, str(event.get("targetId", "")), event))
        elif kind == "snapshot":
            timeline.append((t, 2, str(event.get("actorId", "")), event))
    # Stable ordering preserves source order between multiple state updates.
    timeline.sort(key=lambda row: (row[0], row[1]))

    alive = {pid: True for pid in active}
    last_pos: dict[str, tuple[float, tuple[float, float]]] = {}
    life = {pid: [(0.0, True)] for pid in active}
    positions: list[dict[str, Any]] = []
    kills: list[dict[str, Any]] = []
    killed_this_life: set[str] = set()
    wiped_at: float | None = None
    wiped_side: str | None = None

    def set_alive(pid: str, value: bool, t: float) -> None:
        nonlocal wiped_at, wiped_side
        if pid not in alive or alive[pid] == value:
            return
        alive[pid] = value
        last_pos.pop(pid, None)
        if value:
            killed_this_life.discard(pid)
        action_t = max(0.0, (t - freeze) / 1000.0)
        if life[pid][-1][0] == action_t:
            life[pid][-1] = (action_t, value)
        else:
            life[pid].append((action_t, value))
        side = teams.get(pid)
        if value and side == wiped_side:
            wiped_at, wiped_side = None, None
        elif not value and t >= freeze and side and not any(alive[p] for p in active if teams.get(p) == side):
            if wiped_at is None:
                wiped_at, wiped_side = t, side

    def consume(t: float, kind: int, pid: str, item: Any) -> None:
        if pid not in alive:
            return
        if kind == 0:
            set_alive(pid, item, t)
        elif kind == 1:
            # State updates can already mark the victim dead at this timestamp.
            # Deduplicate kill markers per life, independently of state deaths.
            if pid in killed_this_life:
                return
            actor = str(item.get("actorId", ""))
            kxy = _xy(item.get("pos"))
            kills.append({
                "action_s": (t - freeze) / 1000.0,
                "actor_id": actor, "target_id": pid,
                "actor_side": teams.get(actor), "target_side": teams.get(pid),
                "kill_xy": kxy, "death_xy": _xy(item.get("targetPos")) or kxy,
            })
            killed_this_life.add(pid)
            set_alive(pid, False, t)
        elif alive[pid]:
            xy = _xy(item.get("pos"))
            if xy is not None:
                last_pos[pid] = (t, xy)

    cursor = 0
    end_s = max(0, math.floor((end_t - freeze) / 1000.0))
    for second in range(end_s + 1):
        cutoff = freeze + second * 1000
        while cursor < len(timeline) and timeline[cursor][0] <= cutoff + 1e-6:
            consume(*timeline[cursor])
            cursor += 1
        for pid in active:
            previous = last_pos.get(pid)
            if not alive[pid] or previous is None or cutoff - previous[0] > POSITION_MAX_AGE_MS:
                continue
            positions.append({"action_s": second, "player_id": pid, "x": previous[1][0], "y": previous[1][1]})

    # Keep sub-second deaths and terminal events after the last integer slice.
    while cursor < len(timeline) and timeline[cursor][0] <= end_t + 1e-6:
        consume(*timeline[cursor])
        cursor += 1
    if wiped_at is not None and rnd.get("winType") == "opponentEliminated":
        end_t = min(end_t, wiped_at)
        end_s = max(0, math.floor((end_t - freeze) / 1000.0))
    end_action = (end_t - freeze) / 1000.0
    return {
        "end_s": end_s,
        "positions": [row for row in positions if row["action_s"] <= end_s],
        "kills": [row for row in kills if row["action_s"] <= end_action],
        "life_states": [
            {"t": t, "player_id": pid, "alive": value}
            for pid, changes in life.items() for t, value in changes if t <= end_action
        ],
    }


def _prepare_replay(replay: dict[str, Any]) -> dict[str, Any]:
    return {
        "members": {side: _side_members(replay, side) for side in ("A", "B")},
        "rounds": {
            number: _sample_round(raw, replay)
            for number, raw in _round_by_num(replay).items() if not invalid_round_reasons(raw)
        },
    }


@lru_cache(maxsize=16)
def _prepared_map(map_id: str) -> dict[str, Any] | None:
    replay = load_replay(map_id)
    return _prepare_replay(replay) if replay else None


def clear_stance_caches() -> None:
    _catalog_by_map.cache_clear()
    load_replay.cache_clear()
    _prepared_map.cache_clear()


def build_stances(
    sample: pd.DataFrame,
    map_name: str,
    *,
    replay_loader: ReplayLoader | None = None,
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> dict[str, Any]:
    name = str(map_name or "").strip().lower()
    if sample is None or sample.empty:
        return _empty_payload(name)

    sample = filter_context(sample, eco=eco, comp=comp, patch=patch)
    occ = occupancy_for(name)
    players: list[dict[str, str]] = []
    player_index: dict[tuple[str, str], int] = {}
    lineup_acc: dict[str, dict[str, Any]] = {}
    rounds: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    kills: list[dict[str, Any]] = []
    deaths: list[dict[str, Any]] = []
    life_states: list[dict[str, Any]] = []

    def player_idx_for(member: dict[str, str]) -> int:
        key = (member["player_id"], member["agent"])
        idx = player_index.get(key)
        if idx is None:
            idx = len(players)
            player_index[key] = idx
            players.append(
                {
                    "player_id": member["player_id"],
                    "name": member["name"],
                    "agent": member["agent"],
                }
            )
        return idx

    for map_id, map_rounds in sample.groupby(sample["map_id"].astype(str), sort=False):
        if replay_loader is None:
            prepared = _prepared_map(str(map_id))
        else:
            replay = replay_loader(str(map_id))
            prepared = _prepare_replay(replay) if replay else None
        if not prepared:
            continue
        focal_side = str(map_rounds["focal_side"].iloc[0])
        members = prepared["members"].get(focal_side) or []
        if not members:
            continue
        fingerprint = lineup_fingerprint([(m["player_id"], m["agent"]) for m in members])
        idxs = [player_idx_for(m) for m in members]
        acc = lineup_acc.get(fingerprint)
        if acc is None:
            acc = {
                "id": fingerprint,
                "player_ids": idxs,
                "map_ids": set(),
                "n_rounds": 0,
            }
            lineup_acc[fingerprint] = acc
        acc["map_ids"].add(str(map_id))

        by_num = prepared["rounds"]
        pid_to_idx = {players[i]["player_id"]: i for i in idxs}

        for rec in map_rounds.itertuples(index=False):
            facts = by_num.get(int(rec.round_num))
            if facts is None:
                continue
            round_idx = len(rounds)
            end_s = facts["end_s"]
            context = dict(
                plant_site=getattr(rec, "plant_site", ""),
                eco_bucket=getattr(rec, "eco_bucket", ""),
                focal_comp=getattr(rec, "focal_comp", ""),
                is_pistol=bool(getattr(rec, "is_pistol", False)),
            )
            rounds.append(
                {
                    "key": f"{map_id}:{int(rec.round_num)}",
                    "map_id": str(map_id),
                    **context,
                    "round_num": int(rec.round_num),
                    "lineup_id": fingerprint,
                    "end_s": end_s,
                    **_round_meta(rec),
                }
            )
            acc["n_rounds"] += 1
            for state in facts["life_states"]:
                pidx = pid_to_idx.get(state["player_id"])
                if pidx is not None:
                    life_states.append({"t": state["t"], "round_idx": round_idx, "player_idx": pidx, "alive": state["alive"]})
            for pos in facts["positions"]:
                pidx = pid_to_idx.get(str(pos["player_id"]))
                if pidx is None:
                    continue
                x = float(pos["x"])
                y = float(pos["y"])
                rows.append(
                    {
                        "t": int(pos["action_s"]),
                        "round_idx": round_idx,
                        "player_idx": pidx,
                        "x": x,
                        "y": y,
                        **context,
                        "z": occ.zone_index(x, y),
                        "area": occ.assign(x, y),
                    }
                )
            for event in facts["kills"]:
                if str(event.get("actor_side") or "") == focal_side:
                    pidx = pid_to_idx.get(str(event.get("actor_id") or ""))
                    xy = event["kill_xy"]
                    if pidx is not None and xy is not None:
                        kills.append(
                            {
                                "t": event["action_s"],
                                "round_idx": round_idx,
                                "player_idx": pidx,
                                "x": xy[0],
                                "y": xy[1],
                            }
                        )
                if str(event.get("target_side") or "") == focal_side:
                    pidx = pid_to_idx.get(str(event.get("target_id") or ""))
                    xy = event["death_xy"]
                    if pidx is not None and xy is not None:
                        deaths.append(
                            {
                                "t": event["action_s"],
                                "round_idx": round_idx,
                                "player_idx": pidx,
                                "x": xy[0],
                                "y": xy[1],
                            }
                        )

    lineups = [
        {
            "id": acc["id"],
            "n_maps": len(acc["map_ids"]),
            "n_rounds": int(acc["n_rounds"]),
            "player_ids": list(acc["player_ids"]),
        }
        for acc in lineup_acc.values()
    ]
    lineups.sort(key=lambda row: (-int(row["n_maps"]), -int(row["n_rounds"]), str(row["id"])))
    t_max = max((int(r["end_s"]) for r in rounds), default=0)
    default_id = str(lineups[0]["id"]) if lineups else None
    return {
        "players": players,
        "lineups": lineups,
        "rounds": rounds,
        "rows": rows,
        "kills": kills,
        "deaths": deaths,
        "life_states": life_states,
        "position_max_age_ms": POSITION_MAX_AGE_MS,
        "geometry": geometry_payload(name),
        "default_lineup_id": default_id,
        "t_max": t_max,
        "note": OCCUPANCY_NOTE,
    }
