"""Full 2D round replay payload from canonical RIB replay JSON."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from team_analysis.deep_facts import buy_tier
from team_analysis.occupancy import geometry_payload

from .catalog_index import TEAM_ORDER_CONFLICT_WARNING, _teams, team_order_conflict
from .models.base import TERMINAL_SLACK_MS
from .round_events import (
    _load_replay,
    invalid_round_reasons,
    normalize_round_clock,
    terminal_event_t,
)

REPLAY_EVENT_TYPES = frozenset({"kill", "plant", "defuse", "explode", "ability"})
KEY_TYPES = frozenset({"kill", "plant", "defuse", "explode"})


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _xy(value: Any) -> list[float] | None:
    if not isinstance(value, dict) or not _finite(value.get("x")) or not _finite(value.get("y")):
        return None
    return [float(value["x"]), float(value["y"])]


def _lookup(mapping: Any, pid: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    if pid in mapping:
        return mapping[pid]
    if pid.isdigit() and int(pid) in mapping:
        return mapping[int(pid)]
    return None


def build_round_replay(map_id: str, round_num: int) -> dict[str, Any] | None:
    loaded = _load_replay(str(map_id))
    if loaded is None:
        return None
    row, replay = loaded
    raw_rounds = [r for r in (replay.get("rounds") or []) if isinstance(r, dict)]
    found = None
    score_a = 0
    score_b = 0
    for rnd in raw_rounds:
        rn = int(rnd.get("roundNum") or 0)
        if rn == int(round_num):
            found = rnd
        elif rn < int(round_num):
            w = str(rnd.get("winner") or "")
            if w == "A":
                score_a += 1
            elif w == "B":
                score_b += 1
    if found is None or invalid_round_reasons(found):
        return None

    rnd = normalize_round_clock(found, replay)
    freeze = float(rnd.get("freezetimeEndT") or 0.0)
    duration_raw = float(rnd.get("durationMs") or freeze)
    duration_ms = max(0, round(duration_raw - freeze))
    terminal_t = terminal_event_t(rnd, replay)
    terminal_action_ms = (
        max(0, round(float(terminal_t) - freeze))
        if terminal_t is not None and _finite(terminal_t)
        else None
    )

    map_name = str(replay.get("map") or row.get("map_name") or "").strip().lower()
    geom = geometry_payload(map_name)
    if isinstance(replay.get("bounds"), dict):
        geom = {**geom, "bounds": replay["bounds"]}

    roster = replay.get("roster") or {}
    agents = replay.get("agents") or {}
    players: dict[str, dict[str, str]] = {}
    for raw_pid, info in roster.items():
        pid = str(raw_pid)
        if not isinstance(info, dict):
            continue
        agent = _lookup(agents, pid)
        players[pid] = {
            "id": pid,
            "name": str(info.get("name") or pid),
            "team": str(info.get("team") or ""),
            "agent": str(agent).lower() if agent else "",
        }

    tracks: dict[str, dict[str, Any]] = {
        pid: {"p": [], "s": [], "ab": [], "eco": {"money": None, "loadout": None}}
        for pid in players
    }
    events: list[dict[str, Any]] = []
    cutoff_t = (
        float(terminal_t) + TERMINAL_SLACK_MS
        if terminal_t is not None and _finite(terminal_t)
        else None
    )

    raw_events = [e for e in (rnd.get("events") or []) if isinstance(e, dict) and _finite(e.get("t"))]
    raw_events.sort(key=lambda ev: float(ev["t"]))
    for ev in raw_events:
        t_val = float(ev["t"])
        ms = round(t_val - freeze)
        if ms > duration_ms:
            continue
        kind = str(ev.get("type") or "")
        actor = str(ev.get("actorId") or "")
        if kind == "snapshot" and actor in tracks:
            xy = _xy(ev.get("pos"))
            if xy is None:
                continue
            vec = ev.get("viewVector") if isinstance(ev.get("viewVector"), dict) else {}
            vx = float(vec["x"]) if _finite(vec.get("x")) else None
            vy = float(vec["y"]) if _finite(vec.get("y")) else None
            entry = [max(0, ms), xy[0], xy[1], vx, vy]
            if ms <= 0:
                tracks[actor]["p"] = [entry]
            else:
                tracks[actor]["p"].append(entry)
        elif ms >= 0 and kind in REPLAY_EVENT_TYPES:
            if kind in KEY_TYPES and cutoff_t is not None and t_val > cutoff_t:
                continue
            target = str(ev.get("targetId") or "") if ev.get("targetId") is not None else ""
            events.append(
                {
                    "t_ms": t_val,
                    "action_ms": ms,
                    "type": kind,
                    "actor_id": actor,
                    "target_id": target,
                    "weapon": ev.get("weapon"),
                    "ability": ev.get("ability"),
                    "pos": _xy(ev.get("pos")),
                    "target_pos": _xy(ev.get("targetPos")),
                }
            )

    pstates = rnd.get("playerStates") or {}
    for pid in players:
        states = _lookup(pstates, pid) or []
        valid_states = [s for s in states if isinstance(s, dict) and _finite(s.get("t"))]
        valid_states.sort(key=lambda s: float(s["t"]))
        rows = tracks[pid]["s"]
        ab_rows = tracks[pid]["ab"]
        ab_state: dict[str, int] = {}
        eco_money: int | None = None
        eco_loadout: int | None = None
        for st in valid_states:
            ms = round(float(st["t"]) - freeze)
            if ms > duration_ms:
                break
            money = int(st["money"]) if _finite(st.get("money")) else None
            loadout = int(st["loadoutValue"]) if _finite(st.get("loadoutValue")) else None
            if ms <= 0:
                if money is not None:
                    eco_money = money
                if loadout is not None:
                    eco_loadout = loadout
            elif eco_money is None and eco_loadout is None:
                eco_money = money
                eco_loadout = loadout

            value = [
                1 if bool(st.get("alive", True)) else 0,
                st.get("health"),
                st.get("armor"),
                st.get("weapon"),
                money,
                loadout,
            ]
            if ms <= 0:
                rows[:] = [[0, *value]]
            elif not rows or rows[-1][1:] != value:
                rows.append([ms, *value])

            raw_ab = st.get("abilities")
            if isinstance(raw_ab, list) and raw_ab:
                changed = False
                for item in raw_ab:
                    if not isinstance(item, dict):
                        continue
                    aid = str(item.get("id") or "").strip().lower()
                    if not aid or not _finite(item.get("charges")):
                        continue
                    chg = max(0, int(item["charges"]))
                    if ab_state.get(aid) != chg:
                        ab_state[aid] = chg
                        changed = True
                if changed:
                    snap = sorted([k, v] for k, v in ab_state.items())
                    ab_ms = max(0, ms)
                    if ab_rows and ab_rows[-1][0] == ab_ms:
                        ab_rows[-1][1] = snap
                    else:
                        ab_rows.append([ab_ms, snap])

        tracks[pid]["eco"] = {"money": eco_money, "loadout": eco_loadout}

    # Compute unified opening team economy (aligned with deep_facts.py 20k threshold + optional VLR override).
    contact_t = float("inf")
    for ev in raw_events:
        if float(ev["t"]) >= freeze and str(ev.get("type") or "") in {"kill", "damage"}:
            contact_t = min(contact_t, float(ev["t"]))

    conflict = team_order_conflict(str(map_id))
    vlr_buy_map: dict[str, str] = {}
    if not conflict:
        try:
            from crosswalk.store import database, load as load_crosswalk

            cw = load_crosswalk()
            link = cw.get("maps", {}).get(str(map_id))
            if link and link.get("game_id"):
                abbrs = link.get("vlr_abbrs", [])
                with database() as conn:
                    for side_idx, side_key in enumerate(("A", "B")):
                        if side_idx >= len(abbrs):
                            continue
                        row_buy = conn.execute(
                            "select buy_type from economy_rounds where game_id=? and round_num=? and team=?",
                            (link["game_id"], int(round_num), abbrs[side_idx]),
                        ).fetchone()
                        if row_buy and row_buy[0]:
                            mapped = {"$": "semi_eco", "$$": "semi_buy", "$$$": "full_buy"}.get(
                                row_buy[0], row_buy[0]
                            )
                            if mapped in {"eco", "semi_eco", "semi_buy", "full_buy", "pistol"}:
                                vlr_buy_map[side_key] = "pistol" if int(round_num) in (1, 13) else mapped
        except Exception:
            pass

    opening_economy: dict[str, dict[str, Any]] = {}
    for side_key in ("A", "B"):
        side_pids = [pid for pid, p in players.items() if p["team"] == side_key]
        values: list[int] = []
        for pid in side_pids:
            states = [
                s
                for s in (_lookup(pstates, pid) or [])
                if isinstance(s, dict)
                and _finite(s.get("t"))
                and _finite(s.get("loadoutValue"))
                and float(s["loadoutValue"]) >= 0
            ]
            prior = [s for s in states if float(s["t"]) <= freeze and float(s["t"]) < contact_t]
            chosen = (
                max(reversed(prior), key=lambda s: float(s["t"]))
                if prior
                else min(
                    (s for s in states if freeze < float(s["t"]) < contact_t),
                    key=lambda s: float(s["t"]),
                    default=None,
                )
            )
            if chosen is not None:
                values.append(int(chosen["loadoutValue"]))
        loadout_total = sum(values) if len(values) == 5 else (sum(values) if values else None)
        vlr_tier = vlr_buy_map.get(side_key)
        if vlr_tier:
            tier_val: str | None = vlr_tier
            source_val = "vlr"
        elif len(values) == 5:
            tier_val = buy_tier(sum(values), int(round_num))
            source_val = "rib"
        else:
            tier_val = None
            source_val = "unknown"
        opening_economy[side_key] = {
            "loadout": loadout_total,
            "known_players": len(values),
            "total_players": len(side_pids),
            "buy_tier": tier_val,
            "source": source_val,
        }

    teams = ["A", "B"] if conflict else _teams(row)
    payload: dict[str, Any] = {
        "map_id": str(map_id),
        "map_name": map_name,
        "map_number": row.get("map_number"),
        "series_id": row.get("series_id"),
        "event_name": row.get("event_name") or "",
        "match_name": "A vs B" if conflict else (row.get("match_name") or f"{teams[0]} vs {teams[1]}"),
        "start_date": row.get("start_date"),
        "teams": teams,
        "round_num": int(round_num),
        "attacker": str(rnd.get("attackerTeam") or ""),
        "winner": str(rnd.get("winner") or ""),
        "win_type": str(rnd.get("winType") or ""),
        "score_before": [score_a, score_b],
        "freeze_ms": round(freeze),
        "duration_ms": duration_ms,
        "terminal_action_ms": terminal_action_ms,
        "geometry": geom,
        "players": players,
        "tracks": tracks,
        "events": events,
        "opening_economy": opening_economy,
    }
    if conflict:
        payload["team_order_conflict"] = True
        payload["team_order_warning"] = TEAM_ORDER_CONFLICT_WARNING
    return payload
