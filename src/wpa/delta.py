"""ΔWP attribution, clutch starts, and per-player round rolls from a curve + replay."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock
from lightgbm.players import active_by_side, active_player_ids, player_teams
from lightgbm.sample import terminal_event_t

DISCRETE_TYPES = frozenset({"kill", "plant", "defuse"})
HIGH_LEVERAGE = 0.08
LOW_VALUE = 0.03
TERMINAL_SLACK_MS = 1.0


def side_p(p_atk: float, side: str, attacker: str) -> float:
    if side == attacker:
        return float(p_atk)
    return 1.0 - float(p_atk)


def side_dwp(delta_p_atk: float, side: str, attacker: str) -> float:
    if side == attacker:
        return float(delta_p_atk)
    return -float(delta_p_atk)


def p_before_after(
    times: Sequence[float],
    probs: Sequence[float],
    t: float,
) -> tuple[float | None, float | None]:
    """p immediately before t, and at the first sample with time >= t."""
    if len(times) == 0 or len(probs) == 0 or len(times) != len(probs):
        return None, None
    t = float(t)
    after_i: int | None = None
    before_i: int | None = None
    for i, ts in enumerate(times):
        if float(ts) < t - 1e-9:
            before_i = i
        elif after_i is None:
            after_i = i
            break
    p_before = float(probs[before_i]) if before_i is not None else None
    p_after = float(probs[after_i]) if after_i is not None else None
    return p_before, p_after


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


def _player(replay: dict[str, Any], pid: str) -> dict[str, str]:
    key = str(pid or "")
    info = _lookup(replay.get("roster"), key)
    if not isinstance(info, dict):
        info = {}
    agent = _lookup(replay.get("agents"), key)
    teams = player_teams(replay)
    return {
        "id": key,
        "name": str(info.get("name") or ""),
        "side": str(teams.get(key) or info.get("team") or ""),
        "agent": str(agent).lower() if agent else "",
    }


def _org(team_a: str, team_b: str, side: str) -> str:
    if side == "A":
        return team_a
    if side == "B":
        return team_b
    return ""


def _opp_org(team_a: str, team_b: str, side: str) -> str:
    if side == "A":
        return team_b
    if side == "B":
        return team_a
    return ""


def peak_min_p(times: Sequence[float], probs: Sequence[float], side: str, attacker: str) -> tuple[float, float, float]:
    if len(probs) == 0:
        return float("nan"), float("nan"), float("nan")
    vals = [side_p(p, side, attacker) for p in probs]
    return float(vals[0]), float(max(vals)), float(min(vals))


def _key_t(t: float) -> int:
    return int(round(float(t)))


def audit_round(
    rnd: dict[str, Any],
    replay: dict[str, Any],
    times: Sequence[float],
    probs: Sequence[float],
    *,
    team_a: str = "A",
    team_b: str = "B",
    normalized: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Attribute ΔWP and clutch starts for one round.

    ``times`` / ``probs`` are the model curve including event-sample rows.
    Features at event ``t`` already include that event (left-closed), so p at
    the event sample is *after*.
    """
    empty: dict[str, list[dict[str, Any]]] = {"events": [], "clutches": [], "player_rounds": []}
    if invalid_round_reasons(rnd):
        return empty
    if not normalized:
        rnd = normalize_round_clock(rnd, replay)
    if len(times) == 0 or len(probs) == 0:
        return empty

    freeze = float(rnd["freezetimeEndT"])
    attacker = str(rnd["attackerTeam"])
    winner = str(rnd["winner"])
    terminal = terminal_event_t(rnd, replay)
    teams = player_teams(replay)
    by_side = active_by_side(replay)
    active = set(active_player_ids(replay))
    events_raw = list(rnd.get("events") or [])

    discrete: list[dict[str, Any]] = []
    abilities: list[dict[str, Any]] = []
    dead: set[str] = set()
    ordered = sorted(
        (e for e in events_raw if isinstance(e, dict) and "t" in e),
        key=lambda e: float(e["t"]),
    )
    for event in ordered:
        t = float(event["t"])
        if t < freeze - 1e-6:
            continue
        if terminal is not None and t > float(terminal) + TERMINAL_SLACK_MS:
            continue
        etype = str(event.get("type") or "")
        if etype == "ability":
            abilities.append(event)
            continue
        if etype not in DISCRETE_TYPES:
            continue
        actor = str(event.get("actorId") or "")
        target = str(event.get("targetId") or "") if etype == "kill" else ""
        if etype == "kill":
            if target and target in dead:
                continue
            if actor and actor in dead:
                continue
            if target:
                dead.add(target)
        discrete.append(event)

    attributed: list[dict[str, Any]] = []
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in discrete:
        buckets[_key_t(event["t"])].append(event)
    discrete_keys = set(buckets)

    for key in sorted(buckets):
        group = buckets[key]
        p_b, p_a = p_before_after(times, probs, float(key))
        if p_b is None or p_a is None:
            continue
        share = (p_a - p_b) / float(len(group))
        for event in group:
            etype = str(event.get("type") or "")
            t = float(event["t"])
            actor = _player(replay, str(event.get("actorId") or ""))
            target = (
                _player(replay, str(event.get("targetId") or ""))
                if event.get("targetId") is not None and etype == "kill"
                else None
            )
            actor_side = actor["side"]
            dwp_actor = side_dwp(share, actor_side, attacker) if actor_side else 0.0
            high = abs(dwp_actor) >= HIGH_LEVERAGE
            low = abs(dwp_actor) < LOW_VALUE
            row_base = {
                "t_ms": t,
                "action_s": (t - freeze) / 1000.0,
                "type": etype,
                "p_before": p_b,
                "p_after": p_a,
                "delta_p_atk": share,
                "approximate": False,
                "weapon": event.get("weapon"),
                "ability": event.get("ability"),
            }
            if actor["id"]:
                attributed.append(
                    {
                        **row_base,
                        "role": "actor",
                        "player_id": actor["id"],
                        "player_name": actor["name"],
                        "side": actor_side,
                        "agent": actor["agent"],
                        "team": _org(team_a, team_b, actor_side),
                        "other_id": target["id"] if target else "",
                        "other_name": target["name"] if target else "",
                        "dwp": dwp_actor,
                        "high_leverage": high,
                        "low_value": low,
                    }
                )
            if target and target["id"] and etype == "kill":
                tgt_side = target["side"]
                dwp_tgt = side_dwp(share, tgt_side, attacker) if tgt_side else -dwp_actor
                attributed.append(
                    {
                        **row_base,
                        "role": "target",
                        "player_id": target["id"],
                        "player_name": target["name"],
                        "side": tgt_side,
                        "agent": target["agent"],
                        "team": _org(team_a, team_b, tgt_side),
                        "other_id": actor["id"],
                        "other_name": actor["name"],
                        "dwp": dwp_tgt,
                        "high_leverage": abs(dwp_tgt) >= HIGH_LEVERAGE,
                        "low_value": abs(dwp_tgt) < LOW_VALUE,
                    }
                )

    for event in abilities:
        t = float(event["t"])
        key = _key_t(t)
        p_b, p_a = p_before_after(times, probs, float(key))
        if p_b is None or p_a is None:
            continue
        after_t = None
        for ts in times:
            if float(ts) >= float(key) - 1e-9:
                after_t = float(ts)
                break
        before_t = None
        for ts in times:
            if float(ts) < float(key) - 1e-9:
                before_t = float(ts)
        if after_t is None:
            continue
        lo = before_t if before_t is not None else float(key) - 1000.0
        hi = after_t
        if any(lo < float(k) <= hi + 1e-9 for k in discrete_keys):
            continue
        actor = _player(replay, str(event.get("actorId") or ""))
        if not actor["id"] or not actor["side"]:
            continue
        delta = p_a - p_b
        dwp = side_dwp(delta, actor["side"], attacker)
        attributed.append(
            {
                "t_ms": t,
                "action_s": (t - freeze) / 1000.0,
                "type": "ability",
                "role": "actor",
                "player_id": actor["id"],
                "player_name": actor["name"],
                "side": actor["side"],
                "agent": actor["agent"],
                "team": _org(team_a, team_b, actor["side"]),
                "other_id": "",
                "other_name": "",
                "weapon": None,
                "ability": event.get("ability"),
                "p_before": p_b,
                "p_after": p_a,
                "delta_p_atk": delta,
                "dwp": dwp,
                "approximate": True,
                "high_leverage": abs(dwp) >= HIGH_LEVERAGE,
                "low_value": abs(dwp) < LOW_VALUE,
            }
        )

    clutches: list[dict[str, Any]] = []
    alive = {pid: True for pid in active}
    clutched: set[str] = set()
    planted = False
    for event in ordered:
        t = float(event["t"])
        if t < freeze - 1e-6:
            continue
        if terminal is not None and t > float(terminal) + TERMINAL_SLACK_MS:
            break
        etype = str(event.get("type") or "")
        if etype == "plant":
            planted = True
        if etype != "kill":
            continue
        target = str(event.get("targetId") or "")
        if target not in alive:
            continue
        alive[target] = False
        p_b, p_a = p_before_after(times, probs, float(_key_t(t)))
        p_now = p_a if p_a is not None else p_b
        if p_now is None:
            continue
        for side, pids in by_side.items():
            living = [pid for pid in pids if alive.get(pid)]
            opp_side = "B" if side == "A" else "A"
            opp_live = [pid for pid in (by_side.get(opp_side) or []) if alive.get(pid)]
            if len(living) != 1 or not opp_live:
                continue
            pid = living[0]
            if pid in clutched:
                continue
            clutched.add(pid)
            info = _player(replay, pid)
            p_team = side_p(p_now, side, attacker)
            won = winner == side
            clutches.append(
                {
                    "t_ms": t,
                    "action_s": (t - freeze) / 1000.0,
                    "player_id": pid,
                    "player_name": info["name"],
                    "side": side,
                    "agent": info["agent"],
                    "team": _org(team_a, team_b, side),
                    "vs": int(len(opp_live)),
                    "planted": int(planted),
                    "p_team": p_team,
                    "won": bool(won),
                    "overperform": float(won) - p_team,
                }
            )

    by_player: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "wpa": 0.0,
            "wpa_kill": 0.0,
            "wpa_death": 0.0,
            "wpa_plant": 0.0,
            "wpa_defuse": 0.0,
            "wpa_ability": 0.0,
            "n_kills": 0.0,
            "n_deaths": 0.0,
            "n_high_leverage_kills": 0.0,
            "n_low_value_kills": 0.0,
        }
    )
    team_attributed = {"A": 0.0, "B": 0.0}
    for row in attributed:
        pid = row["player_id"]
        stats = by_player[pid]
        etype = row["type"]
        role = row["role"]
        if etype == "ability":
            stats["wpa_ability"] += float(row["dwp"])
            continue
        stats["wpa"] += float(row["dwp"])
        if etype == "kill" and role == "actor":
            stats["wpa_kill"] += float(row["dwp"])
            stats["n_kills"] += 1
            if row["high_leverage"]:
                stats["n_high_leverage_kills"] += 1
            if row["low_value"]:
                stats["n_low_value_kills"] += 1
        elif etype == "kill" and role == "target":
            stats["wpa_death"] += float(row["dwp"])
            stats["n_deaths"] += 1
        elif etype == "plant" and role == "actor":
            stats["wpa_plant"] += float(row["dwp"])
        elif etype == "defuse" and role == "actor":
            stats["wpa_defuse"] += float(row["dwp"])
        side = row["side"]
        if side in team_attributed:
            team_attributed[side] += float(row["dwp"])

    # Team attributed WPA from kills is only the actors on that team (dwp already team-signed).
    player_rounds: list[dict[str, Any]] = []
    for pid in active:
        side = teams.get(pid) or ""
        if side not in {"A", "B"}:
            continue
        p0, pmax, pmin = peak_min_p(times, probs, side, attacker)
        won = winner == side
        p_end = 1.0 if won else 0.0
        context = (p_end - p0) - team_attributed.get(side, 0.0) if p0 == p0 else float("nan")
        info = _player(replay, pid)
        stats = by_player[pid]
        player_rounds.append(
            {
                "player_id": pid,
                "player_name": info["name"],
                "agent": info["agent"],
                "side": side,
                "is_atk": int(side == attacker),
                "team": _org(team_a, team_b, side),
                "opponent": _opp_org(team_a, team_b, side),
                "won": bool(won),
                "p_start": p0,
                "peak_p_team": pmax,
                "min_p_team": pmin,
                "team_context": context,
                **stats,
            }
        )

    return {"events": attributed, "clutches": clutches, "player_rounds": player_rounds}
