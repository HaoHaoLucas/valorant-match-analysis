from __future__ import annotations

from typing import Any
import math

from .ability_cd import AbilityClock, charges_from_state, empty_cd_features, side_cooldown_features
from .constants import (
    ALIVE_SLOTS,
    FLASH_AGENTS,
    RECON_AGENTS,
    SMOKE_AGENTS,
    SPIKE_MS_HINT,
)
from .form_kd import emit_form_kd, prior_map_kd, round_kd_before
from .index import RoundIndex
from .map_geometry import MapGeometry, geometry_for
from .players import active_by_side, active_player_ids
from .state import collapse_player_states, explicitly_revived_after, state_at_or_before


def _pos_xy(pos: Any) -> tuple[float, float] | None:
    if not isinstance(pos, dict):
        return None
    try:
        return float(pos["x"]), float(pos["y"])
    except (KeyError, TypeError, ValueError):
        return None


def _view_xy(view: Any) -> tuple[float, float] | None:
    if not isinstance(view, dict):
        return None
    try:
        return float(view["x"]), float(view["y"])
    except (KeyError, TypeError, ValueError):
        return None


def _agent_flags(name: str) -> dict[str, int]:
    low = (name or "").lower()
    return {
        "smoke": int(low in SMOKE_AGENTS),
        "flash": int(low in FLASH_AGENTS),
        "recon": int(low in RECON_AGENTS),
    }


def position_class(xy, observed_t, casts):
    """Classify an observed normalized XY using only casts at or before the observation.

    A far off-map coordinate shortly after Kill Contract is a duel proxy.
    Slight boundary excursions remain anomalies. Neither belongs in map distances.
    """
    if xy is None or observed_t is None or not all(math.isfinite(v) for v in xy):
        return "unknown"
    outside = max(-xy[0], xy[0] - 1, -xy[1], xy[1] - 1)
    if outside <= 0:
        return "normal"
    if outside > .10 and any(0 <= observed_t - cast <= 20_000 for cast in casts):
        return "duel"
    return "anomaly"


def snapshots_by_player(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("type") != "snapshot":
            continue
        pid = str(event.get("actorId") or "")
        if not pid:
            continue
        out.setdefault(pid, []).append(event)
    for pid in out:
        out[pid].sort(key=lambda e: float(e["t"]))
    return out


def pos_at(
    snaps: list[dict[str, Any]], t: float
) -> tuple[
    tuple[float, float] | None,
    float | None,
    tuple[float, float] | None,
    tuple[float, float] | None,
    float | None,
]:
    last = None
    last_t = None
    last_view = None
    prev = None
    prev_t = None
    for event in snaps:
        et = float(event["t"])
        if et <= t + 1e-6:
            prev, prev_t = last, last_t
            last = _pos_xy(event.get("pos"))
            last_view = _view_xy(event.get("viewVector"))
            last_t = et
        else:
            break
    return last, last_t, last_view, prev, prev_t


def build_player_timelines(rnd: dict[str, Any], replay: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    timelines: dict[str, list[dict[str, Any]]] = {}
    player_states = rnd.get("playerStates") or {}
    for pid in active_player_ids(replay):
        raw = player_states.get(pid) or player_states.get(int(pid) if pid.isdigit() else pid) or []
        if not isinstance(raw, list):
            raw = []
        timelines[pid] = collapse_player_states(raw)
    return timelines


def force_dead_from_kills(
    state: dict[str, Any],
    pid: str,
    index: RoundIndex,
    t: float,
) -> dict[str, Any]:
    kill_t = index.killed_by(pid, t)
    if kill_t is None:
        return state
    # A player remains dead after a kill until the replay explicitly emits a
    # later alive=True state.  Forward-filled/stale state rows cannot revive.
    timeline = state.get("_timeline") or []
    if explicitly_revived_after(timeline, kill_t, t):
        return state
    state = dict(state)
    state["alive"] = False
    state["hp"] = 0.0
    state["killed_t"] = kill_t
    state["pos_usable"] = False
    return state


def _side_agg(
    pids: list[str],
    states: dict[str, dict[str, Any]],
    agents: dict[str, Any],
) -> dict[str, float]:
    alive_ids = [pid for pid in pids if states[pid].get("alive")]
    n_alive = len(alive_ids)
    hps = [float(states[pid].get("hp") or 0) for pid in alive_ids]
    armors = [float(states[pid].get("armor") or 0) for pid in alive_ids]
    loadouts = [float(states[pid].get("loadoutValue") or 0) for pid in alive_ids]
    flags = [_agent_flags(str(agents.get(pid, ""))) for pid in alive_ids]
    return {
        "alive": float(n_alive),
        "hp_sum": float(sum(hps)),
        "hp_min": float(min(hps) if hps else 0.0),
        "armor_n": float(sum(1 for a in armors if a and a > 0)),
        "loadout_sum": float(sum(loadouts)),
        "smoke_agents": float(sum(f["smoke"] for f in flags)),
        "flash_agents": float(sum(f["flash"] for f in flags)),
        "recon_agents": float(sum(f["recon"] for f in flags)),
    }


def _hp_sum_at(
    pids: list[str],
    timelines: dict[str, list[dict[str, Any]]],
    index: RoundIndex,
    t: float,
) -> float:
    total = 0.0
    for pid in pids:
        timeline = timelines.get(pid) or []
        st = state_at_or_before(timeline, t)
        st["_timeline"] = timeline
        st = force_dead_from_kills(st, pid, index, t)
        if st.get("alive"):
            total += float(st.get("hp") or 0)
    return total


def _nearest_enemy_dist(atk_states: list[dict[str, Any]], def_states: list[dict[str, Any]]) -> float:
    best = float("nan")
    for a in atk_states:
        xy = a.get("_nxy")
        if xy is None or not a.get("alive") or not a.get("pos_usable", True):
            continue
        for d in def_states:
            dxy = d.get("_nxy")
            if dxy is None or not d.get("alive") or not d.get("pos_usable", True):
                continue
            dist = ((xy[0] - dxy[0]) ** 2 + (xy[1] - dxy[1]) ** 2) ** 0.5
            if dist < best or best != best:
                best = dist
    return float(best)


def _living_xy(pids: list[str], states: dict[str, dict[str, Any]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for pid in pids:
        st = states.get(pid) or {}
        xy = st.get("_nxy")
        if xy is None or not st.get("alive") or not st.get("pos_usable", True):
            continue
        out.append(xy)
    return out


def _centroid_spread(pts: list[tuple[float, float]]) -> tuple[float, float, float]:
    if not pts:
        return float("nan"), float("nan"), float("nan")
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    if len(pts) == 1:
        return cx, cy, 0.0
    spread = (sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in pts) / len(pts)) ** 0.5
    return cx, cy, spread


def _min_dist(
    pts: list[tuple[float, float]],
    targets: list[tuple[float, float]],
) -> float:
    if not pts or not targets:
        return float("nan")
    best = float("inf")
    for x, y in pts:
        for tx, ty in targets:
            d = ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5
            if d < best:
                best = d
    return float(best) if best != float("inf") else float("nan")


def _mean_speed(pids: list[str], states: dict[str, dict[str, Any]]) -> float:
    vals = []
    for pid in pids:
        st = states.get(pid) or {}
        if not st.get("alive"):
            continue
        sp = st.get("_speed")
        if sp is not None and sp == sp:
            vals.append(float(sp))
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _mean_push(pids: list[str], states: dict[str, dict[str, Any]], targets: list[tuple[float, float]]) -> float:
    if not targets:
        return float("nan")
    vals = []
    for pid in pids:
        st = states.get(pid) or {}
        xy = st.get("_nxy")
        vel = st.get("_vel")
        if xy is None or vel is None or not st.get("alive"):
            continue
        nearest = min(targets, key=lambda s: (xy[0] - s[0]) ** 2 + (xy[1] - s[1]) ** 2)
        dx, dy = nearest[0] - xy[0], nearest[1] - xy[1]
        norm = (dx * dx + dy * dy) ** 0.5
        if norm < 1e-6:
            continue
        vals.append((vel[0] * dx + vel[1] * dy) / norm)
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _mean_facing_site(
    pids: list[str], states: dict[str, dict[str, Any]], targets: list[tuple[float, float]]
) -> float:
    if not targets:
        return float("nan")
    vals = []
    for pid in pids:
        st = states.get(pid) or {}
        xy = st.get("_nxy")
        view = st.get("_view")
        if xy is None or view is None or not st.get("alive"):
            continue
        nearest = min(targets, key=lambda s: (xy[0] - s[0]) ** 2 + (xy[1] - s[1]) ** 2)
        dx, dy = nearest[0] - xy[0], nearest[1] - xy[1]
        norm = (dx * dx + dy * dy) ** 0.5
        vnorm = (view[0] ** 2 + view[1] ** 2) ** 0.5
        if norm < 1e-6 or vnorm < 1e-6:
            continue
        vals.append((view[0] * dx + view[1] * dy) / (norm * vnorm))
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _max_pos_age(pids: list[str], states: dict[str, dict[str, Any]]) -> float:
    ages = []
    for pid in pids:
        st = states.get(pid) or {}
        if not st.get("alive"):
            continue
        age = st.get("_pos_age")
        if age is not None and age == age:
            ages.append(float(age))
    return float(max(ages)) if ages else float("nan")


def _is_holding_spike(state: dict[str, Any]) -> bool:
    held = str(state.get("held_weapon") or "").strip().lower()
    if held == "spike":
        return True
    return str(state.get("weapon") or "").strip().lower() == "spike"


def _unit_xy(vec: tuple[float, float] | None) -> tuple[float, float] | None:
    if vec is None:
        return None
    x, y = float(vec[0]), float(vec[1])
    norm = (x * x + y * y) ** 0.5
    if norm < 1e-6:
        return None
    return x / norm, y / norm


def _dist_to_targets(
    xy: tuple[float, float] | None,
    targets: list[tuple[float, float]],
) -> float:
    if xy is None or not targets:
        return float("nan")
    return _min_dist([xy], targets)


def _spike_norm_xy(
    states: dict[str, dict[str, Any]],
    planted: bool,
    plant_n: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Causal spike location: planted site, else the living carrier's last pos."""
    if planted and plant_n is not None:
        return plant_n
    for st in states.values():
        if not st.get("alive") or not st.get("pos_usable", True):
            continue
        if not _is_holding_spike(st):
            continue
        xy = st.get("_nxy")
        if xy is not None:
            return xy
    return None


_DEAD_SLOT = {
    "pid": "",
    "agent": "",
    "alive": False,
    "weapon": "",
    "xy": None,
    "hp": 0.0,
    "armor": 0.0,
    "loadout": 0.0,
    "holding_spike": 0.0,
    "speed": float("nan"),
    "facing": None,
    "pos_age": float("nan"),
    "dist_site_min": float("nan"),
    "dist_spike": float("nan"),
    "smoke_charges": 0.0,
    "flash_charges": 0.0,
    "recon_charges": 0.0,
}


def _side_slots(
    pids: list[str],
    states: dict[str, dict[str, Any]],
    agents: dict[str, Any],
    *,
    site_n: list[tuple[float, float]],
    spike_n: tuple[float, float] | None,
) -> list[dict[str, Any]]:
    """Fixed 5 slots per side, sorted by locked agent then player id. Dead keep the slot."""
    rows: list[dict[str, Any]] = []
    for pid in pids:
        st = states.get(pid) or {}
        agent = str(agents.get(pid) or "").lower()
        alive = bool(st.get("alive"))
        xy = st.get("_nxy") if alive and st.get("pos_usable", True) else None
        if alive:
            facing = _unit_xy(st.get("_view") if isinstance(st.get("_view"), tuple) else None)
            speed = st.get("_speed")
            pos_age = st.get("_pos_age")
            smoke, _ = charges_from_state(st, "smoke")
            flash, _ = charges_from_state(st, "flash")
            recon, _ = charges_from_state(st, "recon")
            rows.append(
                {
                    "pid": pid,
                    "agent": agent,
                    "alive": True,
                    "weapon": str(st.get("slot_weapon") or ""),
                    "xy": xy,
                    "hp": float(st.get("hp") or 0),
                    "armor": float(st.get("armor") or 0),
                    "loadout": float(st.get("loadoutValue") or 0),
                    "holding_spike": 1.0 if _is_holding_spike(st) else 0.0,
                    "speed": float(speed) if speed is not None and speed == speed else float("nan"),
                    "facing": facing,
                    "pos_age": float(pos_age) if pos_age is not None and pos_age == pos_age else float("nan"),
                    "dist_site_min": _dist_to_targets(xy, site_n),
                    "dist_spike": _dist_to_targets(xy, [spike_n] if spike_n is not None else []),
                    "smoke_charges": float(smoke),
                    "flash_charges": float(flash),
                    "recon_charges": float(recon),
                }
            )
        else:
            dead = dict(_DEAD_SLOT)
            dead["pid"] = pid
            dead["agent"] = agent
            rows.append(dead)
    rows.sort(key=lambda r: (r["agent"], r["pid"]))
    if len(rows) > ALIVE_SLOTS:
        rows = rows[:ALIVE_SLOTS]
    return rows + [dict(_DEAD_SLOT) for _ in range(ALIVE_SLOTS - len(rows))]


def _emit_slots(feats: dict[str, Any], side: str, slots: list[dict[str, Any]]) -> None:
    feats[f"{side}_alive_agents"] = ",".join(r["agent"] for r in slots if r["agent"])
    for i, row in enumerate(slots, start=1):
        feats[f"{side}_weapon_{i}"] = row["weapon"]
        xy = row["xy"]
        if xy is None:
            feats[f"{side}_x_{i}"] = float("nan")
            feats[f"{side}_y_{i}"] = float("nan")
        else:
            feats[f"{side}_x_{i}"] = float(xy[0])
            feats[f"{side}_y_{i}"] = float(xy[1])
        feats[f"{side}_hp_{i}"] = float(row["hp"])
        feats[f"{side}_armor_{i}"] = float(row["armor"])
        feats[f"{side}_loadout_{i}"] = float(row["loadout"])
        feats[f"{side}_holding_spike_{i}"] = float(row["holding_spike"])
        feats[f"{side}_speed_{i}"] = float(row["speed"])
        facing = row["facing"]
        if facing is None:
            feats[f"{side}_facing_x_{i}"] = float("nan")
            feats[f"{side}_facing_y_{i}"] = float("nan")
        else:
            feats[f"{side}_facing_x_{i}"] = float(facing[0])
            feats[f"{side}_facing_y_{i}"] = float(facing[1])
        feats[f"{side}_pos_age_{i}"] = float(row["pos_age"])
        feats[f"{side}_dist_site_min_{i}"] = float(row["dist_site_min"])
        feats[f"{side}_dist_spike_{i}"] = float(row["dist_spike"])
        feats[f"{side}_smoke_charges_{i}"] = float(row["smoke_charges"])
        feats[f"{side}_flash_charges_{i}"] = float(row["flash_charges"])
        feats[f"{side}_recon_charges_{i}"] = float(row["recon_charges"])


def _event_history(index: RoundIndex, t: float) -> dict[str, float]:
    return {
        "ms_since_kill": index.ms_since("kill", t),
        "ms_since_damage": index.ms_since("damage", t),
        "ms_since_ability": index.ms_since("ability", t),
        "kills_5s": index.count_since("kill", t, 5_000),
        "kills_10s": index.count_since("kill", t, 10_000),
        "damage_5s": index.count_since("damage", t, 5_000),
        "ability_5s": index.count_since("ability", t, 5_000),
        "ms_since_kill_atk": index.ms_since_side("kill", "atk", t),
        "ms_since_kill_def": index.ms_since_side("kill", "def", t),
        "ms_since_damage_atk": index.ms_since_side("damage", "atk", t),
        "ms_since_damage_def": index.ms_since_side("damage", "def", t),
        "last_kill_side": index.last_kill_side(t),
        "trade_2s": index.trade_window(t, 2_000),
        "kills_3s_atk": float(index.count_since_side("kill", "atk", t, 3_000)),
        "kills_3s_def": float(index.count_since_side("kill", "def", t, 3_000)),
        "kills_5s_atk": float(index.count_since_side("kill", "atk", t, 5_000)),
        "kills_5s_def": float(index.count_since_side("kill", "def", t, 5_000)),
        "kills_10s_atk": float(index.count_since_side("kill", "atk", t, 10_000)),
        "kills_10s_def": float(index.count_since_side("kill", "def", t, 10_000)),
        "damage_5s_atk": float(index.count_since_side("damage", "atk", t, 5_000)),
        "damage_5s_def": float(index.count_since_side("damage", "def", t, 5_000)),
        "first_contact_ms": index.first_contact_ms(t),
    }


def extract_features(
    *,
    rnd: dict[str, Any],
    replay: dict[str, Any],
    timelines: dict[str, list[dict[str, Any]]],
    snaps: dict[str, list[dict[str, Any]]],
    index: RoundIndex,
    t: float,
    prev_atk_rounds: int,
    prev_def_rounds: int,
    site_xy: list[tuple[float, float]] | None = None,
    ability_clock: AbilityClock | None = None,
    geometry: MapGeometry | None = None,
    map_kills: dict[str, float] | None = None,
    map_deaths: dict[str, float] | None = None,
    spatial_v5: bool = False,
) -> dict[str, Any]:
    attacker = str(rnd["attackerTeam"])
    sides = active_by_side(replay)
    agents = {str(k): v for k, v in (replay.get("agents") or {}).items()}
    geom = geometry or geometry_for(replay.get("map"), replay.get("bounds"), spatial_v5=spatial_v5)
    casts = [float(e["t"]) for e in rnd.get("events", []) if e.get("type") == "ability"
             and e.get("ability") == "kill-contract" and "t" in e] if spatial_v5 else []
    states: dict[str, dict[str, Any]] = {}
    for pid, filled in timelines.items():
        st = state_at_or_before(filled, t)
        st["_timeline"] = filled
        st = force_dead_from_kills(st, pid, index, t)
        xy, pos_t, view, prev_xy, prev_t = pos_at(snaps.get(pid, []), t)
        if not st.get("alive"):
            xy = None
            st["pos_usable"] = False
            view = None
            prev_xy = None
        else:
            st["pos_usable"] = xy is not None
        if spatial_v5:
            location = position_class(geom.norm_pair(xy), pos_t, casts)
            st["_position_class"] = location
            if location != "normal":
                xy = view = pos_t = None
                st["pos_usable"] = False
            if position_class(geom.norm_pair(prev_xy), prev_t, casts) != "normal":
                prev_xy = None
        st["_xy"] = xy
        st["_nxy"] = geom.norm_pair(xy)
        st["_pos_t"] = pos_t
        st["_view"] = view
        st["_query_t"] = t
        st["_pos_age"] = (t - pos_t) if pos_t is not None else float("nan")
        vel = None
        speed = float("nan")
        if xy is not None and prev_xy is not None and prev_t is not None and pos_t is not None:
            dt = (pos_t - prev_t) / 1000.0
            if dt > 1e-6:
                nxy = geom.norm_pair(xy)
                nprev = geom.norm_pair(prev_xy)
                if nxy is not None and nprev is not None:
                    vel = ((nxy[0] - nprev[0]) / dt, (nxy[1] - nprev[1]) / dt)
                    speed = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
        st["_vel"] = vel
        st["_speed"] = speed
        states[pid] = st

    atk_ids = sides.get(attacker, [])
    def_ids = sides.get("B" if attacker == "A" else "A", [])
    atk = _side_agg(atk_ids, states, agents)
    dfn = _side_agg(def_ids, states, agents)
    planted, since_plant, plant_xy = index.plant_at(t)
    freeze = float(rnd["freezetimeEndT"])
    site_raw = list(geom.sites) if geom.sites else list(site_xy or [])
    site_n = [p for p in (geom.norm_pair(s) for s in site_raw) if p is not None]
    atk_spawn_n = geom.norm_pair(geom.atk_spawn)
    def_spawn_n = geom.norm_pair(geom.def_spawn)
    atk_pts = _living_xy(atk_ids, states)
    def_pts = _living_xy(def_ids, states)
    atk_cx, atk_cy, atk_spread = _centroid_spread(atk_pts)
    def_cx, def_cy, def_spread = _centroid_spread(def_pts)

    plant_n = geom.norm_pair(plant_xy) if planted else None
    spike_n = _spike_norm_xy(states, planted, plant_n)
    atk_to_plant = float("nan")
    def_to_plant = float("nan")
    if planted and plant_n is not None:
        atk_to_plant = _min_dist(atk_pts, [plant_n])
        def_to_plant = _min_dist(def_pts, [plant_n])

    t_hp = max(freeze, t - 5_000)
    atk_hp_drop = max(0.0, _hp_sum_at(atk_ids, timelines, index, t_hp) - atk["hp_sum"])
    def_hp_drop = max(0.0, _hp_sum_at(def_ids, timelines, index, t_hp) - dfn["hp_sum"])

    round_num = int(rnd.get("roundNum") or 0)
    feats: dict[str, Any] = {
        "atk_alive": atk["alive"],
        "def_alive": dfn["alive"],
        "alive_diff": atk["alive"] - dfn["alive"],
        "atk_hp_sum": atk["hp_sum"],
        "def_hp_sum": dfn["hp_sum"],
        "atk_hp_min": atk["hp_min"],
        "def_hp_min": dfn["hp_min"],
        "atk_armor_n": atk["armor_n"],
        "def_armor_n": dfn["armor_n"],
        "atk_loadout_sum": atk["loadout_sum"],
        "def_loadout_sum": dfn["loadout_sum"],
        "loadout_diff": atk["loadout_sum"] - dfn["loadout_sum"],
        "planted": int(planted),
        "replay_ms_since_plant": since_plant,
        "spike_ms_left": (
            max(0.0, float(SPIKE_MS_HINT) - float(since_plant)) if planted else -1.0
        ),
        "plant_x": float(plant_n[0]) if plant_n is not None else float("nan"),
        "plant_y": float(plant_n[1]) if plant_n is not None else float("nan"),
        "action_ms": t - freeze,
        "freeze_ms": freeze,
        "long_freeze": int(freeze > 40_000),
        "round_num": round_num,
        "is_pistol": int(round_num in {1, 13}),
        "is_anti_eco": int(round_num in {2, 14}),
        "score_atk": prev_atk_rounds,
        "score_def": prev_def_rounds,
        "nearest_enemy_dist": _nearest_enemy_dist(
            [states[pid] for pid in atk_ids],
            [states[pid] for pid in def_ids],
        ),
        "atk_min_dist_to_plant": atk_to_plant,
        "def_min_dist_to_plant": def_to_plant,
        "atk_min_dist_to_site": _min_dist(atk_pts, site_n),
        "def_min_dist_to_site": _min_dist(def_pts, site_n),
        "atk_cx": atk_cx,
        "atk_cy": atk_cy,
        "def_cx": def_cx,
        "def_cy": def_cy,
        "atk_spread": atk_spread,
        "def_spread": def_spread,
        "atk_min_dist_to_atk_spawn": _min_dist(atk_pts, [atk_spawn_n] if atk_spawn_n else []),
        "atk_min_dist_to_def_spawn": _min_dist(atk_pts, [def_spawn_n] if def_spawn_n else []),
        "def_min_dist_to_atk_spawn": _min_dist(def_pts, [atk_spawn_n] if atk_spawn_n else []),
        "def_min_dist_to_def_spawn": _min_dist(def_pts, [def_spawn_n] if def_spawn_n else []),
        "atk_speed_mean": _mean_speed(atk_ids, states),
        "def_speed_mean": _mean_speed(def_ids, states),
        "atk_push": _mean_push(atk_ids, states, site_n),
        "def_push": _mean_push(def_ids, states, site_n),
        "atk_facing_site": _mean_facing_site(atk_ids, states, site_n),
        "def_facing_site": _mean_facing_site(def_ids, states, site_n),
        "atk_pos_age_max": _max_pos_age(atk_ids, states),
        "def_pos_age_max": _max_pos_age(def_ids, states),
        "atk_hp_drop_5s": atk_hp_drop,
        "def_hp_drop_5s": def_hp_drop,
        "atk_smoke_agents": atk["smoke_agents"],
        "def_smoke_agents": dfn["smoke_agents"],
        "atk_flash_agents": atk["flash_agents"],
        "def_flash_agents": dfn["flash_agents"],
        "atk_recon_agents": atk["recon_agents"],
        "def_recon_agents": dfn["recon_agents"],
        "map": replay.get("map"),
        "win_type": rnd.get("winType"),
    }
    feats.update(_event_history(index, t))
    atk_slots = _side_slots(atk_ids, states, agents, site_n=site_n, spike_n=spike_n)
    def_slots = _side_slots(def_ids, states, agents, site_n=site_n, spike_n=spike_n)
    _emit_slots(feats, "atk", atk_slots)
    _emit_slots(feats, "def", def_slots)
    if spatial_v5:
        for side, slots in (("atk", atk_slots), ("def", def_slots)):
            for i, slot in enumerate(slots, start=1):
                state = states.get(slot.get("pid"), {})
                alive = state.get("alive")
                kind = state.get("_position_class", "unknown")
                feats[f"{side}_alive_{i}"] = int(alive) if alive is not None else float("nan")
                if alive is None:
                    # The legacy dead-slot placeholder is zero. An unobserved
                    # first state has no usable HP for the encoder's fallback.
                    feats[f"{side}_hp_{i}"] = float("nan")
                feats[f"{side}_position_valid_{i}"] = int(kind == "normal")
                feats[f"{side}_position_missing_{i}"] = int(bool(alive) and kind == "unknown")
                feats[f"{side}_position_class_{i}"] = kind
    prior_k = map_kills
    prior_d = map_deaths
    if prior_k is None or prior_d is None:
        prior_k, prior_d = prior_map_kd(replay, round_num)
    round_k, round_d = round_kd_before(rnd.get("events") or [], t)
    emit_form_kd(
        feats,
        atk_ids=atk_ids,
        def_ids=def_ids,
        atk_slots=atk_slots,
        def_slots=def_slots,
        prior_kills=prior_k,
        prior_deaths=prior_d,
        round_kills=round_k,
        round_deaths=round_d,
    )
    if ability_clock is None:
        feats.update(empty_cd_features())
    else:
        feats.update(side_cooldown_features(atk_ids, states, ability_clock, t, "atk"))
        feats.update(side_cooldown_features(def_ids, states, ability_clock, t, "def"))
    return feats


def features_at(
    rnd: dict[str, Any],
    replay: dict[str, Any],
    t: float,
    *,
    prev_atk_rounds: int = 0,
    prev_def_rounds: int = 0,
    map_kills: dict[str, float] | None = None,
    map_deaths: dict[str, float] | None = None,
    spatial_v5: bool = False,
) -> dict[str, Any]:
    """Build indexes and extract features at t. Used by tests and one-off probes."""
    freeze = float(rnd["freezetimeEndT"])
    events = rnd.get("events") or []
    timelines = build_player_timelines(rnd, replay)
    snaps = snapshots_by_player(events)
    index = RoundIndex(events, replay, freeze, str(rnd.get("attackerTeam") or ""))
    clock = AbilityClock(events, replay, freeze)
    geom = geometry_for(replay.get("map"), replay.get("bounds"), spatial_v5=spatial_v5)
    return extract_features(
        rnd=rnd,
        replay=replay,
        timelines=timelines,
        snaps=snaps,
        index=index,
        t=t,
        prev_atk_rounds=prev_atk_rounds,
        prev_def_rounds=prev_def_rounds,
        ability_clock=clock,
        geometry=geom,
        spatial_v5=spatial_v5,
        map_kills=map_kills,
        map_deaths=map_deaths,
    )
