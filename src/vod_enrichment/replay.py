"""Read-only replay context. Never treat ability charges as ultimate points."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

from .discovery import read_catalog

REPO = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else Path(__file__).resolve().parents[2]
)
from .smoke_registry import RULES as SMOKE_RULES

SMOKES = set(SMOKE_RULES)
WALLS = {"toxic-screen", "high-tide", "cascade", "blaze", "fast-lane", "cosmic-divide", "contingency"}


@lru_cache(maxsize=4)
def _read(path: str, stamp: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["replayData"]


def load_replay(map_id: str, repo: Path = REPO) -> tuple[dict, dict]:
    row = next((r for r in read_catalog(repo) if r["map_id"] == map_id), None)
    if row is None:
        raise FileNotFoundError("Map not in replay catalog")
    root = (repo / "exports/vct_2026").resolve()
    path = (root / row["rel_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Replay path outside dataset")
    return row, _read(str(path), path.stat().st_mtime_ns)


def context(map_id: str, round_num: int, repo: Path = REPO) -> dict:
    row, replay = load_replay(map_id, repo)
    rnd = next((r for r in replay["rounds"] if r["roundNum"] == round_num), None)
    if rnd is None:
        raise FileNotFoundError("Round not in replay")
    freeze = float(rnd["freezetimeEndT"])
    end = max(0, float(rnd["durationMs"]) - freeze)
    players = [{"player_id": str(pid), "name": p["name"], "team": p["team"],
                "team_name": row["teams"][0 if p["team"] == "A" else 1],
                "agent": replay["agents"].get(str(pid))} for pid, p in replay["roster"].items()]
    alive = {p["player_id"]: True for p in players}
    timeline = []
    for pid, states in rnd.get("playerStates", {}).items():
        for st in states:
            if isinstance(st.get("alive"), bool):
                timeline.append((float(st["t"]) - freeze, 0, str(pid), st["alive"]))
    casts = []
    ability_agents = {}
    ability_casts = []
    for raw_round in replay['rounds']:
        for event in raw_round.get('events', []):
            if event['type'] == 'ability' and event.get('ability'):
                agent = replay['agents'].get(str(event['actorId']))
                if agent:
                    ability_agents.setdefault(event['ability'], set()).add(agent)
    for index, ev in enumerate(rnd.get("events", [])):
        t = float(ev["t"]) - freeze
        if ev["type"] == "kill":
            timeline.append((t, 1, str(ev["targetId"]), False))
        elif ev["type"] == "snapshot":
            timeline.append((t, 2, str(ev["actorId"]), ev["pos"]))
        elif ev["type"] == "ability" and ev.get("ability"):
            ability = ev["ability"]
            actor = str(ev["actorId"])
            record = {"id": f"{map_id}-r{round_num}-e{index}", "action_ms": t,
                      "player_id": actor, "ability_id": ability, "cast_pos_rib": ev.get('pos'),
                      "family": "smoke" if ability in SMOKES else "wall" if ability in WALLS else "other"}
            ability_casts.append(record)
            if ability in SMOKES | WALLS:
                casts.append({"id": record["id"], "action_ms": t,
                              "player_id": actor, "ability_id": ability,
                              "category": record["family"], "cast_pos_rib": ev.get('pos')})
    positions, last = [], {}
    life_states = [{"action_ms": 0, "player_id": pid, "alive": True} for pid in alive]
    for t, kind, pid, value in sorted(timeline, key=lambda item: (item[0], item[1])):
        if pid not in alive:
            continue
        if kind < 2:
            if alive[pid] != value:
                if pid in last:
                    previous = positions[last.pop(pid)]
                    previous["valid_until_ms"] = min(previous["valid_until_ms"], t)
                alive[pid] = value
                life_states.append({"action_ms": max(0, t), "player_id": pid, "alive": value})
        elif alive[pid] and t <= end and all(math.isfinite(float(value[k])) for k in ("x", "y")):
            if pid in last:
                previous = positions[last[pid]]
                previous["valid_until_ms"] = min(previous["valid_until_ms"], t)
            last[pid] = len(positions)
            positions.append({"player_id": pid, "action_ms": t, "valid_until_ms": min(end, t + 2000),
                              "x": float(value["x"]), "y": float(value["y"])})
    positions = [p for p in positions if p["valid_until_ms"] > max(0, p["action_ms"])]
    return {"map_id": map_id, "round_num": round_num, "map_name": replay["map"], "players": players,
            "geometry": {"map_name": replay["map"], "bounds": replay["bounds"], "sites": [], "atk_spawn": None, "def_spawn": None},
            "action_end_ms": end, "attacker_team": rnd["attackerTeam"], "positions": positions,
            "life_states": life_states, "casts": casts, "ability_casts": ability_casts,
            "ability_agents": {k: sorted(v) for k, v in ability_agents.items()}}
