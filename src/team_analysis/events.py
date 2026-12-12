"""On-demand combat and plant evidence, independent of 1 Hz stance samples."""
from functools import lru_cache
import math
from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock
from lightgbm.players import player_teams, active_player_ids
from .stances import load_replay, _lookup, _xy, _finite, _side_members, lineup_fingerprint, _round_meta
from .metrics import filter_context
from .occupancy import geometry_payload
from .event_regions import assign_xy, region_map

def extract_events(raw, replay):
    if invalid_round_reasons(raw):
        return None
    rnd = normalize_round_clock(raw, replay)
    freeze = float(rnd["freezetimeEndT"])
    teams = player_teams(replay)
    members = sorted(active_player_ids(replay))
    alive = dict.fromkeys(members, True)
    killed = set()
    death_at = {}
    timeline = []
    for pid in members:
        for state in _lookup(rnd.get("playerStates"), pid) or []:
            if isinstance(state, dict) and isinstance(state.get("alive"), bool) and _finite(state.get("t")):
                timeline.append((float(state["t"]), 0, pid, state))
    for index, event in enumerate(rnd.get("events") or []):
        if isinstance(event, dict) and _finite(event.get("t")) and event.get("type") in {"kill", "plant", "defuse", "explode"}:
            timeline.append((float(event["t"]), 1 if event["type"] == "kill" else 2, str(index), event))
    timeline.sort(key=lambda row: (row[0], row[1]))
    end = float(rnd["durationMs"]) if _finite(rnd.get("durationMs")) else max([freeze] + [row[0] for row in timeline])
    terminal = [t for t, _, _, e in timeline if e.get("type") in {"defuse", "explode"} and t >= freeze]
    if terminal:
        end = min(end, min(terminal))
    events, seen = [], set()
    planted = False
    for t, kind, key, event in timeline:
        if t > end:
            break
        if kind == 0:
            was_alive = alive[key]
            alive[key] = event["alive"]
            if alive[key] and not was_alive:
                killed.discard(key)
                death_at.pop(key, None)
            elif not alive[key] and was_alive:
                death_at[key] = t
            continue
        if t < freeze:
            continue
        actor, target = str(event.get("actorId") or ""), str(event.get("targetId") or "")
        etype = event["type"]
        identity = (etype, t, actor, target)
        if identity in seen:
            continue
        seen.add(identity)
        if etype == "kill":
            if target not in alive or target in killed:
                continue
            # A cast ability can kill after its owner dies. Sparse death states
            # can precede the corresponding kill marker; deduplicate by life,
            # not by the current alive flag.
            if actor in alive and actor != target and teams.get(actor) in {"A", "B"} and teams.get(target) in {"A", "B"} and teams[actor] != teams[target]:
                events.append({"key": key, "kind": "kill", "t": (t-freeze)/1000, "actor_id": actor, "target_id": target,
                               "actor_side": teams[actor], "actor_xy": _xy(event.get("pos")), "target_xy": _xy(event.get("targetPos"))})
            killed.add(target)
            alive[target] = False
            death_at[target] = t
            # Any wipe ends pre-plant action. With a planted spike an attacker
            # wipe does not end a defuse/explosion round.
            wiped = [side for side in ("A", "B") if any(teams.get(p)==side for p in members) and all(p in killed for p in members if teams.get(p)==side)]
            if wiped and (not planted or rnd.get("winType") == "opponentEliminated"):
                end = min(end, t)
        elif etype == "plant" and not planted and teams.get(actor) == rnd.get("attackerTeam"):
            # A simultaneous wipe is terminal: do not count a victory plant.
            if any(not any(alive[p] for p in members if teams.get(p)==side) for side in ("A", "B")):
                continue
            planted = True
            events.append({"key": key, "kind": "plant", "t": (t-freeze)/1000, "actor_id": actor, "actor_side": teams[actor], "xy": _xy(event.get("pos"))})
    return {"events": events, "end_s": max(0, (end-freeze)/1000)}

@lru_cache(maxsize=16)
def prepared_events(map_id):
    replay = load_replay(map_id)
    if not replay:
        return None
    return {"members": {side: _side_members(replay, side) for side in ("A", "B")},
            "rounds": {int(r["roundNum"]): extract_events(r, replay) for r in replay.get("rounds", [])}}

def build_events(sample, map_name, *, loader=None, eco=None, comp=None, patch=None):
    sample = filter_context(sample, eco=eco, comp=comp, patch=patch)
    geometry = geometry_payload(map_name)
    output = {"geometry": geometry, "regions": region_map(map_name), "players": [], "lineups": [], "rounds": [], "events": [], "t_max": 0, "missing_rounds": 0}
    players, lineups = {}, {}
    for map_id, group in sample.groupby("map_id", sort=False):
        prepared = loader(str(map_id)) if loader else prepared_events(str(map_id))
        if not prepared:
            output["missing_rounds"] += len(group)
            continue
        for rec in group.itertuples(index=False):
            facts = prepared["rounds"].get(int(rec.round_num))
            if facts is None:
                output["missing_rounds"] += 1
                continue
            side = str(rec.focal_side)
            members = prepared["members"].get(side, [])
            lineup = lineup_fingerprint([(m["player_id"], m["agent"]) for m in members])
            lineups[lineup] = {"id": lineup, "player_ids": [m["player_id"] for m in members]}
            for m in members:
                players[m["player_id"]] = m
            names = {m["player_id"]: m["name"] for ms in prepared["members"].values() for m in ms}
            round_key = f"{map_id}:{rec.round_num}"
            output["rounds"].append({"key": round_key, "map_id": str(map_id), "round_num": int(rec.round_num), "lineup_id": lineup, "end_s": facts["end_s"], **_round_meta(rec)})
            output["t_max"] = max(output["t_max"], math.ceil(facts["end_s"]))
            for e in facts["events"]:
                if e["actor_side"] != side:
                    continue
                row = {**e, "id": f"{round_key}:{e['key']}", "round_key": round_key, "map_id": str(map_id), "round_num": int(rec.round_num), "lineup_id": lineup, "side": "atk" if bool(rec.is_atk) else "def", "actor_name": names.get(e["actor_id"], e["actor_id"])}
                if e["kind"] == "kill":
                    row.update(target_name=names.get(e["target_id"], e["target_id"]), actor_region=assign_xy(e["actor_xy"], geometry), target_region=assign_xy(e["target_xy"], geometry))
                else:
                    row["site"] = assign_xy(e["xy"], geometry, sites=True)
                output["events"].append(row)
    output["players"] = list(players.values())
    output["lineups"] = list(lineups.values())
    return output
