"""Economy, composition and event-level context for one normalized replay round."""

from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
import json
from math import dist, nan, isfinite
from typing import NamedTuple

from lightgbm.map_geometry import geometry_for
from .minimap import rib_to_plot

ROLES = (
    ("双决斗", "jett raze neon yoru reyna phoenix iso waylay".split()),
    ("双哨", "sage killjoy cypher deadlock chamber vyse veto".split()),
    ("双控", "brimstone omen astra viper harbor clove miks".split()),
    ("双先锋", "sova fade gekko breach skye kayo kay/o tejo".split()),
)


def buy_tier(value, number):
    if number in (1, 13):
        return "pistol"
    if value < 5000:
        return "eco"
    if value < 10000:
        return "semi_eco"
    return "semi_buy" if value < 20000 else "full_buy"


def nearest(samples, t):
    i = bisect_left(samples, (t,))
    window = samples[max(0, i - 1) : i + 1]
    if window:
        time, xy = min(window, key=lambda s: abs(s[0] - t))
        if abs(time - t) <= 1500:
            return xy


def _life_states(rnd, kills):
    death_times = defaultdict(set)
    for event in kills:
        death_times[str(event.get("targetId"))].add(event["t"])
    states = []
    for pid, rows in rnd.get("playerStates", {}).items():
        observations = sorted(
            (s for s in rows if isinstance(s.get("alive"), bool) and "t" in s),
            key=lambda s: s["t"],
        )
        for alive, group in groupby(observations, key=lambda s: s["alive"]):
            times = [s["t"] for s in group]
            if not alive:
                # Some RIB state streams flip early and repeat False on the
                # victim's kill event. Use the event clock for that death.
                at = next((t for t in times if t in death_times[pid]), times[0])
                states.append((at, pid, False))
            else:
                states.extend((t, pid, True) for t in times)
    return sorted(states, key=lambda row: row[0])


class KillObservation(NamedTuple):
    event: dict
    dead: frozenset[str]
    killed_this_life: frozenset[str]
    credited: bool
    actor_life: int
    victim_life: int


def validated_kills(rnd, replay, events):
    """Yield one observation per victim life. A corroborated death can outlive its killer."""
    active = set(replay.get("agents", {}))
    kills = [
        event for event in events
        if event.get("type") == "kill"
        and event.get("t", -1) >= rnd["freezetimeEndT"]
        and str(event.get("actorId")) in active
        and str(event.get("targetId")) in active
    ]
    states = _life_states(rnd, kills)
    cursor = 0
    dead = {}
    recorded = set()
    lives = Counter()
    for event in kills:
        t = event["t"]
        while cursor < len(states) and states[cursor][0] <= t:
            at, pid, alive = states[cursor]
            if alive:
                if pid in dead and dead[pid] != at:
                    lives[pid] += 1
                    dead.pop(pid, None)
                    recorded.discard(pid)
            else:
                dead.setdefault(pid, at)
            cursor += 1
        actor, victim = str(event.get("actorId")), str(event.get("targetId"))
        if victim in recorded:
            continue
        if dead.get(victim, t) < t:
            continue
        # A state-only death can precede the actor's final credited kill.
        # Require a matching victim death observation to accept that event.
        credited = actor not in recorded
        if (not credited or dead.get(actor, t) < t) and dead.get(victim) != t:
            continue
        recorded.add(victim)
        dead[victim] = t
        yield KillObservation(event, frozenset(dead), frozenset(recorded), credited, lives[actor], lives[victim])


def deep_facts(rnd, replay, events, teams, plant_xy, timeline):
    freeze = rnd["freezetimeEndT"]
    number = rnd["roundNum"]
    name = replay.get("map", "")
    bounds = replay.get("bounds")
    geom = geometry_for(name, bounds)
    site = ""
    if plant_xy and geom.sites:
        site = min(
            zip(geom.sites, geom.site_labels), key=lambda s: dist(s[0], plant_xy)
        )[1]
    snaps = defaultdict(list)
    casts = Counter()
    contact = float("inf")
    for e in events:
        t = e.get("t")
        if t is None:
            continue
        pid = str(e.get("actorId"))
        if e["type"] == "snapshot" and e.get("pos") and bounds:
            pos = e["pos"]
            if not all(isinstance(v,(int,float)) and isfinite(v) for v in (pos.get("x"),pos.get("y"))):
                continue
            snaps[pid].append((t, (pos["x"], pos["y"])))
        if t < freeze:
            continue
        if e["type"] in ("kill", "damage"):
            contact = min(contact, t)
        if e["type"] == "ability" and t <= freeze + 20000:
            casts[teams.get(pid)] += 1
    result = dict(
        plant_site=site,
        first_kill_traded=0,
        first_kill_weapon="",
        first_death_player="",
        first_death_side="",
    )
    roster = replay.get("roster") or {}

    def roster_name(pid: str) -> str:
        info = roster.get(pid)
        if not isinstance(info, dict) and pid.isdigit():
            info = roster.get(int(pid))
        return str(info.get("name") or pid) if isinstance(info, dict) else pid

    deaths, traded, distances = Counter(), Counter(), defaultdict(list)
    trade_events: dict[str, list[dict]] = {"A": [], "B": []}
    for i, observation in enumerate(timeline):
        event = observation.event
        t, actor, victim = event["t"], str(event["actorId"]), str(event["targetId"])
        dead = observation.dead
        side = teams.get(victim)
        deaths[side] += 1
        enemy_kill = observation.credited and side is not None and side != teams.get(actor)
        killer_death = next((later for later in timeline[i + 1:]
                             if str(later.event["targetId"]) == actor), None)
        refrag = (
            enemy_kill and killer_death is not None and killer_death.credited
            and killer_death.victim_life == observation.actor_life
            and killer_death.event["t"] - t <= 4000
            and str(killer_death.event["actorId"]) != victim
            and teams.get(str(killer_death.event["actorId"])) == side
        )
        traded[side] += int(refrag)
        is_opening = bool(enemy_kill and not result["first_death_player"])
        if is_opening:
            result.update(
                first_kill_traded=int(refrag),
                first_kill_weapon=event.get("weapon") or "",
                first_death_player=victim,
                first_death_side=side or "",
            )
        if side in ("A", "B"):
            trader_id = str(killer_death.event["actorId"]) if refrag and killer_death is not None else ""
            trade_events[side].append(
                {
                    "action_ms": int(round(t - freeze)),
                    "victim_id": victim,
                    "victim_name": roster_name(victim),
                    "killer_id": actor,
                    "killer_name": roster_name(actor),
                    "traded": bool(refrag),
                    "trader_id": trader_id,
                    "trader_name": roster_name(trader_id) if trader_id else "",
                    "trade_action_ms": int(round(killer_death.event["t"] - freeze))
                    if refrag and killer_death is not None
                    else None,
                    "opening": is_opening,
                }
            )
        victim_xy = nearest(snaps[victim], t)
        if victim_xy:
            origin = rib_to_plot(*victim_xy, bounds, name)
            allies = [
                rib_to_plot(*xy, bounds, name)
                for pid in replay.get("agents", {})
                if teams.get(pid) == side
                and pid not in dead
                and (xy := nearest(snaps[pid], t))
            ]
            if allies:
                distances[side].append(
                    min(100, min(dist(origin, ally) for ally in allies))
                )
    for side in ("A", "B"):
        players = [pid for pid in replay.get("agents", {}) if teams.get(pid) == side]
        comp = sorted(replay["agents"][p].lower() for p in players)
        values = []
        for pid in players:
            states = [
                s
                for s in rnd.get("playerStates", {}).get(pid, [])
                if isinstance(s.get("loadoutValue"),(int,float)) and isfinite(s["loadoutValue"]) and s["loadoutValue"] >= 0
            ]
            prior = [s for s in states if s["t"] <= freeze and s["t"] < contact]
            state = (
                max(reversed(prior), key=lambda s: s["t"])
                if prior
                else min(
                    (s for s in states if freeze < s["t"] < contact),
                    key=lambda s: s["t"],
                    default={},
                )
            )
            if state:
                values.append(state["loadoutValue"])
        loadout = sum(values) if len(values)==5 else None
        fields = dict(
            loadout=loadout,
            buy_tier=buy_tier(loadout, number) if loadout is not None else "",
            comp=",".join(comp),
            archetype=next(
                (
                    label
                    for label, agents in ROLES
                    if sum(a in agents for a in comp) >= 2
                ),
                "标准",
            ),
            deaths=deaths[side],
            traded_deaths=traded[side],
            untraded_deaths=deaths[side] - traded[side],
            trade_events=json.dumps(trade_events[side], ensure_ascii=False, separators=(",", ":")),
            early_casts=casts[side],
            death_ally_dist_n=len(distances[side]),
            avg_death_ally_dist=sum(distances[side]) / len(distances[side])
            if distances[side]
            else nan,
        )
        result.update({f"{key}_{side.lower()}": value for key, value in fields.items()})
    return result
