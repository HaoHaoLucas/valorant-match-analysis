from math import isfinite
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from .analytics_inputs import dates, stamp, read_database, MAX_INT
from fastapi import APIRouter, HTTPException, Query
from crosswalk.build import aliases, normal
from crosswalk.store import data_root, export_dir, load
from crosswalk.veto import map_key, steps
from .team_analysis import load_rounds, ensure_fresh

router = APIRouter()


def team_aliases(conn, data):
    names = defaultdict(set)
    for a, b in conn.execute("select distinct team_a, team_b from series"):
        for team in (a, b):
            if team:
                names[team].update(aliases(team))
    for link in data.get("maps", {}).values():
        for rib, vlr, ab in zip(
            link["rib_teams"], link["vlr_teams"], link["vlr_abbrs"]
        ):
            names[vlr].update(aliases(rib) | {normal(ab)})
    # For VLR-only series, bind observed abbreviations by exact initials or token.
    pairs = defaultdict(set)
    query = """select distinct s.team_a,s.team_b,p.game_id,p.team from series s join maps m
               on m.series_id=s.vlr_match_id join player_map_stats p on p.game_id=m.game_id"""
    for a, b, gid, ab in conn.execute(query):
        if not (a and b and ab):
            continue
        token = normal(ab)
        pairs[a, b, gid].add(token)
        matches = [
            t
            for t in (a, b)
            if token in names[t]
            or token
            in {normal(w) for w in t.split()}
            | {"".join(w[0].lower() for w in t.split())}
        ]
        if len(matches) == 1:
            names[matches[0]].add(token)
    for (a, b, _), tokens in pairs.items():
        if len(tokens) == 2:
            for own, other in ((a, b), (b, a)):
                known = names[other] & tokens
                if len(known) == 1 and not names[own] & known:
                    names[own].update(tokens - known)
    return names


@lru_cache(maxsize=4)
def cached_aliases(revision):
    with read_database() as conn:
        return team_aliases(conn,load())


def alias_index():
    path = data_root() / "exports/vlr/vct_2026.sqlite"
    return cached_aliases((stamp(path),stamp(Path(str(path)+"-wal"),False),
                           stamp(export_dir("crosswalk")/"vlr_rib_crosswalk.json",False)))


def resolve(team, names):
    matches = [t for t, tokens in names.items() if normal(team) in tokens]
    if not matches:
        raise HTTPException(404, "Unknown team")
    common = set.intersection(*(aliases(name) for name in matches))
    if not common:
        raise HTTPException(409, "Ambiguous team")
    return sorted(name for name in names if common & aliases(name))


def map_counts(name):
    fields = "first_bans second_bans total_bans picks pick_wins pick_losses opp_picks opp_pick_wins opp_pick_losses deciders decider_wins decider_losses played wins losses"
    return {"map_name": name, **dict.fromkeys(fields.split(), 0)}


@router.get("/api/teams/{team}/veto")
def veto(
    team: str,
    event_id: int | None = Query(None,ge=1,le=MAX_INT),
    patch: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    last_n_series: int | None = Query(None, ge=1,le=MAX_INT),
):
    dates(date_from,date_to)
    return veto_payload(team,event_id,patch,date_from,date_to,last_n_series,alias_index())


def veto_payload(team,event_id,patch,date_from,date_to,last_n_series,names):
    with read_database() as conn:
        data = load()
        if not any(normal(team) in tokens for tokens in names.values()):
            ensure_fresh()
            rounds = load_rounds()
            if not rounds.empty and team in set(rounds.team_a) | set(rounds.team_b):
                return dict(
                    team=team,
                    series_count=0,
                    maps_played=0,
                    per_map=[],
                    recent_series=[],
                )
        variants = resolve(team, names)
        team = next(
            (name for name in variants if name in data.get("vlr_to_rib_teams", {})),
            variants[0],
        )
        slots = ",".join("?" for _ in variants)
        params = variants + variants
        where = [f"(s.team_a in ({slots}) or s.team_b in ({slots}))"]
        for clause, value in (
            ("s.event_id=?", event_id),
            ("s.patch=?", patch),
            ("date(s.played_at)>=?", date_from),
            ("date(s.played_at)<=?", date_to),
        ):
            if value is not None:
                where.append(clause)
                params.append(value)
        query = """select s.*,e.name event_name from series s join events e using(event_id) where """
        series = conn.execute(
            query
            + " and ".join(where)
            + " order by played_at desc, vlr_match_id desc limit ?",
            [*params, last_n_series or -1],
        )
        pools, recent = {}, []
        series_ids = {
            m["vlr_match_id"]: m["rib_series_id"] for m in data.get("maps", {}).values()
        }
        for s in series:
            own = "a" if s["team_a"] in variants else "b"
            other = "b" if own == "a" else "a"
            opponent = s["team_" + other]
            actions = steps(s["veto"])
            bans = 0
            picks = {}
            for step in actions:
                name = step["map_name"]
                token = normal(step["team"])
                focal = token in names[s["team_" + own]]
                opp = token in names[opponent]
                action = step["action"]
                if action == "decider":
                    step["side"] = "decider"
                elif focal and not opp:
                    step["side"] = "self"
                elif opp and not focal:
                    step["side"] = "opp"
                else:
                    step["side"] = "unknown"
                if action != "decider" and focal == opp:
                    continue
                counts = pools.setdefault(name, map_counts(name))
                if action == "ban" and focal:
                    counts["total_bans"] += 1
                    if bans < 2:
                        counts[("first_bans", "second_bans")[bans]] += 1
                    bans += 1
                if action == "pick":
                    picks[name] = "pick" if focal else "opp_pick"
                    counts["picks" if focal else "opp_picks"] += 1
                elif action == "decider":
                    picks[name] = "decider"
            for m in conn.execute(
                "select * from maps where series_id=?", (s["vlr_match_id"],)
            ):
                if (
                    not all(isinstance(m[k],(int,float)) and isfinite(m[k]) for k in ("score_a","score_b"))
                    or m["score_a"] == m["score_b"]
                ):
                    continue
                name = map_key(m["map_name"])
                counts = pools.setdefault(name, map_counts(name))
                won = m["score_" + own] > m["score_" + other]
                result = "wins" if won else "losses"
                counts["played"] += 1
                counts[result] += 1
                if name in picks:
                    counts[picks[name] + "_" + result] += 1
                    counts["deciders"] += int(picks[name] == "decider")
            sf, sa = (v if isinstance(v,(float,int)) and isfinite(v) else None for v in (s["score_"+own],s["score_"+other]))
            recent.append(
                dict(
                    vlr_match_id=s["vlr_match_id"],
                    rib_series_id=series_ids.get(s["vlr_match_id"]),
                    event_name=s["event_name"],
                    stage=s["stage"],
                    played_at=s["played_at"],
                    patch=s["patch"] or "",
                    opponent=opponent,
                    score_for=sf,
                    score_against=sa,
                    won=sf > sa if None not in (sf, sa) else None,
                    veto_steps=actions,
                )
            )
    for counts in pools.values():
        counts["wr"] = counts["wins"] / counts["played"] if counts["played"] else None
    return dict(
        team=team,
        vlr_team_names=variants,
        series_count=len(recent),
        maps_played=sum(m["played"] for m in pools.values()),
        per_map=[pools[k] for k in sorted(pools)],
        recent_series=recent,
    )
