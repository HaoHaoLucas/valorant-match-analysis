import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timezone
from itertools import permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

from .veto import map_key
from .store import database, output_dir


def normal(value):
    return "".join(c for c in value.casefold() if c.isalnum())


def aliases(name):
    return {normal(token.strip()) for token in re.split(r"[()]", name) if token.strip()}


def contradicts_team_aliases(rib_teams, vlr_teams, abbrs):
    """Check stat-group labels against team names in the proposed RIB A/B order."""
    team_a, team_b = (aliases(rib) | aliases(vlr) for rib, vlr in zip(rib_teams, vlr_teams))
    return normal(abbrs[0]) in (team_b - team_a) or normal(abbrs[1]) in (team_a - team_b)


def catalog(root):
    directory = root / "exports/vct_2026"
    with (directory / "catalog.jsonl").open(encoding="utf8") as source:
        return {
            row["map_id"]: row
            for line in source
            if line.strip() and (row := json.loads(line))
        }


def replays(root, rows, skipped):
    try:
        from orjson import loads
    except ImportError:
        loads = json.loads
    for key, row in rows.items():
        path = root / "exports/vct_2026" / row.get("rel_path", "")
        if not path.is_file():
            path = root / row.get("details_file", "")
        try:
            replay = loads(path.read_bytes())["replayData"]
            if not isinstance(replay, dict):
                raise ValueError("missing replayData")
        except (OSError, KeyError, ValueError) as exc:
            skipped[key] = type(exc).__name__
            continue
        yield row, path, replay


def agent_key(value):
    # The two feeds spell the same locked agent KAY/O and kayo.
    key = value.strip().lower()
    return "kayo" if key == "kay/o" else key


def candidates(row, replay, games, stats, conflicts=None):
    scores = Counter(r.get("winner") for r in replay["rounds"])
    roster = replay["roster"]
    locked = [
        {
            p: agent_key(a)
            for p, a in replay["agents"].items()
            if roster[p]["team"] == side
        }
        for side in ("A", "B")
    ]
    found = []
    if row.get("tier") == "VCL" or any(len(set(team.values())) != 5 for team in locked):
        return found
    for game in games:
        if (
            not game["played_at"]
            or abs(
                (
                    date.fromisoformat(game["played_at"][:10])
                    - date.fromisoformat(row["start_date"][:10])
                ).days
            )
            > 3
        ):
            continue
        groups = stats[game["game_id"]]
        if len(groups) != 2:
            continue
        for order in permutations(("a", "b")):
            if [scores["A"], scores["B"]] != [game["score_" + s] for s in order]:
                continue
            names = [game["team_" + s] for s in order]
            for abbrs in permutations(groups):
                if any(
                    len(team) != 5
                    or sorted(team.values())
                    != sorted(agent_key(p["agent"]) for p in groups[ab])
                    for team, ab in zip(locked, abbrs)
                ):
                    continue
                players = {}
                for team, ab in zip(locked, abbrs):
                    by_agent = {agent_key(p["agent"]): p for p in groups[ab]}
                    for pid, agent in team.items():
                        p = by_agent[agent]
                        players[pid] = dict(
                            vlr_player_id=p["player_id"],
                            vlr_name=p["player_name"],
                            rib_name=roster[pid]["name"],
                        )
                name_match = all(
                    aliases(rib) & (aliases(vlr) | {normal(ab)})
                    for rib, vlr, ab in zip(row["teams"], names, abbrs)
                )
                if not name_match:
                    if conflicts is not None and all(aliases(r) & aliases(v) for r,v in zip(row["teams"], reversed(names))):
                        conflicts[row["map_id"]] = dict(game_id=game["game_id"],catalog_teams=row["teams"],score_aligned_teams=names)
                    continue
                if contradicts_team_aliases(row["teams"], names, abbrs):
                    continue
                ids = {p["vlr_player_id"] for p in players.values()}
                if None in ids or len(ids) != 10:
                    continue
                found.append(
                    (
                        name_match,
                        dict(
                            rib_map_id=row["map_id"],
                            rib_series_id=row["series_id"],
                            game_id=game["game_id"],
                            vlr_match_id=game["series_id"],
                            patch=(game["patch"] or "").strip(),
                            map_name=row.get("map_name"),
                            map_number=row.get("map_number"),
                            rib_start_date=row["start_date"],
                            vlr_played_at=game["played_at"],
                            score=[scores["A"], scores["B"]],
                            vlr_orientation=order,
                            locked_agents=[sorted(team.values()) for team in locked],
                            veto=game["veto"] or "",
                            rib_teams=row["teams"],
                            vlr_teams=names,
                            vlr_abbrs=abbrs,
                            players=players,
                        ),
                    )
                )
    if len(found) > 1 and any(flag for flag, _ in found):
        found = [(flag, m) for flag, m in found if flag]
    return [m for _, m in found]


def aggregate(maps):
    by_rib, by_vlr = defaultdict(set), defaultdict(set)
    players, links = {}, defaultdict(list)
    for m in maps.values():
        for pid, p in m["players"].items():
            vid = str(p["vlr_player_id"])
            by_rib[pid].add(vid)
            by_vlr[vid].add(pid)
        for rib, vlr, ab in zip(m["rib_teams"], m["vlr_teams"], m["vlr_abbrs"]):
            links[rib].append((vlr, ab))
    conflicts = {
        pid: sorted(ids)
        for pid, ids in by_rib.items()
        if len(ids) != 1 or any(len(by_vlr[v]) != 1 for v in ids)
    }
    conflicting_map_players = {}
    for map_id, m in maps.items():
        for pid in list(m["players"]):
            if pid in conflicts:
                conflicting_map_players.setdefault(map_id, {})[pid] = m["players"].pop(pid)
                continue
            players.setdefault(pid, {**m["players"][pid], "matched_maps": 0})[
                "matched_maps"
            ] += 1
    teams = {
        rib: dict(
            vlr_team_name=rows[0][0],
            vlr_abbrs=sorted({ab for _, ab in rows}),
            matched_maps=len(rows),
        )
        for rib, rows in links.items()
        if len({v for v, _ in rows}) == 1
    }
    reverse = defaultdict(list)
    for rib, info in teams.items():
        reverse[info["vlr_team_name"]].append(rib)
    return dict(
        players=players,
        player_conflicts=conflicts,
        conflicting_map_players=conflicting_map_players,
        teams=teams,
        vlr_to_rib_players={str(p["vlr_player_id"]): pid for pid, p in players.items()},
        vlr_to_rib_teams={v: r[0] for v, r in reverse.items() if len(r) == 1},
    )


def build(root, out):
    out = output_dir("crosswalk", root, out)
    rows = catalog(root)
    stats, games = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    with closing(database(root)) as conn:
        for p in conn.execute(
            "select game_id,player_id,player_name,team,agent from player_map_stats where agent is not null"
        ):
            stats[p["game_id"]][p["team"]].append(p)
        for g in conn.execute("""select m.*,s.team_a,s.team_b,s.played_at,s.patch,s.veto from maps m
                                 join series s on m.series_id=s.vlr_match_id"""):
            games[(map_key(g["map_name"]), g["map_number"])].append(g)
    maps, ambiguous, skipped, pending = {}, {}, {}, {}
    team_order_conflicts = {}
    for row, _, replay in replays(root, rows, skipped):
        key = row["map_id"]
        result = candidates(
            row, replay, games[map_key(row["map_name"]), row["map_number"]], stats, team_order_conflicts
        )
        if len(result) == 1:
            maps[key] = result[0]
        elif result:
            pending[key] = result
    # Resolve mirrored agent compositions using abbreviations independently observed
    # on structurally unique maps. Never resolve ties using iteration order.
    known = defaultdict(set)
    for m in maps.values():
        for vlr, abbr in zip(m["vlr_teams"], m["vlr_abbrs"]):
            known[vlr].add(abbr)
    for key, options in pending.items():
        aligned = [
            m
            for m in options
            if all(
                abbr in known[vlr]
                and bool(aliases(rib) & (aliases(vlr) | {normal(abbr)}))
                for rib, vlr, abbr in zip(
                    m["rib_teams"], m["vlr_teams"], m["vlr_abbrs"]
                )
            )
        ]
        if len(aligned) == 1:
            maps[key] = aligned[0]
        else:
            ambiguous[key] = sorted({m["game_id"] for m in options})
    team_order_conflicts = {k:v for k,v in team_order_conflicts.items() if k not in maps}
    ambiguous.update({k:[v["game_id"]] for k,v in team_order_conflicts.items()})
    counts = Counter(m["game_id"] for m in maps.values())
    for key in list(maps):
        if counts[maps[key]["game_id"]] > 1:
            ambiguous[key] = [maps.pop(key)["game_id"]]
    identities = aggregate(maps)
    result = dict(
        built_at=datetime.now(timezone.utc).isoformat(),
        maps=maps,
        ambiguous_maps=ambiguous,
        team_order_conflicts=team_order_conflicts,
        vlr_to_rib_maps={str(m["game_id"]): k for k, m in maps.items()},
        **identities,
    )
    result["summary"] = dict(
        catalog_maps=len(rows),
        maps_read=len(rows) - len(skipped),
        skipped=skipped,
        matched_maps=len(maps),
        ambiguous_maps=len(ambiguous),
        players=len(result["players"]),
    )
    out.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=out, delete=False, encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True)
    Path(f.name).replace(out / "vlr_rib_crosswalk.json")
    return result["summary"]
