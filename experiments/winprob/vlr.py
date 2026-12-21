"""Read-only supplementary VLR history, resolved through the existing identity crosswalk."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

from src.lightgbm.history import MapResult, SideRound
from src.lightgbm.protocol import file_digest

from .data import read
from .replay import map_record


def identity_dates(crosswalk, development):
    """An offline ID match becomes usable only after its first observed development link."""
    teams, players = {}, {}
    conflicts = set(crosswalk["player_conflicts"])
    for mid, entry in crosswalk["maps"].items():
        if mid not in development or mid in crosswalk["team_order_conflicts"]:
            continue
        day = max(entry["rib_start_date"][:10], entry["vlr_played_at"][:10])
        for team in entry["rib_teams"]:
            teams[team] = min(day, teams.get(team, day))
        if mid in crosswalk["conflicting_map_players"]:
            continue
        for pid, info in entry["players"].items():
            vid = str(info["vlr_player_id"])
            if pid in conflicts or crosswalk["vlr_to_rib_players"].get(vid) != pid:
                continue
            players[pid] = min(day, players.get(pid, day))
    return teams, players


def side_history(rows, aliases, expected):
    """Infer the losing side only when winner, loser and series scores are consistent."""
    paired = defaultdict(list)
    for row in rows:
        if row["team"] not in aliases or row["won"] not in (0, 1):
            return ()
        paired[row["round_num"]].append(row)
    if len(paired) != sum(expected.values()):
        return ()
    wins = Counter()
    result = []
    for both in paired.values():
        if len(both) != 2 or sum(r["won"] for r in both) != 1:
            return ()
        win, lose = sorted(both, key=lambda r: -r["won"])
        a, b = aliases[win["team"]], aliases[lose["team"]]
        if (
            a == b
            or win["side"] not in ("atk", "def")
            or lose["side"] not in (None, "def" if win["side"] == "atk" else "atk")
        ):
            return ()
        wins[a] += 1
        atk = win["side"] == "atk"
        result.extend(
            (
                SideRound(a, "attack" if atk else "defense", True),
                SideRound(b, "defense" if atk else "attack", False),
            )
        )
    return tuple(result) if wins == Counter(expected) else ()


def duplicates(rib):
    # Allow a calendar-day discrepancy for matches spanning midnight across sources.
    seen = set()
    for rec in rib:
        for delta in (-1, 0, 1):
            day = date.fromisoformat(rec.start_date) + timedelta(days=delta)
            seen.add((str(day), *sorted([rec.team_a, rec.team_b])))
    return seen


def load_supplement(database: Path, crosswalk_path: Path, history, cutoff):
    rib = [map_record(item) for item in history]
    cw = read(crosswalk_path)
    team_day, player_day = identity_dates(cw, {rec.map_id for rec in rib})
    duplicate_days = duplicates(rib)
    matched_games = set(cw["vlr_to_rib_maps"])
    matched_games.update(str(game) for games in cw["ambiguous_maps"].values() for game in games)
    audit = Counter()
    additions = []
    aliases = cw["vlr_to_rib_teams"]
    # RIB membership, including ambiguous maps, excludes the entire corresponding VLR series.
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        duplicate_ids = {
            str(sid)
            for gid, sid in db.execute("SELECT game_id,series_id FROM maps")
            if str(gid) in matched_games
        }
        player_rows, econ = defaultdict(list), defaultdict(list)
        for row in db.execute("SELECT game_id,team,player_id,kills_both,deaths_both FROM player_map_stats"):
            player_rows[row["game_id"]].append(row)
        for row in db.execute("SELECT game_id,team,round_num,side,won FROM economy_rounds"):
            econ[row["game_id"]].append(row)
        for row in db.execute("""
            SELECT m.*, s.team_a, s.team_b, substr(s.played_at,1,10) AS day
            FROM maps m JOIN series s ON s.vlr_match_id=m.series_id
            ORDER BY s.played_at, m.series_id, m.map_number
        """):
            gid, day, sid = row["game_id"], row["day"], str(row["series_id"])
            audit["all_maps"] += 1
            if not day or day >= cutoff:
                audit["outside_history"] += 1
                continue
            if sid in duplicate_ids:
                audit["mapped_or_ambiguous_series"] += 1
                continue
            a, b = (aliases.get(row[k]) for k in ("team_a", "team_b"))
            if a not in team_day or b not in team_day or a == b:
                audit["unknown_teams"] += 1
                continue
            if (day, *sorted([a, b])) in duplicate_days:
                audit["duplicate_fixture"] += 1
                continue
            sa, sb = row["score_a"], row["score_b"]
            if sa is None or sb is None or sa == sb or not row["map_name"]:
                audit["invalid_map"] += 1
                continue
            name = row["map_name"].split()[0].lower()
            abbr = {t: set(cw["teams"][t]["vlr_abbrs"]) for t in (a, b)}
            index = {key: t for t in (a, b) for key in abbr[t] if key not in (abbr[a] & abbr[b])}
            sides = side_history(econ[gid], index, {a: sa, b: sb})
            rosters, stats, available = {a: [], b: []}, {}, {}
            for p in player_rows[gid]:
                pid = cw["vlr_to_rib_players"].get(str(p["player_id"]))
                team = index.get(p["team"])
                if (
                    not team
                    or pid not in player_day
                    or pid in available
                    or p["kills_both"] is None
                    or p["deaths_both"] is None
                ):
                    continue
                available[pid] = player_day[pid]
                stats[pid] = [p["kills_both"], p["deaths_both"], sa + sb]
                rosters[team].append(pid)
            rec = MapResult(
                f"vlr-{gid}",
                f"vlr-{sid}",
                day,
                name,
                a,
                b,
                a if sa > sb else b,
                "VCT",
                tuple(rosters[a]),
                tuple(rosters[b]),
                sides,
                "VLR",
            )
            ready = max(day, team_day[a], team_day[b])
            if ready >= cutoff:
                audit["no_timely_identity"] += 1
                continue
            additions.append(
                {
                    "result": asdict(rec),
                    "players": stats,
                    "known_after": ready,
                    "player_known_after": available,
                }
            )
            audit["accepted_maps"] += 1
            audit["maps_with_sides"] += bool(sides)
            audit["matched_player_maps"] += sum(max(ready, d) < cutoff for d in available.values())
    audit["accepted_series"] = len({item["result"]["series_id"] for item in additions})
    return additions, {
        "counts": dict(audit),
        "database_sha256": file_digest(database),
        "crosswalk_sha256": file_digest(crosswalk_path),
        "before": cutoff,
    }
