"""Read-only FastAPI helpers for exports/vlr/vct_2026.sqlite."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import HTTPException

ROOT = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else Path(__file__).resolve().parents[2]
)
DB_PATH = ROOT / "exports" / "vlr" / "vct_2026.sqlite"

PLAYER_STAT_COLS = [
    "game_id",
    "player_id",
    "player_name",
    "team",
    "agent",
    "kills_both",
    "kills_atk",
    "kills_def",
    "deaths_both",
    "deaths_atk",
    "deaths_def",
    "assists_both",
    "assists_atk",
    "assists_def",
    "kd_diff_both",
    "kd_diff_atk",
    "kd_diff_def",
    "acs_both",
    "acs_atk",
    "acs_def",
    "kast_both",
    "kast_atk",
    "kast_def",
    "adr_both",
    "adr_atk",
    "adr_def",
    "hs_both",
    "hs_atk",
    "hs_def",
    "fk_both",
    "fk_atk",
    "fk_def",
    "fd_both",
    "fd_atk",
    "fd_def",
    "stat_2k",
    "stat_3k",
    "stat_4k",
    "stat_5k",
    "clutch_1v1",
    "clutch_1v2",
    "clutch_1v3",
    "clutch_1v4",
    "clutch_1v5",
    "econ",
    "plants",
    "defuses",
]


def _connect() -> sqlite3.Connection | None:
    if not DB_PATH.exists():
        return None
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}


def _strip_rating(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_rating(v) for k, v in obj.items() if "rating" not in k.lower()}
    if isinstance(obj, list):
        return [_strip_rating(x) for x in obj]
    return obj


def list_events() -> list[dict[str, Any]]:
    conn = _connect()
    if conn is None:
        return []
    try:
        rows = conn.execute(
            """
            SELECT e.event_id, e.name, e.dates, e.source_url,
                   COUNT(s.vlr_match_id) AS series_count
            FROM events e
            LEFT JOIN series s ON s.event_id = e.event_id
            GROUP BY e.event_id
            ORDER BY e.event_id
            """
        ).fetchall()
        return [_strip_rating(_row_to_dict(r)) for r in rows]
    finally:
        conn.close()


def list_series(event_id: int) -> list[dict[str, Any]]:
    conn = _connect()
    if conn is None:
        return []
    try:
        event = conn.execute(
            "SELECT 1 FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if event is None:
            raise HTTPException(404, f"vlr event {event_id} not found")
        rows = conn.execute(
            """
            SELECT vlr_match_id, event_id, stage, team_a, team_b,
                   score_a, score_b, played_at, patch, veto, source_url
            FROM series
            WHERE event_id = ?
            ORDER BY played_at, vlr_match_id
            """,
            (event_id,),
        ).fetchall()
        return [_strip_rating(_row_to_dict(r)) for r in rows]
    finally:
        conn.close()


def get_series(match_id: int) -> dict[str, Any]:
    conn = _connect()
    if conn is None:
        raise HTTPException(404, "vlr database not found")
    try:
        series = conn.execute(
            """
            SELECT s.*, e.name AS event_name
            FROM series s
            JOIN events e ON e.event_id = s.event_id
            WHERE s.vlr_match_id = ?
            """,
            (match_id,),
        ).fetchone()
        if series is None:
            raise HTTPException(404, f"vlr series {match_id} not found")
        maps = conn.execute(
            """
            SELECT game_id, series_id, map_number, map_name,
                   score_a, score_b, stats_available
            FROM maps
            WHERE series_id = ?
            ORDER BY map_number
            """,
            (match_id,),
        ).fetchall()
        payload = _row_to_dict(series) or {}
        payload["maps"] = [_row_to_dict(m) for m in maps]
        return _strip_rating(payload)
    finally:
        conn.close()


def get_map(game_id: int) -> dict[str, Any]:
    conn = _connect()
    if conn is None:
        raise HTTPException(404, "vlr database not found")
    try:
        game = conn.execute(
            """
            SELECT m.*, s.team_a, s.team_b, s.vlr_match_id, s.event_id,
                   s.played_at, e.name AS event_name
            FROM maps m
            JOIN series s ON s.vlr_match_id = m.series_id
            JOIN events e ON e.event_id = s.event_id
            WHERE m.game_id = ?
            """,
            (game_id,),
        ).fetchone()
        if game is None:
            raise HTTPException(404, f"vlr map {game_id} not found")

        cols = ", ".join(PLAYER_STAT_COLS)
        players = conn.execute(
            f"SELECT {cols} FROM player_map_stats WHERE game_id = ? ORDER BY team, player_name",
            (game_id,),
        ).fetchall()
        matrix = conn.execute(
            """
            SELECT game_id, kind, killer_id, victim_id, kills
            FROM kill_matrix WHERE game_id = ?
            ORDER BY kind, killer_id, victim_id
            """,
            (game_id,),
        ).fetchall()
        econ_team = conn.execute(
            "SELECT * FROM economy_team WHERE game_id = ? ORDER BY team",
            (game_id,),
        ).fetchall()
        econ_rounds = conn.execute(
            """
            SELECT * FROM economy_rounds
            WHERE game_id = ?
            ORDER BY round_num, team
            """,
            (game_id,),
        ).fetchall()

        payload = _row_to_dict(game) or {}
        payload["players"] = [_row_to_dict(r) for r in players]
        payload["kill_matrix"] = [_row_to_dict(r) for r in matrix]
        payload["economy_team"] = [_row_to_dict(r) for r in econ_team]
        payload["economy_rounds"] = [_row_to_dict(r) for r in econ_rounds]
        return _strip_rating(payload)
    finally:
        conn.close()


def list_players(
    *,
    q: str | None = None,
    team: str | None = None,
    event_id: int | None = None,
) -> list[dict[str, Any]]:
    conn = _connect()
    if conn is None:
        return []
    try:
        sql = """
            SELECT p.player_id, p.player_name,
                   COUNT(DISTINCT p.game_id) AS maps,
                   GROUP_CONCAT(DISTINCT p.team) AS teams
            FROM player_map_stats p
            JOIN maps m ON m.game_id = p.game_id
            JOIN series s ON s.vlr_match_id = m.series_id
            WHERE 1=1
        """
        params: list[Any] = []
        if q:
            sql += " AND p.player_name LIKE ?"
            params.append(f"%{q}%")
        if team:
            sql += " AND p.team LIKE ?"
            params.append(f"%{team}%")
        if event_id is not None:
            sql += " AND s.event_id = ?"
            params.append(event_id)
        sql += " GROUP BY p.player_id, p.player_name ORDER BY p.player_name"
        rows = conn.execute(sql, params).fetchall()
        return [_strip_rating(_row_to_dict(r)) for r in rows]
    finally:
        conn.close()


def get_player(player_id: int, *, event_id: int | None = None) -> dict[str, Any]:
    conn = _connect()
    if conn is None:
        raise HTTPException(404, "vlr database not found")
    try:
        sql = f"""
            SELECT {", ".join("p." + c for c in PLAYER_STAT_COLS)},
                   m.map_name, m.map_number, m.series_id,
                   s.team_a, s.team_b, s.played_at, s.event_id,
                   e.name AS event_name
            FROM player_map_stats p
            JOIN maps m ON m.game_id = p.game_id
            JOIN series s ON s.vlr_match_id = m.series_id
            JOIN events e ON e.event_id = s.event_id
            WHERE p.player_id = ?
        """
        params: list[Any] = [player_id]
        if event_id is not None:
            sql += " AND s.event_id = ?"
            params.append(event_id)
        sql += " ORDER BY s.played_at, m.map_number"
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            raise HTTPException(404, f"vlr player {player_id} not found")
        maps = [_strip_rating(_row_to_dict(r)) for r in rows]
        return {
            "player_id": player_id,
            "player_name": maps[0]["player_name"],
            "maps": maps,
        }
    finally:
        conn.close()
