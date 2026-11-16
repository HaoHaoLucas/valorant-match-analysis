"""SQLite schema and atomic match writes for VCT 2026 VLR stats."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "exports" / "vlr" / "vct_2026.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    dates TEXT,
    source_url TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS series (
    vlr_match_id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL,
    stage TEXT,
    team_a TEXT NOT NULL,
    team_b TEXT NOT NULL,
    score_a INTEGER,
    score_b INTEGER,
    played_at TEXT,
    patch TEXT,
    veto TEXT,
    source_url TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES events(event_id)
);

CREATE TABLE IF NOT EXISTS maps (
    game_id INTEGER PRIMARY KEY,
    series_id INTEGER NOT NULL,
    map_number INTEGER NOT NULL,
    map_name TEXT,
    score_a INTEGER,
    score_b INTEGER,
    stats_available INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (series_id) REFERENCES series(vlr_match_id)
);

CREATE TABLE IF NOT EXISTS player_map_stats (
    game_id INTEGER NOT NULL,
    player_id INTEGER NOT NULL,
    player_name TEXT NOT NULL,
    team TEXT NOT NULL,
    agent TEXT,
    kills_both INTEGER, kills_atk INTEGER, kills_def INTEGER,
    deaths_both INTEGER, deaths_atk INTEGER, deaths_def INTEGER,
    assists_both INTEGER, assists_atk INTEGER, assists_def INTEGER,
    kd_diff_both INTEGER, kd_diff_atk INTEGER, kd_diff_def INTEGER,
    acs_both REAL, acs_atk REAL, acs_def REAL,
    kast_both REAL, kast_atk REAL, kast_def REAL,
    adr_both REAL, adr_atk REAL, adr_def REAL,
    hs_both REAL, hs_atk REAL, hs_def REAL,
    fk_both INTEGER, fk_atk INTEGER, fk_def INTEGER,
    fd_both INTEGER, fd_atk INTEGER, fd_def INTEGER,
    stat_2k INTEGER, stat_3k INTEGER, stat_4k INTEGER, stat_5k INTEGER,
    clutch_1v1 INTEGER, clutch_1v2 INTEGER, clutch_1v3 INTEGER,
    clutch_1v4 INTEGER, clutch_1v5 INTEGER,
    econ REAL, plants INTEGER, defuses INTEGER,
    PRIMARY KEY (game_id, player_id),
    FOREIGN KEY (game_id) REFERENCES maps(game_id)
);

CREATE TABLE IF NOT EXISTS kill_matrix (
    game_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    killer_id INTEGER NOT NULL,
    victim_id INTEGER NOT NULL,
    kills INTEGER NOT NULL,
    PRIMARY KEY (game_id, kind, killer_id, victim_id),
    FOREIGN KEY (game_id) REFERENCES maps(game_id)
);

CREATE TABLE IF NOT EXISTS economy_team (
    game_id INTEGER NOT NULL,
    team TEXT NOT NULL,
    pistol_won INTEGER,
    eco_played INTEGER, eco_won INTEGER,
    semi_eco_played INTEGER, semi_eco_won INTEGER,
    semi_buy_played INTEGER, semi_buy_won INTEGER,
    full_buy_played INTEGER, full_buy_won INTEGER,
    PRIMARY KEY (game_id, team),
    FOREIGN KEY (game_id) REFERENCES maps(game_id)
);

CREATE TABLE IF NOT EXISTS economy_rounds (
    game_id INTEGER NOT NULL,
    round_num INTEGER NOT NULL,
    team TEXT NOT NULL,
    side TEXT,
    won INTEGER NOT NULL DEFAULT 0,
    buy_type TEXT,
    loadout_value INTEGER,
    bank INTEGER,
    PRIMARY KEY (game_id, round_num, team),
    FOREIGN KEY (game_id) REFERENCES maps(game_id)
);

CREATE INDEX IF NOT EXISTS idx_series_event_played
    ON series(event_id, played_at);
CREATE INDEX IF NOT EXISTS idx_series_played
    ON series(played_at, vlr_match_id);
CREATE INDEX IF NOT EXISTS idx_maps_series
    ON maps(series_id);
CREATE INDEX IF NOT EXISTS idx_player_map_player
    ON player_map_stats(player_id);
CREATE INDEX IF NOT EXISTS idx_player_map_team
    ON player_map_stats(team);
CREATE INDEX IF NOT EXISTS idx_player_map_player_game
    ON player_map_stats(player_id, game_id);
CREATE INDEX IF NOT EXISTS idx_player_map_agent_game
    ON player_map_stats(agent, game_id);
CREATE INDEX IF NOT EXISTS idx_player_map_name
    ON player_map_stats(player_name COLLATE NOCASE, player_id);
CREATE INDEX IF NOT EXISTS idx_kill_matrix_game
    ON kill_matrix(game_id);
"""


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DEFAULT_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def series_is_stored(conn: sqlite3.Connection, vlr_match_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM series WHERE vlr_match_id = ?",
        (vlr_match_id,),
    ).fetchone()
    return row is not None


def upsert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO events (event_id, name, dates, source_url)
        VALUES (:event_id, :name, :dates, :source_url)
        ON CONFLICT(event_id) DO UPDATE SET
            name = excluded.name,
            dates = COALESCE(excluded.dates, events.dates),
            source_url = excluded.source_url
        """,
        event,
    )


def replace_match(conn: sqlite3.Connection, payload: dict[str, Any]) -> None:
    """Atomically replace one series and all dependent rows."""
    mid = int(payload["vlr_match_id"])
    game_ids = [int(m["game_id"]) for m in payload.get("maps", []) if m.get("game_id") is not None]

    with conn:
        existing = [
            int(r["game_id"])
            for r in conn.execute(
                "SELECT game_id FROM maps WHERE series_id = ?",
                (mid,),
            )
        ]
        all_games = sorted(set(existing) | set(game_ids))
        if all_games:
            placeholders = ",".join("?" * len(all_games))
            for table in (
                "kill_matrix",
                "economy_team",
                "economy_rounds",
                "player_map_stats",
            ):
                conn.execute(
                    f"DELETE FROM {table} WHERE game_id IN ({placeholders})",
                    all_games,
                )
            conn.execute(
                f"DELETE FROM maps WHERE game_id IN ({placeholders})",
                all_games,
            )
        conn.execute("DELETE FROM maps WHERE series_id = ?", (mid,))
        conn.execute("DELETE FROM series WHERE vlr_match_id = ?", (mid,))

        if payload.get("event"):
            upsert_event(conn, payload["event"])

        conn.execute(
            """
            INSERT INTO series (
                vlr_match_id, event_id, stage, team_a, team_b,
                score_a, score_b, played_at, patch, veto, source_url
            ) VALUES (
                :vlr_match_id, :event_id, :stage, :team_a, :team_b,
                :score_a, :score_b, :played_at, :patch, :veto, :source_url
            )
            """,
            {
                "vlr_match_id": mid,
                "event_id": payload["event_id"],
                "stage": payload.get("stage"),
                "team_a": payload["team_a"],
                "team_b": payload["team_b"],
                "score_a": payload.get("score_a"),
                "score_b": payload.get("score_b"),
                "played_at": payload.get("played_at"),
                "patch": payload.get("patch"),
                "veto": payload.get("veto"),
                "source_url": payload["source_url"],
            },
        )

        for m in payload.get("maps", []):
            conn.execute(
                """
                INSERT INTO maps (
                    game_id, series_id, map_number, map_name,
                    score_a, score_b, stats_available
                ) VALUES (
                    :game_id, :series_id, :map_number, :map_name,
                    :score_a, :score_b, :stats_available
                )
                """,
                {
                    "game_id": m["game_id"],
                    "series_id": mid,
                    "map_number": m["map_number"],
                    "map_name": m.get("map_name"),
                    "score_a": m.get("score_a"),
                    "score_b": m.get("score_b"),
                    "stats_available": 1 if m.get("stats_available") else 0,
                },
            )

        for row in payload.get("player_map_stats", []):
            conn.execute(
                """
                INSERT INTO player_map_stats (
                    game_id, player_id, player_name, team, agent,
                    kills_both, kills_atk, kills_def,
                    deaths_both, deaths_atk, deaths_def,
                    assists_both, assists_atk, assists_def,
                    kd_diff_both, kd_diff_atk, kd_diff_def,
                    acs_both, acs_atk, acs_def,
                    kast_both, kast_atk, kast_def,
                    adr_both, adr_atk, adr_def,
                    hs_both, hs_atk, hs_def,
                    fk_both, fk_atk, fk_def,
                    fd_both, fd_atk, fd_def,
                    stat_2k, stat_3k, stat_4k, stat_5k,
                    clutch_1v1, clutch_1v2, clutch_1v3, clutch_1v4, clutch_1v5,
                    econ, plants, defuses
                ) VALUES (
                    :game_id, :player_id, :player_name, :team, :agent,
                    :kills_both, :kills_atk, :kills_def,
                    :deaths_both, :deaths_atk, :deaths_def,
                    :assists_both, :assists_atk, :assists_def,
                    :kd_diff_both, :kd_diff_atk, :kd_diff_def,
                    :acs_both, :acs_atk, :acs_def,
                    :kast_both, :kast_atk, :kast_def,
                    :adr_both, :adr_atk, :adr_def,
                    :hs_both, :hs_atk, :hs_def,
                    :fk_both, :fk_atk, :fk_def,
                    :fd_both, :fd_atk, :fd_def,
                    :stat_2k, :stat_3k, :stat_4k, :stat_5k,
                    :clutch_1v1, :clutch_1v2, :clutch_1v3, :clutch_1v4, :clutch_1v5,
                    :econ, :plants, :defuses
                )
                """,
                row,
            )

        for row in payload.get("kill_matrix", []):
            conn.execute(
                """
                INSERT INTO kill_matrix (game_id, kind, killer_id, victim_id, kills)
                VALUES (:game_id, :kind, :killer_id, :victim_id, :kills)
                ON CONFLICT(game_id, kind, killer_id, victim_id) DO UPDATE SET
                    kills = excluded.kills
                """,
                row,
            )

        for row in payload.get("economy_team", []):
            conn.execute(
                """
                INSERT INTO economy_team (
                    game_id, team, pistol_won,
                    eco_played, eco_won,
                    semi_eco_played, semi_eco_won,
                    semi_buy_played, semi_buy_won,
                    full_buy_played, full_buy_won
                ) VALUES (
                    :game_id, :team, :pistol_won,
                    :eco_played, :eco_won,
                    :semi_eco_played, :semi_eco_won,
                    :semi_buy_played, :semi_buy_won,
                    :full_buy_played, :full_buy_won
                )
                """,
                row,
            )

        for row in payload.get("economy_rounds", []):
            conn.execute(
                """
                INSERT INTO economy_rounds (
                    game_id, round_num, team, side, won,
                    buy_type, loadout_value, bank
                ) VALUES (
                    :game_id, :round_num, :team, :side, :won,
                    :buy_type, :loadout_value, :bank
                )
                """,
                row,
            )
