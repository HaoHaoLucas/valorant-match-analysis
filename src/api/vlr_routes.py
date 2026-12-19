"""Indexed, bounded player-stat queries over the independently harvested VLR DB.

No replay JSON or parquet is read on this request path. Cache entries are immutable
JSON bytes, scoped to the database and WAL revision, and coalesced for simultaneous
requests. Every cache miss has its own read-only SQLite transaction.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import Event, Lock
from time import monotonic
from typing import Any, Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from . import vlr_stats

router = APIRouter(prefix="/api/vlr", tags=["VLR player statistics"])
CACHE_MAX_ENTRIES = 256
CACHE_MAX_BYTES = 32 * 1024 * 1024
CACHE_TTL = 60.0
_cache: OrderedDict[tuple, tuple[float, bytes, str]] = OrderedDict()
_cache_size = 0
_inflight: dict[tuple, Event] = {}
_cache_lock = Lock()


@dataclass(frozen=True)
class Filters:
    event_id: int | None = None
    date_from: str | None = None
    date_to: str | None = None
    team: str | None = None
    agent: str | None = None


def parse_filters(
    event_id: int | None = Query(None, ge=1),
    date_from: date | None = None,
    date_to: date | None = None,
    team: str | None = Query(None, max_length=100),
    agent: str | None = Query(None, max_length=50),
) -> Filters:
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "date_from must not be later than date_to")
    return Filters(event_id, date_from.isoformat() if date_from else None,
                   date_to.isoformat() if date_to else None,
                   team.strip() or None if team else None,
                   agent.strip().lower() or None if agent else None)


def database_revision() -> tuple:
    path = Path(vlr_stats.DB_PATH).resolve()
    parts: list[Any] = [str(path)]
    for candidate in (path, Path(str(path) + "-wal")):
        try:
            st = candidate.stat()
            parts.extend((st.st_mtime_ns, st.st_size, st.st_ino))
        except FileNotFoundError:
            parts.extend((0, 0, 0))
    return tuple(parts)


@contextmanager
def _connection():
    path = Path(vlr_stats.DB_PATH).resolve()
    if not path.exists():
        raise HTTPException(503, "VLR statistics database is not available")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2,
                           isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 2000")
        conn.execute("PRAGMA cache_size = -2048")
        conn.execute("PRAGMA mmap_size = 268435456")
        conn.execute("BEGIN")
        yield conn
    except sqlite3.OperationalError as exc:
        raise HTTPException(503, "VLR statistics are temporarily unavailable") from exc
    finally:
        conn.close()


def clear_cache() -> None:
    global _cache_size
    with _cache_lock:
        _cache.clear()
        _cache_size = 0


def _cached_json(key: tuple, build: Callable[[], dict]) -> tuple[bytes, str]:
    global _cache_size
    key = (database_revision(), *key)
    while True:
        with _cache_lock:
            entry = _cache.get(key)
            if entry and monotonic() - entry[0] < CACHE_TTL:
                _cache.move_to_end(key)
                return entry[1], entry[2]
            pending = _inflight.get(key)
            if pending is None:
                pending = Event()
                _inflight[key] = pending
                break
        # A failed first request also releases waiters, which may retry normally.
        if not pending.wait(timeout=10):
            raise HTTPException(503, "Player statistics query timed out")
    try:
        body = json.dumps(build(), ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
        etag = '"' + hashlib.sha256(body).hexdigest()[:24] + '"'
        with _cache_lock:
            old = _cache.pop(key, None)
            if old:
                _cache_size -= len(old[1])
            if len(body) <= CACHE_MAX_BYTES:
                _cache[key] = (monotonic(), body, etag)
                _cache_size += len(body)
            while len(_cache) > CACHE_MAX_ENTRIES or _cache_size > CACHE_MAX_BYTES:
                _, evicted = _cache.popitem(last=False)
                _cache_size -= len(evicted[1])
        return body, etag
    finally:
        with _cache_lock:
            _inflight.pop(key).set()


def _response(request: Request, key: tuple, build: Callable[[], dict]) -> Response:
    body, etag = _cached_json(key, build)
    headers = {"Cache-Control": "public, max-age=30, stale-while-revalidate=30", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="application/json", headers=headers)


def _sample(filters: Filters, player_id: int | None = None) -> tuple[str, list[Any]]:
    where = ["m.stats_available = 1"]
    params: list[Any] = []
    for value, condition in ((filters.event_id, "s.event_id = ?"),
                             (filters.date_from, "s.played_at >= ?"),
                             (filters.team, "p.team = ?"),
                             (filters.agent, "p.agent = ?"),
                             (player_id, "p.player_id = ?")):
        if value is not None:
            where.append(condition)
            params.append(value)
    if filters.date_to and filters.date_to != date.max.isoformat():
        # Half-open timestamp comparison includes the entire last calendar day
        # while keeping the played_at indexes usable.
        where.append("s.played_at < ?")
        params.append((date.fromisoformat(filters.date_to) + timedelta(days=1)).isoformat())
    sql = """WITH sample AS (
        SELECT p.game_id, p.player_id, p.player_name, p.team, p.agent,
               p.kills_both, p.deaths_both, p.assists_both, p.fk_both, p.fd_both,
               p.acs_both, p.adr_both, p.kast_both, p.hs_both,
               m.series_id, m.map_name, m.map_number,
               m.score_a AS map_score_a, m.score_b AS map_score_b,
               CASE WHEN m.score_a + m.score_b > 0 THEN m.score_a + m.score_b END AS rounds,
               s.event_id, s.played_at, s.stage, s.team_a, s.team_b,
               s.score_a, s.score_b, s.source_url
        FROM player_map_stats p
        JOIN maps m ON m.game_id = p.game_id
        JOIN series s ON s.vlr_match_id = m.series_id
        WHERE """ + " AND ".join(where) + ")"
    return sql, params


def _aggregate() -> str:
    sums = ", ".join(f"SUM({raw}_both) AS {name}" for raw, name in (
        ("kills", "kills"), ("deaths", "deaths"), ("assists", "assists"),
        ("fk", "fk"), ("fd", "fd")))
    weighted = ", ".join(
        f"SUM({col}_both * rounds) * 1.0 / NULLIF(SUM(CASE WHEN {col}_both IS NOT NULL THEN rounds END), 0) AS {col}"
        for col in ("acs", "adr", "kast"))
    return f"""COUNT(*) AS maps, COUNT(DISTINCT series_id) AS matches,
        COALESCE(SUM(rounds), 0) AS rounds, {sums}, {weighted},
        AVG(hs_both) AS hs,
        SUM(kills_both) * 1.0 / NULLIF(SUM(deaths_both), 0) AS kd,
        substr(MIN(played_at), 1, 10) AS first_date,
        substr(MAX(played_at), 1, 10) AS last_date"""


def _summary(conn: sqlite3.Connection, sample: str, params: list) -> dict:
    # Overview coverage counts each map/round once, even with multiple players.
    # Agent aggregation intentionally counts player-map samples instead.
    aggregate = _aggregate().replace("COUNT(*) AS maps", "COUNT(DISTINCT game_id) AS maps").replace(
        "COALESCE(SUM(rounds), 0) AS rounds",
        "(SELECT COALESCE(SUM(rounds), 0) FROM (SELECT game_id, MAX(rounds) AS rounds FROM sample GROUP BY game_id)) AS rounds")
    return dict(conn.execute(f"{sample} SELECT {aggregate} FROM sample", params).fetchone())


def _split(value: str | None) -> list[str]:
    return sorted(set(value.split("\x1f"))) if value else []


def filter_options() -> dict:
    sample, params = _sample(Filters())
    with _connection() as conn:
        events = [dict(r) for r in conn.execute(f"""{sample}
            SELECT e.event_id, e.name, COUNT(DISTINCT x.game_id) AS maps,
                   COUNT(DISTINCT x.series_id) AS matches,
                   substr(MIN(x.played_at),1,10) AS first_date,
                   substr(MAX(x.played_at),1,10) AS last_date
            FROM events e LEFT JOIN sample x ON x.event_id = e.event_id
            GROUP BY e.event_id ORDER BY first_date DESC, e.event_id DESC""", params)]
        coverage = dict(conn.execute(f"""{sample} SELECT
            COUNT(DISTINCT player_id) AS players, COUNT(DISTINCT game_id) AS maps,
            COUNT(DISTINCT series_id) AS matches, substr(MIN(played_at),1,10) AS date_min,
            substr(MAX(played_at),1,10) AS date_max FROM sample""", params).fetchone())
        choices = conn.execute(f"{sample} SELECT DISTINCT team, agent FROM sample", params).fetchall()
        return {"source": "vlr.gg", "events": events,
                "teams": sorted({r["team"] for r in choices if r["team"]}),
                "agents": sorted({r["agent"] for r in choices if r["agent"]}), **coverage}


def directory(filters: Filters, *, q: str = "", min_maps: int = 1,
              sort: str = "acs", page: int = 1, page_size: int = 30) -> dict:
    sample, params = _sample(filters)
    grouped = f"""{sample}, identities AS (
        SELECT player_id, player_name, team,
               ROW_NUMBER() OVER(PARTITION BY player_id ORDER BY played_at DESC,
               series_id DESC, map_number DESC, game_id DESC) AS recency FROM sample
    ), totals AS (
        SELECT player_id,
               GROUP_CONCAT(team, char(31)) AS teams,
               GROUP_CONCAT(agent, char(31)) AS agents,
               {_aggregate()} FROM sample GROUP BY player_id
    ), grouped AS (
        SELECT t.*, i.player_name, i.team FROM totals t JOIN identities i
        ON i.player_id = t.player_id AND i.recency = 1
    ), eligible AS (SELECT * FROM grouped WHERE maps >= ?"""
    search_params: list[Any] = [*params, min_maps]
    if q.strip():
        # instr treats % and _ as literal text, unlike LIKE wildcard interpolation.
        grouped += " AND (instr(lower(player_name), lower(?)) > 0 OR instr(CAST(player_id AS TEXT), ?) > 0)"
        search_params.extend((q.strip(), q.strip()))
    grouped += ")"
    ordering = {"acs": "acs DESC", "adr": "adr DESC", "kd": "kd DESC",
                "kast": "kast DESC", "maps": "maps DESC", "name": "player_name COLLATE NOCASE ASC",
                "recent": "last_date DESC"}[sort]
    with _connection() as conn:
        rows = conn.execute(f"""{grouped} SELECT *, COUNT(*) OVER() AS total FROM eligible
            ORDER BY {ordering}, maps DESC, player_id ASC LIMIT ? OFFSET ?""",
            [*search_params, page_size, (page - 1) * page_size]).fetchall()
        total = rows[0]["total"] if rows else conn.execute(
            f"{grouped} SELECT COUNT(*) FROM eligible", search_params).fetchone()[0]
        players = []
        for row in rows:
            item = dict(row)
            item.pop("total")
            item["teams"] = _split(item["teams"])
            item["agents"] = _split(item["agents"])
            players.append(item)
        return {"source": "vlr.gg", "players": players, "total": total, "page": page,
                "page_size": page_size, "total_pages": (total + page_size - 1) // page_size,
                "summary": _summary(conn, sample, params)}


def _agents(conn: sqlite3.Connection, sample: str, params: list) -> list[dict]:
    return [dict(r) for r in conn.execute(f"""{sample} SELECT agent,
        COUNT(DISTINCT player_id) AS players, {_aggregate()} FROM sample
        WHERE agent IS NOT NULL AND agent != '' GROUP BY agent
        ORDER BY maps DESC, agent ASC""", params)]


def agent_directory(filters: Filters) -> dict:
    sample, params = _sample(filters)
    with _connection() as conn:
        return {"source": "vlr.gg", "agents": _agents(conn, sample, params)}


def profile(player_id: int, filters: Filters, *, recent_limit: int = 10, recent_offset: int = 0) -> dict:
    sample, params = _sample(filters, player_id)
    with _connection() as conn:
        identity = conn.execute("""SELECT p.player_id, p.player_name, p.team
            FROM player_map_stats p JOIN maps m ON m.game_id = p.game_id
            JOIN series s ON s.vlr_match_id = m.series_id
            WHERE p.player_id = ? ORDER BY s.played_at DESC, s.vlr_match_id DESC,
            m.map_number DESC, m.game_id DESC LIMIT 1""", (player_id,)).fetchone()
        if identity is None:
            raise HTTPException(404, f"VLR player {player_id} not found")
        player = dict(identity)
        player["teams"] = [r[0] for r in conn.execute(
            "SELECT DISTINCT team FROM player_map_stats WHERE player_id = ? ORDER BY team", (player_id,))]
        summary = _summary(conn, sample, params)
        recent = [dict(r) for r in conn.execute(f"""{sample} SELECT
            series_id AS vlr_match_id, event_id, stage, played_at, team_a, team_b,
            score_a, score_b, source_url, team, GROUP_CONCAT(agent, char(31)) AS agents,
            {_aggregate()} FROM sample GROUP BY series_id
            ORDER BY played_at DESC, series_id DESC LIMIT ? OFFSET ?""", [*params, recent_limit, recent_offset])]
        event_names = {r[0]: r[1] for r in conn.execute("SELECT event_id, name FROM events")}
        by_series: dict[int, list[dict]] = {r["vlr_match_id"]: [] for r in recent}
        if by_series:
            placeholders = ",".join("?" for _ in by_series)
            map_rows = conn.execute(f"""{sample} SELECT series_id, game_id, map_name, map_number,
                agent, map_score_a AS score_a, map_score_b AS score_b,
                kills_both AS kills, deaths_both AS deaths, assists_both AS assists,
                acs_both AS acs, adr_both AS adr, kast_both AS kast FROM sample
                WHERE series_id IN ({placeholders}) ORDER BY map_number, game_id""", [*params, *by_series])
            for row in map_rows:
                item = dict(row)
                by_series[item.pop("series_id")].append(item)
        for item in recent:
            item["agents"] = _split(item["agents"])
            item["event_name"] = event_names.get(item["event_id"], "")
            item["map_results"] = by_series[item["vlr_match_id"]]
        try:
            from crosswalk.build import normal as norm_team
            from crosswalk.store import load as load_cw
            from .veto import team_aliases

            cw_aliases = team_aliases(conn, load_cw())
        except Exception:
            cw_aliases = {}
            norm_team = lambda s: (s or "").strip().lower()
        for item in recent:
            tok = norm_team(item.get("team") or "")
            ta = item.get("team_a") or ""
            tb = item.get("team_b") or ""
            in_a = bool(tok) and tok in cw_aliases.get(ta, {norm_team(ta)})
            in_b = bool(tok) and tok in cw_aliases.get(tb, {norm_team(tb)})
            if in_a and not in_b:
                item["player_side"] = "A"
                item["opponent"] = tb
            elif in_b and not in_a:
                item["player_side"] = "B"
                item["opponent"] = ta
            else:
                item["player_side"] = None
                item["opponent"] = None
        events = [dict(r) for r in conn.execute(f"""{sample} SELECT event_id,
            COUNT(*) AS maps, COUNT(DISTINCT series_id) AS matches FROM sample
            GROUP BY event_id ORDER BY MAX(played_at) DESC, event_id DESC""", params)]
        for item in events:
            item["name"] = event_names.get(item["event_id"], "")
        return {"source": "vlr.gg", "player": player, "summary": summary,
                "agents": _agents(conn, sample, params), "recent_matches": recent,
                "recent_total": summary["matches"], "recent_limit": recent_limit,
                "recent_offset": recent_offset, "events": events}


@router.get("/player-filters")
def api_filters(request: Request):
    return _response(request, ("filters",), filter_options)


@router.get("/player-directory")
def api_directory(
    request: Request, filters: Filters = Depends(parse_filters),
    q: str = Query("", max_length=100), min_maps: int = Query(1, ge=1, le=10000),
    sort: Literal["acs", "adr", "kd", "kast", "maps", "name", "recent"] = "acs",
    page: int = Query(1, ge=1, le=100000), page_size: int = Query(30, ge=1, le=100),
):
    q = q.strip()
    return _response(request, ("directory", filters, q, min_maps, sort, page, page_size),
                     lambda: directory(filters, q=q, min_maps=min_maps, sort=sort,
                                       page=page, page_size=page_size))


@router.get("/players/{player_id}/profile")
def api_profile(request: Request, player_id: int, filters: Filters = Depends(parse_filters),
                recent_limit: int = Query(10, ge=1, le=30),
                recent_offset: int = Query(0, ge=0, le=100000)):
    return _response(request, ("profile", player_id, filters, recent_limit, recent_offset),
                     lambda: profile(player_id, filters, recent_limit=recent_limit,
                                     recent_offset=recent_offset))


@router.get("/agents")
def api_agents(request: Request, filters: Filters = Depends(parse_filters)):
    return _response(request, ("agents", filters), lambda: agent_directory(filters))
