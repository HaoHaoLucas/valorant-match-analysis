from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
from threading import Lock
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from api import vlr_routes as api
from vlr.store import connect, init_db


@pytest.fixture
def stats_db(tmp_path, monkeypatch):
    path = tmp_path / "stats.sqlite"
    conn = connect(path)
    init_db(conn)
    conn.executemany("INSERT INTO events VALUES(?,?,?,?)", [
        (1, "Kickoff", None, "https://www.vlr.gg/event/1"),
        (2, "Stage 1", None, "https://www.vlr.gg/event/2"),
        (3, "No statistics yet", None, "https://www.vlr.gg/event/3")])
    conn.executemany("""INSERT INTO series(vlr_match_id,event_id,team_a,team_b,played_at,source_url,score_a,score_b)
        VALUES(?,?,?,?,?,?,?,?)""", [
        (10, 1, "Alpha Esports", "Beta", "2026-01-20T23:59:59", "https://www.vlr.gg/10", 2, 0),
        (20, 2, "Gamma", "Beta", "2026-04-01T00:00:00", "https://www.vlr.gg/20", 0, 2),
        (30, 2, "Gamma", "Beta", "2026-04-02T00:00:00", "https://www.vlr.gg/30", 0, 1)])
    conn.executemany("INSERT INTO maps VALUES(?,?,?,?,?,?,?)", [
        (100, 10, 1, "Haven", 13, 7, 1), (101, 10, 2, "Bind", 13, 17, 1),
        (200, 20, 1, "Lotus", 13, 7, 1), (300, 30, 1, "Ascent", 0, 0, 0)])
    conn.executemany("""INSERT INTO player_map_stats(
        game_id,player_id,player_name,team,agent,kills_both,deaths_both,assists_both,
        acs_both,adr_both,kast_both,hs_both,fk_both,fd_both)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", [
        (100, 42, "Alice", "ALP", "jett", 20, 10, 4, 300, 150, 70, 20, 3, 1),
        (101, 42, "Alice", "ALP", "omen", 30, 20, 8, 100, None, 90, 40, 4, 2),
        (200, 42, "AliceNew", "GAM", "jett", 10, 20, 2, None, 120, None, None, 1, 2),
        (100, 7, "Bob", "BETA", "jett", 10, 20, 3, 200, 130, 60, 30, 1, 3),
        (300, 999, "Missing", "GAM", "omen", None, None, None, None, None, None, None, None, None)])
    conn.commit()
    monkeypatch.setattr(api.vlr_stats, "DB_PATH", path)
    api.clear_cache()
    yield conn
    conn.close()
    api.clear_cache()


@pytest.fixture
def client(stats_db):
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        yield client


def test_directory_weighting_pagination_and_latest_identity(stats_db):
    payload = api.directory(api.Filters(), page_size=1)
    assert payload["total"] == 2
    assert payload["total_pages"] == 2
    assert payload["summary"]["maps"] == 3
    assert payload["summary"]["rounds"] == 70
    # Bob leads because Alice's known ACS rounds are (300*20+100*30)/50 = 180.
    assert payload["players"][0]["player_id"] == 7
    alice = api.directory(api.Filters(), q="Alice", page_size=1)["players"][0]
    assert alice["player_name"] == "AliceNew"
    assert alice["team"] == "GAM"
    assert alice["teams"] == ["ALP", "GAM"]
    assert alice["maps"] == 3
    assert alice["acs"] == 180
    assert alice["adr"] == 135  # Missing ADR map contributes no denominator.
    assert alice["kast"] == 82
    assert alice["hs"] == 30  # Map average, not an invented shot-weighted value.
    assert alice["kd"] == 1.2
    assert alice["rounds"] == 70
    assert api.directory(api.Filters(), page=99)["total"] == 2
    assert api.directory(api.Filters(), page=99)["players"] == []
    assert api.directory(api.Filters(), min_maps=2)["total"] == 1
    assert api.directory(api.Filters(), q="%")["players"] == []


def test_profile_filters_are_shared_by_summary_recent_and_agents(stats_db):
    payload = api.profile(42, api.Filters(event_id=1, date_to="2026-01-20", agent="jett"))
    assert payload["player"]["team"] == "GAM"  # Stable latest-known identity.
    assert payload["summary"]["maps"] == 1
    assert payload["summary"]["kills"] == 20
    assert [a["agent"] for a in payload["agents"]] == ["jett"]
    assert payload["recent_total"] == 1
    match = payload["recent_matches"][0]
    assert match["vlr_match_id"] == 10
    assert match["event_name"] == "Kickoff"
    assert match["maps"] == 1
    assert match["map_results"][0]["game_id"] == 100
    assert "won" not in match  # Team tag is not equal to the full series team name.
    assert [e["event_id"] for e in payload["events"]] == [1]
    empty = api.profile(42, api.Filters(date_from="2026-08-01"))
    assert empty["summary"]["maps"] == 0
    assert empty["summary"]["acs"] is None
    assert empty["recent_matches"] == []
    assert empty["agents"] == []
    previous = api.profile(42, api.Filters(), recent_limit=1, recent_offset=1)
    assert previous["recent_total"] == 2
    assert previous["recent_offset"] == 1
    assert previous["recent_matches"][0]["vlr_match_id"] == 10


def test_options_and_agents_use_statistical_coverage(stats_db):
    options = api.filter_options()
    assert options["players"] == 2
    assert options["maps"] == 3
    assert options["matches"] == 2
    assert options["date_max"] == "2026-04-01"
    assert next(e for e in options["events"] if e["event_id"] == 3)["maps"] == 0
    agents = api.agent_directory(api.Filters(event_id=1))["agents"]
    jett = next(a for a in agents if a["agent"] == "jett")
    assert jett["players"] == 2
    assert jett["maps"] == 2  # Player-map samples, including both teams' picks.


def test_route_validation_inclusive_dates_and_not_found(client):
    path = "/api/vlr/player-directory"
    assert client.get(path, params={"date_from": "bad"}).status_code == 422
    assert client.get(path, params={"date_from": "2026-04-02", "date_to": "2026-04-01"}).status_code == 422
    for params in ({"page_size": 101}, {"page": 0}, {"sort": "sql"}, {"min_maps": 0}):
        assert client.get(path, params=params).status_code == 422
    payload = client.get(path, params={"date_from": "2026-01-20", "date_to": "2026-01-20"}).json()
    assert payload["total"] == 2
    assert payload["summary"]["matches"] == 1
    assert client.get("/api/vlr/players/123456/profile").status_code == 404


def test_cache_revalidates_after_wal_commit(client, stats_db):
    first = client.get("/api/vlr/player-directory")
    etag = first.headers["etag"]
    assert client.get("/api/vlr/player-directory", headers={"If-None-Match": etag}).status_code == 304
    stats_db.execute("UPDATE player_map_stats SET player_name = 'Changed' WHERE player_id = 7")
    stats_db.commit()  # In WAL mode the database file itself need not change.
    updated = client.get("/api/vlr/player-directory", headers={"If-None-Match": etag})
    assert updated.status_code == 200
    assert updated.headers["etag"] != etag
    assert next(p for p in updated.json()["players"] if p["player_id"] == 7)["player_name"] == "Changed"


def test_concurrent_identical_misses_are_coalesced_and_cache_is_bounded(stats_db, monkeypatch):
    builds = 0
    lock = Lock()

    def build():
        nonlocal builds
        with lock:
            builds += 1
        time.sleep(0.02)
        return {"value": 1}

    with ThreadPoolExecutor(max_workers=16) as pool:
        outputs = list(pool.map(lambda _: api._cached_json(("same",), build), range(32)))
    assert builds == 1
    assert all(json.loads(body) == {"value": 1} for body, _ in outputs)
    monkeypatch.setattr(api, "CACHE_MAX_ENTRIES", 3)
    for i in range(10):
        api._cached_json((i,), lambda: {"value": i})
    assert len(api._cache) == 3
    assert api._cache_size == sum(len(entry[1]) for entry in api._cache.values())


def test_read_connection_cannot_write_and_indexes_exist(stats_db):
    with api._connection() as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM events")
    indexes = {r[1] for r in stats_db.execute("PRAGMA index_list(player_map_stats)")}
    assert "idx_player_map_player_game" in indexes
    assert "idx_player_map_agent_game" in indexes
    assert stats_db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
