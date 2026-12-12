"""Win-probability browser API.

Run from repo root:

    uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from . import catalog_index
from . import team_analysis as team_api
from . import crosswalk, matchup, stories, veto
from . import vlr_stats
from .vlr_routes import router as vlr_player_router
from . import wpa as wpa_api
from .enrichment import router as enrichment_router
from .models.lightgbm import loaded_at, source_mtime_iso, start_watcher
from .models.registry import bootstrap, default_id, get, list_models
from .round_events import round_events
from .round_replay import build_round_replay


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        bootstrap()
    except Exception:
        logging.getLogger(__name__).exception("Model unavailable; replay and enrichment remain available")
    start_watcher()
    yield


app = FastAPI(title="VCT win-probability API", version="1.0.0", lifespan=lifespan)
app.include_router(enrichment_router)
app.include_router(vlr_player_router)
for router in (crosswalk.router, matchup.router, stories.router, veto.router):
    app.include_router(router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/models")
def api_models() -> dict:
    try:
        bootstrap()
    except Exception as exc:
        raise HTTPException(503, "胜率模型暂不可用；回放与视频补充数据仍可读取") from exc
    return {
        "default": default_id(),
        "models": list_models(),
        "loaded_at": loaded_at(),
        "source_mtime": source_mtime_iso(),
    }


@app.get("/api/events")
def api_events() -> list[dict]:
    return catalog_index.list_events()


@app.get("/api/events/{event_id}/series")
def api_event_series(event_id: int) -> list[dict]:
    rows = catalog_index.list_series(event_id)
    if not rows and not any(e["event_id"] == event_id for e in catalog_index.list_events()):
        raise HTTPException(404, f"event {event_id} not found")
    return rows


@app.get("/api/series/{series_id}")
def api_series(series_id: str) -> dict:
    payload = catalog_index.series_maps(series_id)
    if payload is None:
        raise HTTPException(404, f"series {series_id} not found")
    return payload


@app.get("/api/maps/{map_id}")
def api_map(map_id: str) -> dict:
    payload = catalog_index.map_rounds(map_id)
    if payload is None:
        raise HTTPException(404, f"map {map_id} not found")
    return payload


@app.get("/api/maps/{map_id}/rounds/{round_num}/curve")
def api_curve(map_id: str, round_num: int, model: str | None = Query(default=None)) -> dict:
    try:
        bootstrap()
    except Exception as exc:
        raise HTTPException(503, "胜率模型暂不可用；视频补充数据仍可读取") from exc
    try:
        predictor = get(model)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        return predictor.predict_round(map_id, round_num)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/maps/{map_id}/rounds/{round_num}/events")
def api_round_events(map_id: str, round_num: int) -> dict:
    rows = round_events(map_id, round_num)
    if rows is None:
        raise HTTPException(404, f"map {map_id} round {round_num} not found")
    return {"map_id": map_id, "round_num": round_num, "events": rows}


@app.get("/api/maps/{map_id}/rounds/{round_num}/replay")
def api_round_replay(map_id: str, round_num: int) -> dict:
    payload = build_round_replay(map_id, round_num)
    if payload is None:
        raise HTTPException(404, f"map {map_id} round {round_num} replay not found")
    return payload


def _analysis_filters(
    last_n: int | None,
    date_from: str | None,
    date_to: str | None,
    tier: str | None,
    opponent: str | None,
    side: str,
) -> dict:
    return {
        "last_n": last_n,
        "date_from": date_from,
        "date_to": date_to,
        "tier": tier,
        "opponent": opponent,
        "side": side,
    }


@app.get("/api/teams")
def api_teams() -> list[dict]:
    return team_api.list_teams()


@app.get("/api/teams/{team}/maps")
def api_team_maps(team: str) -> list[dict]:
    return team_api.team_maps(team)


@app.get("/api/analysis")
def api_analysis(
    team: str = Query(...),
    map: str = Query(..., alias="map"),
    last_n: int | None = Query(default=10, ge=0, le=2**63-1),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    tier: str | None = Query(default=None),
    opponent: str | None = Query(default=None),
    side: str = Query(default="all"),
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> dict:
    return team_api.analysis_payload(
        team=team,
        map_name=map,
        eco=eco,
        comp=comp,
        patch=patch,
        **_analysis_filters(last_n, date_from, date_to, tier, opponent, side),
    )


@app.get("/api/analysis/stances")
def api_analysis_stances(
    team: str = Query(...),
    map: str = Query(..., alias="map"),
    last_n: int | None = Query(default=10, ge=0, le=2**63-1),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    tier: str | None = Query(default=None),
    opponent: str | None = Query(default=None),
    side: str = Query(default="all"),
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> dict:
    return team_api.analysis_stances(
        team=team,
        map_name=map,
        eco=eco,
        comp=comp,
        patch=patch,
        **_analysis_filters(last_n, date_from, date_to, tier, opponent, side),
    )


@app.get("/api/analysis/events")
def api_analysis_events(
    team: str = Query(...),
    map: str = Query(..., alias="map"),
    last_n: int | None = Query(default=10, ge=0, le=2**63-1),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    tier: str | None = Query(default=None),
    opponent: str | None = Query(default=None),
    side: str = Query(default="all"),
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> dict:
    return team_api.analysis_events(
        team=team,
        map_name=map,
        eco=eco,
        comp=comp,
        patch=patch,
        **_analysis_filters(last_n, date_from, date_to, tier, opponent, side),
    )


@app.get("/api/analysis/rounds")
def api_analysis_rounds(
    team: str = Query(...),
    map: str = Query(..., alias="map"),
    last_n: int | None = Query(default=10, ge=0, le=2**63-1),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    tier: str | None = Query(default=None),
    opponent: str | None = Query(default=None),
    side: str = Query(default="all"),
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
    situation: str | None = Query(default=None),
    won: bool | None = Query(default=None),
) -> dict:
    return team_api.analysis_rounds(
        team=team,
        map_name=map,
        situation=situation,
        won=won,
        eco=eco,
        comp=comp,
        patch=patch,
        **_analysis_filters(last_n, date_from, date_to, tier, opponent, side),
    )


@app.get("/api/analysis/export.csv")
def api_analysis_export(
    team: str = Query(...),
    map: str = Query(..., alias="map"),
    last_n: int | None = Query(default=10, ge=0, le=2**63-1),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    tier: str | None = Query(default=None),
    opponent: str | None = Query(default=None),
    side: str = Query(default="all"),
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
    situation: str | None = Query(default=None),
    won: bool | None = Query(default=None),
) -> StreamingResponse:
    return team_api.export_csv(
        team=team,
        map_name=map,
        situation=situation,
        won=won,
        eco=eco,
        comp=comp,
        patch=patch,
        **_analysis_filters(last_n, date_from, date_to, tier, opponent, side),
    )


def _player_filters(
    region: str | None,
    tier: str | None,
    stage_class: str | None,
    date_from: str | None,
    date_to: str | None,
    team: str | None,
) -> dict:
    return {
        "region": region,
        "tier": tier,
        "stage_class": stage_class,
        "date_from": date_from,
        "date_to": date_to,
        "team": team,
    }


@app.get("/api/player-filters")
def api_player_filters(
    region: str | None = Query(default=None),
    tier: str | None = Query(default="VCT"),
    stage_class: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    team: str | None = Query(default=None),
) -> dict:
    return wpa_api.player_filters(
        **_player_filters(region, tier, stage_class, date_from, date_to, team),
    )


@app.get("/api/players")
def api_players(
    region: str | None = Query(default=None),
    tier: str | None = Query(default="VCT"),
    stage_class: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    team: str | None = Query(default=None),
    q: str | None = Query(default=None),
    min_rounds: int | None = Query(default=None),
    limit: int = Query(default=80),
) -> dict:
    return wpa_api.list_players(
        q=q,
        min_rounds=min_rounds,
        limit=limit,
        **_player_filters(region, tier, stage_class, date_from, date_to, team),
    )


@app.get("/api/players/{player_id}")
def api_player(
    player_id: str,
    region: str | None = Query(default=None),
    tier: str | None = Query(default="VCT"),
    stage_class: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    team: str | None = Query(default=None),
) -> dict:
    return wpa_api.get_player(
        player_id,
        **_player_filters(region, tier, stage_class, date_from, date_to, team),
    )


@app.get("/api/vlr/events")
def api_vlr_events() -> list[dict]:
    return vlr_stats.list_events()


@app.get("/api/vlr/events/{event_id}/series")
def api_vlr_event_series(event_id: int) -> list[dict]:
    return vlr_stats.list_series(event_id)


@app.get("/api/vlr/series/{match_id}")
def api_vlr_series(match_id: int) -> dict:
    return vlr_stats.get_series(match_id)


@app.get("/api/vlr/maps/{game_id}")
def api_vlr_map(game_id: int) -> dict:
    return vlr_stats.get_map(game_id)


@app.get("/api/vlr/players")
def api_vlr_players(
    q: str | None = Query(default=None),
    team: str | None = Query(default=None),
    event_id: int | None = Query(default=None),
) -> list[dict]:
    return vlr_stats.list_players(q=q, team=team, event_id=event_id)


@app.get("/api/vlr/players/{player_id}")
def api_vlr_player(
    player_id: int,
    event_id: int | None = Query(default=None),
) -> dict:
    return vlr_stats.get_player(player_id, event_id=event_id)
