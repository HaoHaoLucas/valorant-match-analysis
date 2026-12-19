"""Team map analysis API: load precomputed parquet and aggregate in memory."""

from __future__ import annotations

import csv
import io
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from .analytics_inputs import dates, enum, tier_key, eco_key
from team_analysis.build_facts import OUT_DIR
from team_analysis.metrics import (
    TRADE_SITUATIONS,
    baseline_sample,
    compute_attack,
    breakdown,
    compute_insights,
    compute_metrics,
    compute_situations,
    expand_focals,
    filter_sample,
    round_rows,
    sample_meta,
    trade_evidence_rows,
)
from team_analysis.events import build_events, prepared_events
from team_analysis.stances import build_stances, clear_stance_caches

ROUNDS_PATH = OUT_DIR / "rounds.parquet"
POS_PATH = OUT_DIR / "positions.parquet"

_STAMP: tuple[int, int] | None = None


def _stamp() -> tuple[int, int]:
    if not ROUNDS_PATH.exists():
        return (0, 0)
    st = ROUNDS_PATH.stat()
    return (int(st.st_mtime_ns), int(st.st_size))


def ensure_fresh() -> None:
    global _STAMP
    stamp = _stamp()
    if _STAMP is not None and stamp != _STAMP:
        load_rounds.cache_clear()
        load_positions.cache_clear()
        load_expanded.cache_clear()
        clear_stance_caches()
        prepared_events.cache_clear()
    _STAMP = stamp


@lru_cache(maxsize=1)
def load_rounds() -> pd.DataFrame:
    if not ROUNDS_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(ROUNDS_PATH).replace([float("inf"),-float("inf")],float("nan"))


@lru_cache(maxsize=1)
def load_positions() -> pd.DataFrame:
    if not POS_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(POS_PATH)


@lru_cache(maxsize=1)
def load_expanded() -> pd.DataFrame:
    return expand_focals(load_rounds())


def _require_data() -> pd.DataFrame:
    ensure_fresh()
    frame = load_expanded()
    if frame.empty:
        raise HTTPException(
            503,
            "team analysis facts missing; run python -m team_analysis build-facts",
        )
    return frame


def _decode(value: str) -> str:
    return unquote(value or "").strip()


def list_teams() -> list[dict[str, Any]]:
    frame = _require_data()
    maps = frame.drop_duplicates(["focal", "map_id"])
    rows: list[dict[str, Any]] = []
    for team, sub in maps.groupby("focal", sort=True):
        by_map = sub.groupby(sub["map_name"].astype(str).str.lower()).size().to_dict()
        dates = [str(v) for v in sub["start_date"].dropna().astype(str) if str(v)]
        rows.append(
            {
                "name": str(team),
                "maps": int(len(sub)),
                "map_counts": {str(k): int(v) for k, v in sorted(by_map.items())},
                "last_date": max(dates) if dates else None,
            }
        )
    rows.sort(key=lambda r: (-int(r["maps"]), str(r["name"])))
    return rows


def team_maps(team: str) -> list[dict[str, Any]]:
    frame = _require_data()
    team = _decode(team)
    sub = frame[frame["focal"] == team]
    if sub.empty:
        raise HTTPException(404, f"team {team} not found")
    rows: list[dict[str, Any]] = []
    for map_name, g in sub.groupby(sub["map_name"].astype(str).str.lower()):
        maps = g.drop_duplicates("map_id")
        dates = [str(v) for v in maps["start_date"].dropna().astype(str) if str(v)]
        rows.append(
            {
                "map_name": str(map_name),
                "maps": int(len(maps)),
                "rounds": int(len(g)),
                "last_date": max(dates) if dates else None,
            }
        )
    rows.sort(key=lambda r: (-int(r["maps"]), str(r["map_name"])))
    return rows


def _query_sample(
    *,
    team: str,
    map_name: str,
    last_n: int | None,
    date_from: str | None,
    date_to: str | None,
    tier: str | None,
    opponent: str | None,
    side: str,
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates(date_from,date_to)
    side = enum(side,{"all","atk","def"})
    eco = eco_key(eco)
    tier_filter = tier_key(tier)
    expanded = _require_data()
    team = _decode(team)
    map_name = _decode(map_name).strip().lower()
    if not team or not map_name:
        raise HTTPException(400, "team and map are required")
    opp = _decode(opponent) if opponent else None
    sample = filter_sample(
        expanded,
        team=team,
        map_name=map_name,
        last_n=last_n,
        date_from=date_from or None,
        date_to=date_to or None,
        tier=tier_filter,
        opponent=opp or None,
        side=side,
        eco=eco,
        comp=comp,
        patch=patch,
    )
    bench = baseline_sample(expanded, map_name=map_name, tier=tier_filter, side=side, eco=eco, comp=comp, patch=patch)
    return sample, bench


def analysis_payload(
    *,
    team: str,
    map_name: str,
    last_n: int | None = 10,
    date_from: str | None = None,
    date_to: str | None = None,
    tier: str | None = None,
    opponent: str | None = None,
    side: str = "all",
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> dict[str, Any]:
    sample, bench = _query_sample(
        team=team,
        map_name=map_name,
        last_n=last_n,
        date_from=date_from,
        date_to=date_to,
        tier=tier,
        opponent=opponent,
        side=side,
        eco=eco,
        comp=comp,
        patch=patch,
    )
    metrics = compute_metrics(sample, bench)
    situations = compute_situations(sample, bench)
    attack = compute_attack(sample, _decode(map_name).strip().lower())
    meta = sample_meta(sample, _decode(map_name).strip().lower())
    return {
        "team": _decode(team),
        "map_name": meta["map_name"],
        "filters": {
            "last_n": last_n,
            "eco": eco,
            "comp": comp,
            "patch": patch,
            "date_from": date_from,
            "date_to": date_to,
            "tier": tier,
            "opponent": opponent,
            "side": side,
        },
        "sample": meta,
        **breakdown(sample, bench),
        "metrics": metrics,
        "situations": situations,
        "attack": attack,
        "insights": compute_insights(metrics, situations),
    }


def analysis_rounds(
    *,
    team: str,
    map_name: str,
    last_n: int | None = 10,
    date_from: str | None = None,
    date_to: str | None = None,
    tier: str | None = None,
    opponent: str | None = None,
    side: str = "all",
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
    situation: str | None = None,
    won: bool | None = None,
) -> dict[str, Any]:
    sample, _bench = _query_sample(
        team=team,
        map_name=map_name,
        last_n=last_n,
        date_from=date_from,
        date_to=date_to,
        tier=tier,
        opponent=opponent,
        side=side,
        eco=eco,
        comp=comp,
        patch=patch,
    )
    sit = (situation or "").strip() or None
    try:
        rows = round_rows(sample, situation=sit, won=won)
    except KeyError as exc:
        raise HTTPException(422, f"unknown situation: {sit}") from exc
    payload: dict[str, Any] = {"rounds": rows, "count": len(rows)}
    if sit in TRADE_SITUATIONS:
        from team_analysis.metrics import trade_events_available

        filtered = sample[sample["won"] == bool(won)] if (won is not None and not sample.empty) else sample
        available = trade_events_available(filtered)
        payload["evidence_unit"] = "death"
        payload["evidence_available"] = available
        if not available:
            payload["death_events"] = []
            payload["evidence_summary"] = None
            payload["evidence_warning"] = "当前事实表缺少逐阵亡补枪明细字段，请重建 rounds.parquet 后再下钻查看。"
        else:
            death_events, ev_summary = trade_evidence_rows(filtered, sit)
            payload["death_events"] = death_events
            payload["evidence_summary"] = ev_summary
    return payload


def analysis_stances(
    *,
    team: str,
    map_name: str,
    last_n: int | None = 10,
    date_from: str | None = None,
    date_to: str | None = None,
    tier: str | None = None,
    opponent: str | None = None,
    side: str = "all",
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
) -> dict[str, Any]:
    sample, _bench = _query_sample(
        team=team,
        map_name=map_name,
        last_n=last_n,
        date_from=date_from,
        date_to=date_to,
        tier=tier,
        opponent=opponent,
        side=side,
        eco=eco,
        comp=comp,
        patch=patch,
    )
    return build_stances(sample, _decode(map_name).strip().lower())


def export_csv(
    *,
    team: str,
    map_name: str,
    last_n: int | None = 10,
    date_from: str | None = None,
    date_to: str | None = None,
    tier: str | None = None,
    opponent: str | None = None,
    side: str = "all",
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
    situation: str | None = None,
    won: bool | None = None,
) -> StreamingResponse:
    payload = analysis_rounds(
        team=team,
        map_name=map_name,
        last_n=last_n,
        date_from=date_from,
        date_to=date_to,
        tier=tier,
        opponent=opponent,
        side=side,
        eco=eco,
        comp=comp,
        patch=patch,
        situation=situation,
        won=won,
    )
    buf = io.StringIO()
    fields = [
        "start_date",
        "match_name",
        "map_name",
        "opponent",
        "round_num",
        "side",
        "score",
        "first_kill_s",
        "plant_s",
        "result",
        "map_id",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in payload["rounds"]:
        writer.writerow(row)
    buf.seek(0)
    filename = "team_analysis.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


def invalidate_caches() -> None:
    prepared_events.cache_clear()
    clear_stance_caches()
    load_rounds.cache_clear()
    load_positions.cache_clear()
    load_expanded.cache_clear()

def analysis_events(**filters) -> dict[str, Any]:
    sample, _ = _query_sample(**filters)
    return build_events(sample, _decode(filters["map_name"]).lower())
