"""Player WPA API: load precomputed parquet and aggregate in memory."""

from __future__ import annotations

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

from wpa.aggregate import (
    MIN_ROUNDS_LEADERBOARD,
    clutch_summary,
    filter_choices,
    filter_frame,
    leaderboard,
    player_detail,
    review_queue,
    sample_meta,
    wpa_breakdown,
)
from wpa.build import OUT_DIR

ROUNDS_PATH = OUT_DIR / "player_rounds.parquet"
CLUTCH_PATH = OUT_DIR / "clutches.parquet"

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
        load_player_rounds.cache_clear()
        load_clutches.cache_clear()
    _STAMP = stamp


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if "start_date" in frame.columns:
        parsed = pd.to_datetime(frame["start_date"], errors="coerce")
        frame["start_date"] = parsed.dt.strftime("%Y-%m-%d")
    if "player_id" in frame.columns:
        frame["player_id"] = frame["player_id"].astype(str)
    return frame


@lru_cache(maxsize=1)
def load_player_rounds() -> pd.DataFrame:
    return _read(ROUNDS_PATH)


@lru_cache(maxsize=1)
def load_clutches() -> pd.DataFrame:
    return _read(CLUTCH_PATH)


def _require_rounds() -> pd.DataFrame:
    ensure_fresh()
    frame = load_player_rounds()
    if frame.empty:
        raise HTTPException(
            503,
            "player WPA facts missing; run python -m wpa build",
        )
    return frame


def _decode(value: str | None) -> str | None:
    if value is None:
        return None
    text = unquote(value).strip()
    return text or None


def _norm_tier(tier: str | None) -> str | None:
    if tier is None:
        return "VCT"
    key = tier.strip().upper()
    if key in {"", "ALL"}:
        return None
    return key


def _filters(
    *,
    region: str | None,
    tier: str | None,
    stage_class: str | None,
    date_from: str | None,
    date_to: str | None,
    team: str | None,
    player_id: str | None = None,
) -> dict[str, Any]:
    return {
        "region": _decode(region),
        "tier": _norm_tier(tier),
        "stage_class": _decode(stage_class),
        "date_from": _decode(date_from),
        "date_to": _decode(date_to),
        "team": _decode(team),
        "player_id": _decode(player_id),
    }


def player_filters(
    region: str | None = None,
    tier: str | None = None,
    stage_class: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    team: str | None = None,
) -> dict[str, Any]:
    del region, stage_class, team
    frame = _require_rounds()
    sample = filter_frame(
        frame,
        **_filters(
            region=None,
            tier=tier,
            stage_class=None,
            date_from=date_from,
            date_to=date_to,
            team=None,
        ),
    )
    return filter_choices(sample if not sample.empty else frame)


def list_players(
    region: str | None = None,
    tier: str | None = None,
    stage_class: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    team: str | None = None,
    q: str | None = None,
    min_rounds: int | None = None,
    limit: int = 80,
) -> dict[str, Any]:
    rounds = _require_rounds()
    filt = _filters(
        region=region,
        tier=tier,
        stage_class=stage_class,
        date_from=date_from,
        date_to=date_to,
        team=team,
    )
    sample = filter_frame(rounds, **filt)
    clutch = filter_frame(load_clutches(), **filt)
    needle = _decode(q)
    floor = min_rounds
    if floor is None:
        floor = 1 if (needle or filt["team"]) else MIN_ROUNDS_LEADERBOARD
    players = leaderboard(sample, clutch, q=needle, min_rounds=floor, limit=limit)
    return {
        "sample": sample_meta(sample),
        "players": players,
        "filters": {
            "region": filt["region"],
            "tier": filt["tier"] or "all",
            "stage_class": filt["stage_class"],
            "date_from": filt["date_from"],
            "date_to": filt["date_to"],
            "team": filt["team"],
            "q": needle,
            "min_rounds": floor,
        },
    }


def get_player(
    player_id: str,
    region: str | None = None,
    tier: str | None = None,
    stage_class: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    team: str | None = None,
) -> dict[str, Any]:
    pid = _decode(player_id) or str(player_id)
    rounds = _require_rounds()
    filt = _filters(
        region=region,
        tier=tier,
        stage_class=stage_class,
        date_from=date_from,
        date_to=date_to,
        team=team,
        player_id=pid,
    )
    sample = filter_frame(rounds, **filt)
    if sample.empty:
        raise HTTPException(404, f"player {pid} not found in this sample")
    clutch = filter_frame(load_clutches(), **filt)
    payload = player_detail(pid, sample, clutch)
    if payload is None:
        raise HTTPException(404, f"player {pid} not found in this sample")
    payload["filters"] = {
        "region": filt["region"],
        "tier": filt["tier"] or "all",
        "stage_class": filt["stage_class"],
        "date_from": filt["date_from"],
        "date_to": filt["date_to"],
        "team": filt["team"],
    }
    payload["wpa"] = wpa_breakdown(sample)
    payload["clutch"] = clutch_summary(clutch)
    payload["review"] = review_queue(sample)
    return payload
