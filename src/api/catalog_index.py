"""Catalog tree from catalog.jsonl + usable rounds from snapshots.parquet."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else Path(__file__).resolve().parents[2]
)
VCT_DIR = ROOT / "exports" / "vct_2026"
PARQUET = ROOT / "exports" / "winprob" / "lightgbm" / "snapshots.parquet"
CATALOG_PATH = VCT_DIR / "catalog.jsonl"

# VLR.gg /events tiers: VCT, VCL, T3, Game Changers, Collegiate, Offseason
TIER_LABELS = {
    "VCT": "VCT",
    "VCL": "VCL",
    "T3": "T3",
    "GC": "Game Changers",
    "CG": "Collegiate",
    "Off": "Offseason",
}
TIER_RANK = {key: i for i, key in enumerate(TIER_LABELS)}
CIRCUIT_BY_TIER = {
    "VCT": "Valorant Champions Tour 2026",
    "VCL": "Valorant Challengers League 2026",
    "GC": "VALORANT Game Changers 2026",
    "CG": "VALORANT Collegiate 2026",
    "T3": "Tier 3",
    "Off": "Offseason",
}

_CATALOG_STAMP: tuple[int, int] | None = None


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _teams(row: dict[str, Any]) -> list[str]:
    teams = row.get("teams")
    if isinstance(teams, list) and len(teams) >= 2:
        return [str(teams[0]), str(teams[1])]
    name = str(row.get("match_name") or "")
    if " vs " in name:
        a, b = name.split(" vs ", 1)
        return [a.strip(), b.strip()]
    return ["A", "B"]


TEAM_ORDER_CONFLICT_WARNING = "该地图在跨源校验中存在队序冲突，已暂用 A/B 代号展示以避免误标战队归属。"


def team_order_conflict(map_id: str) -> dict[str, Any] | None:
    """Return crosswalk team-order conflict entry for map_id, if quarantined."""
    try:
        from crosswalk.store import load as load_crosswalk

        cw = load_crosswalk()
        conflicts = cw.get("team_order_conflicts") or {}
        if isinstance(conflicts, dict):
            entry = conflicts.get(str(map_id))
            if entry:
                return entry if isinstance(entry, dict) else {"map_id": str(map_id)}
        elif isinstance(conflicts, list) and str(map_id) in conflicts:
            return {"map_id": str(map_id)}
    except Exception:
        return None
    return None


def _catalog_stamp() -> tuple[int, int]:
    if not CATALOG_PATH.exists():
        return (0, 0)
    st = CATALOG_PATH.stat()
    return (int(st.st_mtime_ns), int(st.st_size))


def ensure_catalog_fresh() -> None:
    global _CATALOG_STAMP
    stamp = _catalog_stamp()
    if _CATALOG_STAMP is not None and stamp != _CATALOG_STAMP:
        invalidate_caches()
    _CATALOG_STAMP = stamp


@lru_cache(maxsize=1)
def _load_catalog_cached() -> list[dict[str, Any]]:
    # The downloader appends corrections to catalog.jsonl; later map_id rows
    # are authoritative throughout both training and serving.
    by_map_id: dict[str, dict[str, Any]] = {}
    with CATALOG_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            map_id = str(row.get("map_id") or "")
            if not map_id:
                continue
            by_map_id[map_id] = row
    return list(by_map_id.values())


def load_catalog() -> list[dict[str, Any]]:
    ensure_catalog_fresh()
    return _load_catalog_cached()


@lru_cache(maxsize=1)
def usable_rounds() -> pd.DataFrame:
    cols = ["map_id", "round_num", "attacker", "winner", "win_type", "y"]
    frame = pd.read_parquet(PARQUET, columns=cols)
    return (
        frame.drop_duplicates(["map_id", "round_num"])
        .sort_values(["map_id", "round_num"])
        .reset_index(drop=True)
    )


def invalidate_caches() -> None:
    _load_catalog_cached.cache_clear()
    usable_rounds.cache_clear()


def resolve_map_path(row: dict[str, Any]) -> Path | None:
    rel = row.get("rel_path")
    if isinstance(rel, str) and rel:
        candidate = VCT_DIR / rel.replace("\\", "/")
        if candidate.exists():
            return candidate
    details = row.get("details_file")
    if isinstance(details, str) and details:
        candidate = ROOT / details.replace("\\", "/")
        if candidate.exists():
            return candidate
    return None


def catalog_by_map() -> dict[str, dict[str, Any]]:
    return {str(row["map_id"]): row for row in load_catalog()}


def _normalize_tier(raw: str, name: str, circuit: str) -> str:
    token = raw.strip()
    aliases = {
        "VCT": "VCT",
        "VCL": "VCL",
        "T3": "T3",
        "T-3": "T3",
        "GC": "GC",
        "GAME CHANGERS": "GC",
        "CG": "CG",
        "COLLEGIATE": "CG",
        "OFF": "Off",
        "OFFSEASON": "Off",
    }
    if token.upper() in aliases:
        return aliases[token.upper()]
    blob = f"{name} {circuit}".lower()
    if "game changers" in blob or blob.startswith("gc "):
        return "GC"
    if "collegiate" in blob:
        return "CG"
    if "offseason" in blob:
        return "Off"
    if (
        name.startswith("Challengers")
        or name.startswith("VCL ")
        or "challengers league" in blob
    ):
        return "VCL"
    if (
        name.startswith("VCT ")
        or name.startswith("Valorant Champions")
        or name.startswith("Valorant Masters")
        or "champions tour" in blob
    ):
        return "VCT"
    if token:
        return token
    return "T3"


def _circuit_meta(row: dict[str, Any]) -> tuple[str, str, str]:
    name = str(row.get("event_name") or "")
    circuit = str(row.get("circuit") or "").strip()
    tier = _normalize_tier(str(row.get("tier") or ""), name, circuit)
    label = TIER_LABELS.get(tier, tier)
    if not circuit:
        circuit = CIRCUIT_BY_TIER.get(tier, "")
    return circuit, tier, label


def list_events() -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    for row in load_catalog():
        eid = _as_int(row.get("event_id"))
        if eid is None:
            continue
        circuit, tier, tier_label = _circuit_meta(row)
        item = grouped.setdefault(
            eid,
            {
                "event_id": eid,
                "event_name": row.get("event_name"),
                "circuit": circuit,
                "tier": tier,
                "tier_label": tier_label,
                "vlr_url": row.get("vlr_url"),
                "stages": [],
                "series_count": 0,
            },
        )
        if row.get("vlr_url") and not item.get("vlr_url"):
            item["vlr_url"] = row.get("vlr_url")
        stage = row.get("stage")
        if stage and stage not in item["stages"]:
            item["stages"].append(stage)
    series_seen: dict[int, set[str]] = {}
    for row in load_catalog():
        eid = _as_int(row.get("event_id"))
        sid = str(row.get("series_id") or "")
        if eid is None or not sid:
            continue
        series_seen.setdefault(eid, set()).add(sid)
    for eid, item in grouped.items():
        item["series_count"] = len(series_seen.get(eid, ()))
        item["stages"] = sorted(item["stages"])
    return sorted(
        grouped.values(),
        key=lambda e: (
            TIER_RANK.get(str(e.get("tier") or ""), 9),
            str(e.get("event_name") or ""),
        ),
    )


def list_series(event_id: int) -> list[dict[str, Any]]:
    by_sid: dict[str, dict[str, Any]] = {}
    for row in load_catalog():
        if _as_int(row.get("event_id")) != int(event_id):
            continue
        sid = str(row.get("series_id") or "")
        if not sid:
            continue
        teams = _teams(row)
        item = by_sid.setdefault(
            sid,
            {
                "series_id": _as_int(sid) if _as_int(sid) is not None else sid,
                "event_id": int(event_id),
                "event_name": row.get("event_name"),
                "match_name": row.get("match_name"),
                "teams": teams,
                "stage": row.get("stage"),
                "start_date": row.get("start_date"),
                "source_url": row.get("source_url"),
                "map_count": 0,
            },
        )
        item["map_count"] += 1
        if row.get("start_date") and (
            not item.get("start_date") or str(row.get("start_date")) < str(item["start_date"])
        ):
            item["start_date"] = row.get("start_date")
    return sorted(
        by_sid.values(),
        key=lambda s: (str(s.get("start_date") or ""), str(s.get("match_name") or "")),
    )


def series_maps(series_id: str) -> dict[str, Any] | None:
    maps: list[dict[str, Any]] = []
    header: dict[str, Any] | None = None
    rounds = usable_rounds()
    usable_maps = set(rounds["map_id"].astype(str))
    for row in load_catalog():
        if str(row.get("series_id") or "") != str(series_id):
            continue
        if header is None:
            teams = _teams(row)
            header = {
                "series_id": _as_int(series_id) if _as_int(series_id) is not None else series_id,
                "event_id": _as_int(row.get("event_id")),
                "event_name": row.get("event_name"),
                "match_name": row.get("match_name"),
                "teams": teams,
                "stage": row.get("stage"),
                "start_date": row.get("start_date"),
                "source_url": row.get("source_url"),
            }
        map_id = str(row.get("map_id") or "")
        if map_id not in usable_maps:
            continue
        n_rounds = int((rounds["map_id"].astype(str) == map_id).sum())
        maps.append(
            {
                "map_id": map_id,
                "map_name": row.get("map_name"),
                "map_number": _as_int(row.get("map_number")),
                "rounds": n_rounds,
            }
        )
    if header is None:
        return None
    maps.sort(key=lambda m: (m.get("map_number") is None, m.get("map_number") or 0))
    header["maps"] = maps
    return header


def map_rounds(map_id: str) -> dict[str, Any] | None:
    row = catalog_by_map().get(str(map_id))
    if row is None:
        return None
    conflict = team_order_conflict(str(map_id))
    teams = ["A", "B"] if conflict else _teams(row)
    team_a, team_b = teams[0], teams[1]
    rounds = usable_rounds()
    sub = rounds[rounds["map_id"].astype(str) == str(map_id)]
    items = []
    for rec in sub.itertuples(index=False):
        attacker = str(rec.attacker)
        winner = str(rec.winner)
        atk_name = team_a if attacker == "A" else team_b
        def_name = team_b if attacker == "A" else team_a
        win_name = team_a if winner == "A" else team_b
        items.append(
            {
                "round_num": int(rec.round_num),
                "attacker": attacker,
                "attacker_name": atk_name,
                "defender_name": def_name,
                "winner": winner,
                "winner_name": win_name,
                "win_type": rec.win_type,
                "y": int(rec.y),
            }
        )
    result: dict[str, Any] = {
        "map_id": str(map_id),
        "map_name": row.get("map_name"),
        "map_number": _as_int(row.get("map_number")),
        "series_id": _as_int(row.get("series_id")) or row.get("series_id"),
        "event_id": _as_int(row.get("event_id")),
        "event_name": row.get("event_name"),
        "match_name": "A vs B" if conflict else row.get("match_name"),
        "teams": teams,
        "stage": row.get("stage"),
        "rounds": items,
    }
    if conflict:
        result["team_order_conflict"] = True
        result["team_order_warning"] = TEAM_ORDER_CONFLICT_WARNING
    return result
