"""Train-time score flags and catalog team priors. Do not write into snapshots.parquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .constants import VCT_DIR
    from .map_meta import UNK_ID, UNK_NAME, _development_series_ids, _id_categories
    from .splits import DEVELOPMENT
except ImportError:
    from constants import VCT_DIR
    from map_meta import UNK_ID, UNK_NAME, _development_series_ids, _id_categories
    from splits import DEVELOPMENT

SCOREPLUS_SOURCE_COLS = ("score_atk", "score_def", "round_num")
TEAM_CAT_COLS = ("atk_team", "def_team")


def derive_score_flags(
    score_atk: float | int,
    score_def: float | int,
    round_num: float | int | None = None,
) -> dict[str, int | float]:
    """OT = both sides already at 12+. Match point = winning this round wins the map.

    round_num is accepted for the frozen derivation contract; flags come from scores.
    """
    _ = round_num
    atk = int(score_atk)
    dfn = int(score_def)
    is_ot = int(atk >= 12 and dfn >= 12)
    return {
        "score_diff": float(atk - dfn),
        "is_ot": is_ot,
        "atk_match_point": int(atk >= 12 and atk > dfn),
        "def_match_point": int(dfn >= 12 and dfn > atk),
    }


def attach_scoreplus(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in SCOREPLUS_SOURCE_COLS if c not in frame.columns]
    if missing:
        raise ValueError(f"scoreplus needs columns {missing}")
    out = frame.copy()
    atk = pd.to_numeric(out["score_atk"], errors="coerce")
    dfn = pd.to_numeric(out["score_def"], errors="coerce")
    out["score_diff"] = (atk - dfn).astype(float)
    out["is_ot"] = ((atk >= 12) & (dfn >= 12)).fillna(False).astype(np.int8)
    out["atk_match_point"] = ((atk >= 12) & (atk > dfn)).fillna(False).astype(np.int8)
    out["def_match_point"] = ((dfn >= 12) & (dfn > atk)).fillna(False).astype(np.int8)
    return out


def load_catalog_teams(path: Path | None = None) -> pd.DataFrame:
    """map_id → team_A / team_B. teams[0]=A, teams[1]=B. Last catalog line wins."""
    src = path if path is not None else (VCT_DIR / "catalog.jsonl")
    by_id: dict[str, dict[str, str]] = {}
    with src.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            map_id = str(row.get("map_id") or "")
            if not map_id:
                continue
            teams = row.get("teams") or []
            team_a = str(teams[0]).strip() if len(teams) > 0 and teams[0] is not None else ""
            team_b = str(teams[1]).strip() if len(teams) > 1 and teams[1] is not None else ""
            by_id[map_id] = {
                "map_id": map_id,
                "team_A": team_a,
                "team_B": team_b,
                "series_id": str(row.get("series_id") or ""),
            }
    if not by_id:
        return pd.DataFrame(columns=["map_id", "team_A", "team_B", "series_id"])
    return pd.DataFrame(list(by_id.values()))


def team_id_map(pool: list[str]) -> dict[str, int]:
    """0 padding unused. 1 is UNK. Known orgs start at 2."""
    return {name: i + 2 for i, name in enumerate(pool)}


def encode_team_name(name: str | None, mapping: dict[str, int]) -> int:
    text = str(name or "").strip()
    if not text or text == UNK_NAME:
        return UNK_ID
    return int(mapping.get(text, UNK_ID))


def side_team_names(team_a: str, team_b: str, attacker: str) -> tuple[str, str]:
    side = str(attacker or "").strip().upper()
    if side == "B":
        return team_b, team_a
    return team_a, team_b


def freeze_team_vocab(
    frame: pd.DataFrame,
    *,
    manifest: dict[str, Any] | None = None,
) -> list[str]:
    """Org names seen on development series only."""
    work = frame
    if manifest is not None:
        series_ids = _development_series_ids(manifest)
        if "series_id" in frame.columns and series_ids:
            work = frame[frame["series_id"].astype(str).isin(series_ids)]
    elif "role" in frame.columns:
        work = frame[frame["role"].astype(str) == DEVELOPMENT]
    names: set[str] = set()
    for col in ("team_A", "team_B"):
        if col not in work.columns:
            continue
        for val in work[col].fillna("").astype(str):
            text = val.strip()
            if text and text != UNK_NAME:
                names.add(text)
    return sorted(names)


def attach_team_priors(
    frame: pd.DataFrame,
    *,
    catalog: pd.DataFrame | None = None,
    catalog_path: Path | None = None,
    manifest: dict[str, Any] | None = None,
    pool: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Join catalog orgs onto rows; encode atk_team / def_team. Unseen → UNK."""
    if "map_id" not in frame.columns or "attacker" not in frame.columns:
        raise ValueError("team_prior needs map_id and attacker")
    teams = catalog if catalog is not None else load_catalog_teams(catalog_path)
    out = frame.copy()
    out["map_id"] = out["map_id"].astype(str)
    meta = teams[["map_id", "team_A", "team_B"]].copy()
    meta["map_id"] = meta["map_id"].astype(str)
    out = out.merge(meta.drop_duplicates("map_id", keep="last"), on="map_id", how="left")
    out["team_A"] = out["team_A"].fillna("").astype(str)
    out["team_B"] = out["team_B"].fillna("").astype(str)
    frozen = list(pool) if pool is not None else freeze_team_vocab(out, manifest=manifest)
    mapping = team_id_map(frozen)
    cats = _id_categories(frozen)
    atk_ids: list[int] = []
    def_ids: list[int] = []
    for team_a, team_b, attacker in zip(
        out["team_A"].to_numpy(),
        out["team_B"].to_numpy(),
        out["attacker"].astype(str).to_numpy(),
    ):
        atk_name, def_name = side_team_names(str(team_a), str(team_b), str(attacker))
        atk_ids.append(encode_team_name(atk_name, mapping))
        def_ids.append(encode_team_name(def_name, mapping))
    out["atk_team"] = pd.Categorical(atk_ids, categories=cats)
    out["def_team"] = pd.Categorical(def_ids, categories=cats)
    return out, frozen, mapping
