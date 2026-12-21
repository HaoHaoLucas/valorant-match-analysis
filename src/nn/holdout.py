"""Append-only true holdout. Never rebuild ``split_manifest.json``.

Production append lives in ``lightgbm.splits.append_holdout_records``. This
module is the sequence/fusion-side stub: load holdout series, score once,
refuse a split-manifest rewrite.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lightgbm.columns import HOLDOUT_MANIFEST, SPLIT_MANIFEST
from lightgbm.metrics import score_pack
from lightgbm.protocol import BLIND_MIN_SERIES, KEYS, LAST_EVALUATED_DAY, grid_mask
from lightgbm.splits import HOLDOUT, append_holdout_records

from .config import HOLDOUT_PATH


class SplitManifestFrozenError(RuntimeError):
    """split_manifest.json is date-atomic and read-only after the first write."""


def refuse_rebuild_split_manifest(path: Path | None = None) -> None:
    dest = path if path is not None else SPLIT_MANIFEST
    raise SplitManifestFrozenError(
        f"{dest} is frozen. New dates go to append-only {HOLDOUT_MANIFEST.name}; "
        "do not call create_split_manifest / --rebuild-manifest from sequence or fusion."
    )


def append_holdout(
    records: list[dict[str, Any]],
    path: Path | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    dest = path if path is not None else HOLDOUT_PATH
    append_holdout_records(records, dest, extra=extra)
    return dest


def load_holdout_records(path: Path | None = None) -> list[dict[str, Any]]:
    dest = path if path is not None else HOLDOUT_PATH
    if not dest.exists() or dest.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    with dest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def holdout_series_ids(path: Path | None = None) -> set[str]:
    return {str(row["series_id"]) for row in load_holdout_records(path) if "series_id" in row}


def score_holdout_once(
    frame: pd.DataFrame,
    p: object,
    *,
    holdout_path: Path | None = None,
    split_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """One diagnostic on registered new series. Only the paired trial can advise a switch."""
    records = load_holdout_records(holdout_path)
    empty = {"scored": False, "fitted": False, "n": 0, "role": HOLDOUT}
    if not records:
        return empty
    ids = {str(row["series_id"]) for row in records}
    manifest = split_manifest_path if split_manifest_path is not None else SPLIT_MANIFEST
    if not manifest.is_file():
        raise ValueError("missing frozen exclusion manifest")
    previous = json.loads(manifest.read_text(encoding="utf-8")).get("series")
    if not previous or len(records) != len(ids):
        raise ValueError("empty exclusion set or repeated registered holdout series")
    if ids & {str(row["series_id"]) for row in previous}:
        raise ValueError("holdout includes previously assigned series")
    cutoff = max([LAST_EVALUATED_DAY, *(date.fromisoformat(str(r["start_date"])[:10]) for r in previous)])
    dates = {}
    for row in records:
        sid = str(row["series_id"])
        day = date.fromisoformat(str(row.get("start_date", "")))
        if (day <= cutoff or row.get("tier") != "VCT" or row.get("role") != HOLDOUT
                or not sid.isdecimal() or sid != str(int(sid))):
            raise ValueError("expected a new, later VCT holdout series")
        dates[sid] = day.isoformat()
    if len(ids) < BLIND_MIN_SERIES:
        return {**empty, "reason": "insufficient_registered_series"}
    required = {"series_id", "tier", "role", "start_date", "y", "action_ms", "terminal_t", *KEYS}
    if missing := required - set(frame):
        raise ValueError(f"holdout needs dated action grid: {sorted(missing)}")
    mask = frame["series_id"].astype(str).isin(ids)
    registered = frame.loc[mask]
    matched = registered.series_id.astype(str)
    if (not registered.role.eq(HOLDOUT).fillna(False).all()
            or not registered.tier.eq("VCT").fillna(False).all()
            or not registered.start_date.astype(str).str[:10].eq(matched.map(dates)).all()
            or not registered.map_id.astype(str).str.fullmatch(r"[0-9]+-m[1-5]").all()
            or not registered.map_id.astype(str).str.split("-").str[0].eq(matched).all()):
        raise ValueError("holdout identity, date, tier or role mismatch")
    mask &= grid_mask(frame)
    sub = frame.loc[mask]
    pred = np.asarray(p, dtype=float)
    if pred.shape != (len(frame),):
        raise ValueError("p length must match frame")
    if sub.empty:
        return empty
    values = pred[mask.to_numpy()]
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("invalid or missing holdout probabilities")
    if set(sub.series_id.astype(str)) != ids:
        raise ValueError("incomplete registered holdout coverage")
    if (sub.duplicated(KEYS).any() or sub[KEYS].isna().any().any()
            or not sub.y.isin((0, 1)).all() or sub.groupby(KEYS[:2]).y.nunique().gt(1).any()):
        raise ValueError("duplicate or invalid holdout keys or labels")
    # This legacy diagnostic cannot authorize deployment. Keep one keyed record
    # per manifest so repeated calls cannot repeatedly score the same samples.
    dest = holdout_path if holdout_path is not None else HOLDOUT_PATH
    with dest.with_suffix(".predictions.parquet").open("xb") as stream:
        sub[["series_id", "start_date", "tier", *KEYS, "y"]].assign(p=values).to_parquet(stream, index=False)
    pack = score_pack(sub, values)
    pack.update({"scored": True, "fitted": False, "role": HOLDOUT})
    return pack
