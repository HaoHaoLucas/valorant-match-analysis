"""Append-only true holdout. Never rebuild ``split_manifest.json``.

Production append lives in ``lightgbm.splits.append_holdout_records``. This
module is the sequence/fusion-side stub: load holdout series, score once,
refuse a split-manifest rewrite.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lightgbm.columns import HOLDOUT_MANIFEST, SPLIT_MANIFEST
from lightgbm.metrics import score_pack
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
    """Score predictions on holdout series. Fit nothing. Do not touch split_manifest."""
    ids = holdout_series_ids(holdout_path)
    manifest = split_manifest_path if split_manifest_path is not None else SPLIT_MANIFEST
    if manifest.is_file():
        split = json.loads(manifest.read_text(encoding="utf-8"))
        known = {str(row["series_id"]) for row in split["series"]}
        if ids & known:
            raise ValueError("holdout includes previously assigned series")
    if "series_id" not in frame.columns:
        raise ValueError("frame needs series_id")
    mask = frame["series_id"].astype(str).isin(ids)
    if "role" in frame.columns:
        mask &= frame["role"].eq(HOLDOUT)
    if "is_main_eval" in frame or "t" in frame:
        from lightgbm.protocol import grid_mask
        mask &= grid_mask(frame)
    sub = frame.loc[mask]
    pred = np.asarray(p, dtype=float)
    if pred.shape != (len(frame),):
        raise ValueError("p length must match frame")
    if len(sub) == 0:
        return {"scored": False, "fitted": False, "n": 0, "role": HOLDOUT}
    values = pred[mask.to_numpy()]
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("invalid or missing holdout probabilities")
    if set(sub.series_id.astype(str)) != ids:
        raise ValueError("incomplete registered holdout coverage")
    keys = ["map_id", "round_num"] + (["t"] if "t" in sub else [])
    if sub.duplicated(keys).any():
        raise ValueError("duplicate holdout keys")
    # This legacy diagnostic cannot authorize deployment. Keep one keyed record
    # per manifest so repeated calls cannot repeatedly score the same samples.
    dest = holdout_path if holdout_path is not None else HOLDOUT_PATH
    with dest.with_suffix(".predictions.parquet").open("xb") as stream:
        sub[["series_id", *keys, "y"]].assign(p=values).to_parquet(stream, index=False)
    pack = score_pack(sub, values)
    pack.update({"scored": True, "fitted": False, "role": HOLDOUT})
    return pack
