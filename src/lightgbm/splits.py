"""Frozen chronological series splits shared by every model family."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .columns import FEATURE_SCHEMA_VERSION, HOLDOUT_MANIFEST, ROOT
except ImportError:
    from columns import FEATURE_SCHEMA_VERSION, HOLDOUT_MANIFEST, ROOT


MANIFEST_VERSION = 2
DEVELOPMENT = "development"
LOCKED_REPORT_ONLY = "locked_report_only"
HOLDOUT = "holdout"

INNER_ES_TAIL_FRAC = 0.20
INNER_ES_MAX_ROUNDS = 1500
INNER_ES_PATIENCE = 50
INNER_ES_NO_TAIL_ROUNDS = 200

EXCLUDED_ROLES = frozenset({LOCKED_REPORT_ONLY, HOLDOUT})


def infer_tier(frame: pd.DataFrame) -> pd.Series:
    """Map each row to VCT or VCL. Missing metadata defaults to VCT."""
    n = len(frame)
    index = frame.index
    raw: pd.Series | None = None
    known: pd.Series | None = None
    if "tier" in frame.columns:
        raw = frame["tier"].fillna("").astype(str).str.upper()
        known = raw.isin(["VCT", "VCL"])
        if bool(known.all()) and n > 0:
            return raw

    if "event_name" in frame.columns:
        event = frame["event_name"].fillna("").astype(str)
    else:
        event = pd.Series([""] * n, index=index, dtype=str)
    if "circuit" in frame.columns:
        circuit = frame["circuit"].fillna("").astype(str)
    else:
        circuit = pd.Series([""] * n, index=index, dtype=str)
    blob = (event + " " + circuit).str.lower()
    inferred = pd.Series(
        np.where(blob.str.contains("challengers") | blob.str.contains("vcl"), "VCL", "VCT"),
        index=index,
    )
    if raw is not None and known is not None:
        return pd.Series(np.where(known.to_numpy(), raw.to_numpy(), inferred.to_numpy()), index=index)
    return inferred


def calendar_day(values) -> pd.Series:
    """UTC calendar day as YYYY-MM-DD. Catalog dates are already date-only strings."""
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    out = parsed.dt.strftime("%Y-%m-%d")
    return out


def _series_table(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame[["series_id"]].copy()
    if "start_date" not in frame.columns:
        raise ValueError("frame missing start_date")
    work["start_date"] = pd.to_datetime(frame["start_date"], errors="coerce", utc=True)
    work["day"] = calendar_day(work["start_date"])
    work["tier"] = infer_tier(frame).to_numpy()
    series = work.groupby("series_id", as_index=False).agg(
        start_date=("start_date", "min"),
        day=("day", "min"),
        tier=("tier", "first"),
    )
    if series["day"].isna().any() | (series["day"] == "NaT").any():
        missing = series.loc[series["day"].isna() | (series["day"] == "NaT"), "series_id"].astype(str).tolist()
        raise ValueError(f"series missing start_date: {missing[:10]}")
    series["_series_sort"] = series["series_id"].astype(str)
    return series.sort_values(["day", "_series_sort"], kind="stable").drop(columns="_series_sort")


def choose_locked_cutoff(
    series: pd.DataFrame,
    *,
    development_fraction: float = 0.8,
) -> str:
    """Earliest calendar day whose pre-day series count is closest to `fraction` of all series.

    The cutoff day itself is entirely locked. Same-day series are never split.
    """
    days = sorted(d for d in series["day"].unique() if d and d != "NaT")
    if not days:
        raise ValueError("no calendar days in series table")
    n = len(series)
    target = development_fraction * n
    best_day = days[0]
    best_dist = None
    for day in days:
        n_before = int((series["day"] < day).sum())
        dist = abs(n_before - target)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_day = day
    return str(best_day)


def _date_block_sizes(n_dates: int, n_blocks: int) -> list[int]:
    if n_dates < n_blocks:
        raise ValueError(f"need at least {n_blocks} development dates, got {n_dates}")
    base, rem = divmod(n_dates, n_blocks)
    sizes = [base] * n_blocks
    for i in range(rem):
        sizes[n_blocks - 1 - i] += 1
    return sizes


def _assign_development_folds(dev_days: list[str], n_folds: int) -> dict[str, int | None]:
    n_blocks = n_folds + 1
    sizes = _date_block_sizes(len(dev_days), n_blocks)
    fold_of_day: dict[str, int | None] = {}
    idx = 0
    for block, size in enumerate(sizes):
        chunk = dev_days[idx : idx + size]
        idx += size
        fold = None if block == 0 else block
        for day in chunk:
            fold_of_day[day] = fold
    return fold_of_day


def create_split_manifest(
    frame: pd.DataFrame,
    path: Path,
    *,
    n_folds: int = 5,
    development_fraction: float = 0.8,
) -> dict[str, Any]:
    """Create the immutable date-atomic series-level split contract."""
    series = _series_table(frame)
    n = len(series)
    if n < n_folds + 2:
        raise ValueError(f"need at least {n_folds + 2} series, got {n}")
    cutoff = choose_locked_cutoff(series, development_fraction=development_fraction)
    dev = series[series["day"] < cutoff].reset_index(drop=True)
    locked = series[series["day"] >= cutoff].reset_index(drop=True)
    dev_days = sorted(d for d in dev["day"].unique() if d and d != "NaT")
    if len(dev_days) < n_folds + 1:
        raise ValueError(
            f"development prefix has {len(dev_days)} dates; need at least {n_folds + 1} for date-atomic folds"
        )
    fold_of_day = _assign_development_folds(dev_days, n_folds)

    records: list[dict[str, Any]] = []
    for row in dev.itertuples(index=False):
        records.append(
            {
                "series_id": str(row.series_id),
                "start_date": str(row.day),
                "tier": str(row.tier),
                "role": DEVELOPMENT,
                "validation_fold": fold_of_day[str(row.day)],
            }
        )
    for row in locked.itertuples(index=False):
        records.append(
            {
                "series_id": str(row.series_id),
                "start_date": str(row.day),
                "tier": str(row.tier),
                "role": LOCKED_REPORT_ONLY,
                "validation_fold": None,
            }
        )

    payload = {
        "schema_version": MANIFEST_VERSION,
        "n_folds": n_folds,
        "cutoff_date": cutoff,
        "policy": {
            "atomic_key": "start_date calendar day",
            "ordering": "calendar_day then series_id for stable sort only; series_id never chunks",
            "development": "start_date strictly before cutoff_date",
            "locked": "entire cutoff day and later; same day is never split",
            "folds": (
                "development dates split into n_folds+1 consecutive date blocks; "
                "block 0 is train prefix (no OOF); blocks 1..n_folds are fold val; remainder dates go to later blocks"
            ),
            "outer_train": "all start_date strictly earlier than fold-k val min date",
            "calibration": "beta on earlier-fold VCT OOF only; fold 1 has no calibrated predictions",
            "china": "no special case",
        },
        "series": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_split_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != MANIFEST_VERSION:
        raise ValueError(f"unsupported split manifest version: {payload.get('schema_version')}")
    return payload


def _manifest_usable(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _git_hash() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def append_holdout_records(
    records: list[dict[str, Any]],
    path: Path | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Append-only holdout lines. Never rewrite split_manifest.json."""
    dest = path if path is not None else HOLDOUT_MANIFEST
    dest.parent.mkdir(parents=True, exist_ok=True)
    stamp = {
        "git_hash": _git_hash(),
        "schema_version": FEATURE_SCHEMA_VERSION,
        "model_hash": None,
    }
    if extra:
        stamp.update(extra)
    with dest.open("a", encoding="utf-8") as handle:
        for row in records:
            payload = dict(stamp)
            payload.update(row)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _load_holdout_series(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["series_id", "start_date", "tier", "role", "validation_fold"])
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame(columns=["series_id", "start_date", "tier", "role", "validation_fold"])
    frame = pd.DataFrame(rows)
    frame["series_id"] = frame["series_id"].astype(str)
    frame["role"] = HOLDOUT
    frame["validation_fold"] = None
    keep = [c for c in ["series_id", "start_date", "tier", "role", "validation_fold"] if c in frame.columns]
    return frame[keep].drop_duplicates("series_id")


def attach_split_manifest(
    frame: pd.DataFrame,
    path: Path,
    *,
    n_folds: int = 5,
    create: bool = True,
    rebuild: bool = False,
    holdout_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    holdout_file = holdout_path if holdout_path is not None else HOLDOUT_MANIFEST
    created = False
    if rebuild or not _manifest_usable(path):
        if not create and not rebuild:
            raise FileNotFoundError(path)
        payload = create_split_manifest(frame, path, n_folds=n_folds)
        created = True
    else:
        payload = load_split_manifest(path)

    manifest = pd.DataFrame(payload["series"])
    manifest["series_id_key"] = manifest["series_id"].astype(str)
    expected = set(manifest["series_id_key"])
    actual = set(frame["series_id"].astype(str))
    new_ids = actual - expected
    absent = sorted(expected - actual)
    if absent:
        raise ValueError(
            "split_manifest series missing from dataset; "
            f"absent={absent[:10]}. Do not silently drop frozen series."
        )

    if new_ids:
        new_frame = frame[frame["series_id"].astype(str).isin(new_ids)].copy()
        new_table = _series_table(new_frame)
        manifest_days = set(manifest["start_date"].astype(str))
        overlap_days = sorted(d for d in new_table["day"].unique() if d in manifest_days)
        if overlap_days:
            bad = new_table[new_table["day"].isin(overlap_days)]["series_id"].astype(str).tolist()
            raise ValueError(
                "new series share a start_date already in split_manifest; "
                f"days={overlap_days[:10]} series={bad[:10]}. Refusing silent merge."
            )
        holdout_rows = [
            {
                "series_id": str(row.series_id),
                "start_date": str(row.day),
                "tier": str(row.tier),
                "role": HOLDOUT,
                "validation_fold": None,
            }
            for row in new_table.itertuples(index=False)
        ]
        already = set(_load_holdout_series(holdout_file)["series_id"].astype(str)) if holdout_file.exists() else set()
        to_append = [r for r in holdout_rows if r["series_id"] not in already]
        if to_append:
            append_holdout_records(to_append, holdout_file)

    holdout = _load_holdout_series(holdout_file)
    roles = manifest[["series_id_key", "role", "validation_fold"]].copy()
    if len(holdout):
        extra = holdout.rename(columns={"series_id": "series_id_key"})
        extra = extra[["series_id_key", "role", "validation_fold"]].copy()
        extra = extra[~extra["series_id_key"].isin(roles["series_id_key"])]
        extra["validation_fold"] = pd.array(extra["validation_fold"], dtype="Int64")
        roles["validation_fold"] = pd.array(roles["validation_fold"], dtype="Int64")
        if len(extra):
            roles = pd.concat([roles, extra], ignore_index=True)

    out = frame.copy()
    out["series_id_key"] = out["series_id"].astype(str)
    out = out.merge(roles, on="series_id_key", how="left", validate="many_to_one")
    out = out.drop(columns="series_id_key")
    missing_role = out["role"].isna()
    if missing_role.any():
        bad = out.loc[missing_role, "series_id"].astype(str).unique().tolist()
        raise ValueError(f"series without split role after attach: {bad[:10]}")
    out["validation_fold"] = pd.array(out["validation_fold"], dtype="Int64")
    out["time_split"] = np.select(
        [
            out["role"].eq(LOCKED_REPORT_ONLY),
            out["role"].eq(HOLDOUT),
        ],
        ["dev_future", "holdout"],
        default="dev",
    )
    payload = dict(payload)
    payload["_created"] = created
    return out, payload


def development_only(frame: pd.DataFrame) -> pd.DataFrame:
    if "role" not in frame.columns:
        raise ValueError("frame missing role from split_manifest")
    if frame["role"].isin(EXCLUDED_ROLES).all() and len(frame):
        raise ValueError("no development rows remain after excluding locked/holdout")
    return frame.loc[frame["role"] == DEVELOPMENT].copy()


def manifest_group_folds(frame: pd.DataFrame) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Return (fold, train rows, validation rows) from the frozen manifest."""
    required = {"role", "validation_fold", "start_date"}
    if not required.issubset(frame.columns):
        raise ValueError(f"frame missing manifest columns: {sorted(required - set(frame.columns))}")
    if frame["role"].isin(EXCLUDED_ROLES).any():
        raise ValueError("locked_report_only/holdout rows must be removed before constructing folds")
    if (frame["role"] != DEVELOPMENT).any():
        raise ValueError("non-development rows must be removed before constructing folds")
    days = calendar_day(frame["start_date"])
    values = frame["validation_fold"]
    fold_values = sorted(int(v) for v in values.dropna().unique())
    folds: list[tuple[int, np.ndarray, np.ndarray]] = []
    for fold in fold_values:
        va_mask = (values == fold).fillna(False).to_numpy(dtype=bool)
        if not va_mask.any():
            raise ValueError(f"manifest fold {fold} is empty")
        va_min_day = min(days.to_numpy()[va_mask])
        tr_mask = (days.to_numpy() < va_min_day)
        tr = np.flatnonzero(tr_mask)
        va = np.flatnonzero(va_mask)
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f"manifest fold {fold} is empty")
        folds.append((fold, tr, va))
    return folds


def inner_early_stop_indices(
    frame: pd.DataFrame,
    train_rows: np.ndarray,
    *,
    tail_frac: float = INNER_ES_TAIL_FRAC,
    tier: str | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Split outer-train rows into date prefix / last-20% tail.

    Returns (prefix_rows, tail_rows, use_early_stop). Tail dates are a subset of
    outer-train dates. If `tier` is set, only that tier's outer-train dates are used.
    A single outer-train date disables early stopping.
    """
    rows = np.asarray(train_rows, dtype=int)
    if tier is not None:
        tiers = infer_tier(frame).to_numpy()
        rows = rows[tiers[rows] == tier]
    if len(rows) == 0:
        return rows, np.array([], dtype=int), False
    days = calendar_day(frame.iloc[rows]["start_date"]).to_numpy()
    uniq = sorted(d for d in pd.unique(days) if d and d != "NaT")
    if len(uniq) <= 1:
        return rows, np.array([], dtype=int), False
    n_tail = max(1, int(len(uniq) * tail_frac))
    n_tail = min(n_tail, len(uniq) - 1)
    tail_days = set(uniq[-n_tail:])
    prefix_days = set(uniq[:-n_tail])
    prefix = rows[np.isin(days, list(prefix_days))]
    tail = rows[np.isin(days, list(tail_days))]
    if len(prefix) == 0 or len(tail) == 0:
        return rows, np.array([], dtype=int), False
    return prefix, tail, True


MIX_SIMPLICITY_ORDER = ("vct", "alpha_0.25", "alpha_0.5", "alpha_1.0", "vcl_pretrain_vct")
KNOWN_MIXES = frozenset({"vct", "alpha", "vcl_pretrain_vct", "vct_vcl"})


def mix_candidates() -> list[dict[str, Any]]:
    """Canonical mix recipes. α=1 is labeled alpha_1.0 (old vct_vcl is an alias)."""
    return [
        {"name": "vct", "mix": "vct", "vcl_alpha": 0.0},
        {"name": "alpha_0.25", "mix": "alpha", "vcl_alpha": 0.25},
        {"name": "alpha_0.5", "mix": "alpha", "vcl_alpha": 0.5},
        {"name": "alpha_1.0", "mix": "alpha", "vcl_alpha": 1.0},
        {"name": "vcl_pretrain_vct", "mix": "vcl_pretrain_vct", "vcl_alpha": 1.0},
    ]


def resolve_mix(mix: str, vcl_alpha: float | None = None) -> tuple[str, float]:
    """Return canonical (mix, alpha). vct_vcl aliases alpha=1. alpha=0 aliases vct."""
    if mix not in KNOWN_MIXES:
        raise ValueError(f"unknown mix {mix}")
    if mix == "vct_vcl":
        return "alpha", 1.0
    if mix == "vct":
        return "vct", 0.0
    if mix == "vcl_pretrain_vct":
        return "vcl_pretrain_vct", 1.0
    if vcl_alpha is None:
        raise ValueError("mix=alpha requires vcl_alpha")
    alpha = float(vcl_alpha)
    if alpha < 0:
        raise ValueError("vcl_alpha must be >= 0")
    if alpha == 0.0:
        return "vct", 0.0
    return "alpha", alpha


def mix_label(mix: str, vcl_alpha: float | None = None) -> str:
    mix, alpha = resolve_mix(mix, vcl_alpha)
    if mix == "vct":
        return "vct"
    if mix == "vcl_pretrain_vct":
        return "vcl_pretrain_vct"
    if abs(alpha - 0.25) < 1e-12:
        return "alpha_0.25"
    if abs(alpha - 0.5) < 1e-12:
        return "alpha_0.5"
    if abs(alpha - 1.0) < 1e-12:
        return "alpha_1.0"
    return f"alpha_{alpha:g}"


def training_rows_for_mix(
    frame: pd.DataFrame,
    rows: np.ndarray,
    mix: str,
    vcl_alpha: float | None = None,
) -> np.ndarray:
    """Filter outer-train rows for a mix. Validation rows are never passed here."""
    mix, alpha = resolve_mix(mix, vcl_alpha)
    rows = np.asarray(rows, dtype=int)
    if mix == "vct" or alpha == 0.0:
        tier = infer_tier(frame).to_numpy()
        return rows[tier[rows] == "VCT"]
    return rows


def chronological_group_folds(
    frame: pd.DataFrame,
    n_folds: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Legacy in-memory splitter for small tests; training uses the manifest."""
    series_date = _series_table(frame).set_index("series_id")["start_date"]
    ids = list(series_date.index)
    n = len(ids)
    if n < n_folds + 1:
        raise ValueError(f"need at least {n_folds + 1} series for chronological CV, got {n}")
    rank_of = {sid: i for i, sid in enumerate(ids)}
    ranks = np.array([rank_of[s] for s in frame["series_id"].to_numpy()])
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_folds):
        cut = int(n * (i + 1) / (n_folds + 1))
        cut2 = int(n * (i + 2) / (n_folds + 1)) if i < n_folds - 1 else n
        tr = np.where(ranks < cut)[0]
        va = np.where((ranks >= cut) & (ranks < cut2))[0]
        if len(tr) and len(va):
            folds.append((tr, va))
    if len(folds) < 2:
        raise ValueError("chronological CV produced fewer than 2 usable folds")
    return folds


def apply_mix(frame: pd.DataFrame, mix: str, vcl_alpha: float | None = None) -> pd.DataFrame:
    """Scale VCL train_weight by α. Does not drop or add validation series.

    VCT row weights are unchanged. α=0 (mix=vct) leaves weights alone; VCL train
    rows are dropped later via training_rows_for_mix. Re-applying is idempotent
    because the unscaled weight is stored as train_weight_raw.
    """
    mix, alpha = resolve_mix(mix, vcl_alpha)
    out = frame.copy()
    out["tier"] = infer_tier(out)
    if "train_weight" not in out.columns:
        raise ValueError("frame missing train_weight")
    raw = out["train_weight_raw"] if "train_weight_raw" in out.columns else out["train_weight"]
    raw = raw.astype(float)
    out["train_weight_raw"] = raw
    weights = raw.to_numpy(dtype=float, copy=True)
    if mix == "alpha":
        vcl = out["tier"].to_numpy() == "VCL"
        weights[vcl] = weights[vcl] * alpha
    out["train_weight"] = weights
    out["mix_name"] = mix_label(mix, alpha)
    out["vcl_alpha"] = float(alpha)
    return out.reset_index(drop=True)
