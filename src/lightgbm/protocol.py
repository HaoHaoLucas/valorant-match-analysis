"""Common action grid and strict out-of-fold prediction contracts."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["map_id", "round_num", "t"]
META = ["series_id", "tier", "y", "fold"]
PROTOCOL_VERSION = 2
CALIBRATION_POLICY = "earlier-vct-raw-beta-blend-v1"
LIMITS = {"overall": 0.0, "5v5_unplanted": 0.002, "pistol": 0.002, "post_plant": 0.002}
RESAMPLES = 1000
SEED = 42
BLIND_MIN_SERIES = 30
LAST_EVALUATED_DAY = date(2026, 8, 31)


def passes_gate(name: str, series: int, upper: float) -> bool:
    """A missing or degenerate sample cannot demonstrate non-inferiority."""
    limit = LIMITS[name]
    if series < 2 or not np.isfinite(upper):
        return False
    return bool(upper < limit if name == "overall" else upper <= limit)


def grid_mask(frame: pd.DataFrame) -> pd.Series:
    """Only pre-terminal action ticks. Coincident grid/event ticks count once."""
    required = {"is_main_eval", "sample_kind", "is_terminal"}
    if missing := required - set(frame):
        raise ValueError(f"missing action-grid columns: {sorted(missing)}")
    keep = (
        frame["is_main_eval"].eq(True)
        & frame["is_terminal"].eq(False)
        & frame["sample_kind"].isin(["grid", "grid_and_event"])
    )
    if "action_ms" in frame:
        keep &= frame["action_ms"].ge(0)
    if {"terminal_t", "t"} <= set(frame):
        keep &= frame["terminal_t"].isna() | frame["t"].lt(frame["terminal_t"])
    return keep.fillna(False)


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_digest(frame: pd.DataFrame) -> str:
    """Include values, order, data types and encoding vocabularies."""
    h = hashlib.sha256()
    for name, col in frame.items():
        cats = col.cat.categories.tolist() if isinstance(col.dtype, pd.CategoricalDtype) else None
        h.update(json.dumps([name, str(col.dtype), cats], default=str).encode())
        h.update(pd.util.hash_pandas_object(col, index=False).to_numpy(dtype="<u8").tobytes())
    return h.hexdigest()


def cache_contract(frame, *, model, schema, config, dependencies=()):
    return {
        "protocol": PROTOCOL_VERSION,
        "schema": schema,
        "model": model,
        "calibration_policy": CALIBRATION_POLICY,
        "data_sha256": frame_digest(frame),
        "inputs": {path.name: file_digest(path) for path in dependencies},
        "config": json.loads(json.dumps(config, sort_keys=True, default=str)),
    }


def expected_oof(frame: pd.DataFrame) -> pd.DataFrame:
    if "role" in frame and not frame["role"].eq("development").all():
        raise ValueError("non-development rows in OOF frame")
    columns = KEYS + ["series_id", "tier", "y", "validation_fold"]
    return frame.loc[frame["validation_fold"].notna(), columns].rename(columns={"validation_fold": "fold"})


def checked_oof(left: pd.DataFrame, right: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One-to-one pairing on the full expected population, keeping left order."""

    def standard(df):
        if "validation_fold" in df and "fold" not in df:
            df = df.rename(columns={"validation_fold": "fold"})
        if missing := set(KEYS + META) - set(df):
            raise ValueError(f"OOF missing identity fields: {sorted(missing)}")
        if df[KEYS + META].isna().any().any() or df.duplicated(KEYS).any():
            raise ValueError("OOF has null identities or duplicate prediction keys")
        return df

    a, b = standard(left), standard(right)
    if len(a) != len(b):
        raise ValueError(f"OOF coverage mismatch: {len(a)} vs {len(b)}")
    if set(columns) & set(a.columns):
        raise ValueError("output prediction columns already exist")
    if missing := set(columns) - set(b):
        raise ValueError(f"OOF missing prediction fields: {sorted(missing)}")
    if all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in KEYS):
        # Full grids are normally serialized in this order. Avoid copying and
        # sorting millions of rows in a hash join for each model.
        merged = a.copy(deep=False)
        for name in columns:
            merged[name] = b[name].to_numpy()
        check = b
    else:
        rhs = b[KEYS + META + columns].rename(columns={c: f"__check_{c}" for c in META})
        merged = a.merge(rhs, on=KEYS, how="left", validate="one_to_one", sort=False)
        check = {c: merged.pop(f"__check_{c}") for c in META}
    for name in META:
        x, y = merged[name], check[name]
        if name in ("series_id", "tier") and x.dtype != y.dtype:
            x, y = x.astype(str), y.astype(str)
        if y.isna().any() or not np.array_equal(x.to_numpy(), y.to_numpy()):
            raise ValueError(f"OOF key or {name} mismatch")
    for name in columns:
        valid = merged["fold"].ge(2) if name == "nested_calibrated_p" else slice(None)
        values = merged.loc[valid, name].to_numpy(dtype=float)
        if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
            raise ValueError(f"OOF invalid probabilities in {name}")
    return merged


def aligned_probabilities(frame, oof, column):
    expected = expected_oof(frame)
    aligned = checked_oof(expected, oof, [column])
    out = np.full(len(frame), np.nan)
    out[frame["validation_fold"].notna().to_numpy()] = aligned[column].to_numpy(dtype=float)
    return out


def tree_contract(path: Path):
    """The training CLI and NN consumer project different columns from the same source."""
    try:
        from . import columns as c
    except ImportError:
        import columns as c
    root = Path(__file__).parent
    inputs = [
        c.resolve_parquet(),
        c.SPLIT_MANIFEST,
        c.AGENT_POOL_PATH,
        c.WEAPON_POOL_PATH,
        c.PID_POOL_PATH,
        c.OUT_DIR / "map_meta.parquet",
    ]
    inputs += [
        root / f"{name}.py"
        for name in (
            "columns",
            "train",
            "enhanced",
            "map_meta",
            "splits",
            "calibrate",
            "protocol",
        )
    ]
    return {
        "protocol": PROTOCOL_VERSION,
        "schema": c.FEATURE_SCHEMA_VERSION,
        "model": path.stem,
        "calibration_policy": CALIBRATION_POLICY,
        "inputs": {p.name: file_digest(p) if p.exists() else None for p in inputs},
    }


def read_tree_oof(path: Path, frame):
    return read_cached_oof(path, frame, tree_contract(path))


def _record_digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_cached_oof(
    path: Path, frame, contract: dict, *, aligned=False, expected_calibrator: str | None = None
) -> pd.DataFrame:
    sidecar = path.with_suffix(".contract.json")
    if not sidecar.is_file():
        raise ValueError("unversioned OOF cache: rebuild predictions")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("malformed OOF cache metadata")
    signature = meta.pop("record_sha256", None)
    # Standalone caches bind the selected calibrator to the file digest.
    # Experiment runners additionally check the independent result record.
    if (
        (signature is None and expected_calibrator is None)
        or (signature is not None and signature != _record_digest(meta))
        or (expected_calibrator is not None and meta.get("calibrator") != expected_calibrator)
        or meta.get("contract") != contract
        or meta.get("oof_sha256") != file_digest(path)
    ):
        raise ValueError("OOF cache mismatch: rebuild predictions for the current inputs")
    if meta.get("calibrator") not in ("raw", "beta", "blend_beta_0.5"):
        raise ValueError("invalid OOF calibration")
    df = pd.read_parquet(path)
    paired = checked_oof(expected_oof(frame), df, ["raw_p", "nested_calibrated_p"])
    if meta["calibrator"] == "raw":
        mask = df["fold"].ge(2)
        if not np.array_equal(df.loc[mask, "raw_p"], df.loc[mask, "nested_calibrated_p"]):
            raise ValueError("cached raw calibration is inconsistent")
    return paired if aligned else df


def seal_oof(path: Path, contract: dict, calibrator: str) -> None:
    if calibrator not in ("raw", "beta", "blend_beta_0.5"):
        raise ValueError("invalid OOF calibration")
    record = {
        "contract": contract,
        "oof_sha256": file_digest(path),
        "calibrator": calibrator,
    }
    record["record_sha256"] = _record_digest(record)
    path.with_suffix(".contract.json").write_text(
        json.dumps(record, sort_keys=True, indent=2), encoding="utf-8"
    )
