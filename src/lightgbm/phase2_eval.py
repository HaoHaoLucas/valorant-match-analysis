"""Fixed-spec Phase 2 ablation selection and one-shot final holdout evaluation.

This module deliberately runs as a script so it can import the installed
LightGBM package rather than this source directory named ``lightgbm``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent


if __package__:
    from .installed_lightgbm import load_installed
else:
    from installed_lightgbm import load_installed


lgb = load_installed()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from metrics import score_pack
from phase2 import validated_split
from protocol import BLIND_MIN_SERIES, KEYS, LAST_EVALUATED_DAY, LIMITS, RESAMPLES, SEED, file_digest, grid_mask


ABLATIONS = ("baseline", "replay_only", "history_only", "combined")
NO_HISTORY = ("baseline", "replay_only")
FINAL_SCORE_SOURCE = {"baseline": "replay_only", "replay_only": "replay_only", "history_only": "combined", "combined": "combined"}
HISTORY_COLUMNS = (
    "atk_pre_elo", "def_pre_elo", "pre_elo_diff",
    "atk_pre_map_attack_rate", "def_pre_map_defense_rate",
    "atk_pre_effective_rounds", "def_pre_effective_rounds",
    "atk_pre_roster_continuity", "def_pre_roster_continuity",
    "atk_pre_roster_missing", "def_pre_roster_missing", "history_missing",
)
FIXED_PARAMS = {
    "objective": "binary", "metric": "None", "learning_rate": 0.05, "num_leaves": 15,
    "min_data_in_leaf": 20, "feature_fraction": 0.85, "bagging_fraction": 0.8,
    "bagging_freq": 1, "seed": 42, "verbose": -1,
}


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    manifest = validated_split(run_dir)
    if manifest["status"] == "holdout_ready":
        targets = [row for row in manifest["series"] if row["role"] == "holdout" and row["tier"] == "VCT"]
        if len(targets) < BLIND_MIN_SERIES or any(row["start_date"] <= LAST_EVALUATED_DAY.isoformat() for row in targets):
            raise ValueError("Phase 2 requires enough new VCT series after the published cutoff")
    return manifest


def _load_phase1_contract(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "phase1_contract.json"
    if not path.is_file():
        raise ValueError(f"missing frozen Phase 1 feature contract: {path}")
    try:
        contract = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid frozen Phase 1 feature contract: {path}") from exc
    columns = contract.get("feature_columns") if isinstance(contract, dict) else None
    if not isinstance(columns, list) or not columns or not all(isinstance(col, str) and col for col in columns):
        raise ValueError("Phase 1 feature contract has no valid feature columns")
    return contract


def _feature_columns(frame: pd.DataFrame, name: str, contract: dict[str, Any]) -> list[str]:
    """Use only the frozen Phase 1 winner plus the declared history block."""
    cols = list(contract["feature_columns"])
    if name not in NO_HISTORY:
        history = contract.get("history_columns") or list(HISTORY_COLUMNS)
        if not isinstance(history, list) or not all(isinstance(col, str) for col in history):
            raise ValueError("Phase 1 feature contract has invalid history columns")
        cols.extend(history)
    if len(set(cols)) != len(cols):
        raise ValueError(f"{name} Phase 2 feature contract contains duplicates")
    missing = [col for col in cols if col not in frame.columns]
    if missing:
        raise ValueError(f"{name}.parquet missing frozen model features: {missing[:10]}")
    return cols


def _selection_series(baseline: pd.DataFrame) -> tuple[set[str], str]:
    dev = baseline.loc[baseline["phase2_role"].eq("development")].copy()
    if "tier" in dev.columns:
        dev = dev.loc[dev["tier"].astype(str).eq("VCT")]
    dates = sorted({str(value) for value in dev["phase2_start_date"] if str(value)})
    if len(dates) < 2:
        raise ValueError("need at least two baseline development dates for Phase 2 selection")
    n_tail = max(1, int(len(dates) * 0.20))
    n_tail = min(n_tail, len(dates) - 1)
    first_day = dates[-n_tail]
    series = set(dev.loc[dev["phase2_start_date"].astype(str) >= first_day, "phase2_series_id"].astype(str))
    if not series:
        raise ValueError("Phase 2 selection tail is empty")
    return series, first_day


def _vct(frame: pd.DataFrame) -> pd.DataFrame:
    if "tier" not in frame.columns:
        raise ValueError("missing explicit Phase 2 tier")
    return frame.loc[frame["tier"].astype(str).eq("VCT")]


def _fit_predict(train: pd.DataFrame, target: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if len(train) < 2 or len(target) == 0:
        raise ValueError("empty Phase 2 train or target frame")
    y = train["y"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("Phase 2 training target has one class")
    weights = train["train_weight"].to_numpy(dtype=float) if "train_weight" in train.columns else None
    train_x = train[cols].copy()
    target_x = target[cols].copy()
    for col in cols:
        if pd.api.types.is_numeric_dtype(train_x[col]):
            continue
        # Categories are fitted from earlier development data only. A new map
        # value in the selection or final holdout becomes LightGBM missing,
        # rather than expanding the vocabulary from future data.
        train_values = train_x[col].astype("string")
        categories = sorted(value for value in train_values.dropna().unique())
        train_x[col] = pd.Categorical(train_values, categories=categories)
        target_x[col] = pd.Categorical(target_x[col].astype("string"), categories=categories)
    dataset = lgb.Dataset(train_x, label=y, weight=weights, free_raw_data=False)
    model = lgb.train(FIXED_PARAMS, dataset, num_boost_round=100)
    return np.asarray(model.predict(target_x), dtype=float)


def _score(frame: pd.DataFrame, pred: np.ndarray) -> dict[str, Any]:
    """Reuse Phase 1 metrics and retain Phase 2's independent series key."""
    result = score_pack(frame, pred)
    result["n_series"] = int(frame["phase2_series_id"].astype(str).nunique())
    return result


def _candidate_frame(run_dir: Path, name: str, contract: dict, role: str) -> pd.DataFrame:
    """Read one projected population. Exclude holdout rows during selection."""
    import pyarrow.parquet as pq

    path = run_dir / f"{name}.parquet"
    available = set(pq.ParquetFile(path).schema_arrow.names)
    mandatory = {"y", "tier", "phase2_role", "phase2_series_id", "phase2_start_date",
                 "is_main_eval", "sample_kind", "is_terminal", *KEYS}
    if missing := mandatory - available:
        raise ValueError(f"{name}.parquet missing Phase 2 columns: {sorted(missing)}")
    features = _feature_columns(pd.DataFrame(columns=sorted(available)), name, contract)
    optional = {"series_id", "train_weight", "action_ms", "terminal_t", "map_name",
                "atk_alive", "def_alive", "planted"} & available
    frame = pd.read_parquet(path, columns=sorted(mandatory | set(features) | optional),
                            filters=[("phase2_role", "==", role)])
    registry = {r["series_id"]: r for r in _load_manifest(run_dir)["series"] if r["role"] == role}
    sid = frame.phase2_series_id.astype(str)
    if (not sid.isin(registry).all()
            or not frame.phase2_start_date.eq(sid.map({k: v["start_date"] for k, v in registry.items()})).fillna(False).all()
            or not frame.tier.eq(sid.map({k: v["tier"] for k, v in registry.items()})).fillna(False).all()
            or ("series_id" in frame and not frame.series_id.astype(str).eq(sid).all())):
        raise ValueError("Phase 2 row identity, role, tier or date differs from the split manifest")
    frame = _vct(frame.loc[grid_mask(frame)]).reset_index(drop=True)
    if role == "holdout" and set(frame.phase2_series_id.astype(str)) != {
        k for k, v in registry.items() if v["tier"] == "VCT"
    }:
        raise ValueError("Phase 2 final population is incomplete")
    if (frame.empty or frame.duplicated(KEYS).any() or not frame.y.isin([0, 1]).all()
            or frame[KEYS + ["y", "phase2_start_date", "phase2_series_id"]].isna().any().any()
            or frame.phase2_series_id.astype(str).str.strip().eq("").any()
            or frame.map_id.astype(str).str.strip().eq("").any()):
        raise ValueError(f"{name}: duplicate ticks or missing identities")
    dates = pd.to_datetime(frame.phase2_start_date, format="%Y-%m-%d", errors="coerce")
    if (dates.isna().any() or not dates.dt.strftime("%Y-%m-%d").eq(frame.phase2_start_date).all()
            or frame.groupby("phase2_series_id").phase2_start_date.nunique().gt(1).any()):
        raise ValueError(f"{name}: invalid or inconsistent dates")
    if frame.groupby(KEYS[:2]).y.nunique().gt(1).any():
        raise ValueError(f"{name}: inconsistent round label")
    return frame.sort_values(KEYS).reset_index(drop=True)


def _selection_record(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Everything affecting selection is frozen before opening the final population."""
    fields = ("winner", "fixed_params", "phase1_contract", "selection_first_day",
              "selection_series", "development")
    return {
        **{k: result[k] for k in fields},
        "files": {name: file_digest(run_dir / name) for name in (
            "phase1_contract.json", "split_manifest.json", *(f"{key}.parquet" for key in ABLATIONS)
        )},
        "protocol": {"upper_ci95": LIMITS, "overall_strict": True, "resamples": RESAMPLES,
                     "seed": SEED, "grid": "preterminal-action"},
    }


def evaluate_phase2(run_dir: Path) -> dict[str, Any]:
    """Select one ablation on development data and score final holdout at most once."""
    manifest = _load_manifest(run_dir)
    report_path = run_dir / "evaluation.json"
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if old.get("final_holdout_scored"):
            raise FileExistsError("final Phase 2 holdout was already scored for this run")
    phase1_contract = _load_phase1_contract(run_dir)
    development_scores: dict[str, Any] = {}
    identity = ["phase2_series_id", "phase2_start_date", *KEYS, "y"]
    expected = None
    for name in ABLATIONS:
        development = _candidate_frame(run_dir, name, phase1_contract, "development")
        if name == "baseline":
            select_series, select_first_day = _selection_series(development)
        cols = _feature_columns(development, name, phase1_contract)
        train = development.loc[development["phase2_start_date"].astype(str) < select_first_day]
        target = development.loc[development["phase2_series_id"].astype(str).isin(select_series)]
        matched = target[identity].sort_values(KEYS).reset_index(drop=True)
        if expected is None:
            expected = matched
        elif not matched.equals(expected):
            raise ValueError("Phase 2 selection keys, dates or labels differ")
        if set(train.phase2_series_id) & set(target.phase2_series_id):
            raise ValueError("Phase 2 training overlaps selection")
        pred = _fit_predict(train, target, cols)
        development_scores[name] = {
            "features": cols, "train_rows": int(len(train)),
            "selection_rows": int(len(target)), "selection": _score(target, pred),
        }
        del train, target, development
    winner = min(
        ABLATIONS,
        key=lambda name: (development_scores[name]["selection"]["brier_round_macro"], ABLATIONS.index(name)),
    )
    result: dict[str, Any] = {
        "schema_version": 2,
        "fixed_params": FIXED_PARAMS,
        "manifest_status": manifest.get("status"),
        "phase1_contract": phase1_contract,
        "selection_first_day": select_first_day,
        "selection_series": sorted(select_series),
        "development": development_scores,
        "winner": winner,
        "final_holdout_scored": False,
        "online_replacement_eligible": False,
    }
    if manifest.get("status") == "holdout_ready":
        if (run_dir / "final_predictions.parquet").exists():
            raise FileExistsError("final predictions already frozen for this run")
        record = _selection_record(run_dir, result)
        frozen = run_dir / "frozen_selection.json"
        if frozen.exists():
            if json.loads(frozen.read_text(encoding="utf-8")) != record:
                raise ValueError("frozen Phase 2 selection or input changed")
        else:
            with frozen.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        result["frozen_selection_sha256"] = file_digest(frozen)
        holdout = _candidate_frame(run_dir, FINAL_SCORE_SOURCE[winner], phase1_contract, "holdout")
        n_series = int(holdout["phase2_series_id"].astype(str).nunique())
        if n_series < BLIND_MIN_SERIES:
            raise ValueError(f"holdout_ready manifest has only {n_series} VCT series")
        train = _candidate_frame(run_dir, winner, phase1_contract, "development")
        if (set(train.phase2_series_id) & set(holdout.phase2_series_id)
                or train.phase2_start_date.max() >= holdout.phase2_start_date.min()):
            raise ValueError("Phase 2 final holdout is not chronologically disjoint")
        pred = _fit_predict(train, holdout, development_scores[winner]["features"])
        if pred.shape != (len(holdout),) or not ((0 <= pred) & (pred <= 1)).all():
            raise ValueError("incomplete or invalid final predictions")
        # Freeze the exact keyed predictions before summarizing. Acceptance never refits them.
        prediction_path = run_dir / "final_predictions.parquet"
        with prediction_path.open("xb") as stream:
            holdout[identity].assign(candidate_p=pred).to_parquet(stream, index=False)
        result["prediction_sha256"] = file_digest(prediction_path)
        result["final_holdout"] = _score(holdout, pred)
        result["final_holdout_scored"] = True
        # A score is evidence only; the plan's bootstrap/slice gates still own publication.
        result["online_replacement_eligible"] = False
    else:
        result["final_holdout"] = {"status": "not_scored_development_only"}
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed Phase 2 ablations")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_phase2(args.run_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
