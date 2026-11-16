"""Tree-logit residual: p = sigmoid(z_tree + bound * tanh(r)).

Training rows use the fold's **prefix early-stop tree** (not the refit in-sample
tree). Outer val uses frozen enhanced OOF. Comparison is fold 2–5 VCT.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lightgbm.columns import AGENT_ID_COLS, L1, L3_BASE, POS_CONTEXT, l1l2_cols
from lightgbm.metrics import PROB_CLIP, clip_p, round_macro_brier
from lightgbm.splits import (
    INNER_ES_MAX_ROUNDS,
    INNER_ES_NO_TAIL_ROUNDS,
    INNER_ES_PATIENCE,
    infer_tier,
    inner_early_stop_indices,
    manifest_group_folds,
    training_rows_for_mix,
)

from .config import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    ENHANCED_TREE_NESTED_VCT_BRIER,
    ENHANCED_TREE_SPEC,
    FROZEN_MIX,
    FROZEN_MIX_ALPHA,
    FUSION_OOF_MIN_FOLD,
    KEY_COLS,
    PREFIX_TREE_OOF_PATH,
    RESIDUAL_BOUND,
    TREE_OOF_PATH,
)
from .fusion import fusion_logit, main_comparison_mask, stratified_paired_bootstrap, tree_only_fold_2_5_mask


def tree_logit(p: np.ndarray, eps: float = PROB_CLIP) -> np.ndarray:
    return fusion_logit(p, eps=eps)


def residual_logits(z_tree: np.ndarray, raw_r: np.ndarray, bound: float = RESIDUAL_BOUND) -> np.ndarray:
    r = float(bound) * np.tanh(np.asarray(raw_r, dtype=float))
    return np.asarray(z_tree, dtype=float) + r


def residual_prob(p_tree: np.ndarray, raw_r: np.ndarray, bound: float = RESIDUAL_BOUND) -> np.ndarray:
    z = tree_logit(p_tree)
    return clip_p(1.0 / (1.0 + np.exp(-residual_logits(z, raw_r, bound=bound))))


def _pip_lightgbm():
    """Load the Boosting wheel, not ``src/lightgbm``."""
    src = Path(__file__).resolve().parents[1]
    local = {k: sys.modules[k] for k in list(sys.modules) if k == "lightgbm" or k.startswith("lightgbm.")}
    saved_path = list(sys.path)
    try:
        for key in list(local):
            sys.modules.pop(key, None)
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != src.resolve()]
        return importlib.import_module("lightgbm")
    finally:
        sys.path[:] = saved_path
        sys.modules.update(local)


def snapshot_numeric_cols(frame: pd.DataFrame) -> list[str]:
    extra = [
        "atk_loadout_sum",
        "def_loadout_sum",
        "loadout_diff",
        "score_atk",
        "score_def",
        "plant_x",
        "plant_y",
        "atk_min_dist_to_plant",
        "def_min_dist_to_plant",
    ]
    want = list(L1) + list(POS_CONTEXT) + extra + list(L3_BASE)
    return [c for c in want if c in frame.columns]


def l3_matrix(frame: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    cols = cols if cols is not None else snapshot_numeric_cols(frame)
    if not cols:
        return np.zeros((len(frame), 1), dtype=np.float32)
    arr = np.column_stack(
        [pd.to_numeric(frame[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) for c in cols]
    )
    return np.nan_to_num(arr, nan=0.0).astype(np.float32)


def standardize_l3(matrix: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(matrix, dtype=np.float64)
    fit = x[np.asarray(rows, dtype=int)]
    mean = fit.mean(axis=0)
    std = fit.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    out = (x - mean) / std
    return out.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def prefix_tree_feature_cols(frame: pd.DataFrame) -> list[str]:
    want = l1l2_cols(list(AGENT_ID_COLS)) + [c for c in L3_BASE if c not in l1l2_cols(list(AGENT_ID_COLS))]
    cols = [c for c in want if c in frame.columns]
    if "map" not in cols and "map" in frame.columns:
        cols.append("map")
    return cols


def _weighted_brier_feval(preds, dataset):
    y = dataset.get_label()
    w = dataset.get_weight()
    if w is None:
        w = np.ones_like(y)
    return "weighted_brier", float(np.average((preds - y) ** 2, weights=w)), False


def _lgb_params(seed: int = 0) -> dict[str, Any]:
    spec = ENHANCED_TREE_SPEC
    return {
        "objective": "binary",
        "metric": "None",
        "learning_rate": spec["learning_rate"],
        "feature_fraction": spec["feature_fraction"],
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": spec["min_data_in_leaf"],
        "num_leaves": spec["num_leaves"],
        "verbose": -1,
        "seed": int(seed),
        "bagging_seed": int(seed),
        "feature_fraction_seed": int(seed),
        "data_random_seed": int(seed),
    }


def _as_lgb_frame(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = frame[cols].copy()
    for col in X.columns:
        if col == "map" or "_alive_id_" in col or "_weapon_id_" in col:
            X[col] = X[col].astype("category")
    return X


def _fit_prefix_booster(lgb, params, X_tr, y_tr, w_tr, X_va, y_va, w_va, use_es: bool):
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature="auto")
    callbacks = [lgb.log_evaluation(0)]
    kwargs: dict[str, Any] = {
        "params": params,
        "train_set": dtrain,
        "num_boost_round": INNER_ES_NO_TAIL_ROUNDS if not use_es else INNER_ES_MAX_ROUNDS,
        "callbacks": callbacks,
    }
    if use_es and X_va is not None and len(X_va):
        dval = lgb.Dataset(X_va, label=y_va, weight=w_va, categorical_feature="auto", reference=dtrain)
        kwargs["valid_sets"] = [dval]
        kwargs["valid_names"] = ["val"]
        kwargs["feval"] = _weighted_brier_feval
        callbacks.append(lgb.early_stopping(INNER_ES_PATIENCE, verbose=False))
    return lgb.train(**kwargs)


def fit_prefix_tree_predictions(
    frame: pd.DataFrame,
    *,
    mix: str = FROZEN_MIX,
    vcl_alpha: float = FROZEN_MIX_ALPHA,
    path: Path | None = None,
    force: bool = False,
    seed: int = 0,
) -> pd.DataFrame:
    """Fit prefix ES tree per fold; predict outer-train rows only. Val stays out."""
    dest = path if path is not None else PREFIX_TREE_OOF_PATH
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return pd.read_parquet(dest)
    cols = prefix_tree_feature_cols(frame)
    if "map" not in cols:
        raise ValueError("prefix tree needs a map column")
    lgb = _pip_lightgbm()
    X = _as_lgb_frame(frame, cols)
    y = frame["y"].to_numpy(dtype=float)
    w = pd.to_numeric(frame["train_weight"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    params = _lgb_params(seed=seed)
    chunks: list[pd.DataFrame] = []
    for fold, tr, va in manifest_group_folds(frame):
        fit_rows = training_rows_for_mix(frame, tr, mix, vcl_alpha)
        prefix, tail, use_es = inner_early_stop_indices(frame, fit_rows)
        va_set = set(np.asarray(va, dtype=int).tolist())
        if set(np.asarray(prefix, dtype=int)).intersection(va_set):
            raise RuntimeError(f"prefix tree fold {fold} leaked outer val into prefix")
        if set(np.asarray(tail, dtype=int)).intersection(va_set):
            raise RuntimeError(f"prefix tree fold {fold} leaked outer val into tail")
        if not use_es or len(tail) == 0:
            booster = _fit_prefix_booster(
                lgb, params, X.iloc[prefix], y[prefix], w[prefix], None, None, None, False
            )
            best_iter = INNER_ES_NO_TAIL_ROUNDS
        else:
            booster = _fit_prefix_booster(
                lgb,
                params,
                X.iloc[prefix],
                y[prefix],
                w[prefix],
                X.iloc[tail],
                y[tail],
                w[tail],
                True,
            )
            best_iter = int(booster.best_iteration or 1)
        pred = booster.predict(X.iloc[fit_rows], num_iteration=best_iter)
        print(
            f"prefix-tree fold {fold} best_iter={best_iter} train_n={len(fit_rows)} val_n={len(va)}",
            flush=True,
        )
        sub = frame.iloc[fit_rows]
        part = pd.DataFrame(
            {
                "fold": np.full(len(fit_rows), int(fold), dtype=np.int16),
                "map_id": sub["map_id"].to_numpy(),
                "round_num": sub["round_num"].to_numpy(),
                "t": sub["t"].to_numpy(),
                "p_prefix": np.asarray(pred, dtype=np.float32),
            }
        )
        chunks.append(part)
        val_keys = set(
            zip(
                frame.iloc[va]["map_id"].astype(str),
                frame.iloc[va]["round_num"].astype(int),
                frame.iloc[va]["t"].astype(float),
            )
        )
        train_keys = set(
            zip(sub["map_id"].astype(str), sub["round_num"].astype(int), sub["t"].astype(float))
        )
        if train_keys & val_keys:
            raise RuntimeError(f"prefix tree fold {fold} wrote val keys")
    out = pd.concat(chunks, ignore_index=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dest, index=False)
    return out


def _align_col(frame: pd.DataFrame, tree: pd.DataFrame, col: str) -> np.ndarray:
    left = frame[list(KEY_COLS)].copy()
    left["_i"] = np.arange(len(frame))
    merged = left.merge(tree[list(KEY_COLS) + [col]], on=list(KEY_COLS), how="left")
    merged = merged.drop_duplicates("_i", keep="first")
    out = np.full(len(frame), np.nan, dtype=float)
    out[merged["_i"].to_numpy()] = pd.to_numeric(merged[col], errors="coerce").to_numpy()
    return out


def attach_oof_tree(frame: pd.DataFrame, path: Path | None = None) -> np.ndarray:
    src = path if path is not None else TREE_OOF_PATH
    tree = pd.read_parquet(src)
    col = "raw_p" if "raw_p" in tree.columns else "p_tree"
    return _align_col(frame, tree, col)


def attach_nested_tree(frame: pd.DataFrame, path: Path | None = None) -> np.ndarray:
    src = path if path is not None else TREE_OOF_PATH
    tree = pd.read_parquet(src)
    col = "nested_calibrated_p" if "nested_calibrated_p" in tree.columns else "raw_p"
    return _align_col(frame, tree, col)


def prefix_p_for_fold(prefix_df: pd.DataFrame, frame: pd.DataFrame, fold: int) -> np.ndarray:
    sub = prefix_df.loc[prefix_df["fold"] == int(fold)]
    return _align_col(frame, sub.rename(columns={"p_prefix": "p_prefix"}), "p_prefix")


def z_tree_for_fold(
    *,
    prefix_p: np.ndarray,
    oof_p: np.ndarray,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
) -> np.ndarray:
    n = len(oof_p)
    z = np.full(n, np.nan, dtype=np.float64)
    tr = np.asarray(train_rows, dtype=int)
    va = np.asarray(val_rows, dtype=int)
    z[tr] = tree_logit(prefix_p[tr])
    z[va] = tree_logit(oof_p[va])
    return z


def evaluate_residual(
    frame: pd.DataFrame,
    p_residual: np.ndarray,
    p_tree: np.ndarray,
    *,
    min_fold: int = FUSION_OOF_MIN_FOLD,
) -> dict[str, Any]:
    main = main_comparison_mask(frame, p_tree, p_residual, min_fold=min_fold)
    tree_ctrl = tree_only_fold_2_5_mask(frame, p_tree, min_fold=min_fold)
    report: dict[str, Any] = {
        "enhanced_tree_nested_vct_brier": ENHANCED_TREE_NESTED_VCT_BRIER,
        "main_n": int(main.sum()),
        "tree_only_n": int(tree_ctrl.sum()),
    }
    if main.any():
        sub = frame.loc[main]
        p_r = np.asarray(p_residual, dtype=float)[main]
        p_t = np.asarray(p_tree, dtype=float)[main]
        report["residual_brier"] = round_macro_brier(sub, p_r)
        report["tree_brier"] = round_macro_brier(sub, p_t)
        report["mean_diff"] = float(report["residual_brier"] - report["tree_brier"])
        boot = stratified_paired_bootstrap(sub, p_r, p_t, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
        report["bootstrap"] = {
            "n": boot.n,
            "seed": boot.seed,
            "label_zh": boot.label_zh,
            "mean_diff": boot.mean,
            "ci_95": [boot.ci_low, boot.ci_high],
            "ci_contains_0": bool(boot.ci_low <= 0.0 <= boot.ci_high),
            "deploy_residual": boot.deploy_fusion,
        }
        report["deploy_residual"] = boot.deploy_fusion
        report["l0_residual_useful"] = bool(boot.mean < 0.0)
    else:
        report["bootstrap"] = None
        report["deploy_residual"] = False
        report["l0_residual_useful"] = False
    return report


def persist_residual_oof(
    path: Path,
    frame: pd.DataFrame,
    raw_p: np.ndarray,
    *,
    p_name: str,
) -> Path:
    mask = np.isfinite(np.asarray(raw_p, dtype=float))
    sub = frame.loc[mask]
    out = pd.DataFrame(
        {
            "map_id": sub["map_id"].to_numpy(),
            "round_num": sub["round_num"].to_numpy(),
            "t": sub["t"].to_numpy(),
            "fold": sub["validation_fold"].astype("Int64").to_numpy(),
            "y": sub["y"].to_numpy(),
            "raw_p": np.asarray(raw_p, dtype=float)[mask],
            p_name: np.asarray(raw_p, dtype=float)[mask],
            "series_id": sub["series_id"].astype(str).to_numpy(),
            "tier": infer_tier(sub).to_numpy(),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path
