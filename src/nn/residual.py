"""Tree-logit residual: p = sigmoid(z_tree + bound * tanh(r)).

Training and validation use chronological out-of-fold raw predictions. The
first fold has no earlier margins and passes through the tree unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lightgbm.columns import L1, L3_BASE, POS_CONTEXT
from lightgbm.metrics import PROB_CLIP, clip_p, round_macro_brier
from lightgbm.splits import infer_tier

from .config import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    FUSION_OOF_MIN_FOLD,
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


def snapshot_numeric_cols(frame: pd.DataFrame | list[str]) -> list[str]:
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
    available = frame.columns if isinstance(frame, pd.DataFrame) else frame
    return [c for c in want if c in available]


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


def honest_margins(frame, raw):
    raw = np.asarray(raw, dtype=float)
    expected = frame.validation_fold.notna().to_numpy()
    if (raw.shape != expected.shape or not np.array_equal(np.isfinite(raw), expected)
            or not ((raw[expected] >= 0) & (raw[expected] <= 1)).all()):
        raise ValueError("expected complete chronological tree OOF and no in-sample prefix")
    return tree_logit(raw)


class ScaledSnapshots:
    """Fit numeric scaling on training rows only. Normalize requested batches lazily."""

    def __init__(self, matrix, rows):
        self.matrix = matrix
        if not len(rows):
            raise ValueError("empty scaling prefix")
        sums = np.zeros(matrix.shape[1])
        squares = np.zeros_like(sums)
        for i in range(0, len(rows), 16384):
            batch = np.asarray(matrix[rows[i:i + 16384]], dtype=np.float64)
            sums += batch.sum(axis=0)
            squares += (batch * batch).sum(axis=0)
        self.mean = sums / len(rows)
        self.std = np.sqrt(np.maximum(squares / len(rows) - self.mean ** 2, 0.))
        self.std[self.std < 1e-6] = 1.

    def __getitem__(self, rows):
        return ((self.matrix[rows] - self.mean) / self.std).astype(np.float32)


def attach_oof_tree(frame: pd.DataFrame, path: Path | None = None) -> np.ndarray:
    src = path if path is not None else TREE_OOF_PATH
    from lightgbm.protocol import read_tree_oof
    tree = read_tree_oof(src, frame)
    col = "raw_p" if "raw_p" in tree.columns else "p_tree"
    from lightgbm.protocol import aligned_probabilities
    return aligned_probabilities(frame, tree, col)


def attach_nested_tree(frame: pd.DataFrame, path: Path | None = None) -> np.ndarray:
    src = path if path is not None else TREE_OOF_PATH
    from lightgbm.protocol import read_tree_oof
    tree = read_tree_oof(src, frame)
    col = "nested_calibrated_p" if "nested_calibrated_p" in tree.columns else "raw_p"
    from lightgbm.protocol import aligned_probabilities
    return aligned_probabilities(frame, tree, col)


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
        "enhanced_tree_nested_vct_brier": None,
        "main_n": int(main.sum()),
        "tree_only_n": int(tree_ctrl.sum()),
    }
    if main.any():
        sub = frame.loc[main]
        p_r = np.asarray(p_residual, dtype=float)[main]
        p_t = np.asarray(p_tree, dtype=float)[main]
        report["residual_brier"] = round_macro_brier(sub, p_r)
        report["tree_brier"] = round_macro_brier(sub, p_t)
        report["enhanced_tree_nested_vct_brier"] = report["tree_brier"]
        report["mean_diff"] = float(report["residual_brier"] - report["tree_brier"])
        boot = stratified_paired_bootstrap(sub, p_r, p_t, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
        report["bootstrap"] = {
            "n": boot.n,
            "seed": boot.seed,
            "label_zh": boot.label_zh,
            "mean_diff": boot.mean,
            "ci_95": [boot.ci_low, boot.ci_high],
            "ci_contains_0": bool(boot.ci_low <= 0.0 <= boot.ci_high),
            "overall_improved": boot.deploy_fusion,
        }
        report["deploy_residual"] = False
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
