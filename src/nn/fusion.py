"""One-layer logit fusion. Development period has no second calibrator.

``logit(clip(p_tree)), logit(clip(p_tcn))`` → L2 logistic regression, C=1.0.
Fold k fits only on ``validation_fold < k`` VCT rows. Fusion OOF starts at fold 2.

Deploy fusion iff the development paired bootstrap 95% CI upper bound on
(fusion − tree) Brier is < 0. ``0.0005`` is a complexity note, not a veto.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lightgbm.metrics import PROB_CLIP, clip_p, score_pack
from lightgbm.splits import infer_tier

from .config import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    COMPLEXITY_NOTE_BRIER,
    FUSION_C,
    FUSION_OOF_MIN_FOLD,
    KEY_COLS,
)


def fusion_logit(p: np.ndarray, eps: float = PROB_CLIP) -> np.ndarray:
    q = clip_p(p, eps=eps)
    return np.log(q) - np.log(1.0 - q)


def _l2_logit_model() -> LogisticRegression:
    return LogisticRegression(
        penalty="l2",
        C=float(FUSION_C),
        solver="lbfgs",
        max_iter=1000,
        fit_intercept=True,
    )


@dataclass
class FusionFoldTrace:
    fold: int
    train_mask: np.ndarray
    val_mask: np.ndarray
    n_train: int
    n_val: int
    coef: np.ndarray | None
    intercept: float | None


@dataclass
class NestedFusionResult:
    p_fusion: np.ndarray
    traces: list[FusionFoldTrace]
    second_calibrator: bool = False
    c: float = FUSION_C


def _both_finite(p_tree: np.ndarray, p_seq: np.ndarray) -> np.ndarray:
    return np.isfinite(p_tree) & np.isfinite(p_seq)


def nested_logit_fusion(
    frame: pd.DataFrame,
    p_tree: np.ndarray,
    p_seq: np.ndarray,
    *,
    seq_name: str = "p_tcn",
    min_fold: int = FUSION_OOF_MIN_FOLD,
) -> NestedFusionResult:
    """Fit fold k on earlier VCT rows only. No second calibrator."""
    if "validation_fold" not in frame.columns:
        raise ValueError("fusion requires validation_fold from split_manifest")
    p_tree = np.asarray(p_tree, dtype=float)
    p_seq = np.asarray(p_seq, dtype=float)
    if len(p_tree) != len(frame) or len(p_seq) != len(frame):
        raise ValueError("probability length must match frame")
    y = frame["y"].to_numpy(dtype=float)
    tier = infer_tier(frame).astype(str).to_numpy()
    folds = frame["validation_fold"]
    fold_ids = sorted(int(v) for v in folds.dropna().unique())
    p_fusion = np.full(len(frame), np.nan, dtype=float)
    traces: list[FusionFoldTrace] = []
    both = _both_finite(p_tree, p_seq)
    for fold in fold_ids:
        if fold < min_fold:
            traces.append(
                FusionFoldTrace(
                    fold=fold,
                    train_mask=np.zeros(len(frame), dtype=bool),
                    val_mask=(folds == fold).fillna(False).to_numpy(dtype=bool),
                    n_train=0,
                    n_val=int((folds == fold).fillna(False).sum()),
                    coef=None,
                    intercept=None,
                )
            )
            continue
        earlier = (folds < fold).fillna(False).to_numpy(dtype=bool)
        is_va = (folds == fold).fillna(False).to_numpy(dtype=bool)
        train_mask = earlier & both & (tier == "VCT")
        val_mask = is_va & both
        # never include fold k (or later) in the fit
        if np.any(train_mask & is_va):
            raise RuntimeError(f"fusion fold {fold} leaked val rows into training")
        tr = np.flatnonzero(train_mask)
        va = np.flatnonzero(val_mask)
        if len(tr) == 0 or len(va) == 0:
            traces.append(
                FusionFoldTrace(
                    fold=fold,
                    train_mask=train_mask,
                    val_mask=val_mask,
                    n_train=int(len(tr)),
                    n_val=int(len(va)),
                    coef=None,
                    intercept=None,
                )
            )
            continue
        x_tr = np.column_stack([fusion_logit(p_tree[tr]), fusion_logit(p_seq[tr])])
        model = _l2_logit_model()
        model.fit(x_tr, (y[tr] >= 0.5).astype(int))
        x_va = np.column_stack([fusion_logit(p_tree[va]), fusion_logit(p_seq[va])])
        p_fusion[va] = clip_p(model.predict_proba(x_va)[:, 1])
        traces.append(
            FusionFoldTrace(
                fold=fold,
                train_mask=train_mask,
                val_mask=val_mask,
                n_train=int(len(tr)),
                n_val=int(len(va)),
                coef=np.asarray(model.coef_, dtype=float).reshape(-1),
                intercept=float(model.intercept_.reshape(-1)[0]),
            )
        )
    return NestedFusionResult(p_fusion=p_fusion, traces=traces)


def main_comparison_mask(
    frame: pd.DataFrame,
    p_tree: np.ndarray,
    p_fusion: np.ndarray,
    *,
    min_fold: int = FUSION_OOF_MIN_FOLD,
) -> np.ndarray:
    """VCT rows where both models have predictions (fusion OOF from fold 2)."""
    tier = infer_tier(frame).astype(str).to_numpy()
    folds = frame["validation_fold"]
    fold_ok = (folds >= min_fold).fillna(False).to_numpy(dtype=bool)
    return fold_ok & (tier == "VCT") & np.isfinite(p_tree) & np.isfinite(p_fusion)


def tree_only_fold_2_5_mask(
    frame: pd.DataFrame,
    p_tree: np.ndarray,
    *,
    min_fold: int = FUSION_OOF_MIN_FOLD,
) -> np.ndarray:
    tier = infer_tier(frame).astype(str).to_numpy()
    folds = frame["validation_fold"]
    fold_ok = (folds >= min_fold).fillna(False).to_numpy(dtype=bool)
    return fold_ok & (tier == "VCT") & np.isfinite(p_tree)


@dataclass
class BootstrapResult:
    diffs: np.ndarray
    mean: float
    ci_low: float
    ci_high: float
    n: int = BOOTSTRAP_N
    seed: int = BOOTSTRAP_SEED
    label: str = "development_paired_bootstrap"
    label_zh: str = "开发期配对 bootstrap"
    deploy_fusion: bool = False
    complexity_note_brier: float = COMPLEXITY_NOTE_BRIER


def stratified_paired_bootstrap(
    frame: pd.DataFrame,
    p_a: np.ndarray,
    p_b: np.ndarray,
    *,
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    series_col: str = "series_id",
    fold_col: str = "validation_fold",
) -> BootstrapResult:
    """Resample series within each validation_fold. Seed 42. 1000 draws.

    ``diffs`` are (metric(p_a) − metric(p_b)) using round-macro Brier, so for
    fusion vs tree pass ``p_a=p_fusion, p_b=p_tree``. Deploy fusion iff
    ``ci_high < 0``.
    """
    if series_col not in frame.columns or fold_col not in frame.columns:
        raise ValueError("bootstrap needs series_id and validation_fold")
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    work = pd.DataFrame(
        {
            series_col: frame[series_col].astype(str).to_numpy(),
            fold_col: frame[fold_col].to_numpy(),
            "map_id": frame["map_id"].to_numpy(),
            "round_num": frame["round_num"].to_numpy(),
            "ea": (p_a - y) ** 2,
            "eb": (p_b - y) ** 2,
        }
    )
    round_err = work.groupby([series_col, "map_id", "round_num"], sort=False)[["ea", "eb"]].mean()
    err_a: dict[str, np.ndarray] = {}
    err_b: dict[str, np.ndarray] = {}
    for sid, part in round_err.groupby(level=0, sort=False):
        err_a[str(sid)] = part["ea"].to_numpy(dtype=float)
        err_b[str(sid)] = part["eb"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    series_by_fold: dict[int, np.ndarray] = {}
    for fold in sorted(int(v) for v in work[fold_col].dropna().unique()):
        sids = work.loc[work[fold_col] == fold, series_col].unique()
        series_by_fold[int(fold)] = np.asarray(sids, dtype=str)
    diffs = np.empty(n, dtype=float)
    fold_items = list(series_by_fold.items())
    for draw in range(n):
        chunks_a: list[np.ndarray] = []
        chunks_b: list[np.ndarray] = []
        for _fold, sids in fold_items:
            if len(sids) == 0:
                continue
            picked = rng.choice(sids, size=len(sids), replace=True)
            for sid in picked:
                key = str(sid)
                chunks_a.append(err_a[key])
                chunks_b.append(err_b[key])
        brier_a = float(np.concatenate(chunks_a).mean()) if chunks_a else float("nan")
        brier_b = float(np.concatenate(chunks_b).mean()) if chunks_b else float("nan")
        diffs[draw] = brier_a - brier_b
    mean = float(np.mean(diffs))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return BootstrapResult(
        diffs=diffs,
        mean=mean,
        ci_low=float(lo),
        ci_high=float(hi),
        n=n,
        seed=seed,
        deploy_fusion=bool(float(hi) < 0.0),
    )


def evaluate_fusion(
    frame: pd.DataFrame,
    p_tree: np.ndarray,
    p_seq: np.ndarray,
    *,
    seq_name: str = "p_tcn",
    bootstrap_n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    nested = nested_logit_fusion(frame, p_tree, p_seq, seq_name=seq_name)
    main = main_comparison_mask(frame, p_tree, nested.p_fusion)
    tree_ctrl = tree_only_fold_2_5_mask(frame, p_tree)
    report: dict[str, Any] = {
        "second_calibrator": False,
        "c": FUSION_C,
        "fusion_oof_min_fold": FUSION_OOF_MIN_FOLD,
        "seq_name": seq_name,
        "main_comparison": {"n": int(main.sum())},
        "tree_only_fold_2_5": {"n": int(tree_ctrl.sum())},
        "complexity_note_brier": COMPLEXITY_NOTE_BRIER,
        "complexity_note": "0.0005 is not a deploy veto; CI upper bound < 0 is.",
    }
    if main.any():
        sub = frame.loc[main]
        p_f = nested.p_fusion[main]
        p_t = np.asarray(p_tree)[main]
        report["main_comparison"].update(
            {
                "n_series": int(sub["series_id"].nunique()) if "series_id" in sub.columns else None,
                "fusion": score_pack(sub, p_f),
                "tree": score_pack(sub, p_t),
            }
        )
        boot = stratified_paired_bootstrap(sub, p_f, p_t, n=bootstrap_n, seed=seed)
        report["bootstrap"] = {
            "n": boot.n,
            "seed": boot.seed,
            "label": boot.label,
            "label_zh": boot.label_zh,
            "diff_mean_fusion_minus_tree": boot.mean,
            "ci_95": [boot.ci_low, boot.ci_high],
            "deploy_fusion": boot.deploy_fusion,
        }
    else:
        report["bootstrap"] = None
    if tree_ctrl.any():
        sub_t = frame.loc[tree_ctrl]
        report["tree_only_fold_2_5"].update(score_pack(sub_t, np.asarray(p_tree)[tree_ctrl]))
    report["p_fusion"] = nested.p_fusion
    report["traces"] = nested.traces
    return report


def align_tree_and_sequence_oof(
    tree: pd.DataFrame,
    seq: pd.DataFrame,
    *,
    tree_p_col: str = "p_tree",
    seq_p_col: str = "p_tcn",
) -> pd.DataFrame:
    """Inner-join LightGBM OOF and sequence OOF on (map_id, round_num, t)."""
    left_keys = [c for c in KEY_COLS if c in tree.columns]
    right_keys = [c for c in KEY_COLS if c in seq.columns]
    if left_keys != list(KEY_COLS) or right_keys != list(KEY_COLS):
        raise ValueError(f"both frames need {KEY_COLS}")
    keep_tree = [c for c in tree.columns if c not in {seq_p_col}]
    merged = tree[keep_tree].merge(
        seq[list(KEY_COLS) + [seq_p_col]],
        on=list(KEY_COLS),
        how="inner",
        suffixes=("", "_seq"),
    )
    if tree_p_col not in merged.columns:
        raise ValueError(f"tree OOF missing {tree_p_col}")
    return merged


__all__ = [
    "BootstrapResult",
    "FusionFoldTrace",
    "NestedFusionResult",
    "align_tree_and_sequence_oof",
    "evaluate_fusion",
    "fusion_logit",
    "main_comparison_mask",
    "nested_logit_fusion",
    "stratified_paired_bootstrap",
    "tree_only_fold_2_5_mask",
]
