"""Causal late fusion of one pre-match logit with out-of-fold in-round estimates."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from src.lightgbm.protocol import file_digest

from .ablation import Recipe, features
from .data import load
from .evaluation import deployed_oof, load_prediction, save_prediction

PHASES = ("5v5_unplanted", "other_pre_plant", "post_plant")
RIDGE = 1.0


def phase_codes(frame):
    full = (frame.atk_alive.eq(5) & frame.def_alive.eq(5)).to_numpy()
    return np.where(frame.planted.eq(1), 2, np.where(full, 0, 1))


def fit_slopes(tree, prior, phase, y, weight):
    """Keep the tree logit fixed. Fit an independent regularized slope per phase."""
    out = []
    for j in range(len(PHASES)):
        take = phase == j
        if not take.any() or not prior[take].any():
            out.append(0.0)
            continue
        base, x = logit(np.clip(tree[take], 1e-6, 1 - 1e-6)), prior[take]
        w, label = weight[take], y[take]

        def loss(slope):
            z = base + slope * x
            return np.sum(w * (np.logaddexp(0.0, z) - z * label)) + 0.5 * RIDGE * slope**2

        fit = minimize_scalar(loss, method="bounded", bounds=(0.0, 2.0))
        if not fit.success:
            raise ValueError("failed to fit prior contribution")
        out.append(float(fit.x) if fit.fun < loss(0.0) else 0.0)
    return out


def apply_slopes(tree, prior, phase, slopes):
    beta = np.asarray(slopes)[phase]
    return np.where(beta == 0, tree, expit(logit(np.clip(tree, 1e-6, 1 - 1e-6)) + beta * prior))


def forward(frame, tree, prior):
    phase = phase_codes(frame)
    folds = frame.validation_fold.fillna(0).to_numpy(int)
    tier = frame.tier.eq("VCT").to_numpy()
    y, weight = frame.y.to_numpy(float), frame.train_weight.to_numpy(float)
    if (
        not np.isfinite(prior).all()
        or not np.isfinite(tree[folds > 0]).all()
        or not (len(tree) == len(prior) == len(frame))
    ):
        raise ValueError("missing prior or tree inputs")
    pred = np.full(len(frame), np.nan)
    trace = []
    dates = frame.start_date.to_numpy()
    for fold in sorted(set(folds) - {0}):
        train = tier & (folds > 0) & (folds < fold)
        val = folds == fold
        if train.any() and dates[train].max() >= dates[val].min():
            raise ValueError("dates not strictly forward")
        slopes = fit_slopes(tree[train], prior[train], phase[train], y[train], weight[train])
        start = time.perf_counter()
        pred[val] = apply_slopes(tree[val], prior[val], phase[val], slopes)
        trace.append(
            {
                "fold": int(fold),
                "n_fit": int(train.sum()),
                "n_val": int(val.sum()),
                "slopes": slopes,
                "predict_s": time.perf_counter() - start,
            }
        )
    train = tier & (folds > 0)
    final = fit_slopes(tree[train], prior[train], phase[train], y[train], weight[train])
    return pred, trace, final


def fuse(run, name, base="enhanced", source="rib", *, calibrated_base=False):
    frame = load(run)
    tree = deployed_oof(run, base, frame) if calibrated_base else load_prediction(run, base, frame, "raw_p")
    _, prior, files = features(run, len(frame), Recipe(prior=source, offset=True))
    start = time.perf_counter()
    pred, trace, fitted = forward(frame, tree, prior)
    config = {
        "method": "phase_prior",
        "base": base,
        "source": source,
        "parents": {base: file_digest(run / "oof" / f"{base}.parquet")},
        "inputs": {"files": files},
        "ridge": RIDGE,
        "phases": list(PHASES),
        "final_slopes": fitted,
        "calibrated_base": calibrated_base,
    }
    return save_prediction(
        run,
        name,
        frame,
        pred,
        config,
        {"folds": trace, "total_s": time.perf_counter() - start},
        calibrate=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--name", default="prior_fusion")
    parser.add_argument("--base", default="enhanced")
    parser.add_argument("--source", choices=["rib", "vlr"], default="rib")
    fuse(**vars(parser.parse_args()))
