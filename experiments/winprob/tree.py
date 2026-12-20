"""Chronological tree controls and matched feature ablations on a memory-mapped grid."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

from src.lightgbm.baselines import constant_rate, lookup_table, predict_lookup
from src.lightgbm.columns import FROZEN_L3PLUS_SPEC, L1, l1l2_cols
from src.lightgbm.splits import (
    INNER_ES_MAX_ROUNDS,
    INNER_ES_NO_TAIL_ROUNDS,
    INNER_ES_PATIENCE,
    inner_early_stop_indices,
    manifest_group_folds,
)

from .data import BASE, load
from .evaluation import save_prediction

CONTROLS = ("constant", "lookup", "l1", "l2", "l3", "enhanced")


def params(name, seed, threads):
    from src.lightgbm.train import _lgb_params

    simple = name in ("l1", "l2", "l3")
    extra = {} if simple else dict(FROZEN_L3PLUS_SPEC)
    extra["num_threads"] = threads
    return _lgb_params(num_leaves=63 if name in ("l2", "l3") else 31, seed=seed, extra=extra)


def probability(booster, x, offset=None, *, threads=4):
    margin = booster.predict(x, raw_score=True, num_threads=threads)
    # LightGBM's Dataset.init_score is external to the serialized model.
    return expit(margin if offset is None else margin + offset)


def fit(x, y, weights, categories, train, prefix, tail, settings, offset=None):
    import lightgbm as lgb
    from src.lightgbm.train import feval_weighted_brier

    def dataset(index, reference=None):
        return lgb.Dataset(
            x[index],
            label=y[index],
            weight=weights[index],
            init_score=None if offset is None else offset[index],
            categorical_feature=categories,
            reference=reference,
        )

    iterations = INNER_ES_NO_TAIL_ROUNDS
    if len(tail):
        part = dataset(prefix)
        stop = lgb.train(
            settings,
            part,
            num_boost_round=INNER_ES_MAX_ROUNDS,
            valid_sets=[dataset(tail, part)],
            feval=feval_weighted_brier,
            callbacks=[lgb.early_stopping(INNER_ES_PATIENCE, verbose=False), lgb.log_evaluation(0)],
        )
        iterations = int(stop.best_iteration or 1)
        del stop, part
        gc.collect()
    return lgb.train(settings, dataset(train), num_boost_round=iterations), iterations


def cv(
    run,
    name,
    frame,
    x,
    columns,
    vocabulary,
    folds,
    *,
    threads,
    offset=None,
    inputs=None,
    control=None,
    seed_group=0,
):
    from src.lightgbm import train as trainer

    started = time.perf_counter()
    spec = control or name
    is_lookup = spec in ("constant", "lookup")
    seeds = [42] if spec in CONTROLS[:-1] else list(range(3 * seed_group, 3 * seed_group + 3))
    settings = [params(spec, seed, threads) for seed in seeds]
    cat = [i for i, col in enumerate(columns) if col in vocabulary]
    n = len(frame)
    p = np.full(n, np.nan)
    weights = frame.train_weight.to_numpy(float)
    y = frame.y.to_numpy(float)
    if offset is not None and (offset.shape != (n,) or not np.isfinite(offset).all()):
        raise ValueError("invalid initial margins")
    trace = []
    for fold, tr, va in folds:
        prefix, tail, _ = inner_early_stop_indices(frame[["start_date"]], tr)
        train_start = time.perf_counter()
        iterations = []
        if is_lookup:
            a = frame.iloc[tr]
            if name == "constant":
                rate = constant_rate(a, weights[tr])
            else:
                table = lookup_table(a, weights[tr])
            pred_start = time.perf_counter()
            p[va] = rate if name == "constant" else predict_lookup(frame.iloc[va], table)
        else:
            models = []
            for cfg in settings:
                model, it = fit(x, y, weights, cat, tr, prefix, tail, cfg, offset)
                iterations.append(it)
                models.append(model)
            pred_start = time.perf_counter()
            xv = x[va]
            p[va] = np.mean(
                [
                    probability(model, xv, None if offset is None else offset[va], threads=threads)
                    for model in models
                ],
                axis=0,
            )
            del xv, models, model
        stop = time.perf_counter()
        trace.append(
            {
                "fold": int(fold),
                "n_fit": len(tr),
                "n_val": len(va),
                "iterations": iterations,
                "train_s": pred_start - train_start,
                "predict_s": stop - pred_start,
            }
        )
        print(f"{name} fold={fold} trees={iterations} seconds={stop - train_start:.1f}", flush=True)
    config = {
        "seeds": seeds,
        "columns": columns,
        "init_score": offset is not None,
        "settings": settings,
        "lightgbm": trainer.lgb.__version__,
        "inputs": inputs or {},
    }
    return save_prediction(
        run,
        name,
        frame,
        p,
        config,
        {"folds": trace, "total_s": time.perf_counter() - started},
        calibrate=not is_lookup,
    )


def run_controls(run, models, threads):
    frame, matrix, metadata = load(run, matrix=True)
    folds = manifest_group_folds(frame)
    for name in models:
        width = {"constant": 0, "lookup": 3, "l1": len(L1), "l2": len(l1l2_cols())}.get(name, len(BASE))
        cols = ["atk_alive", "def_alive", "planted"] if name == "lookup" else BASE[:width]
        cv(run, name, frame, matrix[:, :width], cols, metadata["categories"], folds, threads=threads)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=CONTROLS, default=CONTROLS)
    parser.add_argument("--threads", type=int, default=6)
    run_controls(**vars(parser.parse_args()))
