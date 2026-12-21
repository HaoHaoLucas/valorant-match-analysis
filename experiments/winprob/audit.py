"""Validate the frozen control and emit paired, same-grid slice reports."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.lightgbm.metrics import clip_p
from src.lightgbm.protocol import checked_oof, expected_oof, file_digest

from .data import load, read, write
from .evaluation import LIMITS, compare, load_prediction, selection


def verify_control(run, artifact, frame):
    meta = read(run / "manifest.json")
    if meta["artifact_sha256"] != file_digest(artifact / "manifest.json"):
        raise ValueError("unrelated serving bundle")
    pred = load_prediction(run, "enhanced", frame, "raw_p")
    original = pd.read_parquet(artifact / "oof.parquet")
    aligned = checked_oof(expected_oof(frame), original, ["raw_p", "nested_calibrated_p"])
    expected = pred[frame.validation_fold.notna().to_numpy()]
    difference = np.abs(expected - aligned.raw_p.to_numpy())
    if not np.allclose(difference, 0.0, rtol=0, atol=1e-12):
        raise ValueError(f"control differs from published raw OOF by {difference.max()}")
    report = {
        "oof_sha256": file_digest(artifact / "oof.parquet"),
        "model_sha256": meta["model_sha256"],
        "ticks": len(difference),
        "max_abs_error": float(difference.max()),
        "folds": sorted(set(aligned.fold)),
    }
    write(run / "control_check.json", report)
    print("control", report, flush=True)


def time_per_tick(info):
    folds = [fold for fold in info["timing"]["folds"] if "predict_s" in fold]
    if not folds:
        return None
    return sum(v["predict_s"] for v in folds) * 1e6 / sum(v["n_val"] for v in folds)


def inference_cost(run, info, frame, take, predicted):
    """Mean batch cost across held-out folds, including each required parent once."""
    own = time_per_tick(info)
    config = info["config"]
    if config.get("method") == "equal_mean":
        # Group traces already include every constituent's reported runtime.
        return own
    parents = config.get("parents", {})
    if config.get("method") == "earlier-vct-logistic":
        # Replay the saved coefficients with no fitting, and check the keyed output.
        x = np.column_stack([load_prediction(run, key, frame, "raw_p")[take] for key in parents])
        folds = frame.validation_fold.loc[take].to_numpy(int)
        elapsed = 0.0
        for fold in info["timing"]["folds"]:
            rows = folds == fold["fold"]
            if not rows.any():
                continue
            sample = x[rows]
            start = time.perf_counter()
            p = clip_p(expit(logit(clip_p(sample)) @ fold["coef"] + fold["intercept"]))
            elapsed += time.perf_counter() - start
            np.testing.assert_allclose(p, predicted[rows], rtol=0.0, atol=1e-12)
        own = elapsed * 1e6 / len(x)
    costs = [time_per_tick(read(run / "results" / f"{parent}.json")) for parent in parents]
    if own is None or any(cost is None for cost in costs):
        return None
    return own + sum(costs)


def audit(run, *, artifact=None, models=None, reference="enhanced"):
    frame = load(run)
    if artifact:
        verify_control(run, artifact, frame)
        gc.collect()
    take = selection(frame)
    panel = frame.loc[take].reset_index(drop=True)
    ref = load_prediction(run, reference, frame)[take]
    if models is None:
        models = sorted(p.stem for p in (run / "results").glob("*.json"))
    folder = run / "paired" / reference
    for model in models:
        started = time.perf_counter()
        info = read(run / "results" / f"{model}.json")
        p = load_prediction(run, model, frame)[take] if model != reference else ref
        result = compare(panel, p, ref)
        summary = result["slices"]["overall"]["candidate"]
        if abs(summary["brier_round_macro"] - info["metrics"]["brier_round_macro"]) > 1e-12:
            raise ValueError("score mismatch")
        result.update(
            {
                "model": model,
                "reference": reference,
                "calibrator": info["calibrator"],
                "candidate_sha256": info["oof_sha256"],
                "reference_sha256": file_digest(run / "oof" / f"{reference}.parquet"),
                "manifest": file_digest(run / "manifest.json"),
                "inference_us_per_tick": inference_cost(run, info, frame, take, p),
                "prediction_missing": int((~np.isfinite(p)).sum()),
                "scope": "development",
            }
        )
        write(folder / f"{model}.json", result)
        upper = [round(result["slices"][k]["ci95"][1], 7) for k in LIMITS]
        print(
            f"{model} {summary['brier_round_macro']:.8f} upper={upper} "
            f"pass={result['passes']} time={time.perf_counter() - started:.1f}",
            flush=True,
        )
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--reference", default="enhanced")
    parser.add_argument("--models", nargs="+")
    audit(**vars(parser.parse_args()))
