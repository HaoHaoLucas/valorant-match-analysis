"""Round-macro scoring, paired series intervals and isolated candidate records."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.lightgbm.calibrate import nested_calibrate
from src.lightgbm.metrics import score_pack
from src.lightgbm.protocol import (
    CALIBRATION_POLICY,
    KEYS,
    LIMITS,
    RESAMPLES,
    SEED,
    expected_oof,
    file_digest,
    passes_gate,
    read_cached_oof,
    seal_oof,
)

from .data import SCHEMA, read, write


def masks(frame):
    full = frame.atk_alive.eq(5) & frame.def_alive.eq(5)
    pre = frame.planted.eq(0)
    return {
        "overall": np.ones(len(frame), bool),
        "5v5_unplanted": (full & pre).to_numpy(),
        "pistol": frame.round_num.isin([1, 13]).to_numpy(),
        "post_plant": (~pre).to_numpy(),
        "action_start": frame.action_ms.eq(0).to_numpy(),
        "mid_unplanted": (~full & pre).to_numpy(),
        "late_100s": frame.action_ms.ge(100_000).to_numpy(),
        **{f"map:{name}": frame["map"].eq(name).to_numpy() for name in sorted(frame["map"].unique())},
    }


def paired_interval(frame, candidate, reference, *, resamples=RESAMPLES, seed=SEED):
    """Resample series within folds, duplicating all their rounds on each draw."""
    y = frame.y.to_numpy(float)
    delta = (candidate - y) ** 2 - (reference - y) ** 2
    if not np.isfinite(delta).all():
        raise ValueError("missing paired prediction")
    work = frame[["series_id", *KEYS[:2]]].copy()
    work["fold"] = frame["validation_fold"] if "validation_fold" in frame else 0
    work["delta"] = delta
    rounds = work.groupby(["fold", "series_id", *KEYS[:2]], sort=True).delta.mean()
    if not len(rounds):
        raise ValueError("empty paired sample")
    per_series = rounds.groupby(level=[0, 1]).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    sums, counts = np.zeros(resamples), np.zeros(resamples)
    for _, part in per_series.groupby(level=0):
        picks = rng.integers(0, len(part), size=(resamples, len(part)))
        sums += part["sum"].to_numpy()[picks].sum(axis=1)
        counts += part["count"].to_numpy()[picks].sum(axis=1)
    return {
        "rounds": len(rounds),
        "series": len(per_series),
        "delta": float(rounds.mean()),
        "ci95": np.quantile(sums / counts, [0.025, 0.975]).tolist(),
    }


def compare(frame, candidate, reference):
    candidate, reference = np.asarray(candidate, float), np.asarray(reference, float)
    if any(x.shape != (len(frame),) or not ((0 <= x) & (x <= 1)).all() for x in (candidate, reference)):
        raise ValueError("expected complete probabilities on the same population")
    result = {}
    for key, mask in masks(frame).items():
        if not mask.any():
            result[key] = {"n": 0, "pass": False}
            continue
        body, a, b = frame.loc[mask], candidate[mask], reference[mask]
        entry = {
            "n": len(body),
            "candidate": score_pack(body, a),
            "reference": score_pack(body, b),
            **paired_interval(body, a, b),
        }
        if key in LIMITS:
            high = entry["ci95"][1]
            entry["pass"] = passes_gate(key, entry["series"], high)
        result[key] = entry
    return {
        "slices": result,
        "passes": all(result[k]["pass"] for k in LIMITS),
        "limits": LIMITS,
        "bootstrap": {"series_resamples": RESAMPLES, "seed": SEED},
    }


def selection(frame):
    return (frame.tier.eq("VCT") & frame.validation_fold.ge(2).fillna(False)).to_numpy(bool)


def contract(run, name, config):
    return {
        "model": name,
        "schema": SCHEMA,
        "manifest_sha256": file_digest(run / "manifest.json"),
        "calibration_policy": CALIBRATION_POLICY,
        "config": config,
    }


def load_prediction(run, name, frame, column="nested_calibrated_p"):
    path = run / "oof" / f"{name}.parquet"
    report = read(run / "results" / f"{name}.json")
    seal = read(path.with_suffix(".contract.json"))
    config = report["config"]
    if (
        report["model"] != name
        or report["scope"] != "development"
        or report["calibrator"] != seal["calibrator"]
        or report["oof_sha256"] != seal["oof_sha256"]
    ):
        raise ValueError(f"{name}: inconsistent out-of-fold report")
    for parent, digest in config.get("parents", {}).items():
        if file_digest(run / "oof" / f"{parent}.parquet") != digest:
            raise ValueError(f"{name}: changed parent model {parent}")
    for filename, digest in config.get("inputs", {}).get("files", {}).items():
        if file_digest(run / filename) != digest:
            raise ValueError(f"{name}: changed input {filename}")
    if "projection" in config:
        projection = read(run / "sequences" / "metadata.json")["inputs"]
        if projection != config["projection"]:
            raise ValueError(f"{name}: changed encoder or vocabulary")
    if column not in ("raw_p", "nested_calibrated_p"):
        raise ValueError("unknown prediction column")
    cached = read_cached_oof(
        path, frame, contract(run, name, config), aligned=True, expected_calibrator=report["calibrator"]
    )
    out = np.full(len(frame), np.nan)
    out[frame.validation_fold.notna().to_numpy()] = cached[column].to_numpy(float)
    return out


def deployed_oof(run, name, frame):
    """Use the selected development calibration, with raw predictions only on the warm-up fold."""
    output = load_prediction(run, name, frame)
    warmup = frame.validation_fold.eq(1).fillna(False).to_numpy(bool)
    if np.isnan(output[warmup]).any():
        output[warmup] = load_prediction(run, name, frame, "raw_p")[warmup]
    if not np.array_equal(np.isfinite(output), frame.validation_fold.notna().to_numpy()):
        raise ValueError("incomplete calibrated OOF")
    return output


def save_prediction(run: Path, name: str, frame, raw, config, timing, *, calibrate=True):
    output = run / "oof" / f"{name}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = frame.validation_fold.notna().to_numpy()
    if not np.array_equal(np.isfinite(raw), expected):
        raise ValueError("incomplete or unexpected OOF coverage")
    if not ((raw[expected] >= 0) & (raw[expected] <= 1)).all():
        raise ValueError("invalid OOF probabilities")
    if calibrate:
        nested = nested_calibrate(frame, raw)
        choice = nested["chosen"]
        p = nested["nested_pred"][choice]
    else:
        choice, p = "raw", raw
    mask = selection(frame)
    scores = score_pack(frame.loc[mask], p[mask])
    out = expected_oof(frame)
    out["raw_p"] = raw[expected]
    out["nested_calibrated_p"] = p[expected]
    out.to_parquet(output, index=False)
    seal_oof(output, contract(run, name, config), choice)
    report = {
        "model": name,
        "scope": "development",
        "config": config,
        "calibrator": choice,
        "metrics": scores,
        "timing": timing,
        "oof_sha256": file_digest(output),
        "created_utc": time.strftime("%FT%TZ", time.gmtime()),
    }
    write(run / "results" / f"{name}.json", report)
    print(f"{name}: {scores['brier_round_macro']:.8f} ({choice}), n={scores['n']}", flush=True)
    return report
