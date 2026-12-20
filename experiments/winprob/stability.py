"""Development diagnostics only. Does not alter the gate, candidate, or blind inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.lightgbm.protocol import KEYS, LIMITS, file_digest

from .data import load, write
from .evaluation import load_prediction, masks, paired_interval, selection


def leave_one_out(frame, candidate, reference):
    y = frame.y.to_numpy(float)
    rows = frame[["series_id", *KEYS[:2]]].copy()
    rows["delta"] = (candidate - y) ** 2 - (reference - y) ** 2
    rounds = rows.groupby(["series_id", *KEYS[:2]]).delta.mean()
    per_series = rounds.groupby(level=0).agg(["sum", "count"])
    if len(per_series) < 2:
        return None
    without = (rounds.sum() - per_series["sum"]) / (len(rounds) - per_series["count"])
    return {
        "min": float(without.min()),
        "max": float(without.max()),
        "series_improved": int(per_series["sum"].lt(0).sum()),
        "total": len(per_series),
    }


def plant_step(frame, candidate, reference):
    """First post-plant grid step, excluding round boundaries and gaps."""
    ordered = frame.loc[:, [*KEYS, "planted", "action_ms"]].copy()
    ordered["candidate"], ordered["reference"] = candidate, reference
    ordered = ordered.sort_values(KEYS)
    prev = ordered.shift()
    edge = (
        ordered[KEYS[:2]].eq(prev[KEYS[:2]]).all(axis=1)
        & ordered.planted.eq(1)
        & prev.planted.eq(0)
        & (ordered.action_ms - prev.action_ms).sub(1000).abs().lt(1e-5)
    )
    out = {"transitions": int(edge.sum())}
    for key in ("candidate", "reference"):
        step = (ordered[key] - prev[key]).loc[edge].abs()
        if len(step):
            out[key] = {"mean_abs": float(step.mean()), "p95_abs": float(step.quantile(0.95))}
    return out


def inspect(run, models):
    frame = load(run)
    take = selection(frame)
    panel = frame.loc[take].reset_index(drop=True)
    p0 = load_prediction(run, "enhanced", frame)[take]
    filters = masks(panel)
    for model in models:
        p = load_prediction(run, model, frame)[take]
        report = {
            "model": model,
            "resamples": 10000,
            "seed": 314159,
            "decision_input": False,
            "reference_sha256": file_digest(run / "oof/enhanced.parquet"),
            "candidate_sha256": file_digest(run / "oof" / f"{model}.parquet"),
            "plant_step": plant_step(panel, p, p0),
            "slices": {},
            "folds": {},
        }
        for key in LIMITS:
            mask = filters[key]
            a, b, sub = p[mask], p0[mask], panel.loc[mask]
            report["slices"][key] = {
                **paired_interval(sub, a, b, resamples=10000, seed=314159),
                "leave_one_out": leave_one_out(sub, a, b),
            }
        for fold, idx in panel.groupby("validation_fold").indices.items():
            sub = panel.iloc[idx]
            report["folds"][str(int(fold))] = {
                "first_day": str(sub.start_date.min().date()),
                "last_day": str(sub.start_date.max().date()),
                **paired_interval(sub, p[idx], p0[idx]),
            }
        write(run / "sensitivity" / f"{model}.json", report)
        print(model, report["slices"]["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    inspect(**vars(parser.parse_args()))
