"""Post-selection Phase 2 acceptance report against the frozen Phase 1 artifact.

This runs only after ``phase2_eval.py`` has frozen one candidate and scored its
final holdout.  It never changes the selected candidate or fits on holdout
labels. It pairs the stored keyed predictions with
the immutable Phase 1 artifact, then records the required bootstrap and slice
evidence.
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from artifacts import validate_phase1_artifact
from metrics import score_pack
from phase2_eval import (
    FINAL_SCORE_SOURCE,
    _candidate_frame,
    _feature_columns,
    _fit_predict,
    _load_phase1_contract,
    _selection_record,
    _vct,
)
from train import load_booster_bundle, predict_ensemble
from protocol import KEYS, LIMITS, RESAMPLES, SEED, file_digest, passes_gate


MAJOR_SLICES = {
    "5v5_unplanted": lambda frame: (
        frame["atk_alive"].eq(5) & frame["def_alive"].eq(5) & frame["planted"].eq(0)
    ),
    "post_plant": lambda frame: frame["planted"].eq(1),
    "after_100s": lambda frame: pd.to_numeric(frame["action_ms"], errors="coerce").ge(100_000),
    "pistol": lambda frame: frame["round_num"].isin([1, 13]),
}


def _round_deltas(frame: pd.DataFrame, candidate: np.ndarray, reference: np.ndarray) -> pd.DataFrame:
    """One paired error delta per round, preserving round-macro Brier weighting."""
    required = {"phase2_series_id", "map_id", "round_num", "y"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"acceptance frame missing columns: {sorted(missing)}")
    y = frame["y"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "series_id": frame["phase2_series_id"].astype(str).to_numpy(),
        "map_id": frame["map_id"].astype(str).to_numpy(),
        "round_num": frame["round_num"].to_numpy(),
        "delta": (np.asarray(candidate, dtype=float) - y) ** 2 - (np.asarray(reference, dtype=float) - y) ** 2,
    })
    return out.groupby(["series_id", "map_id", "round_num"], sort=False)["delta"].mean().reset_index()


def series_bootstrap(frame: pd.DataFrame, candidate: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """Paired series bootstrap for candidate-minus-reference round-macro Brier."""
    rounds = _round_deltas(frame, candidate, reference)
    per_series = rounds.groupby("series_id", sort=False)["delta"].agg(["sum", "count"])
    sums = per_series["sum"].to_numpy(dtype=float)
    counts = per_series["count"].to_numpy(dtype=float)
    if not len(sums):
        raise ValueError("bootstrap has no rounds")
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(sums), size=(RESAMPLES, len(sums)))
    draws = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return {
        "label": "paired series bootstrap, candidate minus frozen Phase 1 reference",
        "seed": SEED,
        "resamples": RESAMPLES,
        "n_series": int(len(sums)),
        "point_delta_brier_round_macro": float(rounds["delta"].mean()),
        "mean_delta_brier_round_macro": float(draws.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
    }


def _score(frame: pd.DataFrame, pred: np.ndarray) -> dict[str, Any]:
    result = score_pack(frame, pred)
    result["n_series"] = int(frame["phase2_series_id"].astype(str).nunique())
    return result


def _slice_report(frame: pd.DataFrame, candidate: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    masks: dict[str, np.ndarray] = {
        name: fn(frame).to_numpy(dtype=bool) for name, fn in MAJOR_SLICES.items()
    }
    if "map_name" in frame.columns:
        for name in sorted(frame["map_name"].dropna().astype(str).unique()):
            masks[f"map:{name}"] = frame["map_name"].astype(str).eq(name).to_numpy(dtype=bool)
    report: dict[str, Any] = {}
    for name, mask in masks.items():
        sub = frame.loc[mask].reset_index(drop=True)
        if sub.empty:
            report[name] = {"n": 0, "n_series": 0, "status": "empty"}
            continue
        cand = np.asarray(candidate)[mask]
        ref = np.asarray(reference)[mask]
        item: dict[str, Any] = {
            "n": int(len(sub)),
            "n_series": int(sub["phase2_series_id"].astype(str).nunique()),
            "candidate_brier_round_macro": float(_score(sub, cand)["brier_round_macro"]),
            "reference_brier_round_macro": float(_score(sub, ref)["brier_round_macro"]),
        }
        item["delta_brier_round_macro"] = item["candidate_brier_round_macro"] - item["reference_brier_round_macro"]
        if item["n_series"] >= 2:
            item["bootstrap"] = series_bootstrap(sub, cand, ref)
        report[name] = item
    return report


def _fit_dev_pair(
    frames: dict[str, pd.DataFrame], evaluation: dict[str, Any], contract: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Recreate the already-frozen development comparison, without reselection."""
    winner = str(evaluation["winner"])
    first_day = str(evaluation["selection_first_day"])
    selected = {str(value) for value in evaluation["selection_series"]}
    candidate = _vct(frames[winner].loc[frames[winner]["phase2_role"].eq("development")])
    baseline = _vct(frames["baseline"].loc[frames["baseline"]["phase2_role"].eq("development")])
    cand_train = candidate.loc[candidate["phase2_start_date"].astype(str) < first_day]
    cand_target = candidate.loc[candidate["phase2_series_id"].astype(str).isin(selected)]
    base_train = baseline.loc[baseline["phase2_start_date"].astype(str) < first_day]
    base_target = baseline.loc[baseline["phase2_series_id"].astype(str).isin(selected)]
    keys = ["phase2_series_id", "phase2_start_date", *KEYS, "y"]
    if not cand_target[keys].reset_index(drop=True).equals(base_target[keys].reset_index(drop=True)):
        raise ValueError("development baseline and candidate targets are not pairable")
    candidate_pred = _fit_predict(cand_train, cand_target, _feature_columns(candidate, winner, contract))
    baseline_pred = _fit_predict(base_train, base_target, _feature_columns(baseline, "baseline", contract))
    return cand_target.reset_index(drop=True), candidate_pred, baseline_pred


def build_acceptance_report(run_dir: Path, artifact_dir: Path) -> dict[str, Any]:
    report_path = run_dir / "acceptance.json"
    if report_path.exists():
        raise FileExistsError(f"acceptance report already exists: {report_path}")
    evaluation_path = run_dir / "evaluation.json"
    if not evaluation_path.is_file():
        raise ValueError("run Phase 2 evaluation before acceptance reporting")
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if not evaluation.get("final_holdout_scored"):
        raise ValueError("Phase 2 final holdout was not scored")
    winner = str(evaluation.get("winner") or "")
    if winner not in FINAL_SCORE_SOURCE:
        raise ValueError("evaluation has no valid frozen winner")
    model_path = artifact_dir / "models" / "enhanced.pkl"
    if not model_path.is_file():
        raise ValueError(f"missing frozen Phase 1 artifact model: {model_path}")

    contract = _load_phase1_contract(run_dir)
    frozen = run_dir / "frozen_selection.json"
    if (not frozen.is_file() or file_digest(frozen) != evaluation.get("frozen_selection_sha256")
            or json.loads(frozen.read_text(encoding="utf-8")) != _selection_record(run_dir, evaluation)):
        raise ValueError("frozen Phase 2 selection or input changed")
    predictions = run_dir / "final_predictions.parquet"
    if not predictions.is_file() or file_digest(predictions) != evaluation.get("prediction_sha256"):
        raise ValueError("missing or modified final prediction ledger. Do not refit a scored holdout")
    meta = validate_phase1_artifact(artifact_dir)["metadata"]
    if (meta.get("selection_sha256") != contract.get("selection_sha256")
            or meta.get("feature_columns") != contract.get("feature_columns")
            or meta.get("model_id") != contract.get("model_id")
            or meta.get("model_sha256") != file_digest(model_path)):
        raise ValueError("frozen Phase 1 selection differs from reference artifact")
    frames = {key: _candidate_frame(run_dir, key, contract, "development")
              for key in {"baseline", winner}}
    dev_frame, dev_candidate, dev_reference = _fit_dev_pair(frames, evaluation, contract)
    del frames
    holdout = _candidate_frame(run_dir, FINAL_SCORE_SOURCE[winner], contract, "holdout")
    ledger = pd.read_parquet(predictions)
    identity = ["phase2_series_id", "phase2_start_date", *KEYS, "y"]
    if not ledger[identity].equals(holdout[identity]):
        raise ValueError("frozen final identities, timestamps or labels differ")
    candidate = ledger["candidate_p"].to_numpy(float)
    if not (np.isfinite(candidate) & (candidate >= 0) & (candidate <= 1)).all():
        raise ValueError("invalid final predictions")
    expected = float(evaluation["final_holdout"]["brier_round_macro"])
    actual = float(_score(holdout, candidate)["brier_round_macro"])
    if abs(actual - expected) > 1e-12:
        raise ValueError(f"keyed final candidate differs from frozen evaluation: {actual} != {expected}")
    bundle = load_booster_bundle(model_path)
    _raw, reference = predict_ensemble(bundle, holdout)

    result = {
        "schema_version": 2,
        "winner": winner,
        "artifact": str(artifact_dir),
        "holdout_scored_once_by": "evaluation.json",
        "development": {
            "candidate": _score(dev_frame, dev_candidate),
            "replay_baseline": _score(dev_frame, dev_reference),
            "bootstrap": series_bootstrap(dev_frame, dev_candidate, dev_reference),
        },
        "final_holdout": {
            "candidate": _score(holdout, candidate),
            "frozen_phase1_reference": _score(holdout, reference),
            "bootstrap": series_bootstrap(holdout, candidate, reference),
            "slices": _slice_report(holdout, candidate, reference),
        },
        "online_replacement_eligible": False,
    }
    result["development"]["delta_brier_round_macro"] = (
        result["development"]["candidate"]["brier_round_macro"]
        - result["development"]["replay_baseline"]["brier_round_macro"]
    )
    result["final_holdout"]["delta_brier_round_macro"] = (
        result["final_holdout"]["candidate"]["brier_round_macro"]
        - result["final_holdout"]["frozen_phase1_reference"]["brier_round_macro"]
    )
    final = result["final_holdout"]
    intervals = {"overall": final["bootstrap"],
                 **{key: item["bootstrap"] for key, item in final["slices"].items() if "bootstrap" in item}}
    final["gates"] = {key: key in intervals and passes_gate(
        key, intervals[key]["n_series"], intervals[key]["ci95"][1]
    ) for key in LIMITS}
    final["passes"] = all(final["gates"].values())
    result["online_replacement_reason"] = "offline evidence only, deployment requires a separate decision"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Report frozen Phase 2 acceptance evidence")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_acceptance_report(args.run_dir, args.artifact), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
