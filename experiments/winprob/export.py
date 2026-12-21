"""Export the matched ablation ledger, per-map slices and one-change comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.lightgbm.protocol import LIMITS, file_digest

from .ablation import RECIPES
from .audit import audit
from .data import read, write
from .ensemble import GROUPS, ROUTED

# Diagnostic seed groups are ingredients of the cost control, not separate candidates.
CANDIDATES = [f"v5_{name}" for name in RECIPES if name != "l3" and not name.startswith("seeds_")]
CANDIDATES += ["v5_prior_fusion", *GROUPS, ROUTED]
CONTROLS = ["constant", "lookup", "l1", "l2", "l3", "enhanced", "v5_l3"]
NEURAL = [
    "set_tcn",
    "set_tcn21",
    "set_gru",
    "enhanced_plus_set_tcn",
    "enhanced_plus_set_tcn21",
    "enhanced_plus_set_gru",
    "residual_mlp",
    "residual_tcn",
    "v5_residual_mlp_context",
    "v5_residual_tcn_context",
]
CONTRASTS = {
    "lookup": ["l1"],
    "l1": ["l2"],
    "l2": ["v5_l3"],
    "v5_l3": ["v5_enhanced"],
    "set_tcn": ["set_tcn21", "set_gru"],
    "residual_mlp": ["v5_residual_mlp_context"],
    "residual_tcn": ["v5_residual_tcn_context"],
    "v5_clean_xy": ["v5_position"],
    "v5_position": [
        "v5_age_remove",
        "v5_age_quality",
        "v5_regions",
        "v5_formation",
        "v5_approach",
        "v5_tactical",
    ],
    "v5_tactical": ["v5_invariant"],
    "v5_invariant": ["v5_invariant_no_age"],
    "v5_age_remove": ["v5_age_ultimate", ROUTED],
    "v5_prior_feature": ["v5_prior_offset", "v5_prior_fusion"],
    "v5_nine_seeds": ["v5_spatial_mean"],
}


def role(name):
    if name in CANDIDATES:
        return "rib_candidate"
    if name in CONTROLS:
        return "baseline"
    if name in NEURAL:
        return "neural"
    if name.startswith("v5_source_"):
        return "source"
    if name.startswith("v5_seeds_"):
        return "seed_component"
    return "before_revival_repair"


def flatten(result):
    model, ref = result["model"], result["reference"]
    for name, entry in result["slices"].items():
        row = {
            "model": model,
            "group": role(model),
            "reference": ref,
            "slice": name,
            "ticks": entry["n"],
            "calibrator": result["calibrator"],
        }
        if entry["n"]:
            row.update(
                series=entry["series"],
                rounds=entry["rounds"],
                brier=entry["candidate"]["brier_round_macro"],
                reference_brier=entry["reference"]["brier_round_macro"],
                delta=entry["delta"],
                ci95_low=entry["ci95"][0],
                ci95_high=entry["ci95"][1],
                logloss=entry["candidate"]["logloss"],
                ece=entry["candidate"]["ece"],
                reference_logloss=entry["reference"]["logloss"],
                reference_ece=entry["reference"]["ece"],
            )
        if name in LIMITS:
            row.update(limit=LIMITS[name], passed=entry["pass"])
        yield row


def checked_report(run, path):
    report = read(path)
    model, reference = path.stem, path.parent.name
    info = read(run / "results" / f"{model}.json")
    if (
        report["scope"] != "development"
        or report["manifest"] != file_digest(run / "manifest.json")
        or report["limits"] != LIMITS
        or report["model"] != model
        or report["reference"] != reference
        or report["candidate_sha256"] != file_digest(run / "oof" / f"{model}.parquet")
        or report["candidate_sha256"] != info["oof_sha256"]
        or report["reference_sha256"] != file_digest(run / "oof" / f"{reference}.parquet")
        or report["slices"]["overall"]["candidate"] != info["metrics"]
    ):
        raise ValueError(f"stale paired report {path}")
    return report, info


def export(run, output):
    models = {p.stem for p in (run / "results").glob("*.json")}
    if missing := set(CANDIDATES + CONTROLS + NEURAL) - models:
        raise ValueError(f"incomplete development study: {sorted(missing)}")
    overall, slices, contrasts = [], [], []
    files = {}
    for path in sorted((run / "paired").glob("*/*.json")):
        report, info = checked_report(run, path)
        files[path.relative_to(run).as_posix()] = file_digest(path)
        rows = list(flatten(report))
        if report["reference"] != "enhanced":
            contrasts.extend(rows)
            continue
        slices.extend(rows)
        matched = {r["slice"]: r for r in rows}
        summary = dict(matched["overall"])
        summary.update(
            passes_all=report["passes"],
            prediction_missing=report["prediction_missing"],
            inference_us_per_tick=report["inference_us_per_tick"],
            run_seconds=info["timing"]["total_s"],
            oof_sha256=info["oof_sha256"],
        )
        for key in LIMITS:
            if key != "overall":
                for metric in ("brier", "delta", "ci95_low", "ci95_high", "passed"):
                    summary[f"{key}_{metric}"] = matched[key].get(metric)
        overall.append(summary)
    if {r["model"] for r in overall} != models:
        raise ValueError("not all models have been paired with Enhanced")
    pairs = {(r["model"], r["reference"]) for r in contrasts if r["slice"] == "overall"}
    if any((model, ref) not in pairs for ref, group in CONTRASTS.items() for model in group):
        raise ValueError("missing one-change comparisons")
    output.mkdir(exist_ok=True, parents=True)
    digests = {}
    for name, rows in (("ablations", overall), ("slices", slices), ("contrasts", contrasts)):
        path = output / f"{name}.csv"
        pd.DataFrame(rows).to_csv(path, encoding="utf-8-sig", index=False)
        digests[path.name] = file_digest(path)
    write(
        output / "ledger.json",
        {
            "scope": "development",
            "files": digests,
            "paired": files,
            "model_count": len(overall),
            "candidate_set": CANDIDATES,
            "comparison_count": len(pairs),
            "slice_count": len(slices),
        },
    )
    print("verified export", len(overall), "models", len(slices), "slices", len(pairs), "comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--contrasts", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.contrasts:
        for reference, group in CONTRASTS.items():
            audit(args.run, models=group, reference=reference)
    export(args.run, args.output or args.run / "report")
