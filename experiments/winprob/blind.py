"""Freeze the winning RIB experiment before one matched, forward-only blind comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.lightgbm.artifacts import validate_phase1_artifact
from src.lightgbm.columns import FEATURE_SCHEMA_VERSION
from src.lightgbm.protocol import KEYS, file_digest, passes_gate

from .data import SCHEMA, read, write
from .ensemble import tree_config, validate_group, validate_route
from .evaluation import LIMITS, RESAMPLES, SEED, compare
from .frozen import Predictor, development_probe, refit
from .inference import project
from .inventory import AFTER, MIN_SERIES, inventory
from .replay import checked_inputs, path_for


def utc():
    return datetime.now(timezone.utc).isoformat()


def seal(path, record):
    """An existing freeze, cohort or scored report may never be overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
    # Publish the fully written inode in one exclusive step, including on Windows.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        source = Path(temp) / "record.json"
        source.write_text(encoded, encoding="utf-8")
        os.link(source, path)


def rules():
    return {
        "schema": SCHEMA,
        "after": AFTER.isoformat(),
        "min_series": MIN_SERIES,
        "unit": "preterminal action grid, mean of per-round Brier",
        "delta": "candidate - published Enhanced",
        "upper_ci95": LIMITS,
        "overall_strict": True,
        "resamples": RESAMPLES,
        "bootstrap_unit": "series",
        "selection": "lowest macro Brier passing all gates, guarded diagnostic if none passes",
        "seed": SEED,
        "default_changes": False,
    }


def pipeline_digest():
    root = Path(__file__).resolve().parents[2]
    files = [
        *root.glob("src/lightgbm/*.py"),
        *root.glob("experiments/winprob/*.py"),
        root / "src/refresh_vct_2026.py",
        root / "src/team_analysis/event_regions.py",
        root / "src/team_analysis/minimap.py",
        root / "src/team_analysis/regions/polygons.json",
        root / "src/vod_enrichment/alignment.py",
    ]
    # Windows and POSIX checkouts may use different line endings for the same source.
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
        for p in sorted(files)
    }


def artifact_check(run, artifact):
    meta = read(run / "manifest.json")
    paths = {
        "artifact_sha256": "manifest.json",
        "model_sha256": "models/enhanced.pkl",
        "split_sha256": "split_manifest.json",
    }
    for key, rel in paths.items():
        if file_digest(artifact / rel) != meta[key]:
            raise ValueError(f"published artifact differs: {rel}")
    hashes = {k: meta[k] for k in paths}
    files = read(artifact / "manifest.json")["files"]
    for rel in ("agent_pool.json", "weapon_pool.json", "pid_pool.json", "phase1_selection.json"):
        if file_digest(artifact / rel) != files[rel]:
            raise ValueError(f"published vocabulary or selection differs: {rel}")
        hashes[rel] = files[rel]
    return hashes


def choose(run, names):
    """Use only RIB development results. A guard failure cannot win by a lower overall score."""
    if not names or len(names) != len(set(names)):
        raise ValueError("declare a nonempty, unique candidate set")
    out = []
    reference_sha = file_digest(run / "oof/enhanced.parquet")
    for name in sorted(names):
        if not name.startswith("v5_") or not name.replace("_", "").isalnum():
            raise ValueError("only repaired experiments are eligible")
        score_path = run / "paired/enhanced" / f"{name}.json"
        info = read(run / "results" / f"{name}.json")
        report = read(score_path)
        cfg = info["config"]
        tree = tree_config(name, cfg) and cfg["seeds"] == [0, 1, 2]
        prior = cfg.get("method") == "phase_prior" and cfg["source"] == "rib" and cfg["base"] == "v5_enhanced"
        if (
            not (tree or prior or validate_group(name, cfg) or validate_route(name, cfg))
            or info["scope"] != "development"
        ):
            raise ValueError("RIB-only tree or RIB prior fusion required")
        if (
            report["model"] != name
            or report["reference"] != "enhanced"
            or report["reference_sha256"] != reference_sha
            or report["limits"] != LIMITS
            or report["bootstrap"] != {"series_resamples": RESAMPLES, "seed": SEED}
            or report["prediction_missing"] != 0
            or report["scope"] != "development"
            or report["manifest"] != file_digest(run / "manifest.json")
            or report["candidate_sha256"] != file_digest(run / "oof" / f"{name}.parquet")
            or report["candidate_sha256"] != info["oof_sha256"]
        ):
            raise ValueError("stale paired evaluation")
        slices = report["slices"]
        checks = {
            key: bool(slices[key]["n"]) and passes_gate(key, slices[key]["series"], slices[key]["ci95"][1])
            for key in LIMITS
        }
        if (
            any(slices[key]["pass"] != passed for key, passed in checks.items())
            or report["passes"] != all(checks.values())
            or slices["overall"]["candidate"] != info["metrics"]
        ):
            raise ValueError("inconsistent paired evaluation")
        out.append(
            {
                "name": name,
                "brier": slices["overall"]["candidate"]["brier_round_macro"],
                "guards": all(slices[k]["pass"] for k in LIMITS if k != "overall"),
                "passes": report["passes"],
                "sha256": file_digest(score_path),
            }
        )
    safe = [entry for entry in out if entry["guards"]]
    if not safe:
        raise ValueError("no admissible RIB candidate, retain default")
    ready = [entry for entry in safe if entry["passes"]]
    return min(ready or safe, key=lambda item: (item["brier"], item["name"])), out


def freeze(run, artifact, names, rib, threads=4):
    folder = run / "blind"
    if (folder / "freeze.json").exists() or (folder / "cohort.json").exists():
        raise FileExistsError("trial already frozen")
    validate_phase1_artifact(artifact, expected_feature_schema_version=FEATURE_SCHEMA_VERSION)
    published = artifact_check(run, artifact)
    inputs = checked_inputs(run)
    parity = read(run / "parity.json")
    if (
        parity["inputs"] != file_digest(run / "rib/inputs.json")
        or parity["manifest"] != file_digest(run / "manifest.json")
        or parity["repaired"] != read(run / "repaired.json")["sha256"]
        or parity["maps"] != len(inputs["maps"])
        or parity["differences"]
        or parity["ticks"] != read(run / "manifest.json")["rows"]
    ):
        raise ValueError("incomplete training/inference parity audit")
    control = read(run / "control_check.json")
    if (
        control["model_sha256"] != published["model_sha256"]
        or control["max_abs_error"] > 1e-12
        or control["oof_sha256"] != file_digest(artifact / "oof.parquet")
    ):
        raise ValueError("unverified default reference")
    # Rebuild the comparison from keyed probabilities just before freezing. A
    # hand-edited report or a stale parent cannot select a different candidate.
    from .audit import audit

    audit(run, artifact=artifact, models=names)
    winner, comparison = choose(run, names)
    spec = refit(run, winner["name"], threads)
    candidate = folder / "candidate.json"
    write(candidate, spec)
    # Reload before the irreversible cohort seal, including LightGBM trees and calibration.
    probe = development_probe(run, rib, artifact, read(candidate), threads)
    freeze_record = {
        "created": utc(),
        "rules": rules(),
        "winner": winner,
        "candidates": comparison,
        "published": published,
        "candidate_sha256": file_digest(candidate),
        "development_probe": probe,
        "parity": file_digest(run / "parity.json"),
        "development": file_digest(run / "manifest.json"),
        "history": file_digest(run / "rib/history.json"),
        "pipeline": pipeline_digest(),
    }
    seal(folder / "freeze.json", freeze_record)
    print("frozen", winner, flush=True)


def verify(run, artifact):
    folder = run / "blind"
    lock = read(folder / "freeze.json")
    if (
        lock["rules"] != rules()
        or lock["pipeline"] != pipeline_digest()
        or lock["published"] != artifact_check(run, artifact)
        or lock["candidate_sha256"] != file_digest(folder / "candidate.json")
        or lock["development"] != file_digest(run / "manifest.json")
        or lock["parity"] != file_digest(run / "parity.json")
        or lock["history"] != file_digest(run / "rib/history.json")
    ):
        raise ValueError("frozen trial or data processing changed")
    return lock


def projected_maps(run, artifact, records, categories):
    """Use the frozen projection for both eligibility and scoring, checking every map."""
    for item in records:
        raw = path_for(run / "blind" / item["batch"], item)
        if file_digest(raw) != item["sha256"]:
            raise ValueError("blind replay checksum mismatch")
        inputs = project(item, read(raw)["replayData"], artifact, categories)
        frame = inputs.rows
        if (
            frame.empty
            or not frame.map_id.eq(item["map_id"]).all()
            or not frame.series_id.astype(str).eq(str(item["series_id"])).all()
            or not frame.tier.eq("VCT").all()
            or frame.duplicated(KEYS).any()
        ):
            raise ValueError("blind map has no valid, uniquely keyed VCT action grid")
        yield inputs


def check_cohort_inputs(run, artifact, records):
    """Fail before the immutable cohort seal if any map cannot supply model inputs."""
    if len({str(r["series_id"]) for r in records}) < MIN_SERIES:
        raise ValueError("insufficient distinct series in blind cohort")
    if len({r["map_id"] for r in records}) != len(records):
        raise ValueError("duplicate maps in blind cohort")
    categories = read(run / "blind/candidate.json")["categories"]
    for _ in projected_maps(run, artifact, records, categories):
        pass


def predict_records(run, artifact, records, threads):
    folder = run / "blind"
    spec = read(folder / "candidate.json")
    engine = Predictor(spec, artifact, read(run / "rib/history.json"), threads)
    rows, elapsed = [], {"candidate": 0.0, "reference": 0.0}
    for inputs in projected_maps(run, artifact, records, spec["categories"]):
        frame = inputs.rows.copy()
        for name, method in (("reference", engine.default), ("candidate", engine.candidate)):
            start = time.perf_counter()
            frame[name] = method(inputs)
            elapsed[name] += time.perf_counter() - start
        rows.append(frame)
    paired = pd.concat(rows, ignore_index=True)
    if (
        paired.duplicated(KEYS).any()
        or paired.series_id.nunique() < MIN_SERIES
        or paired.map_id.nunique() != len(records)
        or not (paired[["candidate", "reference"]].ge(0) & paired[["candidate", "reference"]].le(1))
        .all()
        .all()
    ):
        raise ValueError("incomplete blind predictions")
    return paired, elapsed


def score(run, artifact, threads=4):
    folder = run / "blind"
    if (folder / "final.json").exists():
        raise FileExistsError("blind trial already scored")
    lock = verify(run, artifact)
    profile, records = inventory(run, artifact)
    common = {
        "checked": utc(),
        "freeze_sha256": file_digest(folder / "freeze.json"),
        "candidate": lock["winner"]["name"],
        "availability": profile,
        "automatic_switch": False,
    }
    cohort = folder / "cohort.json"
    if not profile["enough"]:
        if cohort.exists():
            raise ValueError("previously sealed blind data missing")
        report = {
            **common,
            "status": "insufficient_compatible_series",
            "scored": False,
            "recommend_switch": False,
            "predicted_ticks": 0,
        }
        write(folder / "status.json", report)
        return report
    seal_data = {"freeze_sha256": common["freeze_sha256"], "batches": profile["batches"], "records": records}
    if cohort.exists():
        if read(cohort) != seal_data:
            raise ValueError("blind cohort drift")
    else:
        check_cohort_inputs(run, artifact, records)
        seal(cohort, seal_data)
    ledger_dir = folder / "ledger"
    ledger = ledger_dir / "predictions.parquet"
    if not ledger_dir.exists():
        paired, elapsed = predict_records(run, artifact, records, threads)
        # No metric is read until both models' complete keyed predictions are sealed.
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp) / "ledger"
            stage.mkdir()
            paired.to_parquet(stage / ledger.name, index=False)
            write(
                stage / "receipt.json",
                {
                    "sha256": file_digest(stage / ledger.name),
                    "seconds": elapsed,
                    "cohort": file_digest(cohort),
                },
            )
            stage.rename(ledger_dir)
    info = read(ledger_dir / "receipt.json")
    if info["sha256"] != file_digest(ledger) or info["cohort"] != file_digest(cohort):
        raise ValueError("sealed prediction ledger changed")
    paired = pd.read_parquet(ledger)
    metrics = compare(paired, paired.candidate.to_numpy(), paired.reference.to_numpy())
    report = {
        **common,
        **metrics,
        "scored": True,
        "status": "complete",
        "ledger": info,
        "predicted_ticks": len(paired),
        "recommend_switch": bool(metrics["passes"] and lock["winner"]["passes"]),
    }
    seal(folder / "final.json", report)
    write(folder / "status.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rib", type=Path, help="Development replay root for the pre-freeze smoke check")
    parser.add_argument(
        "--freeze", action="store_true", help="Select the best eligible registered RIB candidate"
    )
    args = parser.parse_args()
    if args.freeze:
        from .export import CANDIDATES

        if args.rib is None:
            parser.error("--freeze requires --rib")
        freeze(args.run, args.artifact, CANDIDATES, args.rib, args.threads)
    else:
        result = score(args.run, args.artifact, args.threads)
        print(result["status"], result["predicted_ticks"], result["recommend_switch"])
