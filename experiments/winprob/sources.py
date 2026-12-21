"""Paired A/B/C/D experiments with development-only VLR and HUD inputs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.lightgbm.protocol import KEYS, file_digest

from .ablation import recipe_for, run_recipes
from .audit import audit
from .blind import choose
from .data import load, read, write
from .evaluation import compare, load_prediction, selection
from .export import CANDIDATES
from .hud import evaluate
from .mixture import fuse


def history_models(run, base, threads):
    """If A lacks a prior, add a matched RIB-only fusion to isolate the source effect."""
    config = read(run / "results" / f"{base}.json")["config"]
    b = "v5_source_vlr"
    recipe = config.get("inputs", {}).get("recipe", {})
    if recipe.get("prior") == "rib":
        run_recipes(run, {"source_vlr": replace(recipe_for(run, base), prior="vlr")}, threads)
        return base, b
    if config.get("method") == "phase_prior":
        fuse(run, b, base=config["base"], source="vlr")
        return base, b
    rib = "v5_source_rib_control"
    for name, source in ((rib, "rib"), (b, "vlr")):
        fuse(run, name, base, source, calibrated_base=True)
    return rib, b


def match_coverage(frame, ledger):
    keys = ["series_id", *KEYS[:2], "attacker", "start_date"]
    projected = frame[keys].merge(
        ledger[[*keys, "supplement_teams"]], on=keys, how="left", sort=False, validate="many_to_one"
    )
    covered = projected.supplement_teams
    if not covered.isin([0, 1, 2]).all():
        raise ValueError("missing or invalid historical coverage")
    return covered.to_numpy(int)


def population(frame, mask):
    sub = frame.loc[mask]
    return {
        "ticks": len(sub),
        "series": int(sub.series_id.nunique()),
        "rounds": len(sub.drop_duplicates(KEYS[:2])),
    }


def history_comparison(run, base, control, b):
    frame = load(run)
    path = run / "prior/vlr.parquet"
    meta = read(path.with_suffix(".json"))
    if meta.get("rounds_sha256") != file_digest(path):
        raise ValueError("stale VLR history ledger")
    mask = selection(frame)
    panel = frame.loc[mask].reset_index(drop=True)
    counts = match_coverage(panel, pd.read_parquet(path))
    refs = {key: load_prediction(run, key, frame)[mask] for key in dict.fromkeys([base, control, b])}
    result = {
        "model": b,
        "same_method_rib_control": control,
        "input": meta["supplement"],
        "prediction_sha256": {key: file_digest(run / "oof" / f"{key}.parquet") for key in refs},
    }
    for name, take in (("all", np.ones(len(panel), bool)), ("covered", counts > 0), ("both", counts == 2)):
        row = population(panel, take)
        if row["ticks"]:
            row["against_a"] = compare(panel[take], refs[b][take], refs[base][take])
            row["source_effect"] = (
                compare(panel[take], refs[b][take], refs[control][take])
                if base != control
                else row["against_a"]
            )
        result[name] = row
    result["passes"] = bool(
        result["covered"]["ticks"]
        and result["all"]["against_a"]["passes"]
        and result["all"]["source_effect"]["passes"]
    )
    return result


def study(run, candidates, threads=6):
    winner, _ = choose(run, candidates)
    a = winner["name"]
    control, b = history_models(run, a, threads)
    audit(run, reference="enhanced", models=list(dict.fromkeys([control, b])))
    if a != "enhanced":
        audit(run, reference=a, models=[b] if a == control else [control, b])
    if control != a:
        audit(run, reference=control, models=[b])
    vlr = history_comparison(run, a, control, b)
    hud = evaluate(run, a)
    if vlr["passes"] and hud["passes"]:
        joint = evaluate(run, b, joint=True, rib_reference=a)
    else:
        joint = {
            "status": "not_run",
            "requires": ["independent VLR gain", "independent HUD gain"],
            "vlr_passed": vlr["passes"],
            "hud_passed": hud["passes"],
        }
    result = {"a": winner, "b": vlr, "c": hud, "d": joint, "scope": "development"}
    write(run / "sources.json", result)
    print(a, b, vlr["all"]["against_a"]["slices"]["overall"]["delta"], hud["status"], joint["status"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--candidates", nargs="+", default=CANDIDATES)
    parser.add_argument("--threads", type=int, default=6)
    study(**vars(parser.parse_args()))
