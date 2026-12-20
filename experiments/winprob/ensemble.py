"""Compare three complementary spatial views against the same number of Enhanced seeds."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.lightgbm.protocol import file_digest

from .data import load, read
from .evaluation import deployed_oof, load_prediction, save_prediction

GROUPS = {
    "v5_nine_seeds": ("v5_enhanced", "v5_seeds_345", "v5_seeds_678"),
    "v5_spatial_mean": ("v5_enhanced", "v5_age_remove", "v5_invariant"),
}
ROUTED = "v5_postplant"
POST_MODEL = "v5_age_remove"


def route(planted, before, after):
    """Only an already observed plant can select the second model."""
    flag = np.asarray(planted)
    if flag.shape != np.shape(before) or flag.shape != np.shape(after) or not np.isin(flag, [0, 1]).all():
        raise ValueError("invalid plant state or alignment")
    return np.where(flag == 1, after, before)


def validate_route(name, config):
    return (
        name == ROUTED
        and config.get("method") == "observed_plant"
        and config.get("pre") == "enhanced"
        and config.get("post") == POST_MODEL
        and set(config.get("parents", {})) == {"enhanced", POST_MODEL}
    )


def postplant(run, frame):
    """Exploratory follow-up to the development age ablation. Never inspect future plants."""
    parents = ["enhanced", POST_MODEL]
    before, after = [deployed_oof(run, key, frame) for key in parents]
    start = time.perf_counter()
    raw = route(frame["planted"], before, after)
    elapsed = time.perf_counter() - start
    trace = [{"n_val": len(frame), "predict_s": elapsed}]
    config = {
        "method": "observed_plant",
        "pre": parents[0],
        "post": parents[1],
        "exploratory": True,
        "parents": {p: file_digest(run / "oof" / f"{p}.parquet") for p in parents},
    }
    return save_prediction(
        run, ROUTED, frame, raw, config, {"folds": trace, "total_s": elapsed}, calibrate=False
    )


def tree_config(name, cfg):
    """Only the two fixed extra seed groups can depart from the usual three seeds."""
    seeds = {"v5_seeds_345": [3, 4, 5], "v5_seeds_678": [6, 7, 8]}.get(name, [0, 1, 2])
    recipe = cfg.get("inputs", {}).get("recipe")
    return (
        name.startswith("v5_")
        and cfg.get("seeds") == seeds
        and recipe is not None
        and recipe.get("prior") in ("", "rib")
    )


def validate_group(name, config):
    return (
        name in GROUPS
        and config.get("method") == "equal_mean"
        and tuple(config.get("components", [])) == GROUPS[name]
        and set(config.get("parents", {})) == set(GROUPS[name])
    )


def group(run, frame, name):
    """Fit no blending weights. Calibrate the averaged raw probabilities once."""
    parents = GROUPS[name]
    scores = []
    components = []
    start = time.perf_counter()
    for parent in parents:
        report = read(run / "results" / f"{parent}.json")
        cfg = report["config"]
        if not tree_config(parent, cfg) or cfg["inputs"]["recipe"]["prior"]:
            raise ValueError("expected a RIB tree without a prior")
        scores.append(load_prediction(run, parent, frame, "raw_p"))
        components.append(report["timing"]["folds"])
    raw = np.full(len(frame), np.nan)
    trace = []
    for members in zip(*components, strict=True):
        fold = members[0]["fold"]
        take = frame.validation_fold.eq(fold).fillna(False).to_numpy(bool)
        if any(v["n_val"] != int(take.sum()) or v["fold"] != fold for v in members):
            raise ValueError("component folds differ")
        tic = time.perf_counter()
        raw[take] = np.mean([p[take] for p in scores], axis=0)
        trace.append(
            {
                "fold": fold,
                "n_val": int(take.sum()),
                "predict_s": time.perf_counter() - tic + sum(v["predict_s"] for v in members),
            }
        )
    config = {
        "method": "equal_mean",
        "components": list(parents),
        "parents": {p: file_digest(run / "oof" / f"{p}.parquet") for p in parents},
    }
    return save_prediction(
        run, name, frame, raw, config, {"folds": trace, "total_s": time.perf_counter() - start}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--models", choices=[*GROUPS, ROUTED], nargs="+", default=[*GROUPS, ROUTED])
    args = parser.parse_args()
    data = load(args.run)
    for key in args.models:
        if key == ROUTED:
            postplant(args.run, data)
        else:
            group(args.run, data, key)
