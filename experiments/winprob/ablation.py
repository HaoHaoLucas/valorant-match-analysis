"""One-change-at-a-time matched RIB experiments and composable frozen recipes."""

from __future__ import annotations

import argparse
import gc
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.lightgbm.columns import POS_COLS
from src.lightgbm.protocol import file_digest
from src.lightgbm.splits import manifest_group_folds

from .data import BASE, read
from .replay import SPATIAL, checked_inputs
from .revival import load_repaired
from .spatial import AGE, spatial_inputs
from .tree import cv


@dataclass(frozen=True)
class Recipe:
    correct: bool = False
    blocks: tuple[str, ...] = ()
    age: str = "keep"
    xy: bool = True
    prior: str = ""
    offset: bool = False
    ult: bool = False

    def __post_init__(self):
        if self.age not in ("keep", "remove", "quality"):
            raise ValueError("unknown position age variant")
        if self.offset and not self.prior:
            raise ValueError("initial margin requires a prior")
        if self.prior not in ("", "rib", "vlr"):
            raise ValueError("invalid prior source")


CLEAN = Recipe(correct=True)
STATE = replace(CLEAN, blocks=("position",))
COMBINED = replace(CLEAN, blocks=("position", "regions", "formation", "approach"))
RECIPES = {
    "enhanced": Recipe(),
    "l3": Recipe(),
    "clean_xy": CLEAN,
    "position": STATE,
    "age_remove": replace(STATE, age="remove"),
    "age_quality": replace(STATE, age="quality"),
    "regions": replace(STATE, blocks=("position", "regions")),
    "formation": replace(STATE, blocks=("position", "formation")),
    "approach": replace(STATE, blocks=("position", "approach")),
    "tactical": COMBINED,
    "invariant": replace(COMBINED, xy=False),
    "prior_feature": Recipe(prior="rib"),
    "prior_offset": Recipe(prior="rib", offset=True),
    "ultimate": Recipe(ult=True),
    "invariant_no_age": replace(COMBINED, xy=False, age="remove"),
    "age_ultimate": replace(STATE, age="remove", ult=True),
    "seeds_345": Recipe(),
    "seeds_678": Recipe(),
}


def features(run, n, recipe):
    """Load only blocks declared in the frozen recipe. Return the external offset separately."""
    extras, offset, files = {}, None, {}
    if recipe.correct or recipe.blocks or recipe.prior or recipe.ult:
        checked_inputs(run)
        files["rib/inputs.json"] = file_digest(run / "rib" / "inputs.json")
    if recipe.blocks or recipe.age == "quality":
        meta, columns = spatial_inputs(run, n)
        groups = list(recipe.blocks) + (["quality"] if recipe.age == "quality" else [])
        for k in groups:
            extras.update((c, columns[c]) for c in meta["groups"][k])
        files["rib/spatial.json"] = file_digest(run / "rib" / "spatial.json")
    if recipe.prior:
        path = run / "prior" / f"{recipe.prior}.json"
        data = read(path)
        prior_path = path.with_suffix(".npy")
        if data["sha256"] != file_digest(prior_path) or data["input"] != files["rib/inputs.json"]:
            raise ValueError("stale prior")
        margin = np.load(prior_path, allow_pickle=False)
        if margin.shape != (n,) or not np.isfinite(margin).all():
            raise ValueError("invalid margins")
        if recipe.offset:
            offset = margin
        else:
            extras["prior_logit"] = margin
        files[path.relative_to(run).as_posix()] = file_digest(path)
    if recipe.ult:
        path = run / "rib" / "ultimate.json"
        meta = read(path)
        payload = path.with_suffix(".parquet")
        if meta["sha256"] != file_digest(payload) or meta["input"] != files["rib/inputs.json"]:
            raise ValueError("stale cast projection")
        casts = pd.read_parquet(payload)
        if len(casts) != n or list(casts) != meta["columns"]:
            raise ValueError("ultimate grid mismatch")
        extras.update({c: casts[c].to_numpy() for c in casts})
        files["rib/ultimate.json"] = file_digest(path)
    return extras, offset, files


@contextmanager
def matrix(run, base, recipe):
    """Construct one transient matrix. Its source matrices and default weights stay immutable."""
    n = len(base)
    extras, offset, files = features(run, n, recipe)
    drop = set() if recipe.xy else set(POS_COLS)
    if recipe.age != "keep":
        drop.update(AGE)
    keep = [i for i, c in enumerate(BASE) if c not in drop]
    names = [BASE[i] for i in keep] + list(extras)
    if len(set(names)) != len(names):
        raise ValueError("duplicate feature columns")
    if not recipe.correct and not drop and not extras:
        yield base, names, offset, files
        return
    with tempfile.TemporaryDirectory(prefix="matrix-", dir=run) as temp:
        path = Path(temp) / "matrix.f64"
        x = np.memmap(path, np.float64, mode="w+", shape=(n, len(names)))
        for i in range(0, n, 16384):
            sl = slice(i, min(i + 16384, n))
            x[sl, : len(keep)] = base[sl, keep]
            for j, values in enumerate(extras.values(), start=len(keep)):
                x[sl, j] = values[sl]
        if recipe.correct:
            patch = pd.read_parquet(run / "rib" / "corrections.parquet")
            if len(patch):
                idx = patch.row.to_numpy(int)
                if (idx < 0).any() or (idx >= n).any() or patch.row.duplicated().any():
                    raise ValueError("invalid correction keys")
                cols = [c for c in SPATIAL if c in names]
                x[np.ix_(idx, [names.index(c) for c in cols])] = patch[cols].to_numpy()
        x.flush()
        try:
            yield x, names, offset, files
        finally:
            x._mmap.close()


def run_recipes(run, recipes, threads):
    frame, base, meta = load_repaired(run)
    folds = manifest_group_folds(frame)
    for name, recipe in recipes.items():
        print(f"variant {name} {recipe}", flush=True)
        with matrix(run, base, recipe) as (x, names, offset, files):
            files["repaired.json"] = file_digest(run / "repaired.json")
            cv(
                run,
                f"v5_{name}",
                frame,
                x,
                names,
                meta["categories"],
                folds,
                threads=threads,
                offset=offset,
                control=name if name in ("enhanced", "l3") else None,
                seed_group={"seeds_345": 1, "seeds_678": 2}.get(name, 0),
                inputs={"recipe": asdict(recipe), "files": files},
            )
        gc.collect()


def recipe_for(run, name):
    if name == "enhanced":
        return Recipe()
    data = read(run / "results" / f"{name}.json")["config"]["inputs"]["recipe"]
    return Recipe(**{**data, "blocks": tuple(data["blocks"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(RECIPES), default=list(RECIPES))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    run_recipes(args.run, {name: RECIPES[name] for name in args.models}, args.threads)
