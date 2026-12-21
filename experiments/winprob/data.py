"""Read-only projection of a frozen serving artifact onto its development grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.lightgbm.artifacts import validate_phase1_artifact
from src.lightgbm.columns import FEATURE_SCHEMA_VERSION, L3_BASE, l1l2_cols
from src.lightgbm.map_meta import _attach_alive_sequences, _attach_weapon_sequences
from src.lightgbm.protocol import KEYS, PROTOCOL_VERSION, file_digest, grid_mask

SCHEMA = 5  # Experimental only. Serving remains schema 4.
BASE = l1l2_cols() + L3_BASE
TAG = [
    "series_id",
    *KEYS,
    "tier",
    "map",
    "y",
    "attacker",
    "action_ms",
    "planted",
    "atk_alive",
    "def_alive",
    "train_weight",
    "pause_ms_removed",
]
FLAGS = ["is_main_eval", "sample_kind", "is_terminal", "terminal_t"]
SLOTS = [f"{side}_alive_agents" for side in ("atk", "def")] + [
    f"{side}_weapon_{i}" for side in ("atk", "def") for i in range(1, 6)
]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.item()),
        encoding="utf-8",
    )
    tmp.replace(path)


def batches(path, columns, series):
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=32_768,
        columns=list(dict.fromkeys(columns + FLAGS + ["series_id"])),
    ):
        frame = batch.to_pandas()
        frame["series_id"] = frame["series_id"].astype(str)
        mask = frame["series_id"].isin(series) & grid_mask(frame)
        if mask.any():
            yield frame.loc[mask].reset_index(drop=True)


def encoded_base(frame, artifact, categories):
    _attach_alive_sequences(frame, read(artifact / "agent_pool.json"))
    _attach_weapon_sequences(frame, read(artifact / "weapon_pool.json"))
    arr = np.empty((len(frame), len(BASE)), dtype=np.float64)
    for i, col in enumerate(BASE):
        if col in categories:
            codes = pd.Categorical(frame[col], categories=categories[col]).codes
            arr[:, i] = np.where(codes < 0, np.nan, codes)
        else:
            arr[:, i] = frame[col].to_numpy(dtype=np.float64)
    return arr


def prepare(artifact: Path, run: Path):
    artifact, run = artifact.resolve(), run.resolve()
    if artifact == run or artifact in run.parents:
        raise ValueError("choose an independent output directory")
    run.mkdir(exist_ok=True, parents=True)
    if (run / "manifest.json").exists():
        raise FileExistsError("refusing to replace a prepared experiment")
    meta = validate_phase1_artifact(
        artifact,
        expected_feature_schema_version=FEATURE_SCHEMA_VERSION,
    )["metadata"]
    if meta["model_id"] != "enhanced" or meta["feature_columns"] != BASE:
        raise ValueError("expected the 131-feature Enhanced artifact")
    split = pd.DataFrame(read(artifact / "split_manifest.json")["series"]).set_index("series_id")
    split.index = split.index.astype(str)
    dev = split[split.role.eq("development")]
    if (
        split.index.has_duplicates
        or not dev.start_date.max() < split.loc[split.role.ne("development"), "start_date"].min()
    ):
        raise ValueError("duplicate series or overlapping dates")
    if dev.groupby("start_date").validation_fold.nunique(dropna=False).max() != 1:
        raise ValueError("split divides a calendar day")
    raw = artifact / "snapshots.parquet"
    columns = list(dict.fromkeys(TAG + SLOTS + [c for c in BASE if "_id_" not in c]))
    frames = []
    cats = meta["category_vocabulary"]
    with (run / "base.f64").open("wb") as stream:
        for frame in batches(raw, columns, dev.index):
            frames.append(frame[TAG].copy())
            encoded_base(frame, artifact, cats).tofile(stream)
    frame = pd.concat(frames, ignore_index=True)
    if set(frame.series_id) != set(dev.index) or frame.duplicated(KEYS).any():
        raise ValueError("missing development series or duplicate ticks")
    if not frame.tier.eq(frame.series_id.map(dev.tier)).all():
        raise ValueError("tier conflict with frozen manifest")
    frame["start_date"] = pd.to_datetime(frame.series_id.map(dev.start_date))
    frame["validation_fold"] = frame.series_id.map(dev.validation_fold).astype("Int64")
    frame["role"] = "development"
    by_round = frame.groupby(KEYS[:2], sort=False)
    if (
        not np.allclose(by_round.train_weight.sum(), 1)
        or by_round.y.nunique().max() != 1
        or not frame.train_weight.gt(0).all()
        or not frame.y.isin([0, 1]).all()
    ):
        raise ValueError("inconsistent labels or weights")
    frame["train_weight"] *= np.where(frame.tier.eq("VCL"), 0.25, 1.0)
    frame.to_parquet(run / "rows.parquet", index=False)
    write(
        run / "manifest.json",
        {
            "schema": SCHEMA,
            "protocol": PROTOCOL_VERSION,
            "alpha": 0.25,
            "artifact_sha256": file_digest(artifact / "manifest.json"),
            "model_sha256": meta["model_sha256"],
            "split_sha256": meta["split_manifest_sha256"],
            "snapshot_sha256": meta["snapshot_sha256"],
            "categories": cats,
            "rows": len(frame),
            "rounds": by_round.ngroups,
            "development": len(dev),
            "excluded": len(split) - len(dev),
            "last_known_day": max(split.start_date),
            "hashes": {n: file_digest(run / n) for n in ("rows.parquet", "base.f64")},
        },
    )
    print(f"development {len(dev)} series, {by_round.ngroups} rounds, {len(frame)} ticks", flush=True)


def load(run, *, matrix=False):
    manifest = read(run / "manifest.json")
    if manifest["schema"] != SCHEMA or manifest["protocol"] != PROTOCOL_VERSION:
        raise ValueError("stale experiment schema")
    for name, expected in manifest["hashes"].items():
        if (matrix or name == "rows.parquet") and file_digest(run / name) != expected:
            raise ValueError(f"invalid experiment input: {name}")
    frame = pd.read_parquet(run / "rows.parquet")
    if not frame.role.eq("development").all():
        raise ValueError("unexpected test population")
    if not matrix:
        return frame
    x = np.memmap(run / "base.f64", mode="r", dtype=np.float64, shape=(len(frame), len(BASE)))
    return frame, x, manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    prepare(**vars(parser.parse_args()))
