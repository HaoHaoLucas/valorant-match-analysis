"""Replay every development map and compare frozen and repaired train/inference inputs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.lightgbm.protocol import KEYS, file_digest

from .data import BASE, read, write
from .inference import project
from .replay import SPATIAL, catalog, checked_inputs, path_for
from .revival import load_repaired
from .spatial import spatial_inputs


def check_matrix(label, actual, expected, names):
    same = np.isclose(actual, expected, atol=1e-8, rtol=0, equal_nan=True)
    if not same.all():
        columns = {names[i]: int((~same[:, i]).sum()) for i in np.flatnonzero(~same.all(axis=0))}
        raise ValueError(f"{label}: {columns}")


def verify(run, rib, artifact):
    frame, repaired, meta = load_repaired(run)
    if file_digest(artifact / "manifest.json") != meta["artifact_sha256"]:
        raise ValueError("artifact drift")
    if file_digest(run / "base.f64") != meta["hashes"]["base.f64"]:
        raise ValueError("original input drift")
    base = np.memmap(run / "base.f64", np.float64, "r", shape=repaired.shape)
    hashes = checked_inputs(run)["maps"]
    roster = catalog(rib)
    fixes = pd.read_parquet(run / "rib" / "corrections.parquet").set_index("row")
    _, spatial = spatial_inputs(run, len(frame))
    ultimates = pd.read_parquet(run / "rib" / "ultimate.parquet")
    groups = frame.groupby("map_id", sort=False).indices
    # Check all affected maps first to make a historical reconstruction error visible early.
    affected = set(pd.read_parquet(run / "revivals.parquet").map_id)
    order = sorted(groups, key=lambda key: (key not in affected, key))
    ticks = 0
    for j, mid in enumerate(order, 1):
        entry = roster[mid]
        raw = path_for(rib, entry).read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[mid]:
            raise ValueError(f"changed replay: {mid}")
        inputs = project(entry, json.loads(raw)["replayData"], artifact, meta["categories"])
        idx = groups[mid]
        tags = frame.iloc[idx]
        for name in KEYS + ["series_id", "attacker", "tier", "y", "action_ms", "start_date"]:
            if not np.array_equal(inputs.rows[name].to_numpy(), tags[name].to_numpy()):
                raise ValueError(f"{mid}: grid mismatch in {name}")
        check_matrix(f"{mid} published", inputs.base, base[idx], BASE)
        check_matrix(f"{mid} repaired", inputs.revised, repaired[idx], BASE)
        expected = repaired[idx]
        fix = fixes.loc[fixes.index.intersection(tags.index)]
        if len(fix):
            expected[np.ix_(tags.index.get_indexer(fix.index), [BASE.index(c) for c in SPATIAL])] = fix[
                SPATIAL
            ].to_numpy()
        check_matrix(f"{mid} corrected", inputs.corrected, expected, BASE)
        extras = {c: v for block in inputs.groups.values() for c, v in block.items()}
        check_matrix(
            f"{mid} spatial",
            np.column_stack([extras[c] for c in spatial]),
            np.column_stack([v[idx] for v in spatial.values()]),
            list(spatial),
        )
        check_matrix(
            f"{mid} casts",
            np.column_stack([inputs.ultimate[c] for c in ultimates]),
            ultimates.iloc[idx].to_numpy(),
            list(ultimates),
        )
        ticks += len(idx)
        if j % 10 == 0 or j == len(order):
            print(f"matched {j}/{len(order)} maps, {ticks} ticks", flush=True)
            gc.collect()
    if ticks != len(frame):
        raise ValueError("incomplete parity coverage")
    write(
        run / "parity.json",
        {
            "maps": len(order),
            "ticks": ticks,
            "affected_maps": len(affected),
            "artifact_sha256": meta["artifact_sha256"],
            "manifest": file_digest(run / "manifest.json"),
            "repaired": read(run / "repaired.json")["sha256"],
            "inputs": file_digest(run / "rib/inputs.json"),
            "base_columns": len(BASE),
            "spatial_columns": len(spatial),
            "cast_columns": len(ultimates.columns),
            "abs_tolerance": 1e-8,
            "relative_tolerance": 0.0,
            "differences": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--rib", type=Path, required=True)
    verify(**vars(parser.parse_args()))
