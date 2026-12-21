"""Create versioned spatial blocks, keeping the frozen 131 columns read-only."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.lightgbm.protocol import KEYS, file_digest
from src.team_analysis.event_regions import definitions

from .data import BASE, batches, load, read, write
from .replay import SLOTS, SPATIAL, checked_inputs
from .tactical import SIDES, approach, formation, region_features

AGE = ["atk_pos_age_max", "def_pos_age_max"]
HEALTH = [f"{s}_hp_{i}" for s, i in SLOTS]
EQUIPMENT = [f"{s}_loadout_{i}" for s, i in SLOTS]


def slot_projection(run, raw, frame):
    destination = run / "rib" / "slots.f32"
    offset = 0
    with destination.open("wb") as out:
        for rows in batches(raw, KEYS + HEALTH + EQUIPMENT, set(frame.series_id)):
            target = frame.iloc[offset : offset + len(rows)]
            if not rows[KEYS].equals(target[KEYS].reset_index(drop=True)):
                raise ValueError("slot projection grid differs")
            values = rows[HEALTH + EQUIPMENT].to_numpy(np.float32).reshape(-1, 2, 2, 5)
            if not np.isfinite(values).all() or not np.array_equal(
                (values[:, 0] > 0).sum(axis=-1), target[["atk_alive", "def_alive"]]
            ):
                raise ValueError("incomplete or inconsistent slot life information")
            np.ascontiguousarray(values).tofile(out)
            offset += len(rows)
    if offset != len(frame):
        raise ValueError("incomplete slot projection")
    return np.memmap(destination, np.float32, "r", shape=(len(frame), 2, 2, 5))


def per_map(rows, x, slots, fix):
    """Patch affected positions and all their dependent statistics together."""
    if rows["map"].nunique() != 1:
        raise ValueError("spatial block must contain exactly one map")
    name = rows["map"].iat[0]
    xy = np.stack(
        [x[:, [BASE.index(f"{s}_{c}_{i}") for s, i in SLOTS]] for c in ("x", "y")], axis=-1
    ).reshape(-1, 2, 5, 2)
    hp, loadout = slots[:, 0], slots[:, 1]
    alive = hp > 0
    if (np.isfinite(xy) & ((xy < 0) | (xy > 1))).any() or not np.array_equal(
        np.isfinite(xy[..., 0]), np.isfinite(xy[..., 1])
    ):
        raise ValueError("spatial patch did not remove all malformed XY")
    valid = np.isfinite(xy[..., 0]) & alive
    duel, anomaly = np.zeros_like(valid), np.zeros_like(valid)
    if len(fix):
        loc = rows.index.get_indexer(fix.index)
        if (loc < 0).any():
            raise ValueError("cross-map spatial correction")
        cols = [f"{s}_position_class_{i}" for s, i in SLOTS]
        kind = fix[cols].to_numpy().reshape(-1, 2, 5)
        duel[loc] = kind == "duel"
        anomaly[loc] = kind == "anomaly"
    missing = alive & ~valid & ~duel & ~anomaly
    if not np.array_equal(alive.astype(int), valid.astype(int) + missing + duel + anomaly):
        raise ValueError("spatial classes do not partition living players")
    state, quality = {}, {}
    for s, side in enumerate(SIDES):
        age = x[:, BASE.index(AGE[s])]
        state[f"{side}_unknown_n"] = missing[:, s].sum(axis=1)
        state[f"{side}_duel_n"] = duel[:, s].sum(axis=1)
        state[f"{side}_anomaly_n"] = anomaly[:, s].sum(axis=1)
        quality[f"{side}_stale_position"] = (~np.isfinite(age) | (age > 2000)).astype(np.int8)
    plant = x[:, [BASE.index("plant_x"), BASE.index("plant_y")]].copy()
    plant[rows.planted.to_numpy() != 1] = np.nan
    blocks = {
        "position": state,
        "quality": quality,
        "regions": region_features(name, xy, loadout),
        "formation": formation(xy, hp, loadout, plant),
        "approach": approach(name, xy, rows.round_num.to_numpy(), rows.t.to_numpy()),
    }
    summary = {
        "alive_slots": int(alive.sum()),
        "valid": int(valid.sum()),
        "duel": int(duel.sum()),
        "anomaly": int(anomaly.sum()),
        "unknown": int(missing.sum()),
        "unassigned_region": int(sum(blocks["regions"][f"{s}_region_unknown"].sum() for s in SIDES)),
    }
    return blocks, summary


def create(run, raw, *, inputs=None):
    frame, base, meta = load(run, matrix=True) if inputs is None else inputs
    if meta["snapshot_sha256"] != file_digest(raw):
        raise ValueError("spatial inputs differ from base matrix")
    checked_inputs(run)
    root = run / "rib"
    slots = slot_projection(run, raw, frame)
    fix = pd.read_parquet(root / "corrections.parquet").set_index("row", verify_integrity=True)
    out, order, report = None, None, Counter()
    for j, (mid, rows) in enumerate(frame.groupby("map_id", sort=False)):
        indices = rows.index.to_numpy()
        current = fix.loc[fix.index.intersection(rows.index)]
        x = base[indices]
        if len(current):
            x[np.ix_(rows.index.get_indexer(current.index), [BASE.index(c) for c in SPATIAL])] = current[
                SPATIAL
            ].to_numpy()
        blocks, summary = per_map(rows, x, slots[indices], current)
        report.update(summary)
        columns = {key: list(fields) for key, fields in blocks.items()}
        values = np.column_stack([v for fields in blocks.values() for v in fields.values()])
        if out is None:
            order = columns
            out = np.memmap(root / "spatial.f32", np.float32, "w+", shape=(len(frame), values.shape[1]))
        if columns != order:
            raise ValueError("spatial feature ordering changed across maps")
        out[indices] = values
        if (j + 1) % 100 == 0:
            print(f"spatial {j + 1} maps", flush=True)
    out.flush()
    write(
        root / "spatial.json",
        {
            "input": file_digest(root / "inputs.json"),
            "groups": order,
            "summary": dict(report),
            "regions": definitions()["version"],
            "rows": len(frame),
            "hashes": {f: file_digest(root / f) for f in ("spatial.f32", "slots.f32")},
        },
    )
    print(dict(report), flush=True)


def spatial_inputs(run, n):
    root = run / "rib"
    meta = read(root / "spatial.json")
    if (
        meta["input"] != file_digest(root / "inputs.json")
        or meta["rows"] != n
        or meta["regions"] != definitions()["version"]
        or any(file_digest(root / f) != h for f, h in meta["hashes"].items())
    ):
        raise ValueError("stale spatial projection")
    columns = [col for group in meta["groups"].values() for col in group]
    values = np.memmap(root / "spatial.f32", np.float32, "r", shape=(n, len(columns)))
    return meta, {c: values[:, i] for i, c in enumerate(columns)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    create(args.run, args.artifact / "snapshots.parquet")
