"""Observed ultimate casts only. No future cast, inferred readiness or inferred points."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.lightgbm.protocol import KEYS, file_digest

from .data import load, read, write
from .replay import checked_inputs

# RIB cast IDs matched to the Ultimate slot in https://valorant-api.com/v1/agents
# Some agents have no usable cast events. Zero means no cast observed by t.
ULTIMATE = frozenset(
    {
        "thrash",
        "nightfall",
        "rolling-thunder",
        "annihilation",
        "armageddon",
        "showstopper",
        "tour-de-force",
        "null-cmd",
        "seekers",
        "neural-theft",
        "hunter's-fury",
        "bassquake",
        "lockdown",
        "reckoning",
        "steel-garden",
        "viper's-pit",
        "orbital-strike",
        "kill-contract",
        "not-dead-yet",
        "dimensional-drift",
        "convergent-paths",
        "resurrection",
        "from-the-shadows",
        "run-it-back",
        "evolution",
        "cosmic-divide",
        "overdrive",
        "empress",
        "blade-storm",
        "suspension",
    }
)
NAMES = ["cast_count", "since_last_ms", "cast_last_10s", "living_casters", "last_caster_alive"]


def cast_features(times, alive, events):
    """Events belong to exactly one round and side, times are action-relative ms."""
    values = np.zeros((len(times), len(NAMES)), dtype=np.float32)
    values[:, [1, 4]] = np.nan
    used = np.zeros_like(alive, dtype=bool)
    for event in sorted(events, key=lambda e: e.action_ms):
        if event.ability not in ULTIMATE:
            continue
        slot = int(event.slot)
        if slot not in range(alive.shape[1]) or not np.isfinite(event.action_ms):
            raise ValueError("invalid cast slot or clock")
        elapsed = times - float(event.action_ms)
        valid = elapsed >= 0
        values[valid, 0] += 1.0
        values[valid, 1] = elapsed[valid]
        values[valid & (elapsed <= 10_000), 2] += 1.0
        used[valid, slot] = True
        values[valid, 4] = alive[valid, slot]
    values[:, 3] = (used & alive).sum(axis=1)
    return values


def create(run, frame=None):
    checked_inputs(run)
    frame = load(run) if frame is None else frame
    root = run / "rib"
    meta = read(root / "spatial.json")
    path = root / "slots.f32"
    if (
        file_digest(path) != meta["hashes"][path.name]
        or meta["rows"] != len(frame)
        or meta["input"] != file_digest(root / "inputs.json")
    ):
        raise ValueError("life projection differs from the cast grid")
    slots = np.memmap(path, np.float32, "r", shape=(len(frame), 2, 2, 5))
    casts = pd.read_parquet(root / "casts.parquet")
    observed = casts.loc[casts.ability.isin(ULTIMATE)]
    indices = frame.groupby(KEYS[:2], sort=False).indices
    result = np.zeros((len(frame), 2, len(NAMES)), np.float32)
    result[:, :, [1, 4]] = np.nan
    times = frame.action_ms.to_numpy(float)
    for (mid, rn, side), group in observed.groupby([*KEYS[:2], "side"], sort=False):
        idx = indices[(mid, rn)]
        s = ("atk", "def").index(side)
        result[idx, s] = cast_features(times[idx], slots[idx, 0, s] > 0, group.itertuples(index=False))
    columns = [f"{label}_ult_{k}" for label in ("atk", "def") for k in NAMES]
    table = pd.DataFrame(result.reshape(len(frame), -1), columns=columns)
    out = root / "ultimate.parquet"
    table.to_parquet(out, index=False)
    summary = {
        "input": file_digest(root / "inputs.json"),
        "sha256": file_digest(out),
        "columns": columns,
        "counts": observed.ability.value_counts().to_dict(),
        "events": len(observed),
        "known_cast_ticks": int((result[:, :, 0].sum(axis=1) > 0).sum()),
    }
    write(out.with_suffix(".json"), summary)
    print(
        f"observed {len(observed)} ultimate events, {summary['known_cast_ticks']} affected ticks", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    create(**vars(parser.parse_args()))
