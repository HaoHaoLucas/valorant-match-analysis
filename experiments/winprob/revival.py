"""Recover five-second HP changes on the frozen grid without refilling a future state.

The historical extractor did not pass the revival timeline into its lookback.
Current HP at the earlier action tick already includes that timeline. Only the
two HP-drop columns change, leaving the published control byte-for-byte intact.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from src.lightgbm.protocol import KEYS, file_digest

from .data import BASE, load, read, write
from .evaluation import selection

SIDES = ("atk", "def")
VERSION = "explicit-revival-grid-v1"


def lag_indices(frame):
    keys = KEYS[:2]
    boundary = frame[keys].ne(frame[keys].shift()).any(axis=1).to_numpy()
    if frame.loc[boundary, keys].duplicated().any():
        raise ValueError("non-contiguous round")
    idx = np.arange(len(frame))
    starts = np.maximum.accumulate(np.where(boundary, idx, 0))
    action = frame.action_ms.to_numpy(float)
    if not np.allclose(action, (idx - starts) * 1000.0, rtol=0, atol=1e-5):
        raise ValueError("five-second recovery requires complete one-second action grids")
    return np.maximum(idx - 5, starts)


def correct(frame, x):
    prev = lag_indices(frame)
    changed = {}
    for side in SIDES:
        hp = x[:, BASE.index(f"{side}_hp_sum")]
        if not np.isfinite(hp).all():
            raise ValueError("cannot recover missing HP")
        col = BASE.index(f"{side}_hp_drop_5s")
        new = np.maximum(hp[prev] - hp, 0.0)
        changed[side] = ~np.isclose(x[:, col], new, rtol=0, atol=1e-8)
        x[:, col] = new
    return changed


def legacy_drops(rows, slots, replay, frame):
    """Reproduce the historical control on new maps only. New models use correct()."""
    prev = lag_indices(rows)
    times = rows.t.to_numpy(float)[prev]
    legacy = {}
    rounds = {r["roundNum"]: r for r in replay["rounds"]}
    for side in SIDES:
        hp = frame[[f"{side}_hp_{s}" for s in range(1, 6)]].to_numpy(float)[prev]
        for rn, idx in rows.groupby("round_num", sort=False).indices.items():
            raw = rounds[rn]
            atk = raw["attackerTeam"]
            team = atk if side == "atk" else ("B" if atk == "A" else "A")
            pause = rows.pause_ms_removed.iat[idx[0]]
            for e in raw.get("events", []):
                pid = str(e.get("targetId"))
                if e.get("type") == "kill" and pid in slots[team]:
                    killed = times[idx] + pause >= float(e["t"]) - 1e-6
                    hp[idx[killed], slots[team].index(pid)] = 0.0
        legacy[f"{side}_hp_drop_5s"] = np.maximum(
            hp.sum(axis=1) - frame[f"{side}_hp_sum"].to_numpy(float),
            0.0,
        )
    return legacy


def prepare(run):
    path = run / "repaired.f64"
    if path.with_suffix(".json").exists():
        raise FileExistsError("repaired input already sealed")
    frame, base, _ = load(run, matrix=True)
    shutil.copyfile(run / "base.f64", path)
    x = np.memmap(path, np.float64, "r+", shape=base.shape)
    changed = correct(frame, x)
    x.flush()
    del x
    bad = changed["atk"] | changed["def"]
    ticks = frame.loc[bad, KEYS + ["series_id", "tier", "validation_fold"]].copy()
    for side in SIDES:
        ticks[side] = changed[side][bad]
    ticks.to_parquet(run / "revivals.parquet", index=False)
    report = {
        "version": VERSION,
        "manifest": file_digest(run / "manifest.json"),
        "sha256": file_digest(path),
        "changed_ticks": len(ticks),
        "ledger_sha256": file_digest(run / "revivals.parquet"),
        "selection_ticks": int((selection(frame) & bad).sum()),
        "rounds": len(ticks.drop_duplicates(KEYS[:2])),
        "maps": int(ticks.map_id.nunique()),
        "changes": {s: int(changed[s].sum()) for s in SIDES},
    }
    write(path.with_suffix(".json"), report)
    print(report, flush=True)


def load_repaired(run):
    path = run / "repaired.f64"
    info = read(path.with_suffix(".json"))
    if (
        info["version"] != VERSION
        or info["manifest"] != file_digest(run / "manifest.json")
        or file_digest(path) != info["sha256"]
    ):
        raise ValueError("stale revival correction")
    frame = load(run)
    x = np.memmap(path, np.float64, "r", shape=(len(frame), len(BASE)))
    return frame, x, read(run / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    prepare(**vars(p.parse_args()))
