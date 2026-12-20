"""Stream the exact development grid through the shared scalar/batch NN encoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nn.config import (
    N_CONT_CHANNELS,
    N_PLAYERS,
    SLOT_CONT_CHANNELS,
    TENSOR_SCHEMA_VERSION,
)
from nn.pipeline import _parquet_columns
from nn.tensors import encode_frame_arrays, row_player_channels
from nn.vocab import load_frozen_vocabs, vocab_maps
from src.lightgbm.protocol import KEYS, file_digest

from .data import batches, load, read, write


def inputs(artifact: Path, run: Path):
    root = Path(__file__).resolve().parents[2]
    return {
        "manifest": file_digest(run / "manifest.json"),
        "schema": TENSOR_SCHEMA_VERSION,
        "vocab": {n: file_digest(artifact / f"{n}_pool.json") for n in ("agent", "weapon")},
        "encoder": {n: file_digest(root / "src" / "nn" / f"{n}.py") for n in ("config", "tensors", "vocab")},
    }


def prepare(artifact: Path, run: Path):
    tags = load(run)
    raw = artifact / "snapshots.parquet"
    if file_digest(raw) != read(run / "manifest.json")["snapshot_sha256"]:
        raise ValueError("NN snapshots differ from tree inputs")
    pools = load_frozen_vocabs(
        agent_path=artifact / "agent_pool.json", weapon_path=artifact / "weapon_pool.json"
    )
    agents, weapons = vocab_maps(*pools)
    directory = run / "sequences"
    directory.mkdir(exist_ok=True)
    if (directory / "metadata.json").exists():
        raise FileExistsError("sequence projection already completed")
    pos, missing, alive_count, checked = 0, 0, 0, 0
    files = ("players.f32", "agents.u8", "weapons.u8")
    with (
        (directory / files[0]).open("wb") as p,
        (directory / files[1]).open("wb") as a,
        (directory / files[2]).open("wb") as w,
    ):
        for part in batches(raw, _parquet_columns() + ["atk_alive", "def_alive"], set(tags.series_id)):
            target = tags.iloc[pos : pos + len(part)]
            if not part[KEYS + ["y"]].equals(target[KEYS + ["y"]].reset_index(drop=True)):
                raise ValueError("NN and tree grids differ")
            values, ai, wi = encode_frame_arrays(part, agent_map=agents, weapon_map=weapons)
            life = values[..., SLOT_CONT_CHANNELS.index("alive")]
            if not (
                np.array_equal(life[:, :5].sum(axis=1), part.atk_alive)
                and np.array_equal(life[:, 5:].sum(axis=1), part.def_alive)
            ):
                raise ValueError("schema 4 HP fallback disagrees with replay life totals")
            if not np.isfinite(values).all() or max(ai.max(), wi.max()) > 255:
                raise ValueError("unrepresentable sequence input")
            for i in sorted({0, len(part) // 2, len(part) - 1}):
                single = row_player_channels(part, i, agent_map=agents, weapon_map=weapons)
                for batch, one in zip((values, ai, wi), single):
                    np.testing.assert_array_equal(batch[i], one)
                checked += 1
            values.tofile(p)
            ai.astype(np.uint8).tofile(a)
            wi.astype(np.uint8).tofile(w)
            missing += int(values[..., SLOT_CONT_CHANNELS.index("position_missing")].sum())
            alive_count += int(life.sum())
            pos += len(part)
            if pos // 200_000 > (pos - len(part)) // 200_000:
                print(f"NN projection {pos:,} / {len(tags):,}", flush=True)
    if pos != len(tags):
        raise ValueError("incomplete sequence projection")
    meta = {
        "inputs": inputs(artifact, run),
        "shape": [pos, N_PLAYERS, N_CONT_CHANNELS],
        "vocab_sizes": [len(pool) + 2 for pool in pools],
        "hashes": {name: file_digest(directory / name) for name in files},
        "life_checks": pos,
        "scalar_checks": checked,
        "missing_positions": missing,
        "alive_slots": alive_count,
    }
    write(directory / "metadata.json", meta)
    print(meta, flush=True)


def open_inputs(artifact, run, n):
    directory = run / "sequences"
    meta = read(directory / "metadata.json")
    if meta["inputs"] != inputs(artifact, run) or meta["shape"] != [n, N_PLAYERS, N_CONT_CHANNELS]:
        raise ValueError("stale NN projection")
    for name, digest in meta["hashes"].items():
        if file_digest(directory / name) != digest:
            raise ValueError(f"NN cache mismatch: {name}")
    return (
        meta,
        np.memmap(directory / "players.f32", np.float32, "r", shape=tuple(meta["shape"])),
        *(
            np.memmap(directory / name, np.uint8, "r", shape=(n, N_PLAYERS))
            for name in ("agents.u8", "weapons.u8")
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    prepare(**vars(p.parse_args()))
