from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


def constant_rate(train: pd.DataFrame, weights: np.ndarray | None = None) -> float:
    y = train["y"].to_numpy(dtype=float)
    if weights is None:
        return float(y.mean())
    w = np.asarray(weights, dtype=float)
    return float(np.average(y, weights=w)) if len(y) else 0.5


def lookup_table(train: pd.DataFrame, weights: np.ndarray | None = None) -> dict[tuple[int, int, int], float]:
    counts: dict[tuple[int, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    atk = train["atk_alive"].to_numpy(dtype=int)
    dfn = train["def_alive"].to_numpy(dtype=int)
    planted = train["planted"].to_numpy(dtype=int)
    y = train["y"].to_numpy(dtype=int)
    w = np.ones(len(train), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    for a, d, pl, yi, wi in zip(atk, dfn, planted, y, w):
        cell = counts[(int(a), int(d), int(pl))]
        cell[0] += float(wi)
        cell[1] += float(wi) * int(yi)
    global_rate = float(np.average(y, weights=w)) if len(y) else 0.5
    table: dict[tuple[int, int, int], float] = {}
    for key, (n, s) in counts.items():
        table[key] = (s + 2 * global_rate) / (n + 2) if n else global_rate
    table[(-1, -1, -1)] = global_rate
    return table


def predict_lookup(frame: pd.DataFrame, table: dict[tuple[int, int, int], float]) -> np.ndarray:
    fallback = table[(-1, -1, -1)]
    atk = frame["atk_alive"].to_numpy(dtype=int)
    dfn = frame["def_alive"].to_numpy(dtype=int)
    planted = frame["planted"].to_numpy(dtype=int)
    out = np.empty(len(frame), dtype=float)
    for i, (a, d, pl) in enumerate(zip(atk, dfn, planted)):
        out[i] = table.get((int(a), int(d), int(pl)), fallback)
    return out
