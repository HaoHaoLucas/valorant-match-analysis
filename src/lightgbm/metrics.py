from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

BOOTSTRAP_LABEL = "开发期配对 bootstrap"
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
MIX_SIMPLICITY_ORDER = ("vct", "alpha_0.25", "alpha_0.5", "alpha_1.0", "vcl_pretrain_vct")

PROB_CLIP = 1e-4


def clip_p(p: np.ndarray, eps: float = PROB_CLIP) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = clip_p(p)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def round_macro_brier(frame: pd.DataFrame, p: np.ndarray) -> float:
    tmp = frame[["map_id", "round_num", "y"]].copy()
    tmp["err"] = (np.asarray(p, dtype=float) - tmp["y"].to_numpy(dtype=float)) ** 2
    return float(tmp.groupby(["map_id", "round_num"], sort=False)["err"].mean().mean())


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    n = len(y)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, float]] = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            rows.append({"lo": lo, "hi": hi, "n": 0, "p_mean": None, "y_mean": None})
            continue
        rows.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "n": int(mask.sum()),
                "p_mean": float(p[mask].mean()),
                "y_mean": float(y[mask].mean()),
            }
        )
    return rows


def weighted_brier(frame: pd.DataFrame, p: np.ndarray) -> float:
    w = frame["train_weight"].to_numpy(dtype=float) if "train_weight" in frame.columns else None
    y = frame["y"].to_numpy(dtype=float)
    p = np.asarray(p, dtype=float)
    err = (p - y) ** 2
    if w is None or not np.any(w):
        return float(np.mean(err))
    return float(np.average(err, weights=w))


def score_pack(frame: pd.DataFrame, p: np.ndarray) -> dict[str, Any]:
    y = frame["y"].to_numpy(dtype=float)
    pack = {
        "n": int(len(frame)),
        "brier_time_micro": brier(y, p),
        "brier_round_macro": round_macro_brier(frame, p),
        "brier_round_weighted": weighted_brier(frame, p),
        "logloss": logloss(y, p),
        "ece": ece(y, p),
        "p_mean": float(np.mean(p)),
        "y_mean": float(np.mean(y)),
    }
    if "series_id" in frame.columns:
        pack["n_series"] = int(frame["series_id"].astype(str).nunique())
    return pack


def _series_round_briers(
    frame: pd.DataFrame,
    p: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:
    """One row per (series_id, validation_fold, map_id, round_num) with round Brier."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if len(idx) == 0:
        return pd.DataFrame(columns=["series_id", "validation_fold", "round_brier"])
    sub = frame.iloc[idx]
    err = (np.asarray(p, dtype=float)[idx] - sub["y"].to_numpy(dtype=float)) ** 2
    tmp = pd.DataFrame(
        {
            "series_id": sub["series_id"].astype(str).to_numpy(),
            "validation_fold": sub["validation_fold"].astype(int).to_numpy(),
            "map_id": sub["map_id"].astype(str).to_numpy(),
            "round_num": sub["round_num"].to_numpy(),
            "err": err,
        }
    )
    round_tbl = (
        tmp.groupby(["series_id", "validation_fold", "map_id", "round_num"], sort=False)["err"]
        .mean()
        .rename("round_brier")
        .reset_index()
    )
    return round_tbl


def development_paired_bootstrap(
    frame: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    mask: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Stratified paired bootstrap of round-macro Brier difference (a − b).

    Resamples series with replacement within each validation_fold. This is
    「开发期配对 bootstrap」, not confirmatory evidence.
    """
    rounds_a = _series_round_briers(frame, pred_a, mask)
    rounds_b = _series_round_briers(frame, pred_b, mask)
    key = ["series_id", "validation_fold", "map_id", "round_num"]
    merged = rounds_a.merge(rounds_b, on=key, suffixes=("_a", "_b"), how="inner")
    if merged.empty:
        raise ValueError("bootstrap has no overlapping selection rows")
    series = (
        merged.groupby(["validation_fold", "series_id"], sort=False)
        .agg(brier_a=("round_brier_a", "mean"), brier_b=("round_brier_b", "mean"), n_rounds=("round_brier_a", "size"))
        .reset_index()
    )
    # Store per-series lists of round briers so duplicated series duplicate rounds.
    by_fold: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for fold, grp in merged.groupby("validation_fold", sort=False):
        items: list[tuple[np.ndarray, np.ndarray]] = []
        for _, sg in grp.groupby("series_id", sort=False):
            items.append((sg["round_brier_a"].to_numpy(dtype=float), sg["round_brier_b"].to_numpy(dtype=float)))
        by_fold[int(fold)] = items

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        a_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        for _fold, items in by_fold.items():
            n = len(items)
            if n == 0:
                continue
            picks = rng.integers(0, n, size=n)
            for j in picks:
                a_parts.append(items[j][0])
                b_parts.append(items[j][1])
        a_all = np.concatenate(a_parts) if a_parts else np.array([np.nan])
        b_all = np.concatenate(b_parts) if b_parts else np.array([np.nan])
        diffs[i] = float(a_all.mean() - b_all.mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    mean_diff = float(np.mean(diffs))
    return {
        "label": BOOTSTRAP_LABEL,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "mean_diff": mean_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "ci_contains_0": bool(lo <= 0.0 <= hi),
        "n_series": int(series[["validation_fold", "series_id"]].drop_duplicates().shape[0]),
        "confirmatory": False,
    }


def keep_feature_group(
    *,
    old_brier: float,
    new_brier: float,
    bootstrap: dict[str, Any],
) -> bool:
    """Keep a group only if nested VCT Brier drops and bootstrap mean(new−old) < 0.

    95% CI containing 0 → do not keep (parsimony). Bootstrap must be
    development_paired_bootstrap(new, old) so mean_diff is (new − old).
    """
    if float(new_brier) >= float(old_brier):
        return False
    if float(bootstrap["mean_diff"]) >= 0.0:
        return False
    if bootstrap.get("ci_contains_0"):
        return False
    return True


def choose_mix_winner(
    briers: dict[str, float],
    vs_point_best: dict[str, dict[str, Any]],
    *,
    simplicity_order: tuple[str, ...] | list[str] = MIX_SIMPLICITY_ORDER,
) -> tuple[str, str, list[str]]:
    """Lowest nested VCT Brier; if 95% CI vs that point-best contains 0, pick simpler.

    Simplicity: vct > smaller α > pretrain.
    """
    if not briers:
        raise ValueError("no mix briers")
    point_best = min(briers, key=lambda k: (briers[k], simplicity_order.index(k) if k in simplicity_order else 99))
    equivalent = []
    for name in briers:
        boot = vs_point_best[name]
        if name == point_best or boot.get("ci_contains_0"):
            equivalent.append(name)
    order_index = {n: i for i, n in enumerate(simplicity_order)}
    chosen = min(equivalent, key=lambda n: order_index.get(n, 99))
    return chosen, point_best, sorted(equivalent, key=lambda n: order_index.get(n, 99))


def slice_scores(frame: pd.DataFrame, p: np.ndarray) -> dict[str, Any]:
    y = frame["y"].to_numpy(dtype=float)
    p = np.asarray(p, dtype=float)
    out: dict[str, Any] = {"overall": score_pack(frame, p)}
    masks = {
        "5v5_unplanted": (frame["atk_alive"] == 5) & (frame["def_alive"] == 5) & (frame["planted"] == 0),
        "5v4": ((frame["atk_alive"] == 5) & (frame["def_alive"] == 4))
        | ((frame["atk_alive"] == 4) & (frame["def_alive"] == 5)),
        "planted": frame["planted"] == 1,
        "pistol": frame["is_pistol"] == 1,
        "anti_eco": frame["is_anti_eco"] == 1,
        "action_start": frame["action_ms"] <= 2000,
        "action_30s": (frame["action_ms"] >= 29000) & (frame["action_ms"] < 31000),
        "action_60s": (frame["action_ms"] >= 59000) & (frame["action_ms"] < 61000),
        "action_100s": frame["action_ms"] >= 100000,
        "near_terminal": frame["is_main_eval"] & (frame["terminal_t"] - frame["t"] <= 3000),
    }
    for name, mask in masks.items():
        sub = frame.loc[mask]
        if len(sub) == 0:
            out[name] = {"n": 0}
            continue
        out[name] = score_pack(sub, p[mask.to_numpy()])
    maps: dict[str, Any] = {}
    values = pd.Series(p, index=frame.index)
    for map_name, sub in frame.groupby("map", sort=False):
        maps[str(map_name)] = score_pack(sub, values.loc[sub.index].to_numpy())
    out["by_map"] = maps
    if "tier" in frame.columns:
        tiers: dict[str, Any] = {}
        for tier, sub in frame.groupby("tier", sort=False):
            tiers[str(tier)] = score_pack(sub, values.loc[sub.index].to_numpy())
        out["by_tier"] = tiers
    return out
