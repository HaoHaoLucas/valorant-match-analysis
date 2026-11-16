"""Calibration plots, SHAP, and round win-probability curves.

Run after train.py: python src/lightgbm/evaluate.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from baselines import predict_lookup
from columns import MODELS_DIR, OUT_DIR, PLOTS_DIR
from metrics import reliability_table
from train import load_booster_bundle, load_main, predict_ensemble


def _calib_ax(ax, y, p, label: str) -> None:
    rows = reliability_table(y, p, bins=10)
    xs = [r["p_mean"] for r in rows if r["n"]]
    ys = [r["y_mean"] for r in rows if r["n"]]
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.plot(xs, ys, marker="o", label=label)
    ax.set_xlabel("predicted p")
    ax.set_ylabel("empirical attacker win rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def plot_calibration(test: pd.DataFrame, preds: dict[str, np.ndarray], title: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    y = test["y"].to_numpy(dtype=float)
    for name, p in preds.items():
        _calib_ax(ax, y, p, name)
    ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "calibration.png", dpi=140)
    plt.close(fig)


def plot_shap(bundle: dict, test: pd.DataFrame) -> None:
    try:
        import shap
    except ImportError:
        print("shap not installed; writing LightGBM gain importance instead", flush=True)
        booster = bundle["boosters"][0]
        gain = booster.feature_importance(importance_type="gain")
        names = bundle["cols"]
        order = np.argsort(gain)[::-1][:20]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh([names[i] for i in order][::-1], gain[order][::-1])
        ax.set_title("LightGBM gain importance (fold 0)")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "shap_or_importance.png", dpi=140)
        plt.close(fig)
        return

    from train import split_xy

    sample = test.sample(n=min(15000, len(test)), random_state=42)
    X, _ = split_xy(sample, bundle["cols"], bundle.get("cat_categories"))
    booster = bundle["boosters"][0]
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_or_importance.png", dpi=140, bbox_inches="tight")
    plt.close()


def pick_rounds(full: pd.DataFrame) -> list[tuple[str, int]]:
    keys = []
    seen_maps = set()
    for (mid, rnd), sub in full.groupby(["map_id", "round_num"]):
        planted = int(sub["planted"].max())
        pistol = int(sub["is_pistol"].max())
        mmap = str(sub["map"].iloc[0])
        score = planted * 2 + pistol + (0 if mmap in seen_maps else 3)
        keys.append((score, str(mid), int(rnd), mmap))
    keys.sort(reverse=True)
    picked = []
    for _, mid, rnd, mmap in keys:
        if (mid, rnd) in picked:
            continue
        picked.append((mid, rnd))
        seen_maps.add(mmap)
        if len(picked) >= 10:
            break
    return picked


def plot_round_curves(grid_frame: pd.DataFrame, event_frame: pd.DataFrame, bundle: dict) -> None:
    from train import predict_ensemble

    picked = pick_rounds(grid_frame)
    fig, axes = plt.subplots(5, 2, figsize=(12, 14), sharey=True)
    axes = axes.ravel()
    for ax, (mid, rnd) in zip(axes, picked):
        sub = grid_frame[(grid_frame["map_id"] == mid) & (grid_frame["round_num"] == rnd)].sort_values("t")
        _, p = predict_ensemble(bundle, sub)
        action = sub["action_ms"].to_numpy() / 1000.0
        ax.plot(action, p, color="C0", linewidth=1.5)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="gray", linewidth=0.8, linestyle="--")
        y = int(sub["y"].iloc[0])
        mmap = sub["map"].iloc[0]
        ax.set_title(f"{mid} r{rnd} {mmap} y={y}", fontsize=9)
        events = event_frame[
            (event_frame["map_id"] == mid)
            & (event_frame["round_num"] == rnd)
            & (event_frame["is_event"])
        ]
        for _, row in events.iterrows():
            x = float(row["action_ms"]) / 1000.0
            et = row.get("event_type") or ""
            color = {"kill": "C3", "plant": "C2", "defuse": "C4", "explode": "C5"}.get(et, "C1")
            ax.axvline(x, color=color, alpha=0.5, linewidth=0.8)
        ax.set_xlabel("action s")
        ax.set_ylabel("P(atk win)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "round_curves.png", dpi=140)
    plt.close(fig)
    (OUT_DIR / "curve_rounds.json").write_text(
        json.dumps([{"map_id": m, "round_num": r} for m, r in picked], indent=2),
        encoding="utf-8",
    )


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    main_frame, split_info = load_main()
    report = main_frame[main_frame["time_split"].isin(["dev_future", "test"])].reset_index(drop=True)
    if report.empty:
        report = main_frame
    with (MODELS_DIR / "baseline_b.pkl").open("rb") as handle:
        base_b = pickle.load(handle)
    preds = {
        "A_constant": np.full(len(report), base_b["rate"]),
        "B_lookup": predict_lookup(report, base_b["table"]),
    }
    accepted = json.loads((OUT_DIR / "metrics.json").read_text(encoding="utf-8")).get("accepted_model", "l1l2")
    l1 = load_booster_bundle(MODELS_DIR / "l1.pkl")
    _, preds["C_L1"] = predict_ensemble(l1, report)
    main_bundle = load_booster_bundle(MODELS_DIR / "l1l2.pkl")
    _, preds["L1L2"] = predict_ensemble(main_bundle, report)
    curve_bundle = main_bundle
    if (MODELS_DIR / "l1l2l3.pkl").exists():
        l3 = load_booster_bundle(MODELS_DIR / "l1l2l3.pkl")
        _, preds["L3"] = predict_ensemble(l3, report)
        if accepted == "l1l2l3":
            curve_bundle = l3

    cutoff = split_info.get("cutoff_date")
    plot_calibration(report, preds, f"Dev-future reporting split (cutoff {cutoff})")
    plot_shap(curve_bundle, report)
    keys = report[["map_id", "round_num"]].drop_duplicates()
    events = pd.read_parquet(OUT_DIR / "snapshots.parquet")
    events = events.merge(keys, on=["map_id", "round_num"], how="inner")
    plot_round_curves(report, events, curve_bundle)
    print(
        json.dumps(
            {
                "calibration": str(PLOTS_DIR / "calibration.png"),
                "importance": str(PLOTS_DIR / "shap_or_importance.png"),
                "curves": str(PLOTS_DIR / "round_curves.png"),
                "accepted_model": accepted,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
