"""Load snapshots, train TCN/GRU OOF, one-layer fusion, holdout/dev-audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lightgbm.calibrate import nested_calibrate
from lightgbm.columns import L1, L2, L3_BASE, OUT_DIR, PARQUET, SPLIT_MANIFEST
from lightgbm.metrics import round_macro_brier, score_pack
from lightgbm.splits import (
    LOCKED_REPORT_ONLY,
    apply_mix,
    attach_split_manifest,
    development_only,
    infer_tier,
)
from lightgbm.map_meta import load_map_meta

from .config import (
    ENHANCED_TREE_NESTED_VCT_BRIER,
    FROZEN_MIX,
    FROZEN_MIX_ALPHA,
    FROZEN_MIX_LABEL,
    FUSION_METRICS_PATH,
    FUSION_OOF_PATH,
    GRU_OOF_PATH,
    KEY_COLS,
    N_SLOTS_PER_SIDE,
    PREFIX_TREE_OOF_PATH,
    RESIDUAL_METRICS_PATH,
    RESIDUAL_MLP_OOF_PATH,
    RESIDUAL_TCN_OOF_PATH,
    TCN_OOF_PATH,
    TREE_OOF_PATH,
)
from .fusion import align_tree_and_sequence_oof
from .holdout import load_holdout_records, score_holdout_once
from .loop import build_cache, train_sequence_cv, vocab_sizes
from .train import cuda_available
from .vocab import load_frozen_vocabs


SLOT_STEMS = (
    "x",
    "y",
    "hp",
    "armor",
    "loadout",
    "holding_spike",
    "speed",
    "facing_x",
    "facing_y",
    "pos_age",
    "weapon",
    "weapon_id",
    "alive_id",
)


def _parquet_columns(*, residual: bool = False) -> list[str]:
    cols = [
        "event_name",
        "tier",
        "circuit",
        "series_id",
        "map_id",
        "round_num",
        "t",
        "y",
        "sample_kind",
        "is_main_eval",
        "is_terminal",
        "train_weight",
        "planted",
        "spike_ms_left",
        "replay_ms_since_plant",
        "action_ms",
        "score_atk",
        "score_def",
        "atk_alive_agents",
        "def_alive_agents",
        "terminal_t",
        "map",
    ]
    for side in ("atk", "def"):
        for stem in SLOT_STEMS:
            for slot in range(1, N_SLOTS_PER_SIDE + 1):
                cols.append(f"{side}_{stem}_{slot}")
    if residual:
        for col in list(L1) + list(L2) + list(L3_BASE):
            if col not in cols:
                cols.append(col)
    return cols


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "coef") and hasattr(obj, "fold"):
        return {
            "fold": int(obj.fold),
            "n_train": int(obj.n_train),
            "n_val": int(obj.n_val),
            "coef": None if obj.coef is None else [float(x) for x in obj.coef],
            "intercept": obj.intercept,
        }
    return obj


def load_sequence_frame(*, parquet_path: Path | None = None, residual: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main-eval snapshots + frozen manifest. Does not rebuild split_manifest."""
    src = parquet_path if parquet_path is not None else PARQUET
    import pyarrow.parquet as pq

    available = set(pq.ParquetFile(src).schema.names)
    want = [c for c in _parquet_columns(residual=residual) if c in available]
    frame = pd.read_parquet(src, columns=want)
    if "is_main_eval" in frame.columns:
        frame = frame[frame["is_main_eval"]].copy()
    if "sample_kind" in frame.columns:
        frame = frame[frame["sample_kind"] != "event"].copy()
    frame = frame.reset_index(drop=True)
    meta = load_map_meta()[["map_id", "start_date"]].drop_duplicates("map_id")
    frame = frame.merge(meta, on="map_id", how="left")
    frame["start_date"] = pd.to_datetime(frame["start_date"], errors="coerce")
    if "spike_ms_left" not in frame.columns and "replay_ms_since_plant" in frame.columns:
        planted = frame["planted"].fillna(0).astype(int).eq(1) if "planted" in frame.columns else False
        since = pd.to_numeric(frame["replay_ms_since_plant"], errors="coerce").fillna(-1.0)
        frame["spike_ms_left"] = np.where(planted, (45_000.0 - since).clip(lower=0.0), -1.0)
    frame["tier"] = infer_tier(frame)
    frame, _payload = attach_split_manifest(frame, SPLIT_MANIFEST, create=False, rebuild=False)
    locked = frame.loc[frame["role"] == LOCKED_REPORT_ONLY].copy()
    train = development_only(frame).reset_index(drop=True)
    return train, locked.reset_index(drop=True)


def persist_sequence_oof(
    path: Path,
    frame: pd.DataFrame,
    raw_p: np.ndarray,
    *,
    p_name: str,
    nested_p: np.ndarray | None = None,
) -> Path:
    mask = np.isfinite(np.asarray(raw_p, dtype=float))
    sub = frame.loc[mask]
    out = pd.DataFrame(
        {
            "map_id": sub["map_id"].to_numpy(),
            "round_num": sub["round_num"].to_numpy(),
            "t": sub["t"].to_numpy(),
            "fold": sub["validation_fold"].astype("Int64").to_numpy(),
            "y": sub["y"].to_numpy(),
            "raw_p": np.asarray(raw_p, dtype=float)[mask],
            p_name: np.asarray(raw_p, dtype=float)[mask],
            "series_id": sub["series_id"].astype(str).to_numpy(),
            "tier": infer_tier(sub).to_numpy(),
        }
    )
    if nested_p is not None:
        out["nested_calibrated_p"] = np.asarray(nested_p, dtype=float)[mask]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def _selection_brier(frame: pd.DataFrame, p: np.ndarray) -> dict[str, Any]:
    nested = nested_calibrate(frame, p)
    return {
        "nested_vct_brier": float(nested["selection_brier"]),
        "nested_scores": nested["nested_scores"],
        "selection_n": int(nested["selection_mask"].sum()),
    }


def _raw_sel_brier(frame: pd.DataFrame, p: np.ndarray) -> float:
    tier = infer_tier(frame).astype(str).to_numpy()
    folds = frame["validation_fold"]
    mask = (folds >= 2).fillna(False).to_numpy() & (tier == "VCT") & np.isfinite(p)
    if not mask.any():
        return float("nan")
    return round_macro_brier(frame.loc[mask], p[mask])


def run_sequence_models(
    train: pd.DataFrame,
    *,
    kinds: tuple[str, ...] = ("set_tcn", "set_gru"),
    force: bool = False,
) -> dict[str, Any]:
    gpu = cuda_available()
    mode = "full" if gpu else "cpu_fold"
    gpu_smoke = not gpu
    work = apply_mix(train, FROZEN_MIX, FROZEN_MIX_ALPHA)
    device_note = "cpu_fold 50k cap"
    train_device = None
    if gpu:
        import torch

        torch.cuda.set_device(0)
        train_device = torch.device("cuda:0")
        device_note = f"cuda:0 {torch.cuda.get_device_name(0)}"
    print(
        f"sequence mix={FROZEN_MIX_LABEL} rows={len(work)} gpu={gpu} mode={mode} device={device_note}",
        flush=True,
    )
    if not gpu:
        print("WARNING: CUDA not available; refusing to pretend this is confirmatory TCN", flush=True)
    load_frozen_vocabs()
    n_agents, n_weapons = vocab_sizes()
    print(f"vocab agents={n_agents} weapons={n_weapons}", flush=True)
    cache = build_cache(work)
    paths = {"set_tcn": TCN_OOF_PATH, "set_gru": GRU_OOF_PATH}
    names = {"set_tcn": "p_tcn", "set_gru": "p_gru"}
    reports: dict[str, Any] = {
        "gpu": gpu,
        "gpu_smoke": gpu_smoke,
        "mode": mode,
        "mix": FROZEN_MIX_LABEL,
        "n_rows": int(len(work)),
        "models": {},
    }
    for kind in kinds:
        dest = paths[kind]
        p_name = names[kind]
        if dest.exists() and dest.stat().st_size > 0 and not force:
            oof_df = pd.read_parquet(dest)
            print(f"reuse {kind} OOF {dest} rows={len(oof_df)}", flush=True)
            aligned = np.full(len(work), np.nan, dtype=float)
            left = work[list(KEY_COLS)].copy()
            left["_i"] = np.arange(len(work))
            merged = left.merge(oof_df[list(KEY_COLS) + ["raw_p"]], on=list(KEY_COLS), how="left")
            merged = merged.drop_duplicates("_i", keep="first")
            aligned[merged["_i"].to_numpy()] = pd.to_numeric(merged["raw_p"], errors="coerce").to_numpy()
            nested = _selection_brier(work, aligned)
            reports["models"][kind] = {
                "oof": str(dest),
                "reused": True,
                "nested_vct_brier": nested["nested_vct_brier"],
                "raw_fold_2_5_vct_brier": _raw_sel_brier(work, aligned),
                "gpu_smoke": gpu_smoke,
            }
            continue
        result = train_sequence_cv(
            work,
            kind=kind,
            cache=cache,
            mode=mode,
            gpu_smoke=gpu_smoke,
            device=train_device,
        )
        nested_pred = nested_calibrate(work, result.oof)
        persist_sequence_oof(
            dest,
            work,
            result.oof,
            p_name=p_name,
            nested_p=nested_pred["nested_pred"]["beta"],
        )
        reports["models"][kind] = {
            "oof": str(dest),
            "reused": False,
            "backend": result.backend,
            "param_count": result.param_count,
            "best_epochs": result.best_epochs,
            "n_train_windows": result.n_train_windows,
            "nested_vct_brier": float(nested_pred["selection_brier"]),
            "raw_fold_2_5_vct_brier": _raw_sel_brier(work, result.oof),
            "gpu_smoke": bool(result.gpu_smoke),
            "mode": result.mode,
        }
        print(
            f"{kind} nested VCT Brier {nested_pred['selection_brier']:.5f} "
            f"raw fold2-5 {reports['models'][kind]['raw_fold_2_5_vct_brier']:.5f}",
            flush=True,
        )
    return reports


def _load_tree_oof(train: pd.DataFrame, path: Path | None = None) -> pd.DataFrame:
    src = path if path is not None else TREE_OOF_PATH
    if not src.exists():
        raise FileNotFoundError(f"enhanced tree OOF missing: {src}")
    tree = pd.read_parquet(src)
    tree = tree.rename(columns={"fold": "validation_fold"})
    if "raw_p" not in tree.columns:
        raise ValueError("tree OOF missing raw_p")
    tree["p_tree_raw"] = pd.to_numeric(tree["raw_p"], errors="coerce")
    if "nested_calibrated_p" in tree.columns:
        tree["p_tree_nested"] = pd.to_numeric(tree["nested_calibrated_p"], errors="coerce")
    else:
        tree["p_tree_nested"] = tree["p_tree_raw"]
    keep = [
        c
        for c in [
            "map_id",
            "round_num",
            "t",
            "series_id",
            "validation_fold",
            "tier",
            "y",
            "p_tree_raw",
            "p_tree_nested",
        ]
        if c in tree.columns
    ]
    return tree[keep]


def run_fusion(
    train: pd.DataFrame,
    *,
    tree_path: Path | None = None,
    tcn_path: Path | None = None,
    gpu_smoke: bool = False,
) -> dict[str, Any]:
    from .fusion import (
        main_comparison_mask,
        nested_logit_fusion,
        stratified_paired_bootstrap,
        tree_only_fold_2_5_mask,
    )
    from lightgbm.metrics import score_pack
    from .config import BOOTSTRAP_N, BOOTSTRAP_SEED, COMPLEXITY_NOTE_BRIER, FUSION_C, FUSION_OOF_MIN_FOLD

    tree = _load_tree_oof(train, tree_path)
    seq_path = tcn_path if tcn_path is not None else TCN_OOF_PATH
    seq = pd.read_parquet(seq_path)
    p_name = "p_tcn" if "p_tcn" in seq.columns else "raw_p"
    if p_name != "p_tcn":
        seq = seq.rename(columns={p_name: "p_tcn"})
    tree["p_tree"] = tree["p_tree_raw"]
    merged = align_tree_and_sequence_oof(tree, seq, tree_p_col="p_tree", seq_p_col="p_tcn")
    if "validation_fold" not in merged.columns:
        raise ValueError("fusion frame missing validation_fold")
    # Fit on tree raw_p (finite from fold 1) so fusion OOF starts at fold 2.
    fitted = nested_logit_fusion(merged, merged["p_tree_raw"].to_numpy(), merged["p_tcn"].to_numpy())
    p_fusion = np.asarray(fitted.p_fusion, dtype=float)
    p_tree_nested = merged["p_tree_nested"].to_numpy(dtype=float)
    main = main_comparison_mask(merged, p_tree_nested, p_fusion)
    tree_ctrl = tree_only_fold_2_5_mask(merged, p_tree_nested)
    report: dict[str, Any] = {
        "second_calibrator": False,
        "c": FUSION_C,
        "fusion_oof_min_fold": FUSION_OOF_MIN_FOLD,
        "seq_name": "p_tcn",
        "main_comparison": {"n": int(main.sum())},
        "tree_only_fold_2_5": {"n": int(tree_ctrl.sum())},
        "complexity_note_brier": COMPLEXITY_NOTE_BRIER,
        "complexity_note": "0.0005 is not a deploy veto; CI upper bound < 0 is.",
        "tree_fit_column": "raw_p",
        "tree_compare_column": "nested_calibrated_p",
    }
    boot = None
    if main.any():
        sub = merged.loc[main]
        p_f = p_fusion[main]
        p_t = p_tree_nested[main]
        report["main_comparison"].update(
            {
                "n_series": int(sub["series_id"].nunique()) if "series_id" in sub.columns else None,
                "fusion": score_pack(sub, p_f),
                "tree": score_pack(sub, p_t),
            }
        )
        boot_obj = stratified_paired_bootstrap(sub, p_f, p_t, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
        boot = {
            "n": boot_obj.n,
            "seed": boot_obj.seed,
            "label": boot_obj.label,
            "label_zh": boot_obj.label_zh,
            "diff_mean_fusion_minus_tree": boot_obj.mean,
            "ci_95": [boot_obj.ci_low, boot_obj.ci_high],
            "deploy_fusion": boot_obj.deploy_fusion,
        }
        report["bootstrap"] = boot
    else:
        report["bootstrap"] = None
    if tree_ctrl.any():
        report["tree_only_fold_2_5"].update(score_pack(merged.loc[tree_ctrl], p_tree_nested[tree_ctrl]))
    traces = fitted.traces
    out = merged[list(KEY_COLS)].copy()
    out["y"] = merged["y"].to_numpy()
    out["series_id"] = merged["series_id"].astype(str).to_numpy()
    out["validation_fold"] = merged["validation_fold"].to_numpy()
    out["tier"] = infer_tier(merged).to_numpy()
    out["p_tree"] = p_tree_nested
    out["p_tree_raw"] = merged["p_tree_raw"].to_numpy()
    out["p_tcn"] = merged["p_tcn"].to_numpy()
    out["p_fusion"] = p_fusion
    FUSION_OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    finite = np.isfinite(p_fusion)
    out.loc[finite].to_parquet(FUSION_OOF_PATH, index=False)
    deploy = bool((boot or {}).get("deploy_fusion")) if boot else False
    if gpu_smoke and deploy:
        deploy_decision = False
        deploy_note = "gpu_smoke=true; fusion CI not a confirmatory deploy of TCN"
    else:
        deploy_decision = deploy
        deploy_note = "deploy fusion iff development paired bootstrap CI upper bound of (fusion-tree) Brier < 0"
    tree_brier = None
    fusion_brier = None
    if report.get("main_comparison") and "tree" in report["main_comparison"]:
        tree_brier = report["main_comparison"]["tree"].get("brier_round_macro")
        fusion_brier = report["main_comparison"]["fusion"].get("brier_round_macro")
    payload = {
        "stage": "fusion",
        "second_calibrator": False,
        "mix": FROZEN_MIX_LABEL,
        "gpu_smoke": gpu_smoke,
        "enhanced_tree_nested_vct_brier": ENHANCED_TREE_NESTED_VCT_BRIER,
        "tree_only_fold_2_5": report.get("tree_only_fold_2_5"),
        "main_comparison": report.get("main_comparison"),
        "bootstrap": boot,
        "deploy_fusion": deploy_decision,
        "deploy_note": deploy_note,
        "complexity_note_brier": COMPLEXITY_NOTE_BRIER,
        "oof": {
            "tree": str(tree_path or TREE_OOF_PATH),
            "tcn": str(seq_path),
            "fusion": str(FUSION_OOF_PATH),
        },
        "n_aligned": int(len(merged)),
        "fusion_minus_tree_point": (
            None if tree_brier is None or fusion_brier is None else float(fusion_brier - tree_brier)
        ),
        "traces": _jsonable(traces),
        "c": FUSION_C,
        "label": "开发期配对 bootstrap",
        "confirmatory": False,
        "tree_fit_column": "raw_p",
        "tree_compare_column": "nested_calibrated_p",
    }
    FUSION_METRICS_PATH.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_path = OUT_DIR / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics = {}
        metrics["fusion"] = {
            "deploy_fusion": deploy_decision,
            "gpu_smoke": gpu_smoke,
            "path": str(FUSION_METRICS_PATH),
        }
        metrics["fusion_blocker"] = None
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "deploy_fusion": deploy_decision,
                "gpu_smoke": gpu_smoke,
                "fusion_brier": fusion_brier,
                "tree_brier": tree_brier,
                "ci_95": boot.get("ci_95") if boot else None,
                "main_n": report["main_comparison"]["n"],
                "tree_only_n": report["tree_only_fold_2_5"]["n"],
            },
            indent=2,
        ),
        flush=True,
    )
    payload["_p_fusion"] = p_fusion
    payload["_frame"] = merged
    return payload


def _champions_maps() -> int:
    summary = Path(__file__).resolve().parents[2] / "exports" / "vct_2026" / "run_summary.json"
    if not summary.exists():
        return 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    by_event = payload.get("by_event") or {}
    return int(by_event.get("Valorant_Champions_2026") or 0)


def holdout_status(locked: pd.DataFrame, p_locked: np.ndarray | None = None) -> dict[str, Any]:
    records = load_holdout_records()
    n_champions = _champions_maps()
    true_holdout = bool(records) or n_champions > 0
    status: dict[str, Any] = {
        "true_holdout": true_holdout,
        "champions_maps": n_champions,
        "holdout_manifest_rows": len(records),
        "scored": False,
        "fitted": False,
    }
    if not true_holdout:
        status["reason"] = (
            "no Champions maps and no new harvest; "
            "locked_report_only / dev_future is not true holdout"
        )
        if len(locked) and p_locked is not None:
            pack = score_pack(locked, p_locked)
            status["dev_audit"] = {
                "label": "dev_audit",
                "not_holdout": True,
                "n": pack.get("n"),
                "brier_round_macro": pack.get("brier_round_macro"),
                "role": LOCKED_REPORT_ONLY,
            }
        return status
    dummy = locked if len(locked) else pd.DataFrame({"series_id": pd.Series(dtype=str), "y": pd.Series(dtype=float), "map_id": pd.Series(dtype=str), "round_num": pd.Series(dtype=int)})
    pred = p_locked if p_locked is not None else np.full(len(dummy), np.nan)
    scored = score_holdout_once(dummy, pred)
    scored["true_holdout"] = True
    return scored


def run_phase45(*, force: bool = False, kinds: tuple[str, ...] = ("set_tcn", "set_gru")) -> dict[str, Any]:
    train, locked = load_sequence_frame()
    seq_report = run_sequence_models(train, kinds=kinds, force=force)
    gpu_smoke = bool(seq_report.get("gpu_smoke"))
    fusion_report = run_fusion(train, gpu_smoke=gpu_smoke)
    holdout = holdout_status(locked)
    fusion_report["holdout"] = holdout
    fusion_report["sequence"] = {k: v for k, v in seq_report.items() if k != "models"}
    fusion_report["sequence_models"] = seq_report.get("models")
    FUSION_METRICS_PATH.write_text(
        json.dumps({k: _jsonable(v) for k, v in fusion_report.items() if not str(k).startswith("_")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return fusion_report


def run_residual(*, force: bool = False, force_tcn: bool = False) -> dict[str, Any]:
    """L0 residual MLP; L1 residual TCN only if L0 bootstrap mean < 0."""
    from .loop import build_cache, train_residual_cv, vocab_sizes
    from .residual import (
        attach_nested_tree,
        attach_oof_tree,
        evaluate_residual,
        fit_prefix_tree_predictions,
        l3_matrix,
        persist_residual_oof,
        prefix_p_for_fold,
        snapshot_numeric_cols,
        z_tree_for_fold,
    )
    from lightgbm.splits import apply_mix, manifest_group_folds, training_rows_for_mix
    from .train import cuda_available

    train, locked = load_sequence_frame(residual=True)
    work = apply_mix(train, FROZEN_MIX, FROZEN_MIX_ALPHA)
    if "map" not in work.columns:
        raise SystemExit("residual run needs map in parquet")
    gpu = cuda_available()
    mode = "full" if gpu else "cpu_fold"
    gpu_smoke = not gpu
    train_device = None
    if gpu:
        import torch

        torch.cuda.set_device(0)
        train_device = torch.device("cuda:0")
        print(f"residual device=cuda:0 {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("WARNING: no CUDA; residual tagged gpu_smoke=true", flush=True)

    oof_raw = attach_oof_tree(work)
    oof_nested = attach_nested_tree(work)
    prefix_df = fit_prefix_tree_predictions(work, force=force)
    z_by_fold: dict[int, np.ndarray] = {}
    for fold, tr, va in manifest_group_folds(work):
        fit_rows = training_rows_for_mix(work, tr, FROZEN_MIX, FROZEN_MIX_ALPHA)
        prefix_p = prefix_p_for_fold(prefix_df, work, int(fold))
        z_by_fold[int(fold)] = z_tree_for_fold(
            prefix_p=prefix_p, oof_p=oof_raw, train_rows=fit_rows, val_rows=va
        )
    l3_cols = snapshot_numeric_cols(work)
    l3 = l3_matrix(work, l3_cols)
    print(f"residual L3 snapshot cols={len(l3_cols)} rows={len(work)}", flush=True)
    load_frozen_vocabs()
    cache = build_cache(work)

    mlp_result = train_residual_cv(
        work,
        kind="residual_mlp",
        z_tree_by_fold=z_by_fold,
        oof_tree=oof_raw,
        l3=l3,
        cache=cache,
        mode=mode,
        gpu_smoke=gpu_smoke,
        device=train_device,
    )
    persist_residual_oof(RESIDUAL_MLP_OOF_PATH, work, mlp_result.oof, p_name="p_residual_mlp")
    mlp_eval = evaluate_residual(work, mlp_result.oof, oof_nested)
    print(
        json.dumps(
            {
                "l0_brier": mlp_eval.get("residual_brier"),
                "tree_brier": mlp_eval.get("tree_brier"),
                "l0_useful": mlp_eval.get("l0_residual_useful"),
                "deploy_residual": mlp_eval.get("deploy_residual"),
            },
            indent=2,
        ),
        flush=True,
    )

    tcn_block: dict[str, Any] | None = None
    skipped_tcn = not bool(mlp_eval.get("l0_residual_useful")) and not force_tcn
    if skipped_tcn:
        print("L0 residual mean not negative; skip residual TCN", flush=True)
    else:
        tcn_result = train_residual_cv(
            work,
            kind="residual_tcn",
            z_tree_by_fold=z_by_fold,
            oof_tree=oof_raw,
            l3=l3,
            cache=cache,
            mode=mode,
            gpu_smoke=gpu_smoke,
            device=train_device,
        )
        persist_residual_oof(RESIDUAL_TCN_OOF_PATH, work, tcn_result.oof, p_name="p_residual_tcn")
        tcn_eval = evaluate_residual(work, tcn_result.oof, oof_nested)
        tcn_block = {
            "best_epochs": tcn_result.best_epochs,
            "param_count": tcn_result.param_count,
            "oof": str(RESIDUAL_TCN_OOF_PATH),
            **{k: v for k, v in tcn_eval.items() if k != "enhanced_tree_nested_vct_brier"},
        }
        print(
            json.dumps(
                {
                    "l1_brier": tcn_eval.get("residual_brier"),
                    "deploy_residual": tcn_eval.get("deploy_residual"),
                },
                indent=2,
            ),
            flush=True,
        )

    deploy = bool((tcn_block or mlp_eval).get("deploy_residual")) if tcn_block else bool(mlp_eval.get("deploy_residual"))
    if gpu_smoke:
        deploy = False
    holdout = holdout_status(locked)
    payload = {
        "stage": "residual",
        "mix": FROZEN_MIX_LABEL,
        "gpu_smoke": gpu_smoke,
        "mode": mode,
        "enhanced_tree_nested_vct_brier": ENHANCED_TREE_NESTED_VCT_BRIER,
        "prefix_tree": str(PREFIX_TREE_OOF_PATH),
        "l0_mlp": {
            "best_epochs": mlp_result.best_epochs,
            "param_count": mlp_result.param_count,
            "oof": str(RESIDUAL_MLP_OOF_PATH),
            "n_l3": int(l3.shape[1]),
            **{k: v for k, v in mlp_eval.items() if k != "enhanced_tree_nested_vct_brier"},
        },
        "l1_tcn": tcn_block,
        "skipped_tcn": skipped_tcn,
        "deploy_residual": deploy,
        "deploy_note": "deploy residual iff development paired bootstrap CI upper bound of (residual-tree) Brier < 0",
        "holdout": holdout,
        "confirmatory": False,
    }
    RESIDUAL_METRICS_PATH.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_path = OUT_DIR / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics = {}
        metrics["residual"] = {
            "deploy_residual": deploy,
            "skipped_tcn": skipped_tcn,
            "path": str(RESIDUAL_METRICS_PATH),
        }
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload

