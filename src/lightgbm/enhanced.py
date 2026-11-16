"""Phase 3 enhanced LightGBM: slot-increment ablation, last-fold coarse search, 3-seed OOF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from calibrate import DEV_CALIBRATOR, fit_production_calibrator, nested_calibrate
from columns import (
    ENHANCED_ABLATION_PATH,
    ENHANCED_METRICS_PATH,
    ENHANCED_NESTED_VCT_BRIER,
    ENHANCED_SEARCH_PATH,
    FEATURE_SCHEMA_VERSION,
    FROZEN_L3PLUS_SPEC,
    HONEST_BASELINE_PATH,
    HONEST_L3_NESTED_VCT_BRIER,
    L3PLUS_EXTRA,
    L3PLUS_METRICS_PATH,
    L3PLUS_NESTED_VCT_BRIER,
    MODELS_DIR,
    OOF_DIR,
    OUT_DIR,
    SCOREPLUS_EXTRA,
    SCOREPLUS_METRICS_PATH,
    SLOT_GROUP_ORDER,
    PID_ID_COLS,
    PID_SLOTS_METRICS_PATH,
    TEAM_PRIOR_COLS,
    TEAM_PRIOR_METRICS_PATH,
    enhanced_cols,
    l3plus_cols,
    pid_slots_cols,
    scoreplus_cols,
    slot_increment_cols,
    team_prior_cols,
)
from identity import attach_scoreplus, attach_team_priors
from metrics import (
    BOOTSTRAP_LABEL,
    development_paired_bootstrap,
    keep_feature_group,
    round_macro_brier,
    weighted_brier,
)
from splits import (
    INNER_ES_MAX_ROUNDS,
    INNER_ES_NO_TAIL_ROUNDS,
    INNER_ES_PATIENCE,
    apply_mix,
    infer_tier,
    inner_early_stop_indices,
    manifest_group_folds,
    resolve_mix,
    training_rows_for_mix,
)

COARSE_NUM_LEAVES = (31, 63, 127)
COARSE_MIN_DATA = (100, 200, 400)
COARSE_LEARNING_RATES = (0.03, 0.05)
COARSE_FEATURE_FRACTIONS = (0.7, 0.85)
ENHANCED_SEEDS = (0, 1, 2)
ENHANCED_MIX = "alpha"
ENHANCED_ALPHA = 0.25
FROZEN_MIX_LABEL = "alpha_0.25"


def _align_col_from_parquet(frame: pd.DataFrame, path: Path, col: str) -> np.ndarray:
    oof = pd.read_parquet(path, columns=["map_id", "round_num", "t", col])
    left = frame[["map_id", "round_num", "t"]].copy()
    left["_i"] = np.arange(len(frame))
    merged = left.merge(oof, on=["map_id", "round_num", "t"], how="left")
    merged = merged.drop_duplicates("_i", keep="first")
    out = np.full(len(frame), np.nan, dtype=float)
    idx = merged["_i"].to_numpy()
    out[idx] = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)
    return out


def _l3plus_baseline_on_work(work: pd.DataFrame) -> tuple[float, np.ndarray, np.ndarray]:
    """Nested VCT l3plus predictions aligned to work, plus selection mask."""
    l3_path = OOF_DIR / "l3plus.parquet"
    if not l3_path.exists():
        raise SystemExit(f"l3plus OOF missing at {l3_path}")
    metrics: dict = {}
    if L3PLUS_METRICS_PATH.exists():
        metrics = json.loads(L3PLUS_METRICS_PATH.read_text(encoding="utf-8"))
    old_brier = float(metrics.get("nested_vct_brier") or L3PLUS_NESTED_VCT_BRIER)
    nested = _align_col_from_parquet(work, l3_path, "nested_calibrated_p")
    raw = _align_col_from_parquet(work, l3_path, "raw_p")
    nested_cv = nested_calibrate(work, raw)
    if int(np.isfinite(nested).sum()) < int(
        np.isfinite(nested_cv["nested_pred"][nested_cv["chosen"]]).sum() * 0.5
    ):
        nested = nested_cv["nested_pred"][nested_cv["chosen"]]
    return old_brier, nested, nested_cv["selection_mask"]


def _fit_frozen_l3plus_family(
    work: pd.DataFrame,
    cols: list[str],
    *,
    name: str,
    tm: Any,
) -> dict:
    print(
        f"{name} mix {FROZEN_MIX_LABEL} spec {FROZEN_L3PLUS_SPEC} cols={len(cols)}",
        flush=True,
    )
    return cv_lgbm_seed_mean(
        work,
        cols,
        spec=FROZEN_L3PLUS_SPEC,
        name=name,
        mix=ENHANCED_MIX,
        vcl_alpha=ENHANCED_ALPHA,
        tm=tm,
        seeds=ENHANCED_SEEDS,
    )


def _persist_frozen_vs_l3plus(
    work: pd.DataFrame,
    bundle: dict,
    *,
    name: str,
    split_info: dict,
    n_locked: int,
    extra_columns: list[str],
    cols: list[str],
    metrics_path: Path,
    extra_metrics: dict | None = None,
    tm: Any,
) -> dict:
    deploy = tm._deploy_from_bundle(work, bundle)
    oof_parquet = OOF_DIR / f"{name}.parquet"
    tm.persist_oof_parquet(
        oof_parquet,
        work,
        bundle["oof"],
        nested_p=bundle["oof_cal"],
        deploy_p=deploy,
    )
    model_path = MODELS_DIR / f"{name}.pkl"
    if bundle.get("boosters"):
        tm.dump_booster_bundle(model_path, bundle)
    old_brier, old_nested, old_sel = _l3plus_baseline_on_work(work)
    shared = np.asarray(bundle["selection_mask"], dtype=bool) & np.asarray(old_sel, dtype=bool)
    shared &= np.isfinite(bundle["oof_cal"]) & np.isfinite(old_nested)
    vs = development_paired_bootstrap(work, bundle["oof_cal"], old_nested, shared)
    new_brier = float(bundle["nested_selection_brier"])
    kept = keep_feature_group(old_brier=old_brier, new_brier=new_brier, bootstrap=vs)
    metrics = {
        "stage": name,
        "mix": FROZEN_MIX_LABEL,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "extra_columns": list(extra_columns),
        "kept_columns": cols,
        "l3plus_nested_vct_brier": old_brier,
        "l3plus_protocol_brier": L3PLUS_NESTED_VCT_BRIER,
        "nested_vct_brier": new_brier,
        "brier_vs_l3plus": float(new_brier - old_brier),
        "bootstrap_vs_l3plus": vs,
        "kept": kept,
        "keep_rule": (
            "nested VCT Brier must drop, and 开发期配对 bootstrap mean(new-old) < 0; "
            "95% CI containing 0 → drop (parsimony)"
        ),
        "bootstrap_label": BOOTSTRAP_LABEL,
        "chosen_spec": dict(FROZEN_L3PLUS_SPEC),
        "seed_briers": bundle.get("seed_briers"),
        "seeds": bundle.get("seeds"),
        "selection_rule": (
            "nested beta, fold 2-5, tier==VCT, round-macro Brier; "
            "OOF is arithmetic mean of seeds {0,1,2} then nested beta"
        ),
        "oof": str(oof_parquet),
        "model": str(model_path),
        "metrics": tm._lgbm_metrics_block(work, bundle),
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    tm._write_json(metrics_path, metrics)
    print(
        json.dumps(
            tm._jsonable(
                {
                    "nested_vct_brier": new_brier,
                    "l3plus": old_brier,
                    "brier_vs_l3plus": metrics["brier_vs_l3plus"],
                    "bootstrap_mean_diff": vs.get("mean_diff"),
                    "ci95": [vs.get("ci95_lo"), vs.get("ci95_hi")],
                    "ci_contains_0": vs.get("ci_contains_0"),
                    "kept": kept,
                    "oof": str(oof_parquet),
                    "model": str(model_path),
                    "schema": FEATURE_SCHEMA_VERSION,
                    "spec": FROZEN_L3PLUS_SPEC,
                }
            ),
            indent=2,
        ),
        flush=True,
    )
    return metrics


def _param_spec_key(spec: dict) -> str:
    return (
        f"nl{int(spec['num_leaves'])}_md{int(spec['min_data_in_leaf'])}"
        f"_lr{spec['learning_rate']}_ff{spec['feature_fraction']}"
    )


def _coarse_grid() -> list[dict]:
    grid: list[dict] = []
    for num_leaves in COARSE_NUM_LEAVES:
        for min_data in COARSE_MIN_DATA:
            for lr in COARSE_LEARNING_RATES:
                for ff in COARSE_FEATURE_FRACTIONS:
                    grid.append(
                        {
                            "num_leaves": int(num_leaves),
                            "min_data_in_leaf": int(min_data),
                            "learning_rate": float(lr),
                            "feature_fraction": float(ff),
                        }
                    )
    if len(grid) > 36:
        raise RuntimeError(f"coarse grid has {len(grid)} specs; max 36")
    return grid


def score_last_fold_inner_tail(train: pd.DataFrame, cols: list[str], *, spec: dict, mix: str, vcl_alpha: float, tm: Any) -> dict:
    """Train prefix, score inner ES tail of the last outer fold. Never reads outer val."""
    mix, alpha = resolve_mix(mix, vcl_alpha)
    extra = {
        "min_data_in_leaf": spec["min_data_in_leaf"],
        "learning_rate": spec["learning_rate"],
        "feature_fraction": spec["feature_fraction"],
    }
    params = tm._lgb_params(num_leaves=spec["num_leaves"], seed=tm.SEED, extra=extra)
    X, y = tm.split_xy(train, cols)
    w = tm._weights(train)
    folds = manifest_group_folds(train)
    fold, tr, _va = folds[-1]
    fit_rows = training_rows_for_mix(train, tr, mix, alpha)
    prefix, tail, use_es = inner_early_stop_indices(train, fit_rows)
    if len(prefix) == 0:
        raise ValueError("last-fold inner prefix is empty")
    if not use_es or len(tail) == 0:
        booster = tm._fit_booster(
            params,
            X.iloc[prefix],
            y[prefix],
            w[prefix],
            num_boost_round=INNER_ES_NO_TAIL_ROUNDS,
            early_stopping_rounds=None,
        )
        best_iter = INNER_ES_NO_TAIL_ROUNDS
        eval_idx = tail if len(tail) else prefix
        pred = booster.predict(X.iloc[eval_idx], num_iteration=best_iter)
        body = train.iloc[eval_idx]
    else:
        booster = tm._fit_booster(
            params,
            X.iloc[prefix],
            y[prefix],
            w[prefix],
            X_va=X.iloc[tail],
            y_va=y[tail],
            w_va=w[tail],
            num_boost_round=INNER_ES_MAX_ROUNDS,
            early_stopping_rounds=INNER_ES_PATIENCE,
        )
        best_iter = int(booster.best_iteration or 1)
        pred = booster.predict(X.iloc[tail], num_iteration=best_iter)
        body = train.iloc[tail]
        eval_idx = tail
    return {
        "fold": int(fold),
        "best_iter": int(best_iter),
        "n_prefix": int(len(prefix)),
        "n_tail": int(len(eval_idx)),
        "weighted_brier": weighted_brier(body, pred),
        "round_macro_brier": round_macro_brier(body, pred),
        "spec": spec,
        "seed": int(tm.SEED),
    }


def cv_lgbm_seed_mean(
    train: pd.DataFrame,
    cols: list[str],
    *,
    spec: dict,
    name: str,
    mix: str,
    vcl_alpha: float,
    tm: Any,
    seeds: tuple[int, ...] = ENHANCED_SEEDS,
) -> dict:
    extra = {
        "min_data_in_leaf": spec.get("min_data_in_leaf"),
        "learning_rate": spec.get("learning_rate"),
        "feature_fraction": spec.get("feature_fraction"),
    }
    extra = {k: v for k, v in extra.items() if v is not None}
    raws: list[np.ndarray] = []
    seed_briers: dict[str, float] = {}
    last = None
    for seed in seeds:
        bundle = tm.cv_lgbm(
            train,
            cols,
            num_leaves=int(spec["num_leaves"]),
            name=f"{name}_s{seed}",
            mix=mix,
            vcl_alpha=vcl_alpha,
            seed=int(seed),
            extra_params=extra or None,
        )
        raws.append(np.asarray(bundle["oof"], dtype=float))
        seed_briers[str(seed)] = float(bundle["nested_selection_brier"])
        last = bundle
        print(f"{name} seed {seed} nested VCT brier {bundle['nested_selection_brier']:.6f}", flush=True)
    mean_raw = np.mean(np.stack(raws, axis=0), axis=0)
    nested = nested_calibrate(train, mean_raw)
    chosen_calibrator = str(nested["chosen"])
    oof_cal = nested["nested_pred"][chosen_calibrator]
    last = last or {}
    vct = infer_tier(train).to_numpy() == "VCT"
    deploy_mask = np.isfinite(mean_raw) & vct
    cal = fit_production_calibrator(
        chosen_calibrator,
        mean_raw[deploy_mask],
        train["y"].to_numpy(dtype=float)[deploy_mask],
        train["planted"].to_numpy(dtype=int)[deploy_mask],
        tm._weights(train)[deploy_mask],
    )
    # The final serving ensemble must not be the last outer-CV seed/fold.
    # Refit all three seeds on all development rows after each seed selected
    # its own internal chronological early-stopping iteration.
    final_boosters, final_iters = tm.refit_final_seed_ensemble(
        train,
        cols,
        num_leaves=int(spec["num_leaves"]),
        mix=mix,
        vcl_alpha=vcl_alpha,
        seeds=tuple(int(seed) for seed in seeds),
        extra_params=extra or None,
    )
    return {
        "name": name,
        "cols": cols,
        "boosters": final_boosters,
        "cal": cal,
        "iso": cal,
        "calibrator": chosen_calibrator,
        "oof": mean_raw,
        "oof_seeds": raws,
        "oof_cal": oof_cal,
        "oof_mask": np.isfinite(mean_raw),
        "selection_mask": nested["selection_mask"],
        "nested_selection_brier": nested["selection_brier"],
        "nested_scores": nested["nested_scores"],
        "best_iters": final_iters,
        "map_categories": last.get("map_categories"),
        "cat_categories": last.get("cat_categories"),
        "mix": last.get("mix"),
        "vcl_alpha": last.get("vcl_alpha"),
        "mix_label": last.get("mix_label"),
        "seed_briers": seed_briers,
        "seeds": list(seeds),
        "spec": spec,
        "lgb_params": last.get("lgb_params"),
    }


def run_enhanced(train: pd.DataFrame, split_info: dict, l3_cols: list[str], n_locked: int, *, tm: Any) -> dict:
    """Train the frozen enhanced candidate on the repaired Phase 1 dataset."""
    work = apply_mix(train, ENHANCED_MIX, ENHANCED_ALPHA)
    input_sha = tm.training_input_sha256(work)
    if not HONEST_BASELINE_PATH.exists():
        raise SystemExit("fixed reference OOF missing; run train.py --stage fixed-reference first")
    reference = json.loads(HONEST_BASELINE_PATH.read_text(encoding="utf-8"))
    if reference.get("input_sha256") != input_sha:
        raise SystemExit(
            "fixed reference OOF does not match the current snapshots; "
            "run train.py --stage fixed-reference first"
        )
    reference_path = Path((reference.get("oof") or {}).get("l3") or (OOF_DIR / "l3.parquet"))
    if not reference_path.is_file():
        raise SystemExit(f"fixed reference L3 OOF missing at {reference_path}")
    reference_brier = float((reference.get("l3") or {}).get("nested_selection_brier"))
    reference_raw = _align_col_from_parquet(work, reference_path, "raw_p")
    reference_nested = _align_col_from_parquet(work, reference_path, "nested_calibrated_p")
    reference_cal = nested_calibrate(work, reference_raw)
    if int(np.isfinite(reference_nested).sum()) < int(
        np.isfinite(reference_cal["nested_pred"][reference_cal["chosen"]]).sum() * 0.5
    ):
        reference_nested = reference_cal["nested_pred"][reference_cal["chosen"]]

    cols = enhanced_cols(l3_cols, ())
    bundle = cv_lgbm_seed_mean(
        work,
        cols,
        spec=FROZEN_L3PLUS_SPEC,
        name="enhanced",
        mix=ENHANCED_MIX,
        vcl_alpha=ENHANCED_ALPHA,
        tm=tm,
        seeds=ENHANCED_SEEDS,
    )
    bundle["input_sha256"] = input_sha
    deploy = tm._deploy_from_bundle(work, bundle)
    oof_path = OOF_DIR / "enhanced.parquet"
    tm.persist_oof_npz(
        OOF_DIR / "enhanced.npz",
        raw=bundle["oof"],
        nested=bundle["oof_cal"],
        selection_mask=bundle["selection_mask"],
        deploy=deploy,
    )
    tm.persist_oof_parquet(
        oof_path,
        work,
        bundle["oof"],
        nested_p=bundle["oof_cal"],
        deploy_p=deploy,
    )
    tm.dump_booster_bundle(MODELS_DIR / "enhanced.pkl", bundle)
    shared = np.asarray(bundle["selection_mask"], dtype=bool) & np.asarray(
        reference_cal["selection_mask"], dtype=bool
    )
    shared &= np.isfinite(bundle["oof_cal"]) & np.isfinite(reference_nested)
    bootstrap = development_paired_bootstrap(work, bundle["oof_cal"], reference_nested, shared)
    metrics = {
        "stage": "enhanced",
        "input_sha256": input_sha,
        "mix": FROZEN_MIX_LABEL,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "kept_groups": [],
        "kept_columns": cols,
        "reference_l3_nested_vct_brier": reference_brier,
        "nested_vct_brier": float(bundle["nested_selection_brier"]),
        "brier_vs_reference_l3": float(bundle["nested_selection_brier"] - reference_brier),
        "bootstrap_vs_reference_l3": bootstrap,
        "chosen_spec": dict(FROZEN_L3PLUS_SPEC),
        "seed_briers": bundle.get("seed_briers"),
        "seeds": bundle.get("seeds"),
        "oof": str(oof_path),
        "model": str(MODELS_DIR / "enhanced.pkl"),
        "selection_rule": (
            "nested calibration selection over raw, beta, blend_beta_0.5 after three-seed raw mean; "
            "VCT round-macro Brier on folds 2-5"
        ),
        "metrics": tm._lgbm_metrics_block(work, bundle),
    }
    tm._write_json(ENHANCED_METRICS_PATH, metrics)
    tm._write_json(OUT_DIR / "metrics.json", metrics)
    return metrics


def run_enhanced_search(train: pd.DataFrame, split_info: dict, l3_cols: list[str], n_locked: int, *, tm: Any) -> dict:
    missing = [c for c in slot_increment_cols() if c not in train.columns]
    if missing:
        raise SystemExit(
            f"parquet missing {len(missing)} slot-increment columns "
            f"(e.g. {missing[:6]}); rebuild with python -m lightgbm build-dataset"
        )
    mix, alpha = ENHANCED_MIX, ENHANCED_ALPHA
    work = apply_mix(train, mix, alpha)
    input_sha = tm.training_input_sha256(work)
    honest: dict = {}
    if HONEST_BASELINE_PATH.exists():
        honest = json.loads(HONEST_BASELINE_PATH.read_text(encoding="utf-8"))
    if honest.get("input_sha256") != input_sha:
        raise SystemExit(
            "fixed reference OOF does not match the current snapshots; "
            "run train.py --stage fixed-reference first"
        )
    l3_brier = float(
        ((honest.get("l3") or {}).get("nested_selection_brier"))
        or ((honest.get("tree_family_nested_vct") or {}).get("l1l2l3"))
        or HONEST_L3_NESTED_VCT_BRIER
    )
    l3_path = Path((honest.get("oof") or {}).get("l3") or (OOF_DIR / "l3.parquet"))
    if not l3_path.exists():
        raise SystemExit(f"honest L3 OOF missing at {l3_path}")
    l3_nested = _align_col_from_parquet(work, l3_path, "nested_calibrated_p")
    l3_raw = _align_col_from_parquet(work, l3_path, "raw_p")
    l3_nested_cv = nested_calibrate(work, l3_raw)
    if int(np.isfinite(l3_nested).sum()) < int(np.isfinite(l3_nested_cv["nested_pred"][l3_nested_cv["chosen"]]).sum() * 0.5):
        l3_nested = l3_nested_cv["nested_pred"][l3_nested_cv["chosen"]]
    l3_sel = l3_nested_cv["selection_mask"]
    print(
        f"enhanced mix {FROZEN_MIX_LABEL} vs honest L3 nested VCT {l3_brier:.5f} "
        f"(protocol {HONEST_L3_NESTED_VCT_BRIER:.5f})",
        flush=True,
    )

    default_spec = {
        "num_leaves": 63,
        "min_data_in_leaf": int(tm.LGB_PARAMS["min_data_in_leaf"]),
        "learning_rate": float(tm.LGB_PARAMS["learning_rate"]),
        "feature_fraction": float(tm.LGB_PARAMS["feature_fraction"]),
    }
    ablation_payload: dict = {
        "status": "in_progress",
        "input_sha256": input_sha,
        "mix": FROZEN_MIX_LABEL,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "baseline": {
            "name": "honest_l3",
            "nested_vct_brier": l3_brier,
            "oof": str(l3_path),
            "protocol_brier": HONEST_L3_NESTED_VCT_BRIER,
        },
        "keep_rule": (
            "nested VCT Brier must drop, and 开发期配对 bootstrap mean(new-old) < 0; "
            "95% CI containing 0 → drop (parsimony)"
        ),
        "bootstrap_label": BOOTSTRAP_LABEL,
        "groups": {},
        "kept": [],
    }
    reuse_ablation = False
    if ENHANCED_ABLATION_PATH.exists() and ENHANCED_ABLATION_PATH.stat().st_size:
        try:
            prior = json.loads(ENHANCED_ABLATION_PATH.read_text(encoding="utf-8"))
            if prior.get("input_sha256") == input_sha and isinstance(prior.get("groups"), dict):
                ablation_payload["groups"] = prior["groups"]
                ablation_payload["kept"] = list(prior.get("kept") or [])
                reuse_ablation = True
        except json.JSONDecodeError:
            pass

    current_groups = list(ablation_payload["kept"])
    current_nested = l3_nested
    current_sel = l3_sel
    current_brier = l3_brier
    if current_groups:
        last_tag = "_".join(current_groups)
        last_npz = OOF_DIR / f"enhanced_ablation_{last_tag}.npz"
        last_name = current_groups[-1]
        last_meta = ablation_payload["groups"].get(last_name) or {}
        if (
            reuse_ablation
            and last_npz.exists()
            and last_meta.get("input_sha256") == input_sha
            and last_meta.get("nested_vct_brier") is not None
        ):
            data = np.load(last_npz)
            current_nested = data["nested"]
            current_sel = np.asarray(data["selection_mask"], dtype=bool)
            current_brier = float(last_meta["nested_vct_brier"])

    for group in SLOT_GROUP_ORDER:
        trial_groups = current_groups + [group]
        tag = "_".join(trial_groups)
        npz_path = OOF_DIR / f"enhanced_ablation_{tag}.npz"
        parquet_path = OOF_DIR / f"enhanced_ablation_{tag}.parquet"
        pkl_path = MODELS_DIR / f"enhanced_ablation_{tag}.pkl"
        prior_g = ablation_payload["groups"].get(group) or {}
        reusable = (
            reuse_ablation
            and prior_g.get("input_sha256") == input_sha
            and prior_g.get("nested_vct_brier") is not None
            and npz_path.exists()
            and list(prior_g.get("added_to") or []) == current_groups
        )
        if reusable:
            data = np.load(npz_path)
            new_nested = data["nested"]
            new_sel = np.asarray(data["selection_mask"], dtype=bool)
            new_brier = float(prior_g["nested_vct_brier"])
            print(f"ablation +{group} reuse nested VCT {new_brier:.6f}", flush=True)
        else:
            cols = enhanced_cols(l3_cols, trial_groups)
            print(
                f"=== ablation add {group} on {current_groups or ['l3']} cols={len(cols)} ===",
                flush=True,
            )
            bundle = tm.cv_lgbm(
                work,
                cols,
                num_leaves=default_spec["num_leaves"],
                name=f"enhanced_{tag}",
                mix=mix,
                vcl_alpha=alpha,
                seed=tm.SEED,
                extra_params={
                    "min_data_in_leaf": default_spec["min_data_in_leaf"],
                    "learning_rate": default_spec["learning_rate"],
                    "feature_fraction": default_spec["feature_fraction"],
                },
            )
            tm.dump_booster_bundle(pkl_path, bundle)
            deploy = tm._deploy_from_bundle(work, bundle)
            tm.persist_oof_npz(
                npz_path,
                raw=bundle["oof"],
                nested=bundle["oof_cal"],
                selection_mask=bundle["selection_mask"],
                deploy=deploy,
            )
            tm.persist_oof_parquet(
                parquet_path,
                work,
                bundle["oof"],
                nested_p=bundle["oof_cal"],
                deploy_p=deploy,
            )
            new_nested = bundle["oof_cal"]
            new_sel = bundle["selection_mask"]
            new_brier = float(bundle["nested_selection_brier"])
        shared = np.asarray(current_sel, dtype=bool) & np.asarray(new_sel, dtype=bool)
        shared &= np.isfinite(current_nested) & np.isfinite(new_nested)
        boot = development_paired_bootstrap(work, new_nested, current_nested, shared)
        kept = keep_feature_group(old_brier=current_brier, new_brier=new_brier, bootstrap=boot)
        ablation_payload["groups"][group] = {
            "input_sha256": input_sha,
            "added_to": list(current_groups),
            "trial_groups": trial_groups,
            "nested_vct_brier": new_brier,
            "baseline_brier": current_brier,
            "brier_drop": float(current_brier - new_brier),
            "kept": kept,
            "bootstrap": boot,
            "oof_npz": str(npz_path),
            "oof_parquet": str(parquet_path),
        }
        print(
            f"ablation +{group} brier {new_brier:.6f} vs {current_brier:.6f} "
            f"drop={current_brier - new_brier:.6f} keep={kept} "
            f"boot_mean={boot['mean_diff']:.6f} ci=({boot['ci95_lo']:.6f},{boot['ci95_hi']:.6f})",
            flush=True,
        )
        if kept:
            current_groups = trial_groups
            current_nested = new_nested
            current_sel = new_sel
            current_brier = new_brier
        ablation_payload["kept"] = list(current_groups)
        tm._write_json(ENHANCED_ABLATION_PATH, ablation_payload)

    ablation_payload["status"] = "complete"
    ablation_payload["kept"] = list(current_groups)
    tm._write_json(ENHANCED_ABLATION_PATH, ablation_payload)
    kept_cols = enhanced_cols(l3_cols, current_groups)
    print(f"kept groups {current_groups} cols={len(kept_cols)}", flush=True)

    search_payload: dict = {
        "status": "in_progress",
        "input_sha256": input_sha,
        "mix": FROZEN_MIX_LABEL,
        "kept_groups": list(current_groups),
        "scope": "last outer fold inner ES tail only; outer val never scored",
        "grid_n": 0,
        "runs": {},
        "top3": [],
    }
    reuse_search = False
    if ENHANCED_SEARCH_PATH.exists() and ENHANCED_SEARCH_PATH.stat().st_size:
        try:
            prior_s = json.loads(ENHANCED_SEARCH_PATH.read_text(encoding="utf-8"))
            if (
                prior_s.get("input_sha256") == input_sha
                and prior_s.get("kept_groups") == current_groups
                and isinstance(prior_s.get("runs"), dict)
            ):
                search_payload["runs"] = prior_s["runs"]
                reuse_search = True
        except json.JSONDecodeError:
            pass
    grid = _coarse_grid()
    search_payload["grid_n"] = len(grid)
    for spec in grid:
        key = _param_spec_key(spec)
        if key in search_payload["runs"] and search_payload["runs"][key].get("weighted_brier") is not None:
            print(f"search {key} reuse {search_payload['runs'][key]['weighted_brier']:.6f}", flush=True)
            continue
        print(f"=== last-fold inner-tail search {key} ===", flush=True)
        scored = score_last_fold_inner_tail(work, kept_cols, spec=spec, mix=mix, vcl_alpha=alpha, tm=tm)
        search_payload["runs"][key] = scored
        tm._write_json(ENHANCED_SEARCH_PATH, search_payload)
        print(
            f"search {key} tail weighted {scored['weighted_brier']:.6f} "
            f"round_macro {scored['round_macro_brier']:.6f} best_iter={scored['best_iter']}",
            flush=True,
        )

    ranked = sorted(
        search_payload["runs"].values(),
        key=lambda r: (float(r["weighted_brier"]), int(r["spec"]["num_leaves"])),
    )
    top3 = ranked[:3]
    search_payload["top3"] = [_param_spec_key(r["spec"]) for r in top3]
    search_payload["status"] = "top3_selected"
    tm._write_json(ENHANCED_SEARCH_PATH, search_payload)

    full_rows: list[dict] = []
    winner: dict | None = None
    win_bundle = None
    if isinstance(search_payload.get("full_fold"), list):
        # keep going; reuse per-key npz below
        pass
    for spec_run in top3:
        spec = spec_run["spec"]
        key = _param_spec_key(spec)
        npz_path = OOF_DIR / f"enhanced_search_{key}.npz"
        parquet_path = OOF_DIR / f"enhanced_search_{key}.parquet"
        pkl_path = MODELS_DIR / f"enhanced_{key}.pkl"
        if reuse_search and npz_path.exists() and parquet_path.exists():
            data = np.load(npz_path)
            raw = np.asarray(data["raw"], dtype=float)
            nested = nested_calibrate(work, raw)
            oof_cal = data["nested"] if "nested" in data.files else nested["nested_pred"][nested["chosen"]]
            sel = (
                np.asarray(data["selection_mask"], dtype=bool)
                if "selection_mask" in data.files
                else nested["selection_mask"]
            )
            bundle = {
                "name": f"enhanced_{key}",
                "cols": kept_cols,
                "boosters": None,
                "cal": None,
                "iso": None,
                "calibrator": nested["chosen"],
                "oof": raw,
                "oof_cal": oof_cal,
                "oof_mask": np.isfinite(raw),
                "selection_mask": sel,
                "nested_selection_brier": float(nested["selection_brier"]),
                "nested_scores": nested["nested_scores"],
                "mix": mix,
                "vcl_alpha": alpha,
                "mix_label": FROZEN_MIX_LABEL,
                "spec": spec,
            }
            if pkl_path.exists():
                loaded = tm.load_booster_bundle(pkl_path)
                bundle.update({k: loaded[k] for k in loaded if k not in {"oof", "oof_cal", "selection_mask"}})
                bundle["oof"] = raw
                bundle["oof_cal"] = oof_cal
                bundle["selection_mask"] = sel
                bundle["nested_selection_brier"] = float(nested["selection_brier"])
                bundle["nested_scores"] = nested["nested_scores"]
            print(f"full {key} reuse nested VCT {bundle['nested_selection_brier']:.6f}", flush=True)
        else:
            print(f"=== full 5-fold 3-seed {key} ===", flush=True)
            bundle = cv_lgbm_seed_mean(
                work,
                kept_cols,
                spec=spec,
                name=f"enhanced_{key}",
                mix=mix,
                vcl_alpha=alpha,
                tm=tm,
                seeds=ENHANCED_SEEDS,
            )
            deploy = tm._deploy_from_bundle(work, bundle)
            tm.persist_oof_npz(
                npz_path,
                raw=bundle["oof"],
                nested=bundle["oof_cal"],
                selection_mask=bundle["selection_mask"],
                deploy=deploy,
            )
            tm.persist_oof_parquet(
                parquet_path,
                work,
                bundle["oof"],
                nested_p=bundle["oof_cal"],
                deploy_p=deploy,
            )
            if bundle.get("boosters"):
                tm.dump_booster_bundle(pkl_path, bundle)
        row = {
            "key": key,
            "spec": spec,
            "nested_vct_brier": float(bundle["nested_selection_brier"]),
            "seed_briers": bundle.get("seed_briers"),
            "oof_npz": str(npz_path),
            "oof_parquet": str(parquet_path),
        }
        full_rows.append(row)
        if winner is None or row["nested_vct_brier"] < winner["nested_vct_brier"]:
            winner = row
            win_bundle = bundle
        print(f"full {key} nested VCT {row['nested_vct_brier']:.6f}", flush=True)

    if winner is None or win_bundle is None:
        raise SystemExit("enhanced search produced no full-fold candidate")
    search_payload["full_fold"] = full_rows
    search_payload["chosen"] = winner["key"]
    search_payload["status"] = "complete"
    tm._write_json(ENHANCED_SEARCH_PATH, search_payload)

    deploy = tm._deploy_from_bundle(work, win_bundle)
    oof_parquet = OOF_DIR / "enhanced.parquet"
    tm.persist_oof_npz(
        OOF_DIR / "enhanced.npz",
        raw=win_bundle["oof"],
        nested=win_bundle["oof_cal"],
        selection_mask=win_bundle["selection_mask"],
        deploy=deploy,
    )
    tm.persist_oof_parquet(
        oof_parquet,
        work,
        win_bundle["oof"],
        nested_p=win_bundle["oof_cal"],
        deploy_p=deploy,
    )
    if win_bundle.get("boosters"):
        tm.dump_booster_bundle(MODELS_DIR / "enhanced.pkl", win_bundle)
    shared = np.asarray(win_bundle["selection_mask"], dtype=bool) & np.asarray(l3_sel, dtype=bool)
    shared &= np.isfinite(win_bundle["oof_cal"]) & np.isfinite(l3_nested)
    vs_l3 = development_paired_bootstrap(work, win_bundle["oof_cal"], l3_nested, shared)
    metrics = {
        "stage": "enhanced",
        "input_sha256": input_sha,
        "mix": FROZEN_MIX_LABEL,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "kept_groups": list(current_groups),
        "kept_columns": kept_cols,
        "honest_l3_nested_vct_brier": l3_brier,
        "honest_l3_protocol_brier": HONEST_L3_NESTED_VCT_BRIER,
        "nested_vct_brier": float(win_bundle["nested_selection_brier"]),
        "brier_vs_honest_l3": float(win_bundle["nested_selection_brier"] - l3_brier),
        "bootstrap_vs_honest_l3": vs_l3,
        "chosen_spec": winner["spec"],
        "search_top3": full_rows,
        "ablation": str(ENHANCED_ABLATION_PATH),
        "search": str(ENHANCED_SEARCH_PATH),
        "oof": str(oof_parquet),
        "fusion_blocker": (
            "fusion needs TCN/GRU OOF on the same (map_id, round_num, t) is_main_eval grid; "
            "do not fit production fusion until sequence OOF is aligned"
        ),
        "selection_rule": (
            "nested beta, fold 2-5, tier==VCT, round-macro Brier; "
            "OOF is arithmetic mean of seeds {0,1,2} then nested beta"
        ),
        "metrics": tm._lgbm_metrics_block(work, win_bundle),
    }
    tm._write_json(ENHANCED_METRICS_PATH, metrics)
    tm._write_json(OUT_DIR / "metrics.json", metrics)
    print(
        json.dumps(
            tm._jsonable(
                {
                    "kept_groups": current_groups,
                    "nested_vct_brier": metrics["nested_vct_brier"],
                    "honest_l3": l3_brier,
                    "oof": str(oof_parquet),
                    "schema": FEATURE_SCHEMA_VERSION,
                    "spec": winner["spec"],
                }
            ),
            indent=2,
        ),
        flush=True,
    )
    return metrics


def run_l3plus(train: pd.DataFrame, split_info: dict, l3_cols: list[str], n_locked: int, *, tm: Any) -> dict:
    """Frozen-spec L3 + cheap extras. Does not write enhanced.pkl / search / ablation."""
    missing = [c for c in L3PLUS_EXTRA if c not in train.columns]
    if missing:
        raise SystemExit(
            f"parquet missing L3+ columns {missing}; rebuild with python -m lightgbm build-dataset"
        )
    mix, alpha = ENHANCED_MIX, ENHANCED_ALPHA
    work = apply_mix(train, mix, alpha)
    input_sha = tm.training_input_sha256(work)
    cols = l3plus_cols(l3_cols)
    enh_path = OOF_DIR / "enhanced.parquet"
    if not enh_path.exists():
        raise SystemExit(f"enhanced OOF missing at {enh_path}")
    enh_metrics: dict = {}
    if ENHANCED_METRICS_PATH.exists():
        enh_metrics = json.loads(ENHANCED_METRICS_PATH.read_text(encoding="utf-8"))
    if enh_metrics.get("input_sha256") != input_sha:
        raise SystemExit(
            "enhanced OOF does not match the current snapshots; run train.py --stage enhanced first"
        )
    enh_brier = float(enh_metrics.get("nested_vct_brier") or ENHANCED_NESTED_VCT_BRIER)
    enh_nested = _align_col_from_parquet(work, enh_path, "nested_calibrated_p")
    enh_raw = _align_col_from_parquet(work, enh_path, "raw_p")
    enh_nested_cv = nested_calibrate(work, enh_raw)
    if int(np.isfinite(enh_nested).sum()) < int(
        np.isfinite(enh_nested_cv["nested_pred"][enh_nested_cv["chosen"]]).sum() * 0.5
    ):
        enh_nested = enh_nested_cv["nested_pred"][enh_nested_cv["chosen"]]
    enh_sel = enh_nested_cv["selection_mask"]
    print(
        f"l3plus mix {FROZEN_MIX_LABEL} spec {FROZEN_L3PLUS_SPEC} cols={len(cols)} "
        f"vs enhanced nested VCT {enh_brier:.5f} (protocol {ENHANCED_NESTED_VCT_BRIER:.5f})",
        flush=True,
    )
    bundle = cv_lgbm_seed_mean(
        work,
        cols,
        spec=FROZEN_L3PLUS_SPEC,
        name="l3plus",
        mix=mix,
        vcl_alpha=alpha,
        tm=tm,
        seeds=ENHANCED_SEEDS,
    )
    bundle["input_sha256"] = input_sha
    deploy = tm._deploy_from_bundle(work, bundle)
    oof_parquet = OOF_DIR / "l3plus.parquet"
    tm.persist_oof_parquet(
        oof_parquet,
        work,
        bundle["oof"],
        nested_p=bundle["oof_cal"],
        deploy_p=deploy,
    )
    model_path = MODELS_DIR / "l3plus.pkl"
    if bundle.get("boosters"):
        tm.dump_booster_bundle(model_path, bundle)
    shared = np.asarray(bundle["selection_mask"], dtype=bool) & np.asarray(enh_sel, dtype=bool)
    shared &= np.isfinite(bundle["oof_cal"]) & np.isfinite(enh_nested)
    vs_enh = development_paired_bootstrap(work, bundle["oof_cal"], enh_nested, shared)
    new_brier = float(bundle["nested_selection_brier"])
    kept = keep_feature_group(old_brier=enh_brier, new_brier=new_brier, bootstrap=vs_enh)
    metrics = {
        "stage": "l3plus",
        "input_sha256": input_sha,
        "mix": FROZEN_MIX_LABEL,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "extra_columns": list(L3PLUS_EXTRA),
        "kept_columns": cols,
        "enhanced_nested_vct_brier": enh_brier,
        "enhanced_protocol_brier": ENHANCED_NESTED_VCT_BRIER,
        "nested_vct_brier": new_brier,
        "brier_vs_enhanced": float(new_brier - enh_brier),
        "bootstrap_vs_enhanced": vs_enh,
        "kept": kept,
        "keep_rule": (
            "nested VCT Brier must drop, and 开发期配对 bootstrap mean(new-old) < 0; "
            "95% CI containing 0 → drop (parsimony)"
        ),
        "bootstrap_label": BOOTSTRAP_LABEL,
        "chosen_spec": dict(FROZEN_L3PLUS_SPEC),
        "seed_briers": bundle.get("seed_briers"),
        "seeds": bundle.get("seeds"),
        "selection_rule": (
            "nested beta, fold 2-5, tier==VCT, round-macro Brier; "
            "OOF is arithmetic mean of seeds {0,1,2} then nested beta"
        ),
        "oof": str(oof_parquet),
        "model": str(model_path),
        "metrics": tm._lgbm_metrics_block(work, bundle),
    }
    tm._write_json(L3PLUS_METRICS_PATH, metrics)
    print(
        json.dumps(
            tm._jsonable(
                {
                    "nested_vct_brier": new_brier,
                    "enhanced": enh_brier,
                    "brier_vs_enhanced": metrics["brier_vs_enhanced"],
                    "bootstrap_mean_diff": vs_enh.get("mean_diff"),
                    "ci95": [vs_enh.get("ci95_lo"), vs_enh.get("ci95_hi")],
                    "ci_contains_0": vs_enh.get("ci_contains_0"),
                    "kept": kept,
                    "oof": str(oof_parquet),
                    "model": str(model_path),
                    "schema": FEATURE_SCHEMA_VERSION,
                    "spec": FROZEN_L3PLUS_SPEC,
                }
            ),
            indent=2,
        ),
        flush=True,
    )
    return metrics


def run_scoreplus(train: pd.DataFrame, split_info: dict, l3_cols: list[str], n_locked: int, *, tm: Any) -> dict:
    """L3+ plus score_diff / OT / match-point. Does not write enhanced.pkl / l3plus.pkl."""
    missing = [c for c in ("score_atk", "score_def", "round_num") if c not in train.columns]
    if missing:
        raise SystemExit(f"parquet missing scoreplus source columns {missing}")
    mix, alpha = ENHANCED_MIX, ENHANCED_ALPHA
    work = attach_scoreplus(apply_mix(train, mix, alpha))
    cols = scoreplus_cols(l3_cols)
    bundle = _fit_frozen_l3plus_family(work, cols, name="scoreplus", tm=tm)
    return _persist_frozen_vs_l3plus(
        work,
        bundle,
        name="scoreplus",
        split_info=split_info,
        n_locked=n_locked,
        extra_columns=list(SCOREPLUS_EXTRA),
        cols=cols,
        metrics_path=SCOREPLUS_METRICS_PATH,
        tm=tm,
    )


def run_team_prior(train: pd.DataFrame, split_info: dict, l3_cols: list[str], n_locked: int, *, tm: Any) -> dict:
    """L3+ plus catalog org categoricals. Join at train time; do not write snapshots.parquet."""
    if "attacker" not in train.columns or "map_id" not in train.columns:
        raise SystemExit("parquet missing map_id/attacker for team_prior join")
    mix, alpha = ENHANCED_MIX, ENHANCED_ALPHA
    mixed = apply_mix(train, mix, alpha)
    manifest = split_info.get("split_manifest")
    manifest_payload = None
    if isinstance(manifest, dict):
        manifest_payload = manifest
    else:
        from columns import SPLIT_MANIFEST

        if SPLIT_MANIFEST.exists():
            manifest_payload = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    work, pool, mapping = attach_team_priors(mixed, manifest=manifest_payload)
    cols = team_prior_cols(l3_cols)
    bundle = _fit_frozen_l3plus_family(work, cols, name="team_prior", tm=tm)
    return _persist_frozen_vs_l3plus(
        work,
        bundle,
        name="team_prior",
        split_info=split_info,
        n_locked=n_locked,
        extra_columns=list(TEAM_PRIOR_COLS),
        cols=cols,
        metrics_path=TEAM_PRIOR_METRICS_PATH,
        extra_metrics={
            "team_pool": pool,
            "team_ids": mapping,
            "team_unk_id": 1,
            "n_teams": int(len(pool)),
            "vocab": "frozen on development rows in this train frame; unseen -> UNK",
        },
        tm=tm,
    )


def run_pid_slots(train: pd.DataFrame, split_info: dict, l3_cols: list[str], n_locked: int, *, tm: Any) -> dict:
    """L3+ plus 10 slot pid categoricals. Agents stay. Does not write enhanced.pkl / l3plus.pkl."""
    missing = [c for c in PID_ID_COLS if c not in train.columns]
    if missing:
        raise SystemExit(
            f"missing pid_id columns {missing}; rebuild snapshots (schema 4) then train pid-slots"
        )
    mix, alpha = ENHANCED_MIX, ENHANCED_ALPHA
    work = apply_mix(train, mix, alpha)
    cols = pid_slots_cols(l3_cols)
    agent_cols = [c for c in cols if "_alive_id_" in c]
    if not agent_cols:
        raise SystemExit("pid_slots must keep agent alive_id columns; none found in spec")
    bundle = _fit_frozen_l3plus_family(work, cols, name="pid_slots", tm=tm)
    pid_pool = list(split_info.get("pid_pool") or [])
    return _persist_frozen_vs_l3plus(
        work,
        bundle,
        name="pid_slots",
        split_info=split_info,
        n_locked=n_locked,
        extra_columns=list(PID_ID_COLS),
        cols=cols,
        metrics_path=PID_SLOTS_METRICS_PATH,
        extra_metrics={
            "pid_pool": pid_pool,
            "pid_ids": split_info.get("pid_ids"),
            "pid_unk_id": 1,
            "pid_pad_id": 0,
            "n_pids": int(len(pid_pool)),
            "agent_slots_kept": True,
            "agent_columns": agent_cols,
            "vocab": "frozen on development series; unseen playerId -> UNK; empty slot -> PAD",
        },
        tm=tm,
    )
