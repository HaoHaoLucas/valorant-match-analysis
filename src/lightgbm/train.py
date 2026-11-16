"""Train baselines + LightGBM win-probability models.

Model selection uses frozen date-atomic manifest folds plus inner-date early stopping.
dev_future / locked_report_only / holdout are excluded from fit, CV, lookup, calib, and _sel.

Run:
  python src/lightgbm/train.py --stage mix
  python src/lightgbm/train.py --stage honest-baseline
  python src/lightgbm/train.py --stage one --mix vct --models l3
  python src/lightgbm/train.py --stage enhanced
    python src/lightgbm/train.py --stage l3plus
  python src/lightgbm/train.py --stage scoreplus
  python src/lightgbm/train.py --stage team-prior
  python src/lightgbm/train.py --stage pid-slots
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
ROOT = HERE.parents[1]


def _import_pip_lightgbm():
    """Load the pip lightgbm package, not this folder."""
    import importlib

    src_res = SRC.resolve()
    here_res = HERE.resolve()
    cleaned = []
    for item in sys.path:
        try:
            resolved = Path(item).resolve()
        except OSError:
            cleaned.append(item)
            continue
        if resolved in {src_res, here_res}:
            continue
        cleaned.append(item)
    sys.path[:] = cleaned
    sys.modules.pop("lightgbm", None)
    return importlib.import_module("lightgbm")


lgb = _import_pip_lightgbm()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from baselines import constant_rate, lookup_table, predict_lookup
from calibrate import DEV_CALIBRATOR, fit_production_calibrator, nested_calibrate, predict_calibrator
from columns import (
    AGENT_POOL_PATH,
    ENHANCED_ABLATION_PATH,
    ENHANCED_METRICS_PATH,
    ENHANCED_SEARCH_PATH,
    FEATURE_SCHEMA_VERSION,
    HONEST_BASELINE_PATH,
    HONEST_L3_NESTED_VCT_BRIER,
    L1,
    MIX_COMPARISON_PATH,
    MODELS_DIR,
    OOF_DIR,
    OUT_DIR,
    PARQUET,
    PID_POOL_PATH,
    PLOTS_DIR,
    SPLIT_MANIFEST,
    SLOT_GROUP_ORDER,
    WEAPON_POOL_PATH,
    enhanced_cols,
    l1l2_cols,
    l3_with_agents,
    resolve_parquet,
    slot_increment_cols,
)
from map_meta import META_PATH, attach_time_and_agents
from metrics import (
    BOOTSTRAP_LABEL,
    choose_mix_winner,
    development_paired_bootstrap,
    keep_feature_group,
    round_macro_brier,
    score_pack,
    weighted_brier,
)
from splits import (
    INNER_ES_MAX_ROUNDS,
    INNER_ES_NO_TAIL_ROUNDS,
    INNER_ES_PATIENCE,
    MIX_SIMPLICITY_ORDER,
    apply_mix,
    development_only,
    infer_tier,
    inner_early_stop_indices,
    manifest_group_folds,
    mix_candidates,
    mix_label,
    resolve_mix,
    training_rows_for_mix,
)

SEED = 42
LGB_PARAMS = {
    "objective": "binary",
    "metric": "None",
    "learning_rate": 0.05,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "min_data_in_leaf": 200,
    "verbose": -1,
    "seed": SEED,
}


def load_main(
    *,
    create_manifest: bool = False,
    rebuild_manifest: bool = False,
    rebuild_vocab: bool = False,
) -> tuple[pd.DataFrame, dict]:
    src = resolve_parquet()
    print(f"loading parquet {src}", flush=True)
    frame = pd.read_parquet(src)
    needed = ["is_main_eval", "sample_kind", "train_weight"]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise SystemExit(f"parquet missing {missing}; rebuild with python -m lightgbm build-dataset")
    keep = frame["is_main_eval"].to_numpy() & (frame["sample_kind"].to_numpy() != "event")
    frame = frame.iloc[keep].reset_index(drop=True)
    frame, split_info = attach_time_and_agents(
        frame,
        create_manifest=create_manifest,
        rebuild_manifest=rebuild_manifest,
        rebuild_vocab=rebuild_vocab,
    )
    raw_pid = [f"{side}_pid_{i}" for side in ("atk", "def") for i in range(1, 6)]
    frame = frame.drop(columns=[c for c in raw_pid if c in frame.columns], errors="ignore")
    return frame, split_info


def split_xy(frame: pd.DataFrame, cols: list[str], cat_categories: dict | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    X = frame[cols].copy()
    cat_categories = cat_categories or {}
    for col in X.columns:
        if (
            col == "map"
            or "_alive_id_" in col
            or "_weapon_id_" in col
            or "_pid_id_" in col
            or col in {"atk_team", "def_team"}
        ):
            cats = cat_categories.get(col)
            if cats is not None:
                X[col] = pd.Categorical(X[col], categories=cats)
            else:
                X[col] = X[col].astype("category")
    return X, frame["y"].to_numpy(dtype=float)


def _cat_categories(X: pd.DataFrame) -> dict:
    out = {}
    for col in X.columns:
        if str(X[col].dtype) == "category":
            out[col] = list(X[col].cat.categories)
    return out


def _weights(frame: pd.DataFrame) -> np.ndarray:
    return frame["train_weight"].to_numpy(dtype=float)


def _hash_json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA:
        return None
    return value


def _frame_category_vocabulary(frame: pd.DataFrame) -> dict[str, dict]:
    """Return category codes and ordering, which pandas row hashes omit."""
    vocab: dict[str, dict] = {}
    for column in frame.columns:
        series = frame[column]
        if not isinstance(series.dtype, pd.CategoricalDtype):
            continue
        vocab[str(column)] = {
            "categories": [_hash_json_value(value) for value in series.cat.categories.tolist()],
            "ordered": bool(series.cat.ordered),
        }
    return vocab


def training_input_sha256(
    frame: pd.DataFrame,
    *,
    dependency_paths: dict[str, Path] | None = None,
) -> str:
    """Fingerprint every prepared training value and frozen preprocessing input.

    Candidate OOF reuse is valid only when the full prepared frame, its
    categorical codebooks, and the metadata that produced those codebooks are
    unchanged.  Stable row identifiers alone are insufficient after a data
    pipeline repair.
    """
    if frame.empty or not len(frame.columns):
        raise ValueError("cannot fingerprint an empty training frame")
    dependencies = dependency_paths or {
        "split_manifest": SPLIT_MANIFEST,
        "map_meta": META_PATH,
        "agent_pool": AGENT_POOL_PATH,
        "weapon_pool": WEAPON_POOL_PATH,
        "pid_pool": PID_POOL_PATH,
    }
    digest = hashlib.sha256()
    schema = {
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(frame[column].dtype) for column in frame.columns},
        "category_vocabulary": _frame_category_vocabulary(frame),
    }
    digest.update(json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    try:
        values = pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(dtype=np.uint64)
    except TypeError as exc:
        raise ValueError("training frame contains an unhashable model input") from exc
    digest.update(values.tobytes())
    dependency_hashes = {
        str(name): hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if Path(path).is_file()
        else "MISSING"
        for name, path in sorted(dependencies.items())
    }
    digest.update(
        json.dumps(dependency_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return digest.hexdigest()


def feval_weighted_brier(preds, dataset):
    y = dataset.get_label()
    w = dataset.get_weight()
    if w is None:
        w = np.ones_like(y)
    return "weighted_brier", float(np.average((preds - y) ** 2, weights=w)), False


def _fit_booster(
    params,
    X_tr,
    y_tr,
    w_tr,
    *,
    X_va=None,
    y_va=None,
    w_va=None,
    init_model=None,
    num_boost_round: int = INNER_ES_MAX_ROUNDS,
    early_stopping_rounds: int | None = INNER_ES_PATIENCE,
):
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature="auto")
    callbacks = [lgb.log_evaluation(0)]
    kwargs: dict = {
        "params": params,
        "train_set": dtrain,
        "num_boost_round": int(num_boost_round),
        "init_model": init_model,
        "callbacks": callbacks,
    }
    if X_va is not None and len(X_va) and early_stopping_rounds:
        dval = lgb.Dataset(
            X_va, label=y_va, weight=w_va, categorical_feature="auto", reference=dtrain
        )
        kwargs["valid_sets"] = [dval]
        kwargs["valid_names"] = ["val"]
        kwargs["feval"] = feval_weighted_brier
        callbacks.append(lgb.early_stopping(int(early_stopping_rounds), verbose=False))
    return lgb.train(**kwargs)


def _fit_outer_train_with_inner_es(
    params,
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    frame: pd.DataFrame,
    train_rows: np.ndarray,
    *,
    init_model=None,
    tier: str | None = None,
):
    """Prefix+tail inner early-stop, then refit full outer train at frozen rounds.

    Outer val is never passed as a valid_set.
    """
    prefix, tail, use_es = inner_early_stop_indices(frame, train_rows, tier=tier)
    if tier is None:
        fit_rows = np.asarray(train_rows, dtype=int)
    elif use_es:
        fit_rows = np.concatenate([prefix, tail])
    else:
        fit_rows = prefix
    if len(fit_rows) == 0:
        fit_rows = np.asarray(train_rows, dtype=int)
        use_es = False
    if not use_es:
        booster = _fit_booster(
            params,
            X.iloc[fit_rows],
            y[fit_rows],
            w[fit_rows],
            init_model=init_model,
            num_boost_round=INNER_ES_NO_TAIL_ROUNDS,
            early_stopping_rounds=None,
        )
        return booster, INNER_ES_NO_TAIL_ROUNDS
    es_model = _fit_booster(
        params,
        X.iloc[prefix],
        y[prefix],
        w[prefix],
        X_va=X.iloc[tail],
        y_va=y[tail],
        w_va=w[tail],
        init_model=init_model,
        num_boost_round=INNER_ES_MAX_ROUNDS,
        early_stopping_rounds=INNER_ES_PATIENCE,
    )
    best_iter = int(es_model.best_iteration or 1)
    booster = _fit_booster(
        params,
        X.iloc[fit_rows],
        y[fit_rows],
        w[fit_rows],
        init_model=init_model,
        num_boost_round=best_iter,
        early_stopping_rounds=None,
    )
    return booster, best_iter


def _lgb_params(
    *,
    num_leaves: int,
    seed: int = SEED,
    extra: dict | None = None,
) -> dict:
    params = dict(LGB_PARAMS)
    params["num_leaves"] = int(num_leaves)
    params["seed"] = int(seed)
    params["bagging_seed"] = int(seed)
    params["feature_fraction_seed"] = int(seed)
    params["data_random_seed"] = int(seed)
    if extra:
        params.update({k: v for k, v in extra.items() if v is not None})
    params["seed"] = int(seed)
    params["bagging_seed"] = int(seed)
    params["feature_fraction_seed"] = int(seed)
    params["data_random_seed"] = int(seed)
    return params


def cv_lgbm(
    train: pd.DataFrame,
    cols: list[str],
    *,
    num_leaves: int,
    name: str,
    mix: str = "alpha",
    vcl_alpha: float | None = 1.0,
    seed: int = SEED,
    extra_params: dict | None = None,
) -> dict:
    mix, _alpha = resolve_mix(mix, vcl_alpha)
    X, y = split_xy(train, cols)
    w = _weights(train)
    planted = train["planted"].to_numpy(dtype=int)
    tier = train["tier"].to_numpy() if "tier" in train.columns else np.array(["VCT"] * len(train))
    folds = manifest_group_folds(train)
    oof = np.full(len(train), np.nan, dtype=float)
    boosters = []
    best_iters = []
    params = _lgb_params(num_leaves=num_leaves, seed=seed, extra=extra_params)
    for fold, tr, va in folds:
        fit_rows = training_rows_for_mix(train, tr, mix, _alpha)
        if len(fit_rows) == 0:
            raise ValueError(f"mix {mix} left no training rows on fold {fold}")
        if mix == "vcl_pretrain_vct":
            tr_vcl = fit_rows[tier[fit_rows] == "VCL"]
            tr_vct = fit_rows[tier[fit_rows] == "VCT"]
            if len(tr_vcl) >= 200 and len(tr_vct) >= 200:
                pre, _ = _fit_outer_train_with_inner_es(
                    params, X, y, w, train, tr_vcl, tier="VCL"
                )
                booster, best_iter = _fit_outer_train_with_inner_es(
                    params, X, y, w, train, tr_vct, init_model=pre, tier="VCT"
                )
            else:
                booster, best_iter = _fit_outer_train_with_inner_es(
                    params, X, y, w, train, fit_rows
                )
        else:
            booster, best_iter = _fit_outer_train_with_inner_es(
                params, X, y, w, train, fit_rows
            )
        oof[va] = booster.predict(X.iloc[va], num_iteration=best_iter)
        boosters.append(booster)
        best_iters.append(int(best_iter))
        print(f"{name} fold {fold} best_iter={best_iters[-1]} val_n={len(va)}", flush=True)

    nested = nested_calibrate(train, oof)
    chosen_calibrator = str(nested["chosen"])
    oof_cal = nested["nested_pred"][chosen_calibrator]
    vct = tier == "VCT"
    deploy_mask = np.isfinite(oof) & vct
    cal = fit_production_calibrator(
        chosen_calibrator, oof[deploy_mask], y[deploy_mask], planted[deploy_mask], w[deploy_mask]
    )
    return {
        "name": name,
        "cols": cols,
        "boosters": boosters,
        "cal": cal,
        "calibrator": chosen_calibrator,
        "iso": cal,
        "oof": oof,
        "oof_cal": oof_cal,
        "oof_mask": np.isfinite(oof),
        "selection_mask": nested["selection_mask"],
        "nested_selection_brier": nested["selection_brier"],
        "nested_scores": nested["nested_scores"],
        "best_iters": best_iters,
        "map_categories": list(X["map"].cat.categories) if "map" in X.columns else None,
        "cat_categories": _cat_categories(X),
        "mix": mix,
        "vcl_alpha": float(_alpha),
        "mix_label": mix_label(mix, _alpha),
        "seed": int(seed),
        "extra_params": extra_params or {},
        "lgb_params": params,
    }


def refit_final_seed_ensemble(
    train: pd.DataFrame,
    cols: list[str],
    *,
    num_leaves: int,
    mix: str,
    vcl_alpha: float,
    seeds: tuple[int, ...],
    extra_params: dict | None = None,
) -> tuple[list, list[int]]:
    """Fit exactly one full-development booster per seed after inner ES.

    This intentionally never reuses outer-fold boosters.  The production
    ensemble is therefore trained on all permitted development rows, while
    its tree count still comes from an internal chronological tail.
    """
    mix, alpha = resolve_mix(mix, vcl_alpha)
    X, y = split_xy(train, cols)
    w = _weights(train)
    tier = infer_tier(train).to_numpy()
    all_rows = np.arange(len(train), dtype=int)
    fit_rows = training_rows_for_mix(train, all_rows, mix, alpha)
    if len(fit_rows) == 0:
        raise ValueError("final refit has no eligible development rows")
    boosters, best_iters = [], []
    for seed in seeds:
        params = _lgb_params(num_leaves=num_leaves, seed=int(seed), extra=extra_params)
        if mix == "vcl_pretrain_vct":
            tr_vcl = fit_rows[tier[fit_rows] == "VCL"]
            tr_vct = fit_rows[tier[fit_rows] == "VCT"]
            if len(tr_vcl) >= 200 and len(tr_vct) >= 200:
                pre, _ = _fit_outer_train_with_inner_es(params, X, y, w, train, tr_vcl, tier="VCL")
                booster, best_iter = _fit_outer_train_with_inner_es(
                    params, X, y, w, train, tr_vct, init_model=pre, tier="VCT"
                )
            else:
                booster, best_iter = _fit_outer_train_with_inner_es(params, X, y, w, train, fit_rows)
        else:
            booster, best_iter = _fit_outer_train_with_inner_es(params, X, y, w, train, fit_rows)
        boosters.append(booster)
        best_iters.append(int(best_iter))
    return boosters, best_iters


def cv_lookup(train: pd.DataFrame, mix: str = "alpha", vcl_alpha: float | None = 1.0) -> np.ndarray:
    mix, _alpha = resolve_mix(mix, vcl_alpha)
    folds = manifest_group_folds(train)
    oof = np.full(len(train), np.nan, dtype=float)
    w = _weights(train)
    for _fold, tr, va in folds:
        fit_rows = training_rows_for_mix(train, tr, mix, _alpha)
        table = lookup_table(train.iloc[fit_rows], w[fit_rows])
        oof[va] = predict_lookup(train.iloc[va], table)
    return oof


def cv_constant(train: pd.DataFrame, mix: str = "alpha", vcl_alpha: float | None = 1.0) -> np.ndarray:
    mix, _alpha = resolve_mix(mix, vcl_alpha)
    folds = manifest_group_folds(train)
    oof = np.full(len(train), np.nan, dtype=float)
    w = _weights(train)
    for _fold, tr, va in folds:
        fit_rows = training_rows_for_mix(train, tr, mix, _alpha)
        oof[va] = constant_rate(train.iloc[fit_rows], w[fit_rows])
    return oof


def predict_ensemble(bundle: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X, _ = split_xy(frame, bundle["cols"], bundle.get("cat_categories"))
    preds = []
    iters = bundle.get("best_iters") or []
    for i, booster in enumerate(bundle["boosters"]):
        n_iter = iters[i] if i < len(iters) else booster.best_iteration
        preds.append(booster.predict(X, num_iteration=n_iter))
    raw = np.mean(preds, axis=0)
    cal_obj = bundle.get("cal") or bundle.get("iso")
    planted = frame["planted"].to_numpy(dtype=int) if "planted" in frame.columns else np.zeros(len(frame), dtype=int)
    if cal_obj is None:
        return raw, raw
    try:
        cal = predict_calibrator(cal_obj, raw, planted)
    except Exception:
        cal = cal_obj.predict(raw)
    return raw, cal


def dump_booster_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": bundle["name"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "cols": bundle["cols"],
        "best_iters": bundle["best_iters"],
        "map_categories": bundle.get("map_categories"),
        "cat_categories": bundle.get("cat_categories"),
        "boosters": [booster.model_to_string() for booster in bundle["boosters"]],
        "cal": bundle.get("cal"),
        "iso": bundle.get("cal") or bundle.get("iso"),
        "calibrator": bundle.get("calibrator"),
        "mix": bundle.get("mix"),
        "vcl_alpha": bundle.get("vcl_alpha"),
        "mix_label": bundle.get("mix_label"),
        "input_sha256": bundle.get("input_sha256"),
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def load_booster_bundle(path: Path) -> dict:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    payload["boosters"] = [lgb.Booster(model_str=s) for s in payload["boosters"]]
    if "cal" not in payload and payload.get("iso") is not None:
        payload["cal"] = payload["iso"]
    return payload


def publish_phase1_artifact(
    artifact_root: Path,
    *,
    model_id: str,
    bundle_path: Path,
    snapshot_path: Path,
    split_manifest_path: Path,
    oof_path: Path,
    metrics_path: Path,
    serving_path: Path | None = None,
) -> Path:
    """Publish one self-contained, immutable serving artifact.

    Call this only after candidate selection has frozen.  The artifact includes
    the snapshot data, split/OFF evidence, metrics, serving config, and a
    bundle that serializes all three final seed boosters plus its calibrator.
    """
    try:
        from .artifacts import publish_artifact, sha256_file
    except ImportError:
        from artifacts import publish_artifact, sha256_file

    bundle_path = Path(bundle_path)
    snapshot_path = Path(snapshot_path)
    split_manifest_path = Path(split_manifest_path)
    oof_path = Path(oof_path)
    metrics_path = Path(metrics_path)
    selection_path = OUT_DIR / "phase1_selection.json"
    required_sources = {
        "bundle": bundle_path,
        "snapshots": snapshot_path,
        "split manifest": split_manifest_path,
        "oof": oof_path,
        "metrics": metrics_path,
        "phase1 selection": selection_path,
        "map metadata": META_PATH,
        "agent vocabulary": AGENT_POOL_PATH,
        "weapon vocabulary": WEAPON_POOL_PATH,
        "player vocabulary": PID_POOL_PATH,
    }
    missing_sources = [name for name, path in required_sources.items() if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(f"phase1 artifact sources missing: {missing_sources}")
    with bundle_path.open("rb") as handle:
        payload = pickle.load(handle)
    boosters = payload.get("boosters") if isinstance(payload, dict) else None
    if not isinstance(boosters, list) or len(boosters) != 3:
        raise ValueError("phase1 production artifact requires exactly three seed boosters")
    if payload.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("phase1 bundle feature schema does not match this trainer")
    if list(payload.get("cols") or []) == []:
        raise ValueError("phase1 production artifact requires feature columns")
    if not isinstance(payload.get("cat_categories") or {}, dict):
        raise ValueError("phase1 production artifact has invalid category vocabulary")
    if payload.get("calibrator") not in {"raw", "beta", "blend_beta_0.5"}:
        raise ValueError("phase1 production artifact has invalid calibrator")

    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("phase1 selection or metrics is invalid JSON") from exc
    if not isinstance(selection, dict) or selection.get("winner") != model_id:
        raise ValueError("phase1 artifact model is not the frozen Phase 1 winner")
    if selection.get("winner_metrics_file") != metrics_path.name:
        raise ValueError("phase1 selection does not point to the requested metrics file")
    expected_input_sha = selection.get("input_sha256")
    if not isinstance(expected_input_sha, str) or not expected_input_sha:
        raise ValueError("phase1 selection has no training input hash")
    if metrics.get("input_sha256") != expected_input_sha:
        raise ValueError("phase1 metrics input hash does not match frozen selection")
    if payload.get("input_sha256") != expected_input_sha:
        raise ValueError("phase1 model input hash does not match frozen selection")
    if selection.get("feature_schema_version") != payload.get("feature_schema_version"):
        raise ValueError("phase1 selection feature schema does not match model")
    if list(selection.get("feature_columns") or []) != list(payload.get("cols") or []):
        raise ValueError("phase1 selection feature columns do not match model")
    if selection.get("calibrator") != payload.get("calibrator"):
        raise ValueError("phase1 selection calibrator does not match model")
    selected_vocab = json.dumps(_jsonable(selection.get("category_vocabulary") or {}), sort_keys=True)
    model_vocab = json.dumps(_jsonable(payload.get("cat_categories") or {}), sort_keys=True)
    if selected_vocab != model_vocab:
        raise ValueError("phase1 selection category vocabulary does not match model")

    source_paths = {
        "snapshot": snapshot_path,
        "split_manifest": split_manifest_path,
        "map_meta": META_PATH,
        "agent_pool": AGENT_POOL_PATH,
        "weapon_pool": WEAPON_POOL_PATH,
        "pid_pool": PID_POOL_PATH,
        "model": bundle_path,
        "oof": oof_path,
        "metrics": metrics_path,
    }
    selection_hashes = selection.get("source_sha256")
    if not isinstance(selection_hashes, dict):
        raise ValueError("phase1 selection has no source hash contract")
    source_hashes = {name: sha256_file(path) for name, path in source_paths.items()}
    for name, digest in source_hashes.items():
        if selection_hashes.get(name) != digest:
            raise ValueError(f"phase1 selection source hash mismatch: {name}")

    files = {
        "snapshots.parquet": snapshot_path,
        f"models/{model_id}.pkl": bundle_path,
        "split_manifest.json": split_manifest_path,
        "map_meta.parquet": META_PATH,
        "agent_pool.json": AGENT_POOL_PATH,
        "weapon_pool.json": WEAPON_POOL_PATH,
        "pid_pool.json": PID_POOL_PATH,
        "oof.parquet": oof_path,
        "metrics.json": metrics_path,
        "phase1_selection.json": selection_path,
    }
    if serving_path is not None and Path(serving_path).is_file():
        files["serving.json"] = Path(serving_path)
    return publish_artifact(
        Path(artifact_root),
        model_id,
        files,
        metadata={
            "model_id": model_id,
            "seed_count": 3,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "calibration": "selected_from_raw_beta_blend_beta_0.5",
            "feature_columns": list(payload.get("cols") or []),
            "category_vocabulary": payload.get("cat_categories") or {},
            "calibrator": payload.get("calibrator"),
            "input_sha256": expected_input_sha,
            "snapshot_sha256": source_hashes["snapshot"],
            "split_manifest_sha256": source_hashes["split_manifest"],
            "map_meta_sha256": source_hashes["map_meta"],
            "agent_pool_sha256": source_hashes["agent_pool"],
            "weapon_pool_sha256": source_hashes["weapon_pool"],
            "pid_pool_sha256": source_hashes["pid_pool"],
            "model_sha256": source_hashes["model"],
            "oof_sha256": source_hashes["oof"],
            "metrics_sha256": source_hashes["metrics"],
            "selection_sha256": sha256_file(selection_path),
        },
    )


def _oof_pack(frame: pd.DataFrame, pred: np.ndarray) -> dict:
    mask = np.isfinite(pred)
    return score_pack(frame.loc[mask], pred[mask])


def _tier_packs(frame: pd.DataFrame, pred: np.ndarray) -> dict:
    mask = np.isfinite(pred)
    sub = frame.loc[mask]
    p = pred[mask]
    out = {"overall": score_pack(sub, p)}
    if "tier" in sub.columns:
        values = pd.Series(p, index=sub.index)
        for tier, grp in sub.groupby("tier", sort=False):
            out[str(tier)] = score_pack(grp, values.loc[grp.index].to_numpy())
    return out


def _lgbm_metrics_block(frame: pd.DataFrame, bundle: dict) -> dict:
    sel = bundle["selection_mask"]
    return {
        "cv_oof": _tier_packs(frame.loc[sel], bundle["oof_cal"][sel]),
        "cv_oof_raw": _oof_pack(frame, bundle["oof"]),
        "nested_cal": bundle["nested_scores"],
        "nested_selection_brier": bundle["nested_selection_brier"],
        "calibrator": bundle["calibrator"],
        "calibrator_role": (
            "nested selection among raw, beta, and blend_beta_0.5 on VCT folds 2-5; "
            "the selected production calibrator is deploy-only"
        ),
    }


def _jsonable(obj):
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
    return obj


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def write_phase1_selection() -> dict:
    """Freeze the only Phase 1 candidate usable as a Phase 2 baseline.

    This records development evidence only. A future Phase 2 holdout remains
    the sole route to changing the configured serving artifact.
    """
    enhanced_path = OUT_DIR / "enhanced.json"
    l3plus_path = OUT_DIR / "l3plus.json"
    if not enhanced_path.is_file() or not l3plus_path.is_file():
        raise SystemExit("candidate metrics missing; run --stage enhanced and --stage l3plus first")
    try:
        enhanced = json.loads(enhanced_path.read_text(encoding="utf-8"))
        l3plus = json.loads(l3plus_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"candidate metrics are not valid JSON: {exc}") from exc
    if enhanced.get("input_sha256") != l3plus.get("input_sha256"):
        raise SystemExit("candidate metrics were built from different snapshot inputs")

    def accepted(metrics: dict, *, reference_key: str, bootstrap_key: str) -> tuple[bool, str]:
        try:
            brier = float(metrics["nested_vct_brier"])
            reference = float(metrics[reference_key])
            ci_hi = float((metrics[bootstrap_key] or {})["ci95_hi"])
        except (KeyError, TypeError, ValueError):
            return False, "missing_or_invalid_development_evidence"
        if brier >= reference:
            return False, "round_macro_brier_not_lower"
        if ci_hi >= 0.0:
            return False, "bootstrap_ci_upper_not_below_zero"
        return True, "accepted"

    enhanced_ok, enhanced_reason = accepted(
        enhanced,
        reference_key="reference_l3_nested_vct_brier",
        bootstrap_key="bootstrap_vs_reference_l3",
    )
    l3plus_ok, l3plus_reason = accepted(
        l3plus,
        reference_key="enhanced_nested_vct_brier",
        bootstrap_key="bootstrap_vs_enhanced",
    )
    l3plus_ok = bool(l3plus.get("kept")) and l3plus_ok
    if bool(l3plus.get("kept")) is False and l3plus_reason == "accepted":
        l3plus_reason = "candidate_keep_rule_rejected"
    winner = "l3plus" if enhanced_ok and l3plus_ok else "enhanced" if enhanced_ok else None
    winning_metrics = l3plus if winner == "l3plus" else enhanced if winner == "enhanced" else None
    if winning_metrics is None:
        raise SystemExit("no Phase 1 candidate passed the fixed development gate")
    feature_columns = winning_metrics.get("kept_columns")
    if not isinstance(feature_columns, list) or not feature_columns or not all(
        isinstance(column, str) for column in feature_columns
    ):
        raise SystemExit("winning candidate has no valid frozen feature list")
    try:
        from .artifacts import sha256_file
    except ImportError:
        from artifacts import sha256_file

    metrics_path = enhanced_path if winner == "enhanced" else l3plus_path
    bundle_path = MODELS_DIR / f"{winner}.pkl"
    oof_path = OOF_DIR / f"{winner}.parquet"
    source_paths = {
        "snapshot": resolve_parquet(),
        "split_manifest": SPLIT_MANIFEST,
        "map_meta": META_PATH,
        "agent_pool": AGENT_POOL_PATH,
        "weapon_pool": WEAPON_POOL_PATH,
        "pid_pool": PID_POOL_PATH,
        "model": bundle_path,
        "oof": oof_path,
        "metrics": metrics_path,
    }
    missing_sources = [name for name, path in source_paths.items() if not Path(path).is_file()]
    if missing_sources:
        raise SystemExit(f"winning candidate sources are missing: {missing_sources}")
    with bundle_path.open("rb") as handle:
        bundle = pickle.load(handle)
    bundle_input_sha = bundle.get("input_sha256") if isinstance(bundle, dict) else None
    if bundle_input_sha != enhanced.get("input_sha256"):
        raise SystemExit("winning model input hash does not match candidate metrics")
    if bundle.get("feature_schema_version") != winning_metrics.get("feature_schema_version"):
        raise SystemExit("winning model feature schema does not match candidate metrics")
    if list(bundle.get("cols") or []) != feature_columns:
        raise SystemExit("winning model feature columns do not match candidate metrics")
    calibrator = bundle.get("calibrator")
    if calibrator not in {"raw", "beta", "blend_beta_0.5"}:
        raise SystemExit("winning model has no valid calibrator")
    category_vocabulary = _jsonable(bundle.get("cat_categories") or {})
    payload = {
        "schema_version": 1,
        "input_sha256": enhanced.get("input_sha256"),
        "feature_schema_version": winning_metrics.get("feature_schema_version"),
        "winner": winner,
        "winner_metrics_file": f"{winner}.json",
        "feature_columns": feature_columns,
        "calibrator": calibrator,
        "category_vocabulary": category_vocabulary,
        "source_sha256": {name: sha256_file(path) for name, path in source_paths.items()},
        "candidate_decisions": {
            "enhanced": {"accepted": enhanced_ok, "reason": enhanced_reason},
            "l3plus": {"accepted": l3plus_ok, "reason": l3plus_reason},
        },
        "evidence_scope": "development_only",
        "online_activation": False,
        "online_activation_reason": "requires a new-series Phase 2 final holdout",
    }
    _write_json(OUT_DIR / "phase1_selection.json", payload)
    return payload


def persist_oof_parquet(
    path: Path,
    frame: pd.DataFrame,
    raw_p: np.ndarray,
    *,
    nested_p: np.ndarray | None = None,
    deploy_p: np.ndarray | None = None,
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
            "series_id": sub["series_id"].astype(str).to_numpy(),
            "tier": infer_tier(sub).to_numpy(),
        }
    )
    if nested_p is not None:
        out["nested_calibrated_p"] = np.asarray(nested_p, dtype=float)[mask]
    if deploy_p is not None:
        out["deploy_calibrated_p"] = np.asarray(deploy_p, dtype=float)[mask]
        out.attrs["deploy_calibrated_p_for_selection"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def persist_oof_npz(
    path: Path,
    *,
    raw: np.ndarray,
    nested: np.ndarray | None = None,
    selection_mask: np.ndarray | None = None,
    deploy: np.ndarray | None = None,
) -> Path:
    payload = {"raw": np.asarray(raw, dtype=float)}
    if nested is not None:
        payload["nested"] = np.asarray(nested, dtype=float)
    if selection_mask is not None:
        payload["selection_mask"] = np.asarray(selection_mask, dtype=bool)
    if deploy is not None:
        payload["deploy"] = np.asarray(deploy, dtype=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def _deploy_from_bundle(frame: pd.DataFrame, bundle: dict) -> np.ndarray:
    raw = np.asarray(bundle["oof"], dtype=float)
    planted = frame["planted"].to_numpy(dtype=int)
    out = np.full(len(frame), np.nan, dtype=float)
    cal = bundle.get("cal") or bundle.get("iso")
    finite = np.isfinite(raw)
    if cal is None or not finite.any():
        return out
    try:
        out[finite] = predict_calibrator(cal, raw[finite], planted[finite])
    except Exception:
        out[finite] = cal.predict(raw[finite])
    return out


def _parse_models(spec: str) -> set[str]:
    if spec in {"all", ""}:
        return {"a", "b", "l1", "l2", "l3"}
    alias = {"l1l2": "l2", "l1l2l3": "l3", "c": "l1", "baseline_a": "a", "baseline_b": "b"}
    parts = {alias.get(p.strip().lower(), p.strip().lower()) for p in spec.split(",") if p.strip()}
    unknown = parts - {"a", "b", "l1", "l2", "l3"}
    if unknown:
        raise SystemExit(f"unknown --models entries: {sorted(unknown)}")
    return parts


def _mix_npz_path(name: str) -> Path:
    return OOF_DIR / f"mix_{name}_l3.npz"


def _mix_pkl_path(name: str) -> Path:
    return MODELS_DIR / "mix" / f"{name}_l3.pkl"


def _mix_parquet_path(name: str) -> Path:
    return OOF_DIR / f"mix_{name}_l3.parquet"


def run_mix_comparison(train: pd.DataFrame, split_info: dict, l3_cols: list[str]) -> dict:
    """Train L3 under each mix candidate; freeze winner by nested VCT Brier + 开发期配对 bootstrap."""
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "status": "in_progress",
        "split": "date_atomic_manifest_group_cv",
        "selection_rule": (
            "nested beta, fold 2-5, tier==VCT, round-macro Brier; "
            "tie-break 开发期配对 bootstrap 95% CI contains 0 -> simpler "
            "(vct > smaller alpha > pretrain)"
        ),
        "bootstrap_label": BOOTSTRAP_LABEL,
        "bootstrap_confirmatory": False,
        "simplicity_order": list(MIX_SIMPLICITY_ORDER),
        "alias": {"vct_vcl": "alpha_1.0"},
        "candidates": {},
        "split_info": split_info,
        "n_rows": int(len(train)),
    }
    if MIX_COMPARISON_PATH.exists() and MIX_COMPARISON_PATH.stat().st_size:
        try:
            existing = json.loads(MIX_COMPARISON_PATH.read_text(encoding="utf-8"))
            if isinstance(existing.get("candidates"), dict):
                payload["candidates"] = existing["candidates"]
        except json.JSONDecodeError:
            pass

    preds: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    briers: dict[str, float] = {}

    for cand in mix_candidates():
        name = cand["name"]
        npz_path = _mix_npz_path(name)
        pkl_path = _mix_pkl_path(name)
        parquet_path = _mix_parquet_path(name)
        prior = payload["candidates"].get(name) or {}
        reusable = (
            prior.get("nested_vct_brier") is not None
            and npz_path.exists()
        )
        if reusable:
            data = np.load(npz_path)
            raw = data["raw"]
            nested = data["nested"]
            sel = np.asarray(data["selection_mask"], dtype=bool)
            if raw.shape[0] != len(train):
                reusable = False
                print(f"mix {name} npz row count mismatch; retraining", flush=True)
            else:
                brier = float(prior["nested_vct_brier"])
                print(f"mix {name} reuse nested VCT brier {brier:.6f}", flush=True)
        if not reusable:
            work = apply_mix(train, cand["mix"], cand["vcl_alpha"])
            print(f"=== mix {name} L3 train_weight VCL alpha={cand['vcl_alpha']} ===", flush=True)
            bundle = cv_lgbm(
                work,
                l3_cols,
                num_leaves=63,
                name=f"l3_{name}",
                mix=cand["mix"],
                vcl_alpha=cand["vcl_alpha"],
            )
            dump_booster_bundle(pkl_path, bundle)
            deploy = _deploy_from_bundle(work, bundle)
            persist_oof_npz(
                npz_path,
                raw=bundle["oof"],
                nested=bundle["oof_cal"],
                selection_mask=bundle["selection_mask"],
                deploy=deploy,
            )
            persist_oof_parquet(
                parquet_path,
                work,
                bundle["oof"],
                nested_p=bundle["oof_cal"],
                deploy_p=deploy,
            )
            raw = bundle["oof"]
            nested = bundle["oof_cal"]
            sel = bundle["selection_mask"]
            brier = float(bundle["nested_selection_brier"])
            print(f"mix {name} nested VCT brier {brier:.6f}", flush=True)

        preds[name] = nested
        masks[name] = sel
        briers[name] = float(brier)
        payload["candidates"][name] = {
            "mix": cand["mix"],
            "vcl_alpha": cand["vcl_alpha"],
            "nested_vct_brier": float(brier),
            "oof_parquet": str(parquet_path),
            "oof_npz": str(npz_path),
            "model_pkl": str(pkl_path),
            "deploy_calibrated_p_for_selection": False,
        }
        payload["status"] = "in_progress"
        _write_json(MIX_COMPARISON_PATH, payload)

    mask = np.ones(len(train), dtype=bool)
    for sel in masks.values():
        mask &= sel
    if not mask.any():
        raise SystemExit("mix comparison has empty shared selection mask")
    mismatched = [n for n, sel in masks.items() if not np.array_equal(sel, mask)]
    if mismatched:
        print(f"warning: intersecting selection masks; differed for {mismatched}", flush=True)

    point_best = min(briers, key=briers.get)
    vs_best = {
        name: development_paired_bootstrap(train, pred, preds[point_best], mask)
        for name, pred in preds.items()
    }
    chosen, point_best, equivalent = choose_mix_winner(briers, vs_best)
    vs_winner = {
        name: development_paired_bootstrap(train, pred, preds[chosen], mask)
        for name, pred in preds.items()
    }
    table = []
    for name in MIX_SIMPLICITY_ORDER:
        if name not in briers:
            continue
        boot = vs_winner[name]
        table.append(
            {
                "mix": name,
                "nested_vct_brier": briers[name],
                "diff_vs_winner_mean": boot["mean_diff"],
                "ci95_lo": boot["ci95_lo"],
                "ci95_hi": boot["ci95_hi"],
                "ci_contains_0": boot["ci_contains_0"],
            }
        )
    payload.update(
        {
            "status": "complete",
            "chosen": chosen,
            "point_best": point_best,
            "equivalent_to_point_best": equivalent,
            "shared_selection_n": int(mask.sum()),
            "bootstrap": {
                "label": BOOTSTRAP_LABEL,
                "confirmatory": False,
                "n_resamples": 1000,
                "seed": 42,
                "scope": "fold 2-5, tier==VCT, nested beta, round-macro Brier",
                "vs_winner": vs_winner,
            },
            "table": table,
        }
    )
    _write_json(MIX_COMPARISON_PATH, payload)
    print(json.dumps(_jsonable({"chosen": chosen, "point_best": point_best, "table": table}), indent=2), flush=True)
    return payload


def _load_mix_l3_bundle(train: pd.DataFrame, chosen: str) -> dict:
    npz_path = _mix_npz_path(chosen)
    pkl_path = _mix_pkl_path(chosen)
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)
    data = np.load(npz_path)
    raw = data["raw"]
    nested_pred = data["nested"] if "nested" in data.files else None
    nested = nested_calibrate(train, raw)
    chosen_calibrator = str(nested["chosen"])
    oof_cal = nested["nested_pred"][chosen_calibrator]
    if nested_pred is not None and nested_pred.shape == oof_cal.shape:
        oof_cal = nested_pred
        # keep selection from saved mask when present; else use recomputed
    sel = nested["selection_mask"]
    if "selection_mask" in data.files:
        saved = np.asarray(data["selection_mask"], dtype=bool)
        if saved.shape == sel.shape:
            sel = saved
    bundle = {
        "name": "l1l2l3",
        "oof": raw,
        "oof_cal": oof_cal,
        "selection_mask": sel,
        "nested_selection_brier": float(nested["selection_brier"]),
        "nested_scores": nested["nested_scores"],
        "calibrator": chosen_calibrator,
        "cal": None,
        "iso": None,
        "reused_from_mix": True,
    }
    if pkl_path.exists():
        loaded = load_booster_bundle(pkl_path)
        bundle.update({k: loaded[k] for k in loaded if k not in {"oof", "oof_cal", "selection_mask"}})
        bundle["oof"] = raw
        bundle["oof_cal"] = oof_cal
        bundle["selection_mask"] = sel
        bundle["nested_selection_brier"] = float(nested["selection_brier"])
        bundle["nested_scores"] = nested["nested_scores"]
        bundle["reused_from_mix"] = True
        dump_booster_bundle(MODELS_DIR / "l1l2l3.pkl", bundle)
    return bundle


def run_fixed_reference(
    train: pd.DataFrame,
    split_info: dict,
    l3_cols: list[str],
    n_locked: int,
) -> dict:
    """Write a fresh fixed-alpha L3 OOF reference for enhanced ablations.

    This is an evaluation reference only.  It neither searches the VCL mix nor
    publishes a serving model, so Phase 1 selection remains limited to the
    ``enhanced`` and ``l3plus`` candidates.
    """
    mix, alpha = "alpha", 0.25
    work = apply_mix(train, mix, alpha)
    input_sha = training_input_sha256(work)
    bundle = cv_lgbm(
        work,
        l3_cols,
        num_leaves=63,
        name="l1l2l3_reference",
        mix=mix,
        vcl_alpha=alpha,
    )
    deploy = _deploy_from_bundle(work, bundle)
    oof_path = persist_oof_parquet(
        OOF_DIR / "l3.parquet",
        work,
        bundle["oof"],
        nested_p=bundle["oof_cal"],
        deploy_p=deploy,
    )
    persist_oof_npz(
        OOF_DIR / "l3.npz",
        raw=bundle["oof"],
        nested=bundle["oof_cal"],
        selection_mask=bundle["selection_mask"],
        deploy=deploy,
    )
    metrics = {
        "stage": "fixed-reference",
        "input_sha256": input_sha,
        "mix": "alpha_0.25",
        "vcl_alpha": alpha,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "l3": {
            **_lgbm_metrics_block(work, bundle),
            "nested_selection_brier": float(bundle["nested_selection_brier"]),
        },
        "oof": {"l3": str(oof_path)},
    }
    _write_json(HONEST_BASELINE_PATH, metrics)
    _write_json(OUT_DIR / "fixed_reference.json", metrics)
    print(
        json.dumps(
            _jsonable(
                {
                    "input_sha256": input_sha,
                    "nested_vct_brier": bundle["nested_selection_brier"],
                    "oof": str(oof_path),
                }
            ),
            indent=2,
        ),
        flush=True,
    )
    return metrics


def run_honest_baseline(
    train: pd.DataFrame,
    split_info: dict,
    main_cols: list[str],
    l3_cols: list[str],
    n_locked: int,
) -> dict:
    if not MIX_COMPARISON_PATH.exists():
        raise SystemExit("mix comparison missing; run --stage mix first")
    mix_payload = json.loads(MIX_COMPARISON_PATH.read_text(encoding="utf-8"))
    if mix_payload.get("status") != "complete" or not mix_payload.get("chosen"):
        raise SystemExit("mix comparison is incomplete")
    chosen = str(mix_payload["chosen"])
    cand = next(c for c in mix_candidates() if c["name"] == chosen)
    mix, alpha = cand["mix"], cand["vcl_alpha"]
    work = apply_mix(train, mix, alpha)
    print(f"honest baseline on frozen mix {chosen} (mix={mix} alpha={alpha})", flush=True)

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    w = _weights(work)
    rate = constant_rate(work, w)
    table = lookup_table(work, w)
    with (MODELS_DIR / "baseline_b.pkl").open("wb") as handle:
        pickle.dump(
            {"rate": rate, "table": table, "split_info": split_info, "mix": mix, "vcl_alpha": alpha, "mix_label": chosen},
            handle,
        )

    metrics: dict = {
        "split": "date_atomic_manifest_group_cv",
        "input_sha256": training_input_sha256(work),
        "mix": chosen,
        "mix_resolved": mix,
        "vcl_alpha": alpha,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "baseline_a_rate": rate,
        "selection_rule": (
            "mix frozen from mix_comparison.json; nested beta VCT round-macro Brier "
            "on folds 2-5 for LGBM; deploy calibrator not used for selection"
        ),
        "deploy_calibrated_p_for_selection": False,
        "oof": {},
    }

    p_a = cv_constant(work, mix, alpha)
    persist_oof_parquet(OOF_DIR / "a.parquet", work, p_a)
    persist_oof_npz(OOF_DIR / "a.npz", raw=p_a)
    metrics["baseline_a"] = {"cv_oof": _tier_packs(work, p_a)}
    metrics["oof"]["a"] = str(OOF_DIR / "a.parquet")
    print("A cv brier", metrics["baseline_a"]["cv_oof"]["overall"], flush=True)

    p_b = cv_lookup(work, mix, alpha)
    persist_oof_parquet(OOF_DIR / "b.parquet", work, p_b)
    persist_oof_npz(OOF_DIR / "b.npz", raw=p_b)
    metrics["baseline_b"] = {"cv_oof": _tier_packs(work, p_b)}
    metrics["oof"]["b"] = str(OOF_DIR / "b.parquet")
    print("B cv brier", metrics["baseline_b"]["cv_oof"]["overall"], flush=True)

    l1 = cv_lgbm(work, L1, num_leaves=31, name="l1", mix=mix, vcl_alpha=alpha)
    dump_booster_bundle(MODELS_DIR / "l1.pkl", l1)
    deploy_l1 = _deploy_from_bundle(work, l1)
    persist_oof_parquet(OOF_DIR / "l1.parquet", work, l1["oof"], nested_p=l1["oof_cal"], deploy_p=deploy_l1)
    persist_oof_npz(OOF_DIR / "l1.npz", raw=l1["oof"], nested=l1["oof_cal"], selection_mask=l1["selection_mask"], deploy=deploy_l1)
    metrics["baseline_c_l1"] = _lgbm_metrics_block(work, l1)
    metrics["oof"]["l1"] = str(OOF_DIR / "l1.parquet")
    print("L1 nested VCT brier", l1["nested_selection_brier"], flush=True)

    l2 = cv_lgbm(work, main_cols, num_leaves=63, name="l1l2", mix=mix, vcl_alpha=alpha)
    dump_booster_bundle(MODELS_DIR / "l1l2.pkl", l2)
    deploy_l2 = _deploy_from_bundle(work, l2)
    persist_oof_parquet(OOF_DIR / "l2.parquet", work, l2["oof"], nested_p=l2["oof_cal"], deploy_p=deploy_l2)
    persist_oof_npz(OOF_DIR / "l2.npz", raw=l2["oof"], nested=l2["oof_cal"], selection_mask=l2["selection_mask"], deploy=deploy_l2)
    metrics["main_l1l2"] = _lgbm_metrics_block(work, l2)
    metrics["oof"]["l2"] = str(OOF_DIR / "l2.parquet")
    print("L2 nested VCT brier", l2["nested_selection_brier"], flush=True)

    if _mix_npz_path(chosen).exists():
        print(f"reusing mix L3 OOF for winner {chosen}", flush=True)
        l3 = _load_mix_l3_bundle(work, chosen)
        if l3.get("cal") is None:
            vct = infer_tier(work).to_numpy() == "VCT"
            deploy_mask = np.isfinite(l3["oof"]) & vct
            selected_calibrator = str(nested_calibrate(work, l3["oof"])["chosen"])
            l3["cal"] = fit_production_calibrator(
                selected_calibrator,
                l3["oof"][deploy_mask],
                work["y"].to_numpy(dtype=float)[deploy_mask],
                work["planted"].to_numpy(dtype=int)[deploy_mask],
                _weights(work)[deploy_mask],
            )
            l3["iso"] = l3["cal"]
            l3["calibrator"] = selected_calibrator
    else:
        l3 = cv_lgbm(work, l3_cols, num_leaves=63, name="l1l2l3", mix=mix, vcl_alpha=alpha)
        dump_booster_bundle(MODELS_DIR / "l1l2l3.pkl", l3)

    deploy_l3 = _deploy_from_bundle(work, l3)
    persist_oof_parquet(OOF_DIR / "l3.parquet", work, l3["oof"], nested_p=l3["oof_cal"], deploy_p=deploy_l3)
    persist_oof_npz(OOF_DIR / "l3.npz", raw=l3["oof"], nested=l3["oof_cal"], selection_mask=l3["selection_mask"], deploy=deploy_l3)
    metrics["l3"] = _lgbm_metrics_block(work, l3)
    metrics["l3"]["reused_from_mix"] = bool(l3.get("reused_from_mix"))
    metrics["oof"]["l3"] = str(OOF_DIR / "l3.parquet")
    print("L3 nested VCT brier", l3["nested_selection_brier"], flush=True)

    def _sel(block: dict) -> float:
        return float(block["nested_selection_brier"])

    family = {
        "l1": metrics["baseline_c_l1"],
        "l1l2": metrics["main_l1l2"],
        "l1l2l3": metrics["l3"],
    }
    metrics["accepted_model"] = "l1l2l3"
    metrics["tree_family_nested_vct"] = {k: _sel(v) for k, v in family.items()}
    metrics["used_l3"] = True
    metrics["mix_comparison"] = str(MIX_COMPARISON_PATH)

    _write_json(OUT_DIR / "metrics.json", metrics)
    _write_json(HONEST_BASELINE_PATH, metrics)
    _write_json(OUT_DIR / "time_split.json", split_info)
    print(
        json.dumps(
            _jsonable(
                {
                    "mix": chosen,
                    "accepted_model": metrics["accepted_model"],
                    "cutoff": split_info["cutoff_date"],
                    "cv_brier_nested_vct": metrics["tree_family_nested_vct"],
                    "oof": metrics["oof"],
                }
            ),
            indent=2,
        ),
        flush=True,
    )
    return metrics


def run_one(
    train: pd.DataFrame,
    split_info: dict,
    main_cols: list[str],
    l3_cols: list[str],
    n_locked: int,
    *,
    mix: str,
    vcl_alpha: float | None,
    models: set[str],
) -> dict:
    mix, alpha = resolve_mix(mix, vcl_alpha)
    label = mix_label(mix, alpha)
    work = apply_mix(train, mix, alpha)
    print(f"one-shot mix {label} models {sorted(models)}", flush=True)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict = {
        "split": "date_atomic_manifest_group_cv",
        "mix": label,
        "mix_resolved": mix,
        "vcl_alpha": alpha,
        "split_info": split_info,
        "n_rows": int(len(work)),
        "n_locked_excluded": n_locked,
        "stage": "one",
    }
    if "a" in models:
        p_a = cv_constant(work, mix, alpha)
        persist_oof_parquet(OOF_DIR / "a.parquet", work, p_a)
        metrics["baseline_a"] = {"cv_oof": _tier_packs(work, p_a)}
    if "b" in models:
        p_b = cv_lookup(work, mix, alpha)
        persist_oof_parquet(OOF_DIR / "b.parquet", work, p_b)
        metrics["baseline_b"] = {"cv_oof": _tier_packs(work, p_b)}
    if "l1" in models:
        l1 = cv_lgbm(work, L1, num_leaves=31, name="l1", mix=mix, vcl_alpha=alpha)
        dump_booster_bundle(MODELS_DIR / "l1.pkl", l1)
        metrics["baseline_c_l1"] = _lgbm_metrics_block(work, l1)
        print("L1 nested VCT brier", l1["nested_selection_brier"], flush=True)
    if "l2" in models:
        l2 = cv_lgbm(work, main_cols, num_leaves=63, name="l1l2", mix=mix, vcl_alpha=alpha)
        dump_booster_bundle(MODELS_DIR / "l1l2.pkl", l2)
        metrics["main_l1l2"] = _lgbm_metrics_block(work, l2)
        print("L2 nested VCT brier", l2["nested_selection_brier"], flush=True)
    if "l3" in models:
        l3 = cv_lgbm(work, l3_cols, num_leaves=63, name="l1l2l3", mix=mix, vcl_alpha=alpha)
        dump_booster_bundle(MODELS_DIR / "l1l2l3.pkl", l3)
        dump_booster_bundle(_mix_pkl_path(label), l3)
        deploy = _deploy_from_bundle(work, l3)
        persist_oof_npz(
            _mix_npz_path(label),
            raw=l3["oof"],
            nested=l3["oof_cal"],
            selection_mask=l3["selection_mask"],
            deploy=deploy,
        )
        persist_oof_parquet(_mix_parquet_path(label), work, l3["oof"], nested_p=l3["oof_cal"], deploy_p=deploy)
        metrics["l3"] = _lgbm_metrics_block(work, l3)
        print("L3 nested VCT brier", l3["nested_selection_brier"], flush=True)
    _write_json(OUT_DIR / "metrics.json", metrics)
    print(json.dumps(_jsonable({"mix": label, "models": sorted(models)}), indent=2), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", choices=["vct", "alpha", "vcl_pretrain_vct", "vct_vcl"], default=None)
    parser.add_argument("--vcl-alpha", type=float, default=None)
    parser.add_argument("--stage", choices=["mix", "fixed-reference", "honest-baseline", "one", "enhanced", "l3plus", "select", "scoreplus", "team-prior", "pid-slots", "sequence", "fusion", "publish"], default=None)
    parser.add_argument("--models", default=None, help="comma list: a,b,l1,l2,l3 or all")
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--rebuild-vocab", action="store_true")
    parser.add_argument("--artifact-root", type=Path, default=OUT_DIR / "artifacts")
    parser.add_argument("--model-id", default=None)
    args, _ = parser.parse_known_args()
    stage = args.stage
    if stage is None:
        stage = "mix" if args.mix is None else "one"
    if args.rebuild_manifest:
        raise SystemExit("refusing to rebuild split_manifest from train.py; use write-manifest")
    if stage == "publish":
        serving_path = OUT_DIR / "serving.json"
        serving = {}
        if serving_path.is_file():
            try:
                serving = json.loads(serving_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                raise SystemExit(f"invalid serving sidecar: {serving_path}") from None
        model_id = str(args.model_id or serving.get("default_model") or "").strip()
        if not model_id:
            raise SystemExit("--stage publish requires --model-id or serving.json default_model")
        metrics_path = OUT_DIR / f"{model_id}.json"
        if not metrics_path.is_file():
            metrics_path = OUT_DIR / "metrics.json"
        artifact = publish_phase1_artifact(
            args.artifact_root,
            model_id=model_id,
            bundle_path=MODELS_DIR / f"{model_id}.pkl",
            snapshot_path=resolve_parquet(),
            split_manifest_path=OUT_DIR / "split_manifest.json",
            oof_path=OOF_DIR / f"{model_id}.parquet",
            metrics_path=metrics_path,
            serving_path=serving_path if serving_path.is_file() else None,
        )
        print(json.dumps({"artifact": str(artifact), "model_id": model_id}, ensure_ascii=False))
        return
    if stage == "select":
        payload = write_phase1_selection()
        print(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2))
        return
    if stage in {"sequence", "fusion"}:
        src = str(SRC)
        if src not in sys.path:
            sys.path.insert(0, src)
        from nn.pipeline import load_sequence_frame, run_phase45, run_sequence_models

        if stage == "sequence":
            seq_train, _locked = load_sequence_frame()
            run_sequence_models(seq_train)
        else:
            run_phase45()
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    frame, split_info = load_main(
        create_manifest=False,
        rebuild_manifest=False,
        rebuild_vocab=args.rebuild_vocab,
    )
    n_locked = int((frame["role"] != "development").sum()) if "role" in frame.columns else 0
    train = development_only(frame).reset_index(drop=True)
    l3_extra = l3_with_agents(split_info["agent_feature_cols"])
    main_cols = l1l2_cols(split_info["agent_feature_cols"])
    l3_cols = main_cols + l3_extra
    print(
        f"stage {stage} cutoff {split_info['cutoff_date']} "
        f"series {split_info['n_series']} dev_rows {len(train)} locked_rows {n_locked} "
        f"l1l2 {len(main_cols)} l3 {len(l3_cols)} schema={FEATURE_SCHEMA_VERSION}",
        flush=True,
    )
    if stage == "mix":
        run_mix_comparison(train, split_info, l3_cols)
        return
    if stage == "fixed-reference":
        run_fixed_reference(train, split_info, l3_cols, n_locked)
        return
    if stage == "honest-baseline":
        run_honest_baseline(train, split_info, main_cols, l3_cols, n_locked)
        return
    if stage == "enhanced":
        from enhanced import run_enhanced

        run_enhanced(train, split_info, l3_cols, n_locked, tm=sys.modules[__name__])
        return
    if stage == "l3plus":
        from enhanced import run_l3plus

        run_l3plus(train, split_info, l3_cols, n_locked, tm=sys.modules[__name__])
        return
    if stage == "scoreplus":
        from enhanced import run_scoreplus

        run_scoreplus(train, split_info, l3_cols, n_locked, tm=sys.modules[__name__])
        return
    if stage == "team-prior":
        from enhanced import run_team_prior

        run_team_prior(train, split_info, l3_cols, n_locked, tm=sys.modules[__name__])
        return
    if stage == "pid-slots":
        from enhanced import run_pid_slots

        run_pid_slots(train, split_info, l3_cols, n_locked, tm=sys.modules[__name__])
        return
    mix = args.mix or "vct_vcl"
    vcl_alpha = args.vcl_alpha
    if mix == "alpha" and vcl_alpha is None:
        raise SystemExit("--mix alpha requires --vcl-alpha")
    if mix == "vct_vcl":
        vcl_alpha = 1.0
    models = _parse_models(args.models or "all")
    run_one(train, split_info, main_cols, l3_cols, n_locked, mix=mix, vcl_alpha=vcl_alpha, models=models)


if __name__ == "__main__":
    main()
