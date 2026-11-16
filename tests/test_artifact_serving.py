from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lightgbm.artifacts import (
    publish_artifact,
    sha256_file,
    validate_artifact_dir,
    validate_phase1_artifact,
)


def _publish_phase1(tmp_path: Path, *, schema_version: int | None = None) -> Path:
    from lightgbm.columns import FEATURE_SCHEMA_VERSION

    snapshot = tmp_path / "snapshot.bin"
    model = tmp_path / "model.pkl"
    split = tmp_path / "split.json"
    oof = tmp_path / "oof.parquet"
    metrics = tmp_path / "metrics.json"
    map_meta = tmp_path / "map_meta.parquet"
    agent_pool = tmp_path / "agent_pool.json"
    weapon_pool = tmp_path / "weapon_pool.json"
    pid_pool = tmp_path / "pid_pool.json"
    selection = tmp_path / "phase1_selection.json"
    snapshot.write_bytes(b"snapshots")
    model.write_bytes(b"model")
    split.write_text("{}", encoding="utf-8")
    oof.write_bytes(b"oof")
    metrics.write_text("{}", encoding="utf-8")
    map_meta.write_bytes(b"map-meta")
    agent_pool.write_text("[]", encoding="utf-8")
    weapon_pool.write_text("[]", encoding="utf-8")
    pid_pool.write_text("[]", encoding="utf-8")
    selection.write_text("{}", encoding="utf-8")
    return publish_artifact(
        tmp_path / "artifacts",
        "phase1",
        {
            "snapshots.parquet": snapshot,
            "models/enhanced.pkl": model,
            "split_manifest.json": split,
            "map_meta.parquet": map_meta,
            "agent_pool.json": agent_pool,
            "weapon_pool.json": weapon_pool,
            "pid_pool.json": pid_pool,
            "oof.parquet": oof,
            "metrics.json": metrics,
            "phase1_selection.json": selection,
        },
        metadata={
            "model_id": "enhanced",
            "seed_count": 3,
            "feature_schema_version": FEATURE_SCHEMA_VERSION if schema_version is None else schema_version,
            "feature_columns": ["feature"],
            "category_vocabulary": {},
            "calibrator": "raw",
            "input_sha256": "test-input",
            "snapshot_sha256": sha256_file(snapshot),
            "split_manifest_sha256": sha256_file(split),
            "map_meta_sha256": sha256_file(map_meta),
            "agent_pool_sha256": sha256_file(agent_pool),
            "weapon_pool_sha256": sha256_file(weapon_pool),
            "pid_pool_sha256": sha256_file(pid_pool),
            "model_sha256": sha256_file(model),
            "oof_sha256": sha256_file(oof),
            "metrics_sha256": sha256_file(metrics),
            "selection_sha256": sha256_file(selection),
        },
    )


def test_artifact_publish_is_complete_and_hash_verified(tmp_path: Path):
    snapshot = tmp_path / "snapshot.bin"
    model = tmp_path / "model.pkl"
    snapshot.write_bytes(b"snapshots")
    model.write_bytes(b"model")
    artifact = publish_artifact(
        tmp_path / "artifacts",
        "phase1",
        {"snapshots.parquet": snapshot, "models/enhanced.pkl": model},
        metadata={"model": "enhanced", "seeds": [0, 1, 2]},
    )
    manifest = validate_artifact_dir(artifact)
    assert manifest["metadata"]["seeds"] == [0, 1, 2]
    assert (artifact / "COMPLETE").is_file()

    (artifact / "models" / "enhanced.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_artifact_dir(artifact)


def test_api_uses_only_a_verified_artifact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from api.models.lightgbm import _artifact_paths

    artifact = _publish_phase1(tmp_path)
    monkeypatch.setenv("WINPROB_ARTIFACT_DIR", str(artifact))
    parquet, models, _sidecar, active = _artifact_paths()
    assert active == artifact.resolve()
    assert parquet == artifact / "snapshots.parquet"
    assert models == artifact / "models"

    (artifact / "snapshots.parquet").write_bytes(b"tampered")
    parquet, models, _sidecar, active = _artifact_paths()
    assert active is None
    assert parquet.name == "snapshots.parquet"
    assert models.name == "models"


def test_phase1_contract_rejects_schema_mismatch(tmp_path: Path):
    from lightgbm.columns import FEATURE_SCHEMA_VERSION

    artifact = _publish_phase1(tmp_path, schema_version=FEATURE_SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="feature schema mismatch"):
        validate_phase1_artifact(
            artifact,
            expected_feature_schema_version=FEATURE_SCHEMA_VERSION,
        )


def test_training_input_hash_tracks_values_dates_categories_and_vocab(tmp_path: Path):
    from lightgbm.train import training_input_sha256

    deps = {
        "split_manifest": tmp_path / "split.json",
        "map_meta": tmp_path / "meta.parquet",
        "agent_pool": tmp_path / "agents.json",
    }
    for path in deps.values():
        path.write_text("before", encoding="utf-8")
    frame = pd.DataFrame(
        {
            "series_id": ["s1", "s2"],
            "start_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "feature": [1.0, 2.0],
            "map": pd.Categorical(["ascent", "bind"], categories=["ascent", "bind"]),
            "y": [0.0, 1.0],
        }
    )
    baseline = training_input_sha256(frame, dependency_paths=deps)
    changed_value = frame.copy()
    changed_value.loc[0, "feature"] = 1.5
    assert training_input_sha256(changed_value, dependency_paths=deps) != baseline
    changed_date = frame.copy()
    changed_date.loc[0, "start_date"] = pd.Timestamp("2026-01-03")
    assert training_input_sha256(changed_date, dependency_paths=deps) != baseline
    changed_categories = frame.copy()
    changed_categories["map"] = pd.Categorical(
        changed_categories["map"], categories=["bind", "ascent"]
    )
    assert training_input_sha256(changed_categories, dependency_paths=deps) != baseline
    deps["agent_pool"].write_text("after", encoding="utf-8")
    assert training_input_sha256(frame, dependency_paths=deps) != baseline


def test_publish_rejects_model_that_is_not_frozen_winner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import pickle

    import lightgbm.train as train_mod
    from lightgbm.columns import FEATURE_SCHEMA_VERSION

    snapshot = tmp_path / "snapshots.parquet"
    split = tmp_path / "split_manifest.json"
    oof = tmp_path / "enhanced.parquet"
    metrics = tmp_path / "enhanced.json"
    model = tmp_path / "enhanced.pkl"
    for path in (snapshot, split, oof):
        path.write_bytes(b"source")
    metrics.write_text('{"input_sha256":"input"}', encoding="utf-8")
    with model.open("wb") as handle:
        pickle.dump(
            {
                "boosters": ["a", "b", "c"],
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "cols": ["feature"],
                "cat_categories": {},
                "calibrator": "raw",
                "input_sha256": "input",
            },
            handle,
        )
    for name in ("map_meta.parquet", "agent_pool.json", "weapon_pool.json", "pid_pool.json"):
        (tmp_path / name).write_bytes(b"metadata")
    (tmp_path / "phase1_selection.json").write_text(
        '{"winner":"l3plus","winner_metrics_file":"l3plus.json"}', encoding="utf-8"
    )
    monkeypatch.setattr(train_mod, "OUT_DIR", tmp_path)
    monkeypatch.setattr(train_mod, "META_PATH", tmp_path / "map_meta.parquet")
    monkeypatch.setattr(train_mod, "AGENT_POOL_PATH", tmp_path / "agent_pool.json")
    monkeypatch.setattr(train_mod, "WEAPON_POOL_PATH", tmp_path / "weapon_pool.json")
    monkeypatch.setattr(train_mod, "PID_POOL_PATH", tmp_path / "pid_pool.json")

    with pytest.raises(ValueError, match="not the frozen Phase 1 winner"):
        train_mod.publish_phase1_artifact(
            tmp_path / "artifacts",
            model_id="enhanced",
            bundle_path=model,
            snapshot_path=snapshot,
            split_manifest_path=split,
            oof_path=oof,
            metrics_path=metrics,
        )


def test_invalid_configured_artifact_keeps_live_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import api.models.lightgbm as adapter

    live_runtime = object()
    monkeypatch.setattr(adapter, "_RT", live_runtime)
    monkeypatch.setattr(adapter, "_FP", (("old", 1, 1),))
    monkeypatch.setattr(adapter, "source_fingerprint", lambda: (("new", 2, 2),))
    monkeypatch.setenv("WINPROB_ARTIFACT_DIR", str(tmp_path / "missing-artifact"))

    assert adapter.ensure_fresh() is False
    assert adapter._RT is live_runtime


def test_invalid_configured_artifact_is_rejected_on_cold_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    import api.models.lightgbm as adapter

    monkeypatch.setattr(adapter, "_RT", None)
    monkeypatch.setattr(adapter, "_FP", None)
    monkeypatch.setattr(adapter, "source_fingerprint", lambda: (("new", 2, 2),))
    monkeypatch.setenv("WINPROB_ARTIFACT_DIR", str(tmp_path / "missing-artifact"))

    with pytest.raises(ValueError, match="configured artifact rejected"):
        adapter.ensure_fresh()


def test_artifact_runtime_rejects_missing_model_and_snapshot_columns(tmp_path: Path):
    from types import SimpleNamespace

    from api.models.lightgbm import LightGBMRuntime
    from lightgbm.columns import FEATURE_SCHEMA_VERSION

    runtime = object.__new__(LightGBMRuntime)
    runtime._artifact_metadata = {
        "model_id": "enhanced",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_columns": ["required_feature"],
        "category_vocabulary": {},
        "calibrator": "raw",
    }
    runtime._models_dir = tmp_path / "models"
    runtime._models_dir.mkdir()
    runtime._bundles = {}
    runtime._frame = pd.DataFrame({"other_feature": [1.0]})
    runtime._train = SimpleNamespace(
        load_booster_bundle=lambda _path: {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "cols": ["required_feature"],
            "cat_categories": {},
            "boosters": [object(), object(), object()],
            "calibrator": "raw",
            "cal": object(),
        }
    )

    with pytest.raises(ValueError, match="artifact model is missing"):
        runtime.load_bundle("enhanced")

    (runtime._models_dir / "enhanced.pkl").write_bytes(b"model")
    with pytest.raises(ValueError, match="snapshot is missing model columns"):
        runtime.load_bundle("enhanced")


def test_published_artifact_curve_matches_reloaded_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Optional full-data contract test for a concrete published artifact."""
    artifact = os.environ.get("WINPROB_TEST_ARTIFACT_DIR")
    if not artifact:
        pytest.skip("set WINPROB_TEST_ARTIFACT_DIR to run the published-artifact integration check")

    import api.models.lightgbm as adapter
    from api.local_lightgbm import local_lightgbm_module

    monkeypatch.setenv("WINPROB_ARTIFACT_DIR", artifact)
    monkeypatch.setattr(adapter, "_RT", None)
    monkeypatch.setattr(adapter, "_FP", None)
    # A published artifact must not depend on mutable workspace preprocessing
    # files. Runtime supplies explicit paths from the artifact instead.
    map_meta = local_lightgbm_module("map_meta")
    missing_root = tmp_path / "global-metadata-must-not-be-read"
    monkeypatch.setattr(map_meta, "META_PATH", missing_root / "map_meta.parquet")
    monkeypatch.setattr(map_meta, "SPLIT_MANIFEST", missing_root / "split_manifest.json")
    monkeypatch.setattr(map_meta, "AGENT_POOL_PATH", missing_root / "agent_pool.json")
    monkeypatch.setattr(map_meta, "WEAPON_POOL_PATH", missing_root / "weapon_pool.json")
    monkeypatch.setattr(map_meta, "PID_POOL_PATH", missing_root / "pid_pool.json")
    assert adapter.ensure_fresh()
    runtime = adapter._RT
    assert runtime is not None

    model_id = str(runtime._artifact_metadata["model_id"])
    terminal_row = runtime._frame.loc[runtime._frame["is_terminal"].astype(bool)].iloc[0]
    map_id = str(terminal_row["map_id"])
    round_num = int(terminal_row["round_num"])
    curve = runtime.predict_round(model_id, map_id, round_num)

    service_frame = local_lightgbm_module("sample").service_frame

    source = runtime._frame.loc[
        (runtime._frame["map_id"].astype(str) == map_id)
        & (runtime._frame["round_num"] == round_num)
    ]
    served = service_frame(source).reset_index(drop=True)
    bundle = runtime.load_bundle(model_id)
    assert bundle is not None
    live = served.loc[~served["is_terminal"].astype(bool)]
    _raw, expected = runtime._train.predict_ensemble(bundle, live)
    actual = np.asarray(
        [point["p_atk"] for point in curve["points"] if not point["is_terminal"]], dtype=float
    )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-8)

    terminal_y = served.loc[served["is_terminal"].astype(bool), "y"].to_numpy(dtype=float)
    terminal_p = np.asarray(
        [point["p_atk"] for point in curve["points"] if point["is_terminal"]], dtype=float
    )
    assert len(terminal_p) >= 1
    np.testing.assert_allclose(terminal_p, terminal_y[-1], rtol=0.0, atol=0.0)
