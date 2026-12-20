"""LightGBM win-prob adapter. The only API module that touches src/lightgbm."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from .base import RoundCurve, curve_payload
from .registry import default_id, replace_all
from ..local_lightgbm import local_lightgbm_module

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else ROOT
)
SRC = ROOT / "src"
LGB_DIR = SRC / "lightgbm"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
OUT_DIR = DATA_ROOT / "exports" / "winprob" / "lightgbm"
PARQUET = OUT_DIR / "snapshots.parquet"
MODELS_DIR = OUT_DIR / "models"
METRICS = OUT_DIR / "metrics.json"

SERVING_SIDECAR = OUT_DIR / "serving.json"
SERVING_MODELS = ("enhanced", "l1l2l3", "l1l2", "l1")
DEFAULT_MODEL_ID = "enhanced"

DISPLAY_NAMES = {
    "enhanced": "Enhanced",
    "l1": "L1",
    "l1l2": "L1+L2",
    "l1l2l3": "L1+L2+L3",
}

_LOCK = threading.Lock()
_RT = None
_FP: tuple[tuple[str, int, int], ...] | None = None
_LOADED_AT: str | None = None
_WATCH_STARTED = False
_ARTIFACT_CONTRACT_CACHE: dict[Path, tuple[tuple[tuple[str, int, int], ...], dict[str, Any]]] = {}


def _artifact_stat_fingerprint(artifact: Path, manifest: dict[str, Any]) -> tuple[tuple[str, int, int], ...] | None:
    """Cheap change detector for a previously hash-verified immutable artifact."""
    files = manifest.get("files")
    if not isinstance(files, dict):
        return None
    paths = [artifact / "manifest.json", artifact / "COMPLETE"]
    paths.extend(artifact / str(rel) for rel in files)
    items: list[tuple[str, int, int]] = []
    try:
        for path in paths:
            stat = path.stat()
            if not path.is_file():
                return None
            items.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
    except OSError:
        return None
    return tuple(sorted(items))


def _artifact_contract(artifact: Path) -> dict[str, Any]:
    artifacts = local_lightgbm_module("artifacts")
    columns = local_lightgbm_module("columns")
    artifact = Path(artifact).resolve()
    cached = _ARTIFACT_CONTRACT_CACHE.get(artifact)
    if cached is not None:
        cached_fp, cached_manifest = cached
        if _artifact_stat_fingerprint(artifact, cached_manifest) == cached_fp:
            return cached_manifest
    manifest = artifacts.validate_phase1_artifact(
        artifact,
        expected_feature_schema_version=columns.FEATURE_SCHEMA_VERSION,
    )
    fingerprint = _artifact_stat_fingerprint(artifact, manifest)
    if fingerprint is None:
        raise ValueError("artifact changed while its contract was being verified")
    _ARTIFACT_CONTRACT_CACHE[artifact] = (fingerprint, manifest)
    return manifest


def _artifact_paths(*, strict: bool = False) -> tuple[Path, Path, Path, Path | None]:
    """Use a complete, hash-verified artifact when configured, else legacy paths."""
    configured = os.environ.get("WINPROB_ARTIFACT_DIR", "").strip()
    if configured:
        try:
            artifact = Path(configured).expanduser().resolve()
            _artifact_contract(artifact)
            parquet = artifact / "snapshots.parquet"
            models = artifact / "models"
            sidecar = artifact / "serving.json"
            if not parquet.is_file() or not models.is_dir():
                raise ValueError("artifact requires snapshots.parquet and models/")
            return parquet, models, sidecar, artifact
        except Exception as exc:
            if strict:
                raise ValueError(f"configured artifact rejected: {exc}") from exc
            # A bad publish must never take down a working legacy runtime.
            print(f"artifact rejected, using legacy models: {exc}", flush=True)
    return PARQUET, MODELS_DIR, SERVING_SIDECAR, None


def _import_train():
    if str(LGB_DIR) not in sys.path:
        sys.path.insert(0, str(LGB_DIR))
    import train as train_mod

    return train_mod


def source_fingerprint() -> tuple[tuple[str, int, int], ...]:
    parquet, models_dir, sidecar, artifact = _artifact_paths()
    paths = [parquet, sidecar, *sorted(models_dir.glob("*.pkl"))]
    if artifact is not None:
        paths.extend([artifact / "manifest.json", artifact / "COMPLETE"])
    else:
        paths.append(METRICS)
    items: list[tuple[str, int, int]] = []
    for path in paths:
        if not path.exists():
            continue
        st = path.stat()
        items.append((str(path), int(st.st_mtime_ns), int(st.st_size)))
    return tuple(items)


def source_mtime_iso() -> str | None:
    if not _FP:
        return None
    latest = max((ns for _, ns, _ in _FP), default=0)
    if not latest:
        return None
    return datetime.fromtimestamp(latest / 1e9, tz=timezone.utc).isoformat()


def loaded_at() -> str | None:
    return _LOADED_AT


def _artifact_frame(parquet: Path, features: list[str], map_meta, paths: dict[str, Path]):
    """Apply the same frozen preprocessing without copying the entire snapshot table in joins."""
    import pyarrow.parquet as pq

    keys = {"series_id", "map_id", "round_num", "t", "action_ms", "is_main_eval",
            "sample_kind", "terminal_t", "is_terminal", "y"}
    inputs = {"map_id", "series_id", "tier", "event_name", "circuit", "planted",
              "replay_ms_since_plant", "spike_ms_left"}
    for side in ("atk", "def"):
        inputs.add(f"{side}_alive_agents")
        for i in range(1, 6):
            inputs.add(f"{side}_weapon_{i}")
            if f"{side}_pid_id_{i}" in features:
                inputs.add(f"{side}_pid_{i}")
    wanted = keys | set(features)
    with pq.ParquetFile(parquet) as source:
        available = set(source.schema_arrow.names)
        slim = source.read(sorted(inputs & available), use_threads=False).to_pandas()
        slim["_snapshot_index"] = pd.RangeIndex(len(slim))
        encoded, _ = map_meta.attach_time_and_agents(slim, **paths)
        if not pd.Index(encoded["_snapshot_index"]).equals(pd.RangeIndex(len(slim))):
            raise ValueError("artifact preprocessing changed snapshot order")
        columns = {c: encoded[c] for c in encoded if c in wanted}
        del slim, encoded
        # Limit peak memory while materializing numeric columns. This also
        # avoids reading hundreds of unused research columns from the artifact.
        remaining = sorted((wanted & available) - set(columns))
        for i in range(0, len(remaining), 16):
            batch = source.read(remaining[i:i + 16], use_threads=False).to_pandas(split_blocks=True)
            columns.update({c: batch[c] for c in batch})
    return pd.DataFrame(columns, copy=False)


class LightGBMRuntime:
    def __init__(
        self,
        parquet: Path = PARQUET,
        models_dir: Path = MODELS_DIR,
        *,
        artifact_manifest: dict[str, Any] | None = None,
        artifact_dir: Path | None = None,
    ) -> None:
        self._train = _import_train()
        self._models_dir = Path(models_dir)
        self._artifact_metadata = (
            dict(artifact_manifest.get("metadata") or {}) if artifact_manifest is not None else None
        )
        map_meta = local_lightgbm_module("map_meta")
        preprocessing_paths: dict[str, Path] = {}
        if self._artifact_metadata is not None:
            root = Path(artifact_dir) if artifact_dir is not None else Path(parquet).parent
            preprocessing_paths = {
                "meta_path": root / "map_meta.parquet",
                "manifest_path": root / "split_manifest.json",
                "agent_path": root / "agent_pool.json",
                "weapon_path": root / "weapon_pool.json",
                "pid_path": root / "pid_pool.json",
            }
            self._frame = _artifact_frame(
                parquet, self._artifact_metadata["feature_columns"], map_meta, preprocessing_paths,
            )
        else:
            self._frame, _ = map_meta.attach_time_and_agents(pd.read_parquet(parquet))
        self._bundles: dict[str, dict[str, Any]] = {}

    def load_bundle(self, model_id: str) -> dict[str, Any] | None:
        if self._artifact_metadata is not None and model_id != self._artifact_metadata["model_id"]:
            return None
        path = self._models_dir / f"{model_id}.pkl"
        if not path.exists():
            if self._artifact_metadata is not None:
                raise ValueError(f"artifact model is missing: {path.name}")
            return None
        if model_id in self._bundles:
            return self._bundles[model_id]
        bundle = self._train.load_booster_bundle(path)
        if self._artifact_metadata is not None:
            meta = self._artifact_metadata
            if bundle.get("feature_schema_version") != meta["feature_schema_version"]:
                raise ValueError("artifact bundle feature schema mismatch")
            if list(bundle.get("cols") or []) != list(meta["feature_columns"]):
                raise ValueError("artifact bundle feature columns mismatch")
            expected_vocab = json.dumps(meta["category_vocabulary"], sort_keys=True, separators=(",", ":"))
            actual_vocab = json.dumps(bundle.get("cat_categories") or {}, sort_keys=True, separators=(",", ":"))
            if actual_vocab != expected_vocab:
                raise ValueError("artifact bundle category vocabulary mismatch")
            if len(bundle.get("boosters") or []) != 3:
                raise ValueError("artifact bundle must contain exactly three seed boosters")
            if bundle.get("calibrator") != meta["calibrator"] or bundle.get("cal") is None:
                raise ValueError("artifact bundle calibration mismatch")
        missing = [c for c in bundle["cols"] if c not in self._frame.columns]
        if missing:
            if self._artifact_metadata is not None:
                raise ValueError(f"artifact snapshot is missing model columns: {missing[:8]}")
            print(f"skip {model_id}: missing {missing[:8]}", flush=True)
            return None
        self._bundles[model_id] = bundle
        return bundle

    def predict_round(self, model_id: str, map_id: str, round_num: int) -> RoundCurve:
        return self._predict_cached(model_id, str(map_id), int(round_num))

    @lru_cache(maxsize=256)
    def _predict_cached(self, model_id: str, map_id: str, round_num: int) -> RoundCurve:
        bundle = self._bundles.get(model_id) or self.load_bundle(model_id)
        if bundle is None:
            raise KeyError(f"model {model_id} is not loadable")
        sub = self._frame[
            (self._frame["map_id"].astype(str) == str(map_id))
            & (self._frame["round_num"] == int(round_num))
        ]
        sample = local_lightgbm_module("sample")
        sub = sample.service_frame(sub).reset_index(drop=True)
        if sub.empty:
            raise KeyError(f"no snapshots for {map_id} round {round_num}")
        is_term = sub["is_terminal"].to_numpy()
        p = [0.0] * len(sub)
        live = sub.loc[~is_term]
        if len(live):
            _, cal = self._train.predict_ensemble(bundle, live)
            live_i = 0
            for i, flag in enumerate(is_term):
                if flag:
                    continue
                p[i] = float(cal[live_i])
                live_i += 1
        if "y" in sub.columns:
            yvals = sub["y"].to_numpy(dtype=float)
            for i, flag in enumerate(is_term):
                if flag:
                    p[i] = float(yvals[i])
        points = []
        for row, prob in zip(sub.itertuples(index=False), p):
            action = float(getattr(row, "action_ms"))
            points.append(
                {
                    "t_ms": float(getattr(row, "t")),
                    "action_s": action / 1000.0,
                    "p_atk": float(prob),
                    "is_terminal": bool(getattr(row, "is_terminal", False)),
                }
            )
        terminal_t, y = _frame_terminal_meta(sub)
        return curve_payload(
            model_id, str(map_id), int(round_num), points, terminal_t=terminal_t, y=y
        )


class LightGBMWinProb:
    def __init__(self, model_id: str, name: str, runtime: LightGBMRuntime) -> None:
        self.id = model_id
        self.name = name
        self._rt = runtime

    def predict_round(self, map_id: str, round_num: int) -> RoundCurve:
        return self._rt.predict_round(self.id, map_id, round_num)


def load_serving_sidecar(path: Path | None = None) -> dict[str, Any]:
    """Optional sidecar; metrics.json has no accepted_model and must not be the source."""
    target = path or SERVING_SIDECAR
    if not target.exists():
        return {}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def serving_model_ids(sidecar: dict[str, Any] | None = None) -> tuple[str, ...]:
    raw = (sidecar or {}).get("models")
    if isinstance(raw, list) and raw:
        return tuple(str(item) for item in raw)
    return SERVING_MODELS


def resolve_serving_default(
    sidecar: dict[str, Any] | None,
    loaded: list[str],
    *,
    fallback: str = DEFAULT_MODEL_ID,
) -> str:
    if not loaded:
        raise RuntimeError("no LightGBM model pickle could be loaded")
    preferred = str((sidecar or {}).get("default_model") or fallback)
    if preferred in loaded:
        return preferred
    if fallback in loaded:
        return fallback
    return loaded[0]


def _frame_terminal_meta(frame: pd.DataFrame) -> tuple[float | None, float | None]:
    terminal_t: float | None = None
    y: float | None = None
    if "terminal_t" in frame.columns:
        series = frame["terminal_t"].dropna()
        if len(series):
            terminal_t = float(series.iloc[0])
    if terminal_t is None and "is_terminal" in frame.columns and "t" in frame.columns:
        term_t = frame.loc[frame["is_terminal"].astype(bool), "t"]
        if len(term_t):
            terminal_t = float(term_t.iloc[-1])
    if "y" in frame.columns:
        yseries = frame["y"].dropna()
        if len(yseries):
            y = float(yseries.iloc[-1])
    return terminal_t, y


def _install_runtime(rt: LightGBMRuntime, sidecar_path: Path | None = None) -> list[str]:
    sidecar = load_serving_sidecar(sidecar_path)
    models: list[LightGBMWinProb] = []
    model_ids = (
        (str(rt._artifact_metadata["model_id"]),)
        if rt._artifact_metadata is not None
        else serving_model_ids(sidecar)
    )
    for model_id in model_ids:
        if rt.load_bundle(model_id) is None:
            continue
        models.append(LightGBMWinProb(model_id, DISPLAY_NAMES.get(model_id, model_id), rt))
    if not models:
        raise RuntimeError("no LightGBM model pickle could be loaded")
    loaded = [m.id for m in models]
    default = resolve_serving_default(sidecar, loaded)
    replace_all(models, default)
    return loaded


def ensure_fresh() -> bool:
    """Reload pickle/parquet when mtime or size changes. Returns True if swapped."""
    global _RT, _FP, _LOADED_AT
    fp = source_fingerprint()
    if fp == _FP and _RT is not None:
        return False
    with _LOCK:
        fp = source_fingerprint()
        if fp == _FP and _RT is not None:
            return False
        configured = os.environ.get("WINPROB_ARTIFACT_DIR", "").strip()
        if configured:
            try:
                _artifact_paths(strict=True)
            except Exception as exc:
                if _RT is not None:
                    print(f"configured artifact rejected, keeping current runtime: {exc}", flush=True)
                    return False
                raise ValueError(f"configured artifact rejected: {exc}") from exc
        time.sleep(0.2)
        fp2 = source_fingerprint()
        if fp2 != fp:
            return False
        try:
            parquet, models_dir, sidecar, artifact = _artifact_paths(
                strict=bool(configured and _RT is not None)
            )
            manifest = _artifact_contract(artifact) if artifact is not None else None
            rt = LightGBMRuntime(
                parquet,
                models_dir,
                artifact_manifest=manifest,
                artifact_dir=artifact,
            )
            loaded = _install_runtime(rt, sidecar)
            from .. import catalog_index

            catalog_index.invalidate_caches()
            _RT = rt
            _FP = fp2
            _LOADED_AT = datetime.now(timezone.utc).isoformat()
            print(f"loaded models {loaded} default={default_id()}", flush=True)
            return True
        except Exception as exc:
            print(f"model reload failed, keeping previous: {exc}", flush=True)
            if _RT is None:
                raise
            return False


def start_watcher(interval_s: float = 3.0) -> None:
    global _WATCH_STARTED
    if _WATCH_STARTED:
        return
    _WATCH_STARTED = True

    def loop() -> None:
        while True:
            time.sleep(interval_s)
            try:
                ensure_fresh()
            except Exception as exc:
                print(f"model watch error: {exc}", flush=True)

    threading.Thread(target=loop, name="model-watch", daemon=True).start()


def load_lightgbm_models() -> None:
    ensure_fresh()
