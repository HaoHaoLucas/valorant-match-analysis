"""Immutable, hash-verified win-probability artifacts.

Training writes to a staging directory and only exposes an artifact after its
manifest and COMPLETE marker have been written.  Readers reject partial or
tampered directories before touching model files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


MANIFEST = "manifest.json"
COMPLETE = "COMPLETE"
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact_dir(path: Path) -> dict:
    """Return a verified manifest or raise ValueError without loading pickles."""
    path = Path(path)
    marker = path / COMPLETE
    manifest_path = path / MANIFEST
    if not marker.is_file() or not manifest_path.is_file():
        raise ValueError(f"artifact is incomplete: {path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"artifact manifest is unreadable: {path}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("artifact has unsupported manifest schema")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("artifact manifest has no files")
    for rel, expected in files.items():
        if not isinstance(rel, str) or not isinstance(expected, str):
            raise ValueError("artifact manifest has invalid file hash")
        target = (path / rel).resolve()
        if path.resolve() not in target.parents or not target.is_file():
            raise ValueError(f"artifact file missing: {rel}")
        if sha256_file(target) != expected:
            raise ValueError(f"artifact hash mismatch: {rel}")
    return manifest


def validate_phase1_artifact(
    path: Path,
    *,
    expected_feature_schema_version: int | None = None,
) -> dict[str, Any]:
    """Validate the serving contract in addition to immutable file hashes.

    The generic manifest only proves that files were copied consistently.  A
    Phase 1 runtime also needs to know that its snapshot, split, model feature
    schema, vocabulary, and selected calibrator belong to the same artifact.
    This function deliberately does not unpickle the model; callers compare
    the bundle fields to this verified metadata after loading it.
    """
    manifest = validate_artifact_dir(path)
    metadata = manifest.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("phase1 artifact has invalid metadata")
    model_id = metadata.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("phase1 artifact has no model_id")
    if metadata.get("seed_count") != 3:
        raise ValueError("phase1 artifact requires exactly three seed models")
    schema = metadata.get("feature_schema_version")
    if not isinstance(schema, int):
        raise ValueError("phase1 artifact has invalid feature schema")
    if expected_feature_schema_version is not None and schema != expected_feature_schema_version:
        raise ValueError(
            f"feature schema mismatch: artifact={schema} runtime={expected_feature_schema_version}"
        )
    columns = metadata.get("feature_columns")
    if not isinstance(columns, list) or not columns or not all(isinstance(col, str) for col in columns):
        raise ValueError("phase1 artifact has invalid feature columns")
    categories = metadata.get("category_vocabulary")
    if not isinstance(categories, dict):
        raise ValueError("phase1 artifact has invalid category vocabulary")
    calibrator = metadata.get("calibrator")
    if calibrator not in {"raw", "beta", "blend_beta_0.5"}:
        raise ValueError("phase1 artifact has invalid calibrator")

    files = manifest["files"]
    required = {
        "snapshots.parquet",
        "split_manifest.json",
        "map_meta.parquet",
        "agent_pool.json",
        "weapon_pool.json",
        "pid_pool.json",
        "oof.parquet",
        "metrics.json",
        "phase1_selection.json",
        f"models/{model_id}.pkl",
    }
    missing = sorted(required - set(files))
    if missing:
        raise ValueError(f"phase1 artifact missing required files: {missing}")
    contracts = {
        "snapshot_sha256": "snapshots.parquet",
        "split_manifest_sha256": "split_manifest.json",
        "map_meta_sha256": "map_meta.parquet",
        "agent_pool_sha256": "agent_pool.json",
        "weapon_pool_sha256": "weapon_pool.json",
        "pid_pool_sha256": "pid_pool.json",
        "model_sha256": f"models/{model_id}.pkl",
        "oof_sha256": "oof.parquet",
        "metrics_sha256": "metrics.json",
        "selection_sha256": "phase1_selection.json",
    }
    for key, rel in contracts.items():
        if metadata.get(key) != files[rel]:
            raise ValueError(f"phase1 artifact {key} contract mismatch")
    input_sha = metadata.get("input_sha256")
    if not isinstance(input_sha, str) or not input_sha:
        raise ValueError("phase1 artifact has invalid training input hash")
    return manifest


def publish_artifact(
    artifact_root: Path,
    name: str,
    files: Mapping[str, Path],
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Copy a self-contained artifact and atomically publish its version directory.

    `files` maps relative destinations (for example `models/enhanced.pkl`) to
    immutable source files. The returned directory has a unique version name,
    so publishing never overwrites a live artifact.
    """
    if not files:
        raise ValueError("cannot publish an empty artifact")
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    version = f"{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    staging = root / f".{version}.staging"
    final = root / version
    if staging.exists() or final.exists():
        raise FileExistsError(final)
    try:
        hashes: dict[str, str] = {}
        for rel, source in files.items():
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"artifact path must be relative: {rel}")
            source = Path(source)
            if not source.is_file():
                raise FileNotFoundError(source)
            dest = staging / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            hashes[rel_path.as_posix()] = sha256_file(dest)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": hashes,
            "metadata": dict(metadata or {}),
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
        (staging / COMPLETE).write_text("complete\n", encoding="ascii")
        # Verify before exposing it; os.replace is atomic for same-volume dirs.
        validate_artifact_dir(staging)
        os.replace(staging, final)
        return final
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
