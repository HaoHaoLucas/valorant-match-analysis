"""External avatar detection and circle-reference comparison.

This module never trains a model, changes the active review configuration, or
writes external source pixels.  It prepares a frozen view of the existing
grouped-pilot split, recovers an automatic avatar-circle reference from the
original boxes, predicts with three pinned checkpoints, and writes a
traceable comparison report under an ignored export directory.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np

from . import store
from .player_icon_finetune import _iou, _percentile


VERSION = "player-icon-external-eval-1"
CONVERSION_VERSION = "external-avatar-circle-reference-1"
ROOT = store.ROOT / "yolo/player-icons-external-eval"
PUBLIC_ROOT = store.ROOT / "yolo/player-icons-public/v7"
PUBLIC_MANIFEST = PUBLIC_ROOT / "grouped-pilot/manifest.json"
FINETUNE_RUN = store.ROOT / "yolo/player-icons-finetune/b35bdc17056e5d1701b0"
CIRCLE_RUN = store.ROOT / "yolo/player-icons-circle-v2/3a73db61272211e53e50"
ACTIVE = store.ROOT / "yolo/player-icons-finetune/active.json"
ACTIVATION = CIRCLE_RUN / "activation.json"
ASSISTANCE = CIRCLE_RUN / "model-assistance.json"
RIB_BATCH = store.ROOT / "yolo/player-icons-rib/snapshot-sampled/07a0c1b5194690fb4d66"
SNAPSHOT = RIB_BATCH / "snapshots/3356db19cd25cba3d898"

SPLITS = ("test", "val")
SOURCE_SPLIT = {"Pearl": "test", "icebox": "val"}
MODEL_SPECS = (
    {
        "id": "old54",
        "label": "原外部 54 类模型",
        "short": "old54",
        "metadata": PUBLIC_ROOT / "candidate-model.json",
        "hash_prefix": "a668b688",
        "note": "外部 3,504/32/10 原始导出的分组训练模型；合并 54 类为单类。",
    },
    {
        "id": "mixed",
        "label": "外部+本地混训单类模型",
        "short": "mixed",
        "metadata": FINETUNE_RUN / "candidate-model.json",
        "hash_prefix": "dc96fd5d",
        "note": "从外部 54 类权重重建单类分支，混训外部训练集与 27 张本地 RIB 帧（20 次重复）；未启用。",
    },
    {
        "id": "circle",
        "label": "当前圆心模型",
        "short": "circle",
        "metadata": CIRCLE_RUN / "folds/final-all-27/candidate-model.json",
        "hash_prefix": "3037c8a7",
        "note": "以同一单类初始化，仅用 27 张本地 RIB 帧训练；采用 last.pt；当前作为标注页附加圆心建议。",
    },
)

CONVERSION_POLICY = {
    "version": CONVERSION_VERSION,
    "radius_short_min": 0.30,
    "radius_short_max": 0.60,
    "radius_native_min": 4.0,
    "radius_native_max": 32.0,
    "radius_coarse_step_px": 1.0,
    "radius_fine_step_px": 0.25,
    "center_coarse_step_px": 1.0,
    "center_fine_step_px": 0.25,
    "center_fine_radius_px": 1.0,
    "samples": 72,
    "sectors": 8,
    "edge_tolerance_px": 1.5,
    "min_ring_support": 0.875,
    "min_sector_support": 0.50,
    "min_ring_score": 160.0,
    "min_core_std": 20.0,
    "min_colour_edge_ratio": 0.35,
    "min_peak_ratio": 1.12,
    "peak_separation_radius_frac": 0.30,
    "max_center_shift_short_frac": 0.40,
    "min_circle_box_containment": 0.85,
    "shared_center_px": 2.5,
    "shared_center_radius_frac": 0.35,
    "overlap_ratio": 0.15,
    "box_size_local": 18,
    "local_width": 415,
    "external_width": 640,
    "canny_low": 30,
    "canny_high": 90,
    "radial_gradient_threshold": 70.0,
    "radial_alignment_threshold": 0.80,
    "core_radius_frac": 0.55,
    "rim_inner_frac": 0.85,
    "rim_outer_frac": 1.15,
    "colour_saturation_min": 40,
    "colour_value_min": 80,
    "confidence_cache_min": 0.001,
    "working_confidence": 0.25,
    "nms_iou": 0.50,
    "inference_size": 640,
    "equiv_width": 415,
    "equiv_error_px": 3.0,
}

RESULT_LAYOUT = (
    "manifest.json",
    "input.json",
    "protected-before.json",
    "conversion/targets.json",
    "conversion/summary.json",
    "conversion/frozen.json",
    "predictions/old54.json",
    "predictions/mixed.json",
    "predictions/circle.json",
    "metrics.json",
    "per-image.csv",
    "per-target.csv",
    "failures.json",
    "report.json",
    "report.md",
    "report.html",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _read(path: Path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text(path: Path, value: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(value, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _digest(value) -> str:
    return store.digest(value)


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _center(box) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _box_from_xywh(x: float, y: float, w: float, h: float, width: int, height: int):
    return [(x - w / 2.0) * width, (y - h / 2.0) * height,
            (x + w / 2.0) * width, (y + h / 2.0) * height]


def _clip_box(box, width: int, height: int):
    return [max(0.0, min(float(width), float(box[0]))),
            max(0.0, min(float(height), float(box[1]))),
            max(0.0, min(float(width), float(box[2]))),
            max(0.0, min(float(height), float(box[3])))]


def _box_area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _box_iou(a, b) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _circle_intersection_ratio(c1, r1, c2, r2) -> float:
    d = math.dist(c1, c2)
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0 if min(r1, r2) > 0 else 0.0
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    a3 = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) *
                              (d - r1 + r2) * (d + r1 + r2)))
    inter = a1 + a2 - a3
    return max(0.0, min(1.0, inter / (math.pi * min(r1, r2) ** 2)))


def _circle_box_containment(cx: float, cy: float, radius: float, box, grid: int = 48) -> float:
    """Fraction of the circle area inside the original box."""
    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 <= x1 or y2 <= y1 or radius <= 0:
        return 0.0
    xs = np.linspace(cx - radius, cx + radius, grid)
    ys = np.linspace(cy - radius, cy + radius, grid)
    xx, yy = np.meshgrid(xs, ys)
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    denom = int(mask.sum())
    if denom == 0:
        return 0.0
    inside = mask & (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    return float(inside.sum()) / denom


def _target_id(image_sha: str, xywh) -> str:
    canonical = "|".join(f"{float(v):.8f}" for v in xywh)
    return "tgt-" + hashlib.sha1(f"{image_sha}|{canonical}".encode()).hexdigest()[:16]


def _local_reference(center, radius):
    """Map a native 640-px circle centre to the 415-px local definition."""
    cx, cy = float(center[0]), float(center[1])
    center_415 = [cx * CONVERSION_POLICY["local_width"] / CONVERSION_POLICY["external_width"],
                  cy * CONVERSION_POLICY["local_width"] / CONVERSION_POLICY["external_width"]]
    half = CONVERSION_POLICY["box_size_local"] / 2.0
    box_18 = [center_415[0] - half, center_415[1] - half,
              center_415[0] + half, center_415[1] + half]
    out_of_bounds = (box_18[0] < 0 or box_18[1] < 0
                     or box_18[2] > CONVERSION_POLICY["local_width"]
                     or box_18[3] > CONVERSION_POLICY["local_width"])
    return center_415, box_18, bool(out_of_bounds)


def _input_digest(source_manifest_sha: str, source_yaml_sha: str, models: list[dict],
                  images: list[dict], algorithm_sha: str) -> str:
    return _digest({
        "version": VERSION,
        "conversion_version": CONVERSION_VERSION,
        "algorithm_sha256": algorithm_sha,
        "policy": CONVERSION_POLICY,
        "source_manifest_sha256": source_manifest_sha,
        "source_data_yaml_sha256": source_yaml_sha,
        "models": [{"id": m["id"], "weights_sha256": m["weights_sha256"],
                    "metadata_sha256": m["metadata_sha256"]} for m in models],
        "images": [{"sha256": r["sha256"], "label_sha256": r["label_sha256"],
                    "targets": [[t["target_id"], t["xywh"], t["class_ids"]] for t in r["targets"]]}
                   for r in images],
    })


def _aspect_group(box) -> str:
    ratio = (float(box[2]) - float(box[0])) / max(1e-9, float(box[3]) - float(box[1]))
    if ratio < 0.85:
        return "tall"
    if ratio <= 1.15:
        return "square"
    return "wide"


def _size_group(short_side: float) -> str:
    if short_side < 22:
        return "small"
    if short_side <= 30:
        return "medium"
    return "large"


def _neighbor_group(ratio: float | None) -> str:
    if ratio is None or ratio > 3.0:
        return "isolated"
    if ratio > 1.5:
        return "near"
    return "overlapping"


def _protected_paths() -> list[Path]:
    paths = [
        ACTIVE, ACTIVATION, ASSISTANCE,
        RIB_BATCH / "train-human-reviews.json",
        RIB_BATCH / "selection.json",
        RIB_BATCH / "proposals.json",
        RIB_BATCH / "visual-assistance.json",
        RIB_BATCH / "run-manifest.json",
        RIB_BATCH / "review.html",
        SNAPSHOT / "manifest.json",
        SNAPSHOT / "data.yaml",
        PUBLIC_MANIFEST,
        PUBLIC_ROOT / "grouped-pilot/data.yaml",
        PUBLIC_ROOT / "candidate-model.json",
        FINETUNE_RUN / "candidate-model.json",
        CIRCLE_RUN / "folds/final-all-27/candidate-model.json",
    ]
    history = RIB_BATCH / "human-review-history"
    if history.is_dir():
        paths.extend(sorted(p for p in history.rglob("*") if p.is_file()))
    return paths


def _hash_paths(paths) -> dict:
    result = {}
    for path in sorted({Path(p) for p in paths}):
        if not path.is_file():
            continue
        result[path.as_posix()] = {"sha256": _sha256(path), "size": path.stat().st_size}
    return result


def _protected_now() -> dict:
    result = _hash_paths(_protected_paths())
    # The external test/val pixels and labels are source data too.
    manifest = _read(PUBLIC_MANIFEST, {})
    for row in manifest.get("rows", []):
        if row.get("split") in SPLITS:
            for key in ("image", "label"):
                path = Path(row[key])
                if path.is_file():
                    result[path.as_posix()] = {"sha256": _sha256(path), "size": path.stat().st_size}
    return result


def _model_rows() -> list[dict]:
    rows = []
    for spec in MODEL_SPECS:
        metadata = _read(spec["metadata"])
        if not metadata:
            raise FileNotFoundError(spec["metadata"])
        weights = Path(metadata.get("weights", ""))
        if not weights.is_file():
            raise FileNotFoundError(weights)
        actual = _sha256(weights)
        expected = metadata.get("model_sha256")
        if actual != expected or not actual.startswith(spec["hash_prefix"]):
            raise ValueError(f"Pinned model hash mismatch: {spec['id']}: {actual}")
        rows.append({
            "id": spec["id"],
            "label": spec["label"],
            "note": spec["note"],
            "metadata": str(spec["metadata"].resolve()),
            "metadata_sha256": _sha256(spec["metadata"]),
            "weights": str(weights.resolve()),
            "weights_sha256": actual,
            "classes": metadata.get("classes"),
            "nc": metadata.get("nc"),
            "selected_checkpoint": metadata.get("selected_checkpoint"),
            "source_sha256": metadata.get("source_sha256") or (metadata.get("initial_model") or {}).get("source_sha256") or (metadata.get("initial_model") or {}).get("sha256"),
        })
    return rows


def _load_grouped() -> tuple[dict, list[dict]]:
    manifest = _read(PUBLIC_MANIFEST)
    if not manifest or manifest.get("version") != "public-icon-pilot-1":
        raise ValueError("Unexpected grouped-pilot manifest")
    rows = [r for r in manifest.get("rows", []) if r.get("split") in SPLITS]
    counts = Counter(r["split"] for r in rows)
    if counts != {"test": 109, "val": 155}:
        raise ValueError(f"Unexpected grouped-pilot counts: {dict(counts)}")
    for split in SPLITS:
        groups = {r["source_group"] for r in rows if r["split"] == split}
        expected = "Pearl" if split == "test" else "icebox"
        if groups != {expected}:
            raise ValueError(f"Unexpected source groups for {split}: {groups}")
    return manifest, rows


def _parse_and_dedupe_label(label_path: Path, width: int, height: int):
    raw = []
    for line_number, line in enumerate(Path(label_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label row: {label_path}:{line_number}")
        class_id = int(float(parts[0]))
        x, y, w, h = [float(v) for v in parts[1:]]
        if not (0 <= class_id < 54 and all(0 <= v <= 1 for v in (x, y, w, h)) and w > 0 and h > 0):
            raise ValueError(f"Invalid YOLO label value: {label_path}:{line_number}")
        raw.append((class_id, x, y, w, h))
    grouped = {}
    for class_id, x, y, w, h in raw:
        key = (round(x, 9), round(y, 9), round(w, 9), round(h, 9))
        if key not in grouped:
            grouped[key] = {"xywh": [x, y, w, h], "class_ids": [], "raw_count": 0}
        grouped[key]["class_ids"].append(class_id)
        grouped[key]["raw_count"] += 1
    return raw, grouped


def _neighbor_features(targets: list[dict]) -> None:
    for i, target in enumerate(targets):
        cx, cy = _center(target["box"])
        short = min(target["box"][2] - target["box"][0], target["box"][3] - target["box"][1])
        best = None
        max_iou = 0.0
        for j, other in enumerate(targets):
            if i == j:
                continue
            ox, oy = _center(other["box"])
            other_short = min(other["box"][2] - other["box"][0], other["box"][3] - other["box"][1])
            distance = math.hypot(cx - ox, cy - oy)
            ratio = distance / max(1e-9, (short + other_short) / 2.0)
            if best is None or ratio < best["ratio"]:
                best = {"target_id": other["target_id"], "distance": distance, "ratio": ratio}
            max_iou = max(max_iou, _box_iou(target["box"], other["box"]))
        target["neighbor"] = best
        target["neighbor_class"] = _neighbor_group(best["ratio"] if best else None)
        target["neighbor_box_iou"] = max_iou


def _build_manifest(rows: list[dict], models: list[dict], algorithm_sha: str) -> dict:
    images = []
    totals = {split: {"raw": 0, "dedup": 0, "duplicates": 0} for split in SPLITS}
    for row in sorted(rows, key=lambda r: (r["split"], r["image"])):
        image_path = Path(row["image"])
        label_path = Path(row["label"])
        if not image_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(image_path if not image_path.is_file() else label_path)
        if _sha256(image_path) != row["image_sha256"] or _sha256(label_path) != row["label_sha256"]:
            raise ValueError(f"Frozen external input changed: {image_path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable external image: {image_path}")
        height, width = image.shape[:2]
        if (width, height) != (640, 640):
            raise ValueError(f"Expected 640x640 external image, got {width}x{height}: {image_path}")
        raw, grouped = _parse_and_dedupe_label(label_path, width, height)
        targets = []
        for key, value in grouped.items():
            xywh = value["xywh"]
            target = {
                "target_id": _target_id(row["image_sha256"], xywh),
                "xywh": xywh,
                "box": _box_from_xywh(*xywh, width, height),
                "class_ids": sorted(value["class_ids"]),
                "raw_count": value["raw_count"],
                "duplicate_count": value["raw_count"] - 1,
                "aspect_group": None,
                "size_group": None,
            }
            target["aspect_group"] = _aspect_group(target["box"])
            target["size_group"] = _size_group(min(target["box"][2] - target["box"][0],
                                                   target["box"][3] - target["box"][1]))
            targets.append(target)
        _neighbor_features(targets)
        image_id = "img-" + row["image_sha256"][:12]
        totals[row["split"]]["raw"] += len(raw)
        totals[row["split"]]["dedup"] += len(targets)
        totals[row["split"]]["duplicates"] += len(raw) - len(targets)
        images.append({
            "image_id": image_id,
            "split": row["split"],
            "source_group": row["source_group"],
            "path": str(image_path.resolve()),
            "sha256": row["image_sha256"],
            "label_path": str(label_path.resolve()),
            "label_sha256": row["label_sha256"],
            "width": width,
            "height": height,
            "raw_label_count": len(raw),
            "dedup_label_count": len(targets),
            "targets": targets,
        })
    if totals["test"]["raw"] != 601 or totals["test"]["dedup"] != 598:
        raise ValueError(f"Pearl label count check failed: {totals['test']}")
    if totals["val"]["raw"] != 864 or totals["val"]["dedup"] != 864:
        raise ValueError(f"icebox label count check failed: {totals['val']}")
    for split in SPLITS:
        split_images = [r for r in images if r["split"] == split]
        if len(split_images) != (109 if split == "test" else 155):
            raise ValueError(f"Unexpected images in {split}: {len(split_images)}")
    base = {
        "version": VERSION,
        "conversion_version": CONVERSION_VERSION,
        "created_at": _now(),
        "source_manifest": str(PUBLIC_MANIFEST.resolve()),
        "source_manifest_sha256": _sha256(PUBLIC_MANIFEST),
        "source_data_yaml_sha256": _sha256(PUBLIC_ROOT / "grouped-pilot/data.yaml"),
        "algorithm_sha256": algorithm_sha,
        "policy": CONVERSION_POLICY,
        "models": models,
        "splits": {
            split: {
                "source_group": "Pearl" if split == "test" else "icebox",
                "images": 109 if split == "test" else 155,
                "raw_labels": totals[split]["raw"],
                "dedup_targets": totals[split]["dedup"],
                "duplicate_labels_removed": totals[split]["duplicates"],
                "role": "primary external test" if split == "test" else "supplementary diagnostic; used in old model selection",
            }
            for split in SPLITS
        },
        "images": images,
        "label_merging": "54 external classes collapsed to player_icon; only labels with exactly equal normalized xywh were removed.",
        "provenance": "External CC BY 4.0 labels; not local human-reviewed truth.",
        "production_eligible": False,
    }
    base["input_digest"] = _input_digest(base["source_manifest_sha256"], base["source_data_yaml_sha256"],
                                         models, images, algorithm_sha)
    return base


def _algorithm_sha256() -> str:
    return _sha256(Path(__file__))


def prepare(output_root: Path = ROOT) -> dict:
    """Freeze the external split, label dedupe and pinned model inputs."""
    output_root = Path(output_root)
    _, rows = _load_grouped()
    models = _model_rows()
    protected = _protected_now()
    manifest = _build_manifest(rows, models, _algorithm_sha256())
    run = output_root / manifest["input_digest"]
    run.mkdir(parents=True, exist_ok=True)
    existing = _read(run / "manifest.json")
    if existing and existing.get("input_digest") == manifest["input_digest"]:
        # Keep the first frozen timestamp and exact manifest bytes.
        return {"run": str(run.resolve()), "digest": manifest["input_digest"], "reused": True}
    store.atomic_json(run / "manifest.json", manifest)
    store.atomic_json(run / "input.json", {
        "version": VERSION,
        "input_digest": manifest["input_digest"],
        "source_manifest": manifest["source_manifest"],
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "source_data_yaml_sha256": manifest["source_data_yaml_sha256"],
        "algorithm_sha256": manifest["algorithm_sha256"],
        "policy": manifest["policy"],
        "models": manifest["models"],
        "splits": manifest["splits"],
    })
    store.atomic_json(run / "protected-before.json", protected)
    return {"run": str(run.resolve()), "digest": manifest["input_digest"], "reused": False}


def _resolve_run(run: Path | str | None, output_root: Path = ROOT) -> Path:
    output_root = Path(output_root)
    if run:
        path = Path(run)
        if not path.is_absolute():
            path = output_root / path
        if not (path / "manifest.json").is_file():
            raise FileNotFoundError(path / "manifest.json")
        return path
    if not output_root.is_dir():
        raise FileNotFoundError(output_root)
    candidates = [p for p in output_root.iterdir() if (p / "manifest.json").is_file()]
    if not candidates:
        raise FileNotFoundError("No prepared external-eval run")
    return max(candidates, key=lambda p: (p / "manifest.json").stat().st_mtime)


def _verify_manifest(run: Path, manifest: dict) -> None:
    if manifest.get("version") != VERSION:
        raise ValueError("Unexpected external-eval manifest version")
    if _sha256(PUBLIC_MANIFEST) != manifest["source_manifest_sha256"]:
        raise ValueError("Grouped-pilot manifest changed")
    if _sha256(Path(__file__)) != manifest["algorithm_sha256"]:
        raise ValueError("External-eval algorithm changed; prepare a new run")
    for row in manifest["images"]:
        if _sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"External image changed: {row['path']}")
        if _sha256(Path(row["label_path"])) != row["label_sha256"]:
            raise ValueError(f"External label changed: {row['label_path']}")
    for model in manifest["models"]:
        if _sha256(Path(model["weights"])) != model["weights_sha256"]:
            raise ValueError(f"Model weights changed: {model['weights']}")
        if _sha256(Path(model["metadata"])) != model["metadata_sha256"]:
            raise ValueError(f"Model metadata changed: {model['metadata']}")


def _image_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, CONVERSION_POLICY["canny_low"], CONVERSION_POLICY["canny_high"])
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    gx_best = np.zeros_like(gray, dtype=np.float32)
    gy_best = np.zeros_like(gray, dtype=np.float32)
    mag_best = np.zeros_like(gray, dtype=np.float32)
    for channel in range(3):
        gx = cv2.Sobel(image[:, :, channel], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image[:, :, channel], cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        choose = mag > mag_best
        gx_best[choose] = gx[choose]
        gy_best[choose] = gy[choose]
        mag_best[choose] = mag[choose]
    return {"gray": gray, "hsv": hsv, "edge_distance": distance,
            "gx": gx_best, "gy": gy_best, "mag": mag_best}


def _candidate_arrays(features, box):
    height, width = features["gray"].shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    short = min(x2 - x1, y2 - y1)
    radius_lo = max(CONVERSION_POLICY["radius_native_min"], CONVERSION_POLICY["radius_short_min"] * short)
    radius_hi = min(CONVERSION_POLICY["radius_native_max"], CONVERSION_POLICY["radius_short_max"] * short)
    if radius_hi < radius_lo:
        return None, "radius_range_empty"
    xs = np.arange(math.ceil(x1), math.floor(x2) + 1, dtype=np.float32)
    ys = np.arange(math.ceil(y1), math.floor(y2) + 1, dtype=np.float32)
    if len(xs) == 0 or len(ys) == 0:
        return None, "empty_box"
    xx, yy = np.meshgrid(xs, ys)
    centers = np.stack([xx.ravel(), yy.ravel()], axis=1)
    angles = np.arange(CONVERSION_POLICY["samples"]) * 2 * np.pi / CONVERSION_POLICY["samples"]
    ct, st = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    chunks = []
    radii = np.arange(radius_lo, radius_hi + 1e-9, CONVERSION_POLICY["radius_coarse_step_px"])
    for radius in radii:
        inside = ((centers[:, 0] - radius >= 1.5) & (centers[:, 0] + radius <= width - 1.5)
                  & (centers[:, 1] - radius >= 1.5) & (centers[:, 1] + radius <= height - 1.5))
        c = centers[inside]
        if len(c) == 0:
            continue
        xr = (c[:, 0, None] + radius * ct).astype(np.float32)
        yr = (c[:, 1, None] + radius * st).astype(np.float32)
        edge = cv2.remap(features["edge_distance"], xr, yr, cv2.INTER_LINEAR)
        gx = cv2.remap(features["gx"], xr, yr, cv2.INTER_LINEAR)
        gy = cv2.remap(features["gy"], xr, yr, cv2.INTER_LINEAR)
        dot = np.abs(gx * ct + gy * st)
        align = dot / (np.hypot(gx, gy) + 1e-3)
        supported = (edge <= CONVERSION_POLICY["edge_tolerance_px"]) | (
            (dot > CONVERSION_POLICY["radial_gradient_threshold"])
            & (align > CONVERSION_POLICY["radial_alignment_threshold"]))
        score = np.sort(dot, axis=1)[:, 8:-8].mean(axis=1)
        support = supported.mean(axis=1)
        sectors = supported.reshape(len(c), CONVERSION_POLICY["sectors"],
                                    CONVERSION_POLICY["samples"] // CONVERSION_POLICY["sectors"]).mean(axis=2).min(axis=1)
        chunks.append({"center": c, "radius": np.full(len(c), radius, dtype=np.float32),
                       "score": score, "support": support, "sector": sectors})
    if not chunks:
        return None, "image_boundary_or_radius"
    return {key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
            for key in ("center", "radius", "score", "support", "sector")}, None


def _texture_metrics(features, center, radius):
    gray, hsv = features["gray"], features["hsv"]
    height, width = gray.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    half = int(math.ceil(radius * 1.20)) + 2
    x1, y1 = max(0, int(math.floor(cx - half))), max(0, int(math.floor(cy - half)))
    x2, y2 = min(width, int(math.ceil(cx + half)) + 1), min(height, int(math.ceil(cy + half)) + 1)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    distance = np.hypot(xx - cx, yy - cy)
    core = gray[y1:y2, x1:x2][distance <= max(2.0, CONVERSION_POLICY["core_radius_frac"] * radius)]
    rim = hsv[y1:y2, x1:x2][(distance >= CONVERSION_POLICY["rim_inner_frac"] * radius)
                             & (distance <= CONVERSION_POLICY["rim_outer_frac"] * radius)]
    core_std = float(core.std()) if core.size else 0.0
    colour = float(np.mean((rim[:, 1] >= CONVERSION_POLICY["colour_saturation_min"])
                           & (rim[:, 2] >= CONVERSION_POLICY["colour_value_min"]))) if rim.size else 0.0
    return core_std, colour


def _recover_target(features, target: dict) -> dict:
    box = [float(v) for v in target["box"]]
    box_cx, box_cy = _center(box)
    short = min(box[2] - box[0], box[3] - box[1])
    result = {
        "target_id": target["target_id"],
        "original_box": box,
        "status": "failed",
        "reason": None,
        "center": None,
        "radius_px": None,
        "avatar_box": None,
        "center_415": None,
        "box_18_415": None,
        "fixed_box_out_of_bounds": False,
        "ring_score": None,
        "ring_support": None,
        "min_sector_support": None,
        "core_std": None,
        "colour_edge_ratio": None,
        "peak_ratio": None,
        "center_shift_px": None,
        "circle_box_containment": None,
        "reference_kind": "automatic_circle_reference",
        "human_truth": False,
    }
    arrays, error = _candidate_arrays(features, box)
    if arrays is None:
        result["reason"] = error
        return result
    score, support, sector = arrays["score"], arrays["support"], arrays["sector"]
    threshold = ((support >= CONVERSION_POLICY["min_ring_support"])
                 & (sector >= CONVERSION_POLICY["min_sector_support"])
                 & (score >= CONVERSION_POLICY["min_ring_score"]))
    if not threshold.any():
        best_index = int(np.argmax(score))
        result.update({"reason": "insufficient_ring_evidence",
                       "center": arrays["center"][best_index].tolist(),
                       "radius_px": float(arrays["radius"][best_index]),
                       "ring_score": float(score[best_index]),
                       "ring_support": float(support[best_index]),
                       "min_sector_support": float(sector[best_index])})
        return result
    # Refine the best threshold candidate with 0.25 px center and radius steps.
    order = np.argsort(-score[threshold])
    candidate_indices = np.flatnonzero(threshold)[order]
    best_index = int(candidate_indices[0])
    cx, cy = [float(v) for v in arrays["center"][best_index]]
    radius = float(arrays["radius"][best_index])
    fine_centers = []
    for dy in np.arange(-CONVERSION_POLICY["center_fine_radius_px"],
                        CONVERSION_POLICY["center_fine_radius_px"] + 1e-9,
                        CONVERSION_POLICY["center_fine_step_px"]):
        for dx in np.arange(-CONVERSION_POLICY["center_fine_radius_px"],
                            CONVERSION_POLICY["center_fine_radius_px"] + 1e-9,
                            CONVERSION_POLICY["center_fine_step_px"]):
            fine_centers.append([cx + dx, cy + dy])
    fine_centers = np.asarray(fine_centers, dtype=np.float32)
    fine_radii = np.full(len(fine_centers), radius, dtype=np.float32)
    fine = _score_candidates(features, fine_centers, fine_radii)
    if fine:
        passing_fine = [row for row in fine if row["support"] >= CONVERSION_POLICY["min_ring_support"]
                        and row["sector"] >= CONVERSION_POLICY["min_sector_support"]
                        and row["score"] >= CONVERSION_POLICY["min_ring_score"]]
        if passing_fine:
            best_fine = max(passing_fine, key=lambda row: (row["score"], -row["support"], -row["sector"]))
            cx, cy = best_fine["center"]
            radius = best_fine["radius"]
            result.update({"ring_score": best_fine["score"], "ring_support": best_fine["support"],
                           "min_sector_support": best_fine["sector"]})
    # Refine the radius while holding the refined centre fixed.
    radius_values = []
    for dr in np.arange(-CONVERSION_POLICY["center_fine_radius_px"],
                        CONVERSION_POLICY["center_fine_radius_px"] + 1e-9,
                        CONVERSION_POLICY["radius_fine_step_px"]):
        rr = radius + dr
        if rr < max(CONVERSION_POLICY["radius_native_min"], 0.30 * short):
            continue
        if rr > min(CONVERSION_POLICY["radius_native_max"], 0.60 * short):
            continue
        radius_values.append(rr)
    if radius_values:
        radius_array = np.asarray(radius_values, dtype=np.float32)
        refined = _score_candidates(features, np.repeat([[cx, cy]], len(radius_array), axis=0), radius_array)
        passing_refined = [row for row in refined if row["support"] >= CONVERSION_POLICY["min_ring_support"]
                           and row["sector"] >= CONVERSION_POLICY["min_sector_support"]
                           and row["score"] >= CONVERSION_POLICY["min_ring_score"]]
        if passing_refined:
            best_refined = max(passing_refined, key=lambda row: (row["score"], -row["support"], -row["sector"]))
            cx, cy, radius = best_refined["center"][0], best_refined["center"][1], best_refined["radius"]
            result.update({"ring_score": best_refined["score"], "ring_support": best_refined["support"],
                           "min_sector_support": best_refined["sector"]})
    center = (cx, cy)
    result.update({"center": [cx, cy], "radius_px": float(radius),
                   "center_shift_px": math.hypot(cx - box_cx, cy - box_cy)})
    # Shift/containment checks prevent map dots and circles belonging to another target.
    if result["center_shift_px"] > CONVERSION_POLICY["max_center_shift_short_frac"] * short:
        result["reason"] = "circle_outside_box_shift"
        return result
    containment = _circle_box_containment(cx, cy, radius, box)
    result["circle_box_containment"] = containment
    if containment < CONVERSION_POLICY["min_circle_box_containment"]:
        result["reason"] = "circle_outside_box_overlap"
        return result
    core_std, colour = _texture_metrics(features, center, radius)
    result.update({"core_std": core_std, "colour_edge_ratio": colour})
    if core_std < CONVERSION_POLICY["min_core_std"]:
        result["reason"] = "insufficient_core_texture"
        return result
    if colour < CONVERSION_POLICY["min_colour_edge_ratio"]:
        result["reason"] = "insufficient_colour_edge"
        return result
    # Compare with the strongest alternative at least 0.3 radius away.
    separation = CONVERSION_POLICY["peak_separation_radius_frac"] * radius
    distances = np.hypot(arrays["center"][:, 0] - cx, arrays["center"][:, 1] - cy)
    eligible = distances >= separation
    other_score = float(np.max(score[eligible])) if eligible.any() else 0.0
    peak_ratio = float(score[best_index]) / max(1e-9, other_score)
    result["peak_ratio"] = peak_ratio
    if other_score > 0 and peak_ratio < CONVERSION_POLICY["min_peak_ratio"]:
        result["reason"] = "ambiguous_peak"
        return result
    avatar_box = [cx - radius, cy - radius, cx + radius, cy + radius]
    center_415, box_18, out_of_bounds = _local_reference((cx, cy), radius)
    result.update({
        "avatar_box": avatar_box,
        "center_415": center_415,
        "box_18_415": box_18,
        "fixed_box_out_of_bounds": bool(out_of_bounds),
        "status": "box_out_of_bounds" if out_of_bounds else "converted",
        "reason": "fixed_box_out_of_bounds" if out_of_bounds else "clear_unique_avatar_circle",
    })
    return result


def _score_candidates(features, centers, radii):
    """Score a vector of centre/radius candidates in one remap pass."""
    height, width = features["gray"].shape[:2]
    angles = np.arange(CONVERSION_POLICY["samples"]) * 2 * np.pi / CONVERSION_POLICY["samples"]
    ct, st = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    centers = np.asarray(centers, dtype=np.float32)
    radii = np.asarray(radii, dtype=np.float32)
    if len(centers) == 0:
        return []
    xr = (centers[:, 0, None] + radii[:, None] * ct).astype(np.float32)
    yr = (centers[:, 1, None] + radii[:, None] * st).astype(np.float32)
    valid = ((centers[:, 0] - radii >= 1.5) & (centers[:, 1] - radii >= 1.5)
             & (centers[:, 0] + radii <= width - 1.5) & (centers[:, 1] + radii <= height - 1.5))
    if not valid.any():
        return []
    xr, yr = xr[valid], yr[valid]
    c = centers[valid]
    r = radii[valid]
    edge = cv2.remap(features["edge_distance"], xr, yr, cv2.INTER_LINEAR)
    gx = cv2.remap(features["gx"], xr, yr, cv2.INTER_LINEAR)
    gy = cv2.remap(features["gy"], xr, yr, cv2.INTER_LINEAR)
    dot = np.abs(gx * ct + gy * st)
    align = dot / (np.hypot(gx, gy) + 1e-3)
    supported = (edge <= CONVERSION_POLICY["edge_tolerance_px"]) | (
        (dot > CONVERSION_POLICY["radial_gradient_threshold"])
        & (align > CONVERSION_POLICY["radial_alignment_threshold"]))
    scores = np.sort(dot, axis=1)[:, 8:-8].mean(axis=1)
    supports = supported.mean(axis=1)
    sectors = supported.reshape(len(c), CONVERSION_POLICY["sectors"],
                                CONVERSION_POLICY["samples"] // CONVERSION_POLICY["sectors"]).mean(axis=2).min(axis=1)
    out = []
    for center, radius, score, support, sector in zip(c, r, scores, supports, sectors):
        out.append({"center": [float(center[0]), float(center[1])], "radius": float(radius),
                    "score": float(score), "support": float(support), "sector": float(sector)})
    return out


def _postprocess_image(results: list[dict]) -> list[dict]:
    accepted = [r for r in results if r["status"] in ("converted", "box_out_of_bounds")]
    contested = set()
    for i in range(len(accepted)):
        for j in range(i + 1, len(accepted)):
            a, b = accepted[i], accepted[j]
            ca, cb = a["center"], b["center"]
            ra, rb = a["radius_px"], b["radius_px"]
            distance = math.dist(ca, cb)
            if distance <= max(CONVERSION_POLICY["shared_center_px"],
                               CONVERSION_POLICY["shared_center_radius_frac"] * (ra + rb)):
                contested.add(a["target_id"]); contested.add(b["target_id"])
                for row in (a, b):
                    row["status"] = "failed"
                    row["reason"] = "shared_center_conflict"
                continue
            if _circle_intersection_ratio(ca, ra, cb, rb) > CONVERSION_POLICY["overlap_ratio"]:
                contested.add(a["target_id"]); contested.add(b["target_id"])
                for row in (a, b):
                    row["status"] = "failed"
                    row["reason"] = "overlapping_adjacent_avatar"
    for row in results:
        if row["target_id"] in contested:
            row["status"] = "failed"
            if row["reason"] not in ("shared_center_conflict", "overlapping_adjacent_avatar"):
                row["reason"] = "shared_or_overlapping_avatar"
    return results


def convert(run: Path | str | None = None, output_root: Path = ROOT, force: bool = False) -> dict:
    """Recover circle references from source pixels and labels only."""
    run = _resolve_run(run, output_root)
    manifest = _read(run / "manifest.json")
    _verify_manifest(run, manifest)
    frozen_path = run / "conversion/frozen.json"
    if frozen_path.is_file() and not force:
        frozen = _read(frozen_path)
        raise FileExistsError(f"Conversion already frozen: {frozen.get('frozen_at')}. Use --force to refreeze.")
    all_targets = []
    for image_row in manifest["images"]:
        image = cv2.imread(image_row["path"])
        if image is None:
            raise ValueError(f"Unreadable image: {image_row['path']}")
        features = _image_features(image)
        results = []
        for target in image_row["targets"]:
            result = _recover_target(features, target)
            result["image_id"] = image_row["image_id"]
            result["split"] = image_row["split"]
            result["source_group"] = image_row["source_group"]
            result["image_path"] = image_row["path"]
            result["target_aspect_group"] = target["aspect_group"]
            result["target_size_group"] = target["size_group"]
            result["target_neighbor_class"] = target["neighbor_class"]
            results.append(result)
        results = _postprocess_image(results)
        all_targets.extend(results)
    summary = _conversion_summary(all_targets, manifest)
    store.atomic_json(run / "conversion/targets.json", {
        "version": CONVERSION_VERSION,
        "manifest_digest": manifest["input_digest"],
        "algorithm_sha256": manifest["algorithm_sha256"],
        "policy": manifest["policy"],
        "targets": all_targets,
    })
    store.atomic_json(run / "conversion/summary.json", summary)
    selection = _quality_selection(all_targets, manifest)
    store.atomic_json(run / "conversion/quality-selection.json", selection)
    _draw_quality_sheets(run, manifest, all_targets, selection)
    targets_sha = _sha256(run / "conversion/targets.json")
    summary_sha = _sha256(run / "conversion/summary.json")
    frozen = {
        "version": CONVERSION_VERSION,
        "manifest_digest": manifest["input_digest"],
        "algorithm_sha256": manifest["algorithm_sha256"],
        "policy_sha256": _digest(manifest["policy"]),
        "targets_sha256": targets_sha,
        "summary_sha256": summary_sha,
        "quality_selection_sha256": _sha256(run / "conversion/quality-selection.json"),
        "frozen_at": _now(),
        "source_pixels_read_only": True,
        "model_predictions_used": False,
    }
    store.atomic_json(frozen_path, frozen)
    return {"run": str(run.resolve()), "summary": summary, "frozen": frozen}


def _conversion_summary(targets: list[dict], manifest: dict | None = None) -> dict:
    summary = {}
    for split in SPLITS:
        rows = [r for r in targets if r["split"] == split]
        converted = [r for r in rows if r["status"] == "converted"]
        out_of_bounds = [r for r in rows if r["status"] == "box_out_of_bounds"]
        failures = [r for r in rows if r["status"] == "failed"]
        split_image_rows = [r for r in (manifest or {}).get("images", []) if r["split"] == split]
        by_image = defaultdict(list, {r["image_id"]: [] for r in split_image_rows})
        for row in rows:
            by_image[row["image_id"]].append(row)
        complete = [image_id for image_id, values in by_image.items()
                    if values and all(v["status"] == "converted" for v in values)]
        complete_with_targets = [image_id for image_id, values in by_image.items()
                                 if values and all(v["status"] == "converted" for v in values)]
        zero_target_images = [image_id for image_id, values in by_image.items() if not values]
        complete_all = complete + zero_target_images
        summary[split] = {
            "images": len(by_image),
            "targets": len(rows),
            "converted": len(converted),
            "box_out_of_bounds": len(out_of_bounds),
            "failed": len(failures),
            "conversion_coverage": len(converted) / len(rows) if rows else 0.0,
            "complete_images": len(complete),
            "complete_images_all": len(complete_all),
            "complete_images_with_targets": len(complete_with_targets),
            "zero_target_images": len(zero_target_images),
            "complete_image_ratio": len(complete_all) / len(by_image) if by_image else 0.0,
            "complete_image_ratio_with_targets": len(complete_with_targets) / len(by_image) if by_image else 0.0,
            "failure_reasons": dict(Counter(r["reason"] for r in failures)),
            "converted_by_aspect": dict(Counter(r["target_aspect_group"] for r in converted)),
            "targets_by_aspect": dict(Counter(r["target_aspect_group"] for r in rows)),
            "converted_by_size": dict(Counter(r["target_size_group"] for r in converted)),
            "targets_by_size": dict(Counter(r["target_size_group"] for r in rows)),
            "converted_by_neighbor": dict(Counter(r["target_neighbor_class"] for r in converted)),
            "targets_by_neighbor": dict(Counter(r["target_neighbor_class"] for r in rows)),
        }
    return summary


def _stratified_sample(rows: list[dict], count: int, seed: int, key_fn) -> list[dict]:
    if not rows or count <= 0:
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    rng = random.Random(seed)
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    selected = []
    while len(selected) < count and any(groups.values()):
        for key in keys:
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop(0))
    return selected


def _quality_selection(targets: list[dict], manifest: dict) -> dict:
    successes = [r for r in targets if r["status"] == "converted"]
    failures = [r for r in targets if r["status"] == "failed"]
    key = lambda r: (r["split"], r["target_aspect_group"], r["target_neighbor_class"], r["target_size_group"])
    chosen_success = _stratified_sample(successes, 32, 42, key)
    chosen_failure = _stratified_sample(failures, 16, 42, key)
    return {
        "version": CONVERSION_VERSION,
        "seed": 42,
        "success_targets": [r["target_id"] for r in chosen_success],
        "failure_targets": [r["target_id"] for r in chosen_failure],
        "success": [{k: r.get(k) for k in ("target_id", "split", "source_group", "image_id", "target_aspect_group", "target_size_group", "target_neighbor_class", "reason")} for r in chosen_success],
        "failure": [{k: r.get(k) for k in ("target_id", "split", "source_group", "image_id", "target_aspect_group", "target_size_group", "target_neighbor_class", "reason")} for r in chosen_failure],
        "stratification": "split, original-box aspect group, neighbour class, and size group; deterministic seed 42",
        "review_status": "generated_for_visual_inspection",
    }


def _draw_target_panel(image, row):
    box = row["original_box"]
    cx, cy = _center(box)
    radius = row.get("radius_px")
    points = [[box[0], box[1]], [box[2], box[3]]]
    if row.get("center"):
        points.append([row["center"][0] - (radius or 4), row["center"][1] - (radius or 4)])
        points.append([row["center"][0] + (radius or 4), row["center"][1] + (radius or 4)])
    x1 = max(0, int(math.floor(min(p[0] for p in points) - 18)))
    y1 = max(0, int(math.floor(min(p[1] for p in points) - 18)))
    x2 = min(image.shape[1], int(math.ceil(max(p[0] for p in points) + 18)))
    y2 = min(image.shape[0], int(math.ceil(max(p[1] for p in points) + 18)))
    crop = image[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return np.zeros((120, 120, 3), np.uint8)
    cv2.rectangle(crop, (int(box[0] - x1), int(box[1] - y1)), (int(box[2] - x1), int(box[3] - y1)), (0, 255, 0), 1)
    if row.get("center"):
        color = (0, 0, 255) if row["status"] == "converted" else (0, 165, 255)
        if radius:
            cv2.circle(crop, (int(round(row["center"][0] - x1)), int(round(row["center"][1] - y1))),
                       int(round(radius)), color, 1)
        cv2.drawMarker(crop, (int(round(row["center"][0] - x1)), int(round(row["center"][1] - y1))),
                       color, cv2.MARKER_CROSS, 6, 1)
    scale = max(1, int(math.ceil(150 / max(1, max(crop.shape[:2])))))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((190, 190, 3), np.uint8)
    h, w = crop.shape[:2]
    if h > 190 or w > 190:
        s = min(190 / w, 190 / h)
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = crop.shape[:2]
    canvas[:h, :w] = crop
    text = f"{row['target_id'][-8:]} {row['status'][:12]} r={radius or 0:.1f}"
    cv2.putText(canvas, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 0), 1, cv2.LINE_AA)
    reason = str(row.get("reason") or "")[:30]
    cv2.putText(canvas, reason, (3, 183), cv2.FONT_HERSHEY_SIMPLEX, .30, (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def _contact_sheet(panels, path: Path, columns: int = 8, cell: int = 190):
    rows = []
    for i in range(0, len(panels), columns):
        row = panels[i:i + columns]
        while len(row) < columns:
            row.append(np.zeros((cell, cell, 3), np.uint8))
        rows.append(np.hstack(row))
    if rows:
        cv2.imwrite(str(path), np.vstack(rows))


def _draw_quality_sheets(run: Path, manifest: dict, targets: list[dict], selection: dict):
    by_id = {r["target_id"]: r for r in targets}
    by_image = {r["image_id"]: r for r in manifest["images"]}
    out = run / "conversion/quality"
    out.mkdir(parents=True, exist_ok=True)
    success_panels = []
    failure_panels = []
    for key in ("success", "failure"):
        for item in selection[key]:
            row = by_id[item["target_id"]]
            image = cv2.imread(by_image[row["image_id"]]["path"])
            panel = _draw_target_panel(image, row)
            cv2.imwrite(str(out / f"{row['target_id']}.png"), panel)
            (success_panels if key == "success" else failure_panels).append(panel)
    _contact_sheet(success_panels, out / "success-sheet-1.jpg", columns=8)
    _contact_sheet(failure_panels, out / "failure-sheet-1.jpg", columns=8)


def _verify_conversion(run: Path) -> tuple[dict, dict]:
    manifest = _read(run / "manifest.json")
    frozen = _read(run / "conversion/frozen.json")
    if not frozen:
        raise FileNotFoundError("Conversion is not frozen; run convert first")
    if frozen.get("manifest_digest") != manifest.get("input_digest"):
        raise ValueError("Frozen conversion belongs to another input")
    if frozen.get("algorithm_sha256") != manifest.get("algorithm_sha256"):
        raise ValueError("Conversion algorithm changed after freeze")
    if _sha256(run / "conversion/targets.json") != frozen.get("targets_sha256"):
        raise ValueError("Frozen conversion targets changed")
    if _sha256(run / "conversion/summary.json") != frozen.get("summary_sha256"):
        raise ValueError("Frozen conversion summary changed")
    data = _read(run / "conversion/targets.json")
    return manifest, data


def predict(run: Path | str | None = None, output_root: Path = ROOT, force: bool = False) -> dict:
    """Run the three pinned models with identical image and NMS settings."""
    run = _resolve_run(run, output_root)
    manifest, conversion = _verify_conversion(run)
    _verify_manifest(run, manifest)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(run / "ultralytics-config"))
    import torch
    from ultralytics import YOLO
    outputs = {}
    for model_row in manifest["models"]:
        destination = run / f"predictions/{model_row['id']}.json"
        if destination.is_file() and not force:
            cached = _read(destination)
            if (cached.get("model_sha256") == model_row["weights_sha256"]
                    and cached.get("manifest_digest") == manifest["input_digest"]
                    and cached.get("conversion_targets_sha256") == _sha256(run / "conversion/targets.json")):
                outputs[model_row["id"]] = cached
                continue
        model = YOLO(model_row["weights"])
        if int(getattr(model.model, "nc", 0)) != len(model.names):
            raise ValueError(f"Unexpected class count for {model_row['id']}")
        records = []
        paths = [row["path"] for row in manifest["images"]]
        by_path = {row["path"]: row for row in manifest["images"]}
        for start in range(0, len(paths), 8):
            batch_paths = paths[start:start + 8]
            results = model.predict(batch_paths, imgsz=CONVERSION_POLICY["inference_size"],
                                    conf=CONVERSION_POLICY["confidence_cache_min"],
                                    iou=CONVERSION_POLICY["nms_iou"], agnostic_nms=True,
                                    device=0, verbose=False, max_det=300)
            if len(results) != len(batch_paths):
                raise ValueError("Prediction batch length mismatch")
            for path, result in zip(batch_paths, results):
                row = by_path[path]
                if tuple(result.orig_shape) != (row["height"], row["width"]):
                    raise ValueError(f"Prediction shape changed: {path}")
                boxes = result.boxes.xyxy.detach().cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
                scores = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None else np.zeros(0)
                classes = result.boxes.cls.detach().cpu().numpy().astype(int) if result.boxes is not None else np.zeros(0, dtype=int)
                values = []
                for box, score, class_id in zip(boxes, scores, classes):
                    if float(score) < CONVERSION_POLICY["confidence_cache_min"]:
                        continue
                    clipped = _clip_box(box, row["width"], row["height"])
                    values.append({"box": [float(v) for v in clipped], "score": float(score),
                                   "class_name": "player_icon", "raw_class": model.names[int(class_id)],
                                   "raw_class_id": int(class_id)})
                values.sort(key=lambda item: -item["score"])
                records.append({"image_id": row["image_id"], "split": row["split"],
                                "source_group": row["source_group"], "path": path,
                                "width": row["width"], "height": row["height"],
                                "predictions": values})
        payload = {
            "version": VERSION,
            "manifest_digest": manifest["input_digest"],
            "conversion_targets_sha256": _sha256(run / "conversion/targets.json"),
            "model_id": model_row["id"],
            "model_label": model_row["label"],
            "model_sha256": model_row["weights_sha256"],
            "metadata_sha256": model_row["metadata_sha256"],
            "settings": {"imgsz": CONVERSION_POLICY["inference_size"],
                         "conf": CONVERSION_POLICY["confidence_cache_min"],
                         "iou": CONVERSION_POLICY["nms_iou"], "agnostic_nms": True,
                         "max_det": 300, "device": 0, "batch": 8},
            "environment": {"torch": torch.__version__,
                            "cuda_available": bool(torch.cuda.is_available()),
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            "images": records,
        }
        store.atomic_json(destination, payload)
        outputs[model_row["id"]] = payload
    return outputs


def _match_iou(predictions, targets, iou_threshold=0.5):
    """Greedy score-ordered one-to-one matching; returns TP flags for all predictions."""
    predicted = sorted(enumerate(predictions), key=lambda item: (-item[1]["score"], item[0]))
    used = set()
    flags = [False] * len(predictions)
    matched = []
    for index, prediction in predicted:
        best_index, best_iou = None, iou_threshold
        for target_index, target in enumerate(targets):
            if target_index in used:
                continue
            value = _iou(prediction["box"], target)
            if value >= best_iou:
                best_index, best_iou = target_index, value
        if best_index is not None:
            used.add(best_index)
            flags[index] = True
            matched.append((index, best_index))
    return flags, matched


def _ap_standard(images: list[dict], targets_by_image: dict, predictions_by_image: dict):
    """Ultralytics' standard 101-point AP, with class-agnostic one-to-one matching."""
    if not images:
        return {"ap50": None, "ap50_95": None, "predictions": 0, "targets": 0}
    target_count = sum(len(targets_by_image[i]) for i in images)
    all_predictions = [(pred, image_id) for image_id in images for pred in predictions_by_image.get(image_id, [])]
    if target_count == 0 or not all_predictions:
        return {"ap50": 0.0, "ap50_95": 0.0, "predictions": len(all_predictions), "targets": target_count}
    thresholds = np.arange(0.5, 0.951, 0.05)
    tp_columns = []
    for threshold in thresholds:
        flags = []
        for image_id in images:
            predictions = predictions_by_image.get(image_id, [])
            target_boxes = targets_by_image.get(image_id, [])
            image_flags, _ = _match_iou(predictions, target_boxes, float(threshold))
            flags.extend(image_flags)
        tp_columns.append(np.asarray(flags, dtype=np.float32))
    tp = np.stack(tp_columns, axis=1)
    conf = np.asarray([p["score"] for p, _ in all_predictions], dtype=np.float32)
    pred_cls = np.zeros(len(all_predictions), dtype=np.int32)
    target_cls = np.zeros(target_count, dtype=np.int32)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(os.environ.get("TEMP", ".")) / "ultralytics-eval"))
    from ultralytics.utils.metrics import ap_per_class
    result = ap_per_class(tp, conf, pred_cls, target_cls)
    ap = result[5]
    return {"ap50": float(ap[0, 0]), "ap50_95": float(ap[0].mean()),
            "predictions": len(all_predictions), "targets": target_count,
            "ap_per_iou": {f"{t:.2f}": float(ap[0, i]) for i, t in enumerate(thresholds)}}


def _match_center(predictions, targets, limits):
    """Maximum-cardinality, minimum-total-distance one-to-one matching."""
    if not predictions or not targets:
        return [], list(range(len(predictions))), list(range(len(targets)))
    from scipy.optimize import linear_sum_assignment
    n, m = len(predictions), len(targets)
    big = 1e9
    cost = np.full((n, m), big, dtype=np.float64)
    dist = np.zeros((n, m), dtype=np.float64)
    for i, prediction in enumerate(predictions):
        px, py = _center(prediction["box"])
        for j, target in enumerate(targets):
            limit = limits[j]
            if len(target) == 2:
                tx, ty = float(target[0]), float(target[1])
            else:
                tx, ty = _center(target)
            distance = math.hypot(px - tx, py - ty)
            dist[i, j] = distance
            if distance <= limit:
                cost[i, j] = distance
    rows, cols = linear_sum_assignment(cost)
    matches = []
    for i, j in zip(rows, cols):
        if dist[i, j] <= limits[j] and cost[i, j] < big:
            matches.append((int(i), int(j), float(dist[i, j])))
    matched_predictions = {i for i, _, _ in matches}
    matched_targets = {j for _, j, _ in matches}
    return (matches,
            [i for i in range(n) if i not in matched_predictions],
            [j for j in range(m) if j not in matched_targets])


def _center_match_details(predictions, targets, limits):
    matches, _, _ = _match_center(predictions, targets, limits)
    by_target = {j: (i, distance) for i, j, distance in matches}
    matched_predictions = {i for i, _, _ in matches}
    return by_target, matched_predictions


def _center_metrics(predictions_by_image, targets_by_image, limits_by_image, complete_images, image_ids):
    tp = fp = fn = 0
    errors = []
    normalized = []
    per_target = {}
    per_image = {}
    for image_id in image_ids:
        predictions = predictions_by_image.get(image_id, [])
        targets = targets_by_image.get(image_id, [])
        limits = limits_by_image.get(image_id, [])
        by_target, matched_predictions = _center_match_details(predictions, targets, limits)
        image_tp = len(by_target)
        image_fn = len(targets) - image_tp
        image_fp = len(predictions) - len(matched_predictions) if image_id in complete_images else 0
        tp += image_tp; fn += image_fn; fp += image_fp
        for j, target in enumerate(targets):
            if j in by_target:
                pred_index, distance = by_target[j]
                errors.append(distance)
                normalized.append(distance / max(1e-9, limits[j]))
                per_target[(image_id, j)] = {"matched": True, "prediction_index": pred_index,
                                            "distance": distance, "limit": limits[j],
                                            "prediction": predictions[pred_index]}
            else:
                per_target[(image_id, j)] = {"matched": False, "distance": None, "limit": limits[j]}
        per_image[image_id] = {"targets": len(targets), "tp": image_tp, "fp": image_fp, "fn": image_fn,
                               "predictions": len(predictions)}
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    equiv = [value * CONVERSION_POLICY["equiv_width"] / CONVERSION_POLICY["external_width"] for value in errors]
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "center_error_median_px": _percentile(errors, .5) if errors else None,
            "center_error_p95_px": _percentile(errors, .95) if errors else None,
            "radius_normalized_median": _percentile(normalized, .5) if normalized else None,
            "radius_normalized_p95": _percentile(normalized, .95) if normalized else None,
            "equiv_le_3px": sum(value <= CONVERSION_POLICY["equiv_error_px"] for value in equiv),
            "matched": len(errors), "targets": tp + fn, "per_target": per_target, "per_image": per_image}


def _prediction_map(payload: dict) -> dict:
    return {row["image_id"]: row["predictions"] for row in payload["images"]}


def _threshold_predictions(predictions, threshold=0.25):
    return [p for p in predictions if p["score"] >= threshold]


def _detection_a(model_payload, manifest, split):
    images = [r for r in manifest["images"] if r["split"] == split]
    predictions_by_image = _prediction_map(model_payload)
    targets_by_image = {r["image_id"]: [t["box"] for t in r["targets"]] for r in images}
    tp = fp = fn = 0
    per_image = {}
    for row in images:
        preds = _threshold_predictions(predictions_by_image.get(row["image_id"], []))
        targets = targets_by_image[row["image_id"]]
        flags, matched = _match_iou(preds, targets, CONVERSION_POLICY["nms_iou"])
        image_tp = sum(flags)
        image_fp = len(flags) - image_tp
        image_fn = len(targets) - image_tp
        tp += image_tp; fp += image_fp; fn += image_fn
        per_image[row["image_id"]] = {"targets": len(targets), "predictions": len(preds),
                                       "tp": image_tp, "fp": image_fp, "fn": image_fn}
    ap = _ap_standard([r["image_id"] for r in images], targets_by_image, predictions_by_image)
    return {"images": len(images), "targets": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "ap50": ap["ap50"], "ap50_95": ap["ap50_95"],
            "ap_per_iou": ap.get("ap_per_iou"), "per_image": per_image}


def _conversion_maps(conversion):
    by_image = defaultdict(list)
    for row in conversion["targets"]:
        by_image[row["image_id"]].append(row)
    return by_image


def _center_b(model_payload, manifest, conversion, split):
    images = [r for r in manifest["images"] if r["split"] == split]
    by_image = _conversion_maps(conversion)
    predictions_by_image = _prediction_map(model_payload)
    complete = []
    partial = []
    targets_by_image = {}
    limits_by_image = {}
    for row in images:
        values = by_image.get(row["image_id"], [])
        converted = [v for v in values if v["status"] == "converted"]
        targets_by_image[row["image_id"]] = [v["center"] for v in converted]
        limits_by_image[row["image_id"]] = [v["radius_px"] for v in converted]
        if values and len(converted) == len(values):
            complete.append(row["image_id"])
        elif converted:
            partial.append(row["image_id"])
        elif not values:
            complete.append(row["image_id"])
    clean_predictions = {image_id: _threshold_predictions(predictions_by_image.get(image_id, []))
                         for image_id in predictions_by_image}
    all_ids = [r["image_id"] for r in images]
    all_metrics = _center_metrics(clean_predictions, targets_by_image, limits_by_image, set(complete), all_ids)
    complete_metrics = _center_metrics(clean_predictions, targets_by_image, limits_by_image, set(complete), complete)
    partial_metrics = _center_metrics(clean_predictions, targets_by_image, limits_by_image, set(), partial)
    partial_metrics["precision"] = None
    partial_metrics["fp"] = None
    return {"images": len(images), "complete_image_ids": complete, "partial_image_ids": partial,
            "converted_targets": sum(len(v) for v in targets_by_image.values()),
            "all": all_metrics, "complete": complete_metrics, "partial": partial_metrics}


def _group_center_metrics(model_payload, manifest, conversion, split, group_key):
    images = [r for r in manifest["images"] if r["split"] == split]
    by_image = _conversion_maps(conversion)
    predictions_by_image = _prediction_map(model_payload)
    groups = defaultdict(lambda: {"targets": [], "ids": set()})
    for row in images:
        values = by_image.get(row["image_id"], [])
        for value in values:
            if value["status"] != "converted":
                continue
            key = group_key(value)
            groups[key]["targets"].append((row["image_id"], value))
            groups[key]["ids"].add(row["image_id"])
    result = {}
    for key, data in groups.items():
        ids = sorted(data["ids"])
        targets_by_image = defaultdict(list)
        limits_by_image = defaultdict(list)
        for image_id, value in data["targets"]:
            targets_by_image[image_id].append(value["center"])
            limits_by_image[image_id].append(value["radius_px"])
        # Group diagnostics are positioning-only: an image can contain targets
        # from another group, so unmatched predictions must not be counted as FP.
        metrics = _center_metrics({i: _threshold_predictions(predictions_by_image.get(i, [])) for i in ids},
                                  targets_by_image, limits_by_image, set(), ids)
        result[str(key)] = {"targets": len(data["targets"]), "matched": metrics["matched"],
                            "recall": metrics["recall"], "precision": metrics["precision"],
                            "center_error_median_px": metrics["center_error_median_px"],
                            "center_error_p95_px": metrics["center_error_p95_px"],
                            "radius_normalized_median": metrics["radius_normalized_median"],
                            "radius_normalized_p95": metrics["radius_normalized_p95"],
                            "equiv_le_3px": metrics["equiv_le_3px"]}
    return result


def _common_comparison(new_metrics, old_metrics, conversion, split):
    new_by = new_metrics["all"]["per_target"]
    old_by = old_metrics["all"]["per_target"]
    common = []
    new_only = []
    lost = []
    for key, new in new_by.items():
        old = old_by.get(key)
        if not old:
            continue
        if new["matched"] and old["matched"]:
            common.append((key, old["distance"], new["distance"]))
        elif new["matched"] and not old["matched"]:
            new_only.append(key)
        elif old["matched"] and not new["matched"]:
            lost.append(key)
    deltas = [old - new for _, old, new in common]
    old_errors = [old for _, old, _ in common]
    new_errors = [new for _, _, new in common]
    return {
        "common_matched": len(common),
        "new_only_matched": len(new_only),
        "lost_matched": len(lost),
        "common_old_median_px": _percentile(old_errors, .5) if old_errors else None,
        "common_new_median_px": _percentile(new_errors, .5) if new_errors else None,
        "common_old_p95_px": _percentile(old_errors, .95) if old_errors else None,
        "common_new_p95_px": _percentile(new_errors, .95) if new_errors else None,
        "median_delta_px": _percentile(deltas, .5) if deltas else None,
        "improved": sum(value > 0.01 for value in deltas),
        "degraded": sum(value < -0.01 for value in deltas),
        "unchanged": sum(abs(value) <= 0.01 for value in deltas),
        "new_only_keys": [list(key) for key in new_only],
        "lost_keys": [list(key) for key in lost],
        "common_keys": [[list(key), old, new] for key, old, new in common],
    }


def evaluate(run: Path | str | None = None, output_root: Path = ROOT, force: bool = False) -> dict:
    """Compute original-label and automatic-circle metrics without changing inputs."""
    run = _resolve_run(run, output_root)
    manifest, conversion = _verify_conversion(run)
    _verify_manifest(run, manifest)
    payloads = {}
    for model in manifest["models"]:
        payload = _read(run / f"predictions/{model['id']}.json")
        if not payload:
            raise FileNotFoundError(run / f"predictions/{model['id']}.json")
        if payload.get("model_sha256") != model["weights_sha256"] or payload.get("manifest_digest") != manifest["input_digest"]:
            raise ValueError(f"Prediction cache changed: {model['id']}")
        payloads[model["id"]] = payload
    metrics = {"version": VERSION, "manifest_digest": manifest["input_digest"],
               "models": {m["id"]: m for m in manifest["models"]}, "splits": {}, "grouping": {},
               "method": {"ap": "ultralytics.utils.metrics.ap_per_class (101-point interpolation)",
                          "ap_iou": "0.50:0.05:0.95", "working_confidence": 0.25,
                          "detection_iou": 0.5, "center_match": "maximum cardinality then minimum total distance; distance <= estimated radius",
                          "nms": "class-agnostic NMS IoU 0.5 at imgsz 640"}}
    for split in SPLITS:
        split_metrics = {"detection_original": {}, "detection_circle": {},
                         "center": {}, "common": {}, "conversion": _read(run / "conversion/summary.json")[split]}
        for model in manifest["models"]:
            payload = payloads[model["id"]]
            split_metrics["detection_original"][model["id"]] = _detection_a(payload, manifest, split)
            center = _center_b(payload, manifest, conversion, split)
            split_metrics["center"][model["id"]] = center
            split_metrics["detection_circle"][model["id"]] = {
                "complete": {k: center["complete"][k] for k in ("tp", "fp", "fn", "precision", "recall", "center_error_median_px", "center_error_p95_px", "radius_normalized_median", "radius_normalized_p95", "equiv_le_3px")},
                "partial": {k: center["partial"][k] for k in ("tp", "fn", "recall", "center_error_median_px", "center_error_p95_px", "radius_normalized_median", "radius_normalized_p95", "equiv_le_3px")},
                "all": {k: center["all"][k] for k in ("tp", "fn", "recall", "center_error_median_px", "center_error_p95_px", "radius_normalized_median", "radius_normalized_p95", "equiv_le_3px")},
            }
        for old_id in ("old54", "mixed"):
            split_metrics["common"][f"circle_vs_{old_id}"] = _common_comparison(
                split_metrics["center"]["circle"], split_metrics["center"][old_id], conversion, split)
        for key, fn in (("aspect", lambda r: r["target_aspect_group"]),
                        ("size", lambda r: r["target_size_group"]),
                        ("neighbor", lambda r: r["target_neighbor_class"])):
            split_metrics.setdefault("grouped_center", {})[key] = {
                model["id"]: _group_center_metrics(payloads[model["id"]], manifest, conversion, split, fn)
                for model in manifest["models"]
            }
        summary = split_metrics["conversion"]
        split_metrics["evidence"] = {
            "complete_images": summary["complete_images_with_targets"],
            "converted_targets": summary["converted"],
            "complete_images_at_least_20": summary["complete_images_with_targets"] >= 20,
            "converted_targets_at_least_100": summary["converted"] >= 100,
            "sufficient": summary["complete_images_with_targets"] >= 20 and summary["converted"] >= 100,
        }
        metrics["splits"][split] = split_metrics
    _write_per_image_csv(run, manifest, conversion, payloads, metrics)
    _write_per_target_csv(run, manifest, conversion, payloads, metrics)
    store.atomic_json(run / "failures.json", _failure_samples(manifest, conversion, payloads, metrics))
    _write_cases(run, manifest, conversion, payloads, metrics)
    # Positional target keys are intentionally not JSON object keys.  The
    # traceable per-target values live in per-target.csv; keep metrics.json
    # free of non-string keys for strict JSON consumers.
    for split_data in metrics["splits"].values():
        for center in split_data.get("center", {}).values():
            for section in ("all", "complete", "partial"):
                if section in center:
                    center[section].pop("per_target", None)
    store.atomic_json(run / "metrics.json", metrics)
    return metrics


def _write_per_image_csv(run, manifest, conversion, payloads, metrics):
    by_image = _conversion_maps(conversion)
    lines = []
    header = ["split", "image_id", "source_group", "targets", "converted", "failed", "complete",
              "old54_predictions", "mixed_predictions", "circle_predictions"]
    for row in manifest["images"]:
        values = by_image.get(row["image_id"], [])
        converted = sum(v["status"] == "converted" for v in values)
        failed = sum(v["status"] == "failed" for v in values)
        complete = (not values) or (converted == len(values))
        line = [row["split"], row["image_id"], row["source_group"], len(values), converted, failed, int(complete)]
        for model in manifest["models"]:
            payload = payloads[model["id"]]
            count = next((len(r["predictions"]) for r in payload["images"] if r["image_id"] == row["image_id"]), 0)
            line.append(sum(1 for p in next((r["predictions"] for r in payload["images"] if r["image_id"] == row["image_id"]), []) if p["score"] >= 0.25))
        lines.append(line)
    _write_csv(run / "per-image.csv", header, lines)


def _write_per_target_csv(run, manifest, conversion, payloads, metrics):
    by_target = {(r["image_id"], r["target_id"]): r for r in conversion["targets"]}
    by_image = _conversion_maps(conversion)
    pred_maps = {m["id"]: _prediction_map(payloads[m["id"]]) for m in manifest["models"]}
    header = ["split", "source_group", "image_id", "target_id", "aspect_group", "size_group", "neighbor_class",
              "original_x1", "original_y1", "original_x2", "original_y2", "status", "reason",
              "center_x", "center_y", "radius_px", "center_415_x", "center_415_y",
              "box18_x1", "box18_y1", "box18_x2", "box18_y2", "fixed_box_out_of_bounds",
              "ring_score", "ring_support", "min_sector_support", "core_std", "colour_edge_ratio",
              "peak_ratio", "center_shift_px", "circle_box_containment"]
    for model in manifest["models"]:
        header += [f"{model['id']}_matched", f"{model['id']}_score", f"{model['id']}_distance_px",
                   f"{model['id']}_distance_norm", f"{model['id']}_equiv_px"]
    rows = []
    for image in manifest["images"]:
        converted = [r for r in by_image.get(image["image_id"], []) if r["status"] == "converted"]
        converted_index = {r["target_id"]: index for index, r in enumerate(converted)}
        for target in image["targets"]:
            row = by_target.get((image["image_id"], target["target_id"]))
            if not row:
                continue
            base = [image["split"], image["source_group"], image["image_id"], target["target_id"],
                    target["aspect_group"], target["size_group"], target["neighbor_class"],
                    target["box"][0], target["box"][1], target["box"][2], target["box"][3],
                    row["status"], row["reason"], row.get("center", [None, None])[0] if row.get("center") else None,
                    row.get("center", [None, None])[1] if row.get("center") else None, row.get("radius_px"),
                    row.get("center_415", [None, None])[0] if row.get("center_415") else None,
                    row.get("center_415", [None, None])[1] if row.get("center_415") else None,
                    row.get("box_18_415", [None] * 4)[0] if row.get("box_18_415") else None,
                    row.get("box_18_415", [None] * 4)[1] if row.get("box_18_415") else None,
                    row.get("box_18_415", [None] * 4)[2] if row.get("box_18_415") else None,
                    row.get("box_18_415", [None] * 4)[3] if row.get("box_18_415") else None,
                    row.get("fixed_box_out_of_bounds"), row.get("ring_score"), row.get("ring_support"),
                    row.get("min_sector_support"), row.get("core_std"), row.get("colour_edge_ratio"),
                    row.get("peak_ratio"), row.get("center_shift_px"), row.get("circle_box_containment")]
            for model in manifest["models"]:
                target_index = converted_index.get(target["target_id"])
                center_data = (metrics["splits"][image["split"]]["center"][model["id"]]["all"]["per_target"].get((image["image_id"], target_index))
                               if target_index is not None else None)
                if center_data and center_data.get("matched"):
                    pred = center_data["prediction"]
                    base += [1, pred["score"], center_data["distance"],
                             center_data["distance"] / max(1e-9, center_data["limit"]),
                             center_data["distance"] * 415 / 640]
                else:
                    base += [0, None, None, None, None]
            rows.append(base)
    _write_csv(run / "per-target.csv", header, rows)


def _write_csv(path: Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])


def _failure_samples(manifest, conversion, payloads, metrics):
    by_target = {(r["image_id"], r["target_id"]): r for r in conversion["targets"]}
    samples = []
    for split in SPLITS:
        for model in manifest["models"]:
            det = metrics["splits"][split]["detection_original"][model["id"]]
            for image_id, row in det["per_image"].items():
                if row["fn"] or row["fp"]:
                    image = next(r for r in manifest["images"] if r["image_id"] == image_id)
                    samples.append({"split": split, "model": model["id"], "image_id": image_id,
                                    "path": image["path"], "tp": row["tp"], "fp": row["fp"], "fn": row["fn"],
                                    "targets": row["targets"], "predictions": row["predictions"]})
    samples.sort(key=lambda r: (-(r["fn"] + r["fp"]), r["model"], r["image_id"]))
    return {"original_label_failures": samples[:60]}


def _converted_for_image(conversion: dict, image_id: str) -> list[dict]:
    return [row for row in conversion["targets"]
            if row["image_id"] == image_id and row["status"] == "converted"]


def _case_region(image, points, pad=22):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1 = max(0, int(math.floor(min(xs) - pad)))
    y1 = max(0, int(math.floor(min(ys) - pad)))
    x2 = min(image.shape[1], int(math.ceil(max(xs) + pad)))
    y2 = min(image.shape[0], int(math.ceil(max(ys) + pad)))
    if x2 <= x1 or y2 <= y1:
        return 0, 0, image.shape[1], image.shape[0]
    return x1, y1, x2, y2


def _fit_panel(image, size=300):
    h, w = image.shape[:2]
    scale = min(size / max(1, w), size / max(1, h))
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas, scale, x, y


def _draw_models_panel(image, region, target, predictions, color, title, reference=None):
    x1, y1, x2, y2 = region
    crop = image[y1:y2, x1:x2].copy()
    if reference:
        cx, cy, radius = reference
        cv2.circle(crop, (int(round(cx - x1)), int(round(cy - y1))), int(round(radius)), (180, 180, 180), 1)
    if target:
        box = target["original_box"]
        cv2.rectangle(crop, (int(box[0] - x1), int(box[1] - y1)), (int(box[2] - x1), int(box[3] - y1)), (0, 255, 0), 1)
    for item in predictions:
        if item["score"] < CONVERSION_POLICY["working_confidence"]:
            continue
        box = item["box"]
        cv2.rectangle(crop, (int(round(box[0] - x1)), int(round(box[1] - y1))),
                      (int(round(box[2] - x1)), int(round(box[3] - y1))), color, 1)
        cx, cy = _center(box)
        cv2.drawMarker(crop, (int(round(cx - x1)), int(round(cy - y1))), color, cv2.MARKER_CROSS, 5, 1)
        cv2.putText(crop, f"{item['score']:.2f}", (int(round(box[0] - x1)), max(10, int(round(box[1] - y1)) - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, .28, color, 1, cv2.LINE_AA)
    panel, scale, ox, oy = _fit_panel(crop)
    cv2.putText(panel, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
    return panel


def _draw_reference_panel(image, region, target, reference):
    x1, y1, x2, y2 = region
    crop = image[y1:y2, x1:x2].copy()
    box = target["original_box"]
    cv2.rectangle(crop, (int(box[0] - x1), int(box[1] - y1)), (int(box[2] - x1), int(box[3] - y1)), (0, 255, 0), 1)
    accepted = target.get("status") == "converted"
    circle_colour = (0, 255, 255) if accepted else (0, 165, 255)
    if reference:
        cx, cy, radius = reference
        cv2.circle(crop, (int(round(cx - x1)), int(round(cy - y1))), int(round(radius)), circle_colour, 1)
        cv2.drawMarker(crop, (int(round(cx - x1)), int(round(cy - y1))), circle_colour, cv2.MARKER_CROSS, 6, 1)
    if target.get("box_18_415"):
        scale = 640 / 415
        b = [v * scale for v in target["box_18_415"]]
        cv2.rectangle(crop, (int(round(b[0] - x1)), int(round(b[1] - y1))),
                      (int(round(b[2] - x1)), int(round(b[3] - y1))), (255, 255, 0), 1)
    panel, scale, ox, oy = _fit_panel(crop)
    title = "auto circle + 18x18(415)" if accepted else "best candidate (rejected)"
    cv2.putText(panel, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .36, circle_colour, 1, cv2.LINE_AA)
    return panel


def _draw_case_sheet(run: Path, manifest: dict, conversion: dict, payloads: dict, metrics: dict, cases: list[dict]):
    out = run / "cases"
    out.mkdir(parents=True, exist_ok=True)
    by_image = {r["image_id"]: r for r in manifest["images"]}
    by_target = {r["target_id"]: r for r in conversion["targets"]}
    rows = []
    for index, case in enumerate(cases):
        image_row = by_image[case["image_id"]]
        image = cv2.imread(image_row["path"])
        target = by_target.get(case.get("target_id"))
        if target and target.get("center"):
            points = [[target["original_box"][0], target["original_box"][1]],
                      [target["original_box"][2], target["original_box"][3]],
                      [target["center"][0] - target["radius_px"], target["center"][1] - target["radius_px"]],
                      [target["center"][0] + target["radius_px"], target["center"][1] + target["radius_px"]]]
        elif case.get("prediction"):
            box = case["prediction"]["box"]
            points = [[box[0], box[1]], [box[2], box[3]]]
        else:
            points = [[image.shape[1] / 2, image.shape[0] / 2]]
        region = _case_region(image, points)
        full = image.copy()
        for row in image_row["targets"]:
            cv2.rectangle(full, (int(row["box"][0]), int(row["box"][1])),
                          (int(row["box"][2]), int(row["box"][3])), (0, 255, 0), 1)
        if target:
            cv2.rectangle(full, (int(target["original_box"][0]), int(target["original_box"][1])),
                          (int(target["original_box"][2]), int(target["original_box"][3])), (0, 255, 255), 2)
            if target.get("center"):
                cv2.circle(full, (int(round(target["center"][0])), int(round(target["center"][1]))),
                           int(round(target["radius_px"])), (0, 255, 255), 1)
        full_panel, _, _, _ = _fit_panel(full)
        cv2.putText(full_panel, "original + labels", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 0), 1, cv2.LINE_AA)
        ref = (target["center"][0], target["center"][1], target["radius_px"]) if target and target.get("center") else None
        panels = [full_panel]
        if target:
            panels.append(_draw_reference_panel(image, region, target, ref))
        else:
            x1, y1, x2, y2 = region
            panel = _fit_panel(image[y1:y2, x1:x2].copy())[0]
            cv2.putText(panel, "prediction crop", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .36, (200, 200, 200), 1, cv2.LINE_AA)
            panels.append(panel)
        for model in manifest["models"]:
            payload = payloads[model["id"]]
            row = next((r for r in payload["images"] if r["image_id"] == case["image_id"]), None)
            preds = row["predictions"] if row else []
            target_for_panel = {"original_box": target["original_box"]} if target else None
            color = {"old54": (0, 0, 255), "mixed": (0, 165, 255), "circle": (255, 220, 0)}[model["id"]]
            panels.append(_draw_models_panel(image, region, target_for_panel, preds, color, model["label"], ref))
        row_image = np.hstack(panels)
        label = f"{case['kind']} | {case['split']} | {case.get('target_id') or case.get('prediction_id') or ''}"
        if case.get("detail"):
            label += " | " + case["detail"]
        header = np.zeros((30, row_image.shape[1], 3), np.uint8)
        cv2.putText(header, label[:150], (5, 21), cv2.FONT_HERSHEY_SIMPLEX, .52, (235, 235, 235), 1, cv2.LINE_AA)
        composed = np.vstack([header, row_image])
        cv2.imwrite(str(out / f"{index:02d}-{case['kind']}-{case['split']}.jpg"), composed)
        rows.append(composed)
    for start in range(0, len(rows), 3):
        sheet = rows[start:start + 3]
        width = max(r.shape[1] for r in sheet)
        padded = []
        for row in sheet:
            if row.shape[1] < width:
                row = cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
            padded.append(row)
        cv2.imwrite(str(out / f"overview-{start // 3 + 1}.jpg"), np.vstack(padded))
    return [{"kind": c["kind"], "split": c["split"], "image_id": c["image_id"],
             "target_id": c.get("target_id"), "detail": c.get("detail")} for c in cases]


def _write_cases(run: Path, manifest: dict, conversion: dict, payloads: dict, metrics: dict):
    cases = []
    for split in SPLITS:
        common = metrics["splits"][split]["common"]["circle_vs_mixed"]
        converted = [r for r in conversion["targets"] if r["split"] == split and r["status"] == "converted"]
        by_index = {(r["image_id"], i): r for r in []}
        # Map metric positional keys to stable target ids.
        per_image = defaultdict(list)
        for row in converted:
            per_image[row["image_id"]].append(row)
        def target_for(key):
            image_id, index = key
            values = per_image.get(image_id, [])
            return values[index] if 0 <= index < len(values) else None
        improvements = []
        regressions = []
        for key, old, new in common["common_keys"]:
            target = target_for(key)
            if not target:
                continue
            delta = old - new
            item = {"kind": "improvement" if delta > 0 else "regression", "split": split,
                    "image_id": target["image_id"], "target_id": target["target_id"],
                    "detail": f"mixed→circle {old:.2f}→{new:.2f}px"}
            if delta > 0.75:
                improvements.append((delta, item))
            elif delta < -0.75:
                regressions.append((abs(delta), item))
        improvements.sort(key=lambda x: -x[0])
        regressions.sort(key=lambda x: -x[0])
        cases.extend([item for _, item in improvements[:2]])
        cases.extend([item for _, item in regressions[:2]])
        for key in common["lost_keys"][:2]:
            target = target_for(key)
            if target:
                cases.append({"kind": "missed_by_circle", "split": split, "image_id": target["image_id"],
                              "target_id": target["target_id"], "detail": "mixed matched; circle did not"})
        # False positives on complete images, using the same 0.25 threshold.
        fp_cases = []
        complete = set(metrics["splits"][split]["center"]["circle"]["complete_image_ids"])
        for image_row in [r for r in manifest["images"] if r["split"] == split and r["image_id"] in complete]:
            values = per_image.get(image_row["image_id"], [])
            targets = [v["center"] for v in values]
            limits = [v["radius_px"] for v in values]
            payload = payloads["circle"]
            preds = next((r["predictions"] for r in payload["images"] if r["image_id"] == image_row["image_id"]), [])
            preds = _threshold_predictions(preds)
            _, unmatched, _ = _match_center(preds, targets, limits)
            for index in unmatched:
                pred = preds[index]
                fp_cases.append((pred["score"], {"kind": "false_positive", "split": split,
                                                  "image_id": image_row["image_id"],
                                                  "prediction": pred, "prediction_id": f"fp-{len(cases)}",
                                                  "detail": f"circle conf={pred['score']:.2f}"}))
        fp_cases.sort(key=lambda x: -x[0])
        cases.extend([item for _, item in fp_cases[:2]])
        failures = [r for r in conversion["targets"] if r["split"] == split and r["status"] == "failed"]
        for row in failures[:2]:
            cases.append({"kind": "conversion_failure", "split": split, "image_id": row["image_id"],
                          "target_id": row["target_id"], "detail": str(row.get("reason"))})
    # Keep the overview readable; individual images are all kept.
    written = _draw_case_sheet(run, manifest, conversion, payloads, metrics, cases)
    store.atomic_json(run / "cases/cases.json", {"cases": written, "count": len(written)})
    return written


def _fmt(value, digits=4):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _pp(value):
    return "—" if value is None else f"{value * 100:+.2f} pp"


def _delta(new, old):
    if new is None or old is None:
        return None
    return new - old


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def _evidence_text(split_data):
    evidence = split_data["evidence"]
    if evidence["sufficient"]:
        return "证据量达到预注册下限（完整图像≥20且成功目标≥100）。"
    reasons = []
    if not evidence["complete_images_at_least_20"]:
        reasons.append(f"完整图像仅 {evidence['complete_images']} 张")
    if not evidence["converted_targets_at_least_100"]:
        reasons.append(f"成功转换目标仅 {evidence['converted_targets']} 个")
    return "证据不足（" + "；".join(reasons) + "）；以下圆心结论仅作有限诊断。"


def _verification_result(run: Path) -> dict:
    before = _read(run / "protected-before.json")
    after = _protected_now()
    changed = []
    missing = []
    for path, value in before.items():
        if path not in after:
            missing.append(path)
        elif after[path]["sha256"] != value["sha256"]:
            changed.append(path)
    return {"checked": len(before), "changed": changed, "missing": missing,
            "unchanged": not changed and not missing, "after": after}


def _write_report(run: Path, manifest: dict, conversion: dict, metrics: dict) -> dict:
    quality = _read(run / "conversion/quality/review.json")
    verification = _verification_result(run)
    summary = _read(run / "conversion/summary.json")
    models_by_id = {m["id"]: m for m in manifest["models"]}
    lines = ["# 外部头像数据集检测与圆心口径转换对比", "",
             f"- 运行目录：`{run}`",
             f"- 输入摘要：`{manifest['input_digest']}`",
             f"- 转换摘要：`{_sha256(run / 'conversion/targets.json')}`",
             "- 本报告不训练模型、不调整阈值、不改变当前标注页启用状态。", "",
             "## 直接回答", ""]
    # Q1
    q1 = []
    for split in SPLITS:
        d = metrics["splits"][split]["detection_original"]
        q1.append(f"**{split}（{manifest['splits'][split]['source_group']}）**：" + "；".join(
            f"{models_by_id[m['id']]['label']} P={_fmt(d[m['id']]['precision'])} / R={_fmt(d[m['id']]['recall'])} / AP50={_fmt(d[m['id']]['ap50'])} / AP50–95={_fmt(d[m['id']]['ap50_95'])}"
            for m in manifest["models"]))
    for split in SPLITS:
        d = metrics["splits"][split]["detection_original"]
        old, mixed, circle = d["old54"], d["mixed"], d["circle"]
        q1.append(f"{split} 的检测能力判断：当前圆心相对旧54为 P {_pp(_delta(circle['precision'], old['precision']))} / R {_pp(_delta(circle['recall'], old['recall']))} / AP50 {_pp(_delta(circle['ap50'], old['ap50']))}；"
                  f"相对混训为 P {_pp(_delta(circle['precision'], mixed['precision']))} / R {_pp(_delta(circle['recall'], mixed['recall']))} / AP50 {_pp(_delta(circle['ap50'], mixed['ap50']))}。")
    lines += q1 + ["", "原标签口径下，Pearl 是主要外部测试；icebox 是补充诊断，且曾参与旧模型选择，不能视为独立确认集。", ""]
    lines.append("按完整外部框，当前圆心模型没有显示出比两个旧模型更好的整体检测能力：它相对旧54主要用更多假阳性换取更高召回；相对混训模型，召回接近但 Precision 和 AP 更低。")
    lines.append("")
    # Q2
    q2 = []
    for split in SPLITS:
        for old in ("old54", "mixed"):
            c = metrics["splits"][split]["common"][f"circle_vs_{old}"]
            q2.append(f"{split} 当前圆心 vs {models_by_id[old]['label']}：共同匹配 {c['common_matched']} 个，"
                      f"中位 {_fmt(c['common_old_median_px'])}→{_fmt(c['common_new_median_px'])} px，"
                      f"P95 {_fmt(c['common_old_p95_px'])}→{_fmt(c['common_new_p95_px'])} px，"
                      f"改善/退化/持平 {c['improved']}/{c['degraded']}/{c['unchanged']}；新增匹配 {c['new_only_matched']}，丢失 {c['lost_matched']}。")
    for split in SPLITS:
        mixed = metrics["splits"][split]["common"]["circle_vs_mixed"]
        older = metrics["splits"][split]["common"]["circle_vs_old54"]
        if mixed["common_new_median_px"] is not None and mixed["common_old_median_px"] is not None:
            q2.append(f"{split} 的共同目标结论：中心中位误差 {mixed['common_old_median_px']:.2f}→{mixed['common_new_median_px']:.2f}px；相对混训模型丢失 {mixed['lost_matched']} 个匹配，新增 {mixed['new_only_matched']} 个；相对旧54新增 {older['new_only_matched']} 个、丢失 {older['lost_matched']} 个。")
    lines += q2 + ["", "圆心比较只在已冻结的自动参考、且同模型共同匹配的目标上计算；匹配失败的目标会单独列出，不把未转换目标计作假阳性。", ""]
    # Q3
    lines += ["## 覆盖与证据边界", ""]
    lines.append("- 标签合并：Pearl 601→598（3 条完全同坐标重复）；icebox 864→864。仅去掉坐标完全相同的重复标签，其余 54 类全部并为单类；稳定目标 ID 见 per-target.csv / conversion/targets.json。")
    lines.append("")
    for split in SPLITS:
        s = summary[split]
        lines.append(f"- **{split}**：{s['images']} 张图 / {s['targets']} 个去重目标；成功转换 {s['converted']}（{s['conversion_coverage']*100:.1f}%），"
                     f"固定框越界 {s['box_out_of_bounds']}，失败 {s['failed']}；完整图像 {s['complete_images_with_targets']} 张（{s['complete_image_ratio_with_targets']*100:.1f}%）。{_evidence_text(metrics['splits'][split])}")
        lines.append(f"  - 失败原因：{json.dumps(s.get('failure_reasons', {}), ensure_ascii=False)}")
        if s.get("zero_target_images"):
            lines.append(f"  - 含 {s['zero_target_images']} 张无目标负例（黑屏/空画面）；计入完整负例，但不提供圆心目标。")
    lines += ["", "无法判断或不能外推的场景包括：重叠/争用圆心、圆环接触边界、原框长宽比极端、头像过小、自动转换阈值未通过，以及文件名来源组不能证明视频/时间独立。", ""]
    # Q4
    current_recall_loss = []
    for split in SPLITS:
        c = metrics["splits"][split]["common"]["circle_vs_mixed"]
        current_recall_loss.append(c["lost_matched"])
    sufficient = all(metrics["splits"][s]["evidence"]["sufficient"] for s in SPLITS)
    lines += ["## 结论与建议", ""]
    if sufficient and sum(current_recall_loss) == 0:
        lines.append("现有证据支持继续把当前圆心模型作为**标注辅助**，但不支持把它写成已统一的人工真值或生产真值。")
    elif sufficient:
        lines.append("当前圆心模型在共同目标上可比较，但存在匹配丢失；建议继续作为辅助，并保留旧模型对照，暂不扩大自动采用范围。")
    else:
        lines.append("当前证据足以支持“在已有本地布局继续作为圆心辅助建议”的有限结论：共同匹配目标上的中心误差下降；但完整转换图像不足，外部检测 Precision/AP 也不支持把它当作独立检测器。")
        lines.append("若要把结论推广到其他地图或布局，应补充其他布局的独立数据；本轮不能写成“外部布局已统一”。")
    lines += ["", "## 模型与数据边界", "",
              "- 旧 54 类模型在外部训练集上训练；`grouped-pilot val`（icebox）曾用于其验证/最佳权重选择。",
              "- 混训单类模型从旧 54 类权重重建 493 个兼容张量，再混训外部训练集与 27 张本地 RIB 帧（20 次重复）；外部 `val` 用于选最佳权重，外部 `test` 曾用于上一轮对照，且未通过接入门槛。",
              "- 当前圆心模型同样从单类初始化，但只用 27 张本地 RIB 帧训练，采用 `last.pt`；外部标签未用于其训练、验证或选轮。",
              "- 混训与当前圆心模型都继承了旧 54 类模型的特征；旧 54 类模型本身从通用 yolo11s 初始化。因此三个模型不是从零开始的三套独立架构。",
              "- 上一轮报告在置信度 0.25 以上计算的 AP 不是本轮标准 AP50/AP50–95；本轮三个模型都重新按低置信度完整曲线评分，不能与旧 AP 数字直接混比。",
              "- 自动圆心参考不是人工真值；转换成功只表示圆环/纹理/彩色边缘通过了保守规则，不能写成“已统一”。中心误差是相对自动参考的误差，不是真实像素准确率。",
              "- 外部原始框包含方向箭头或视野扇形，原框中心不等于头像中心；原标签口径只回答“按原矩形框能否检测到目标”。", ""]
    lines += ["AP50–95 对框尺寸和形状同样敏感；当前模型在本地 415 像素图的 18×18 框定义上训练，而外部原生头像更大，不能把 AP50–95 的差异解释成圆心误差。", ""]
    rows = [[m["label"], f"`{m['weights_sha256']}`", m.get("selected_checkpoint") or "best" , m["weights"]] for m in manifest["models"]]
    lines.append(_table(["模型", "权重 SHA-256", "选中", "权重路径"], rows))
    lines.append("")
    # Tables
    lines += ["## 原始标签口径（完整外部框）", ""]
    rows = []
    for split in SPLITS:
        d = metrics["splits"][split]["detection_original"]
        for model in manifest["models"]:
            m = d[model["id"]]
            rows.append([split, model["label"], m["targets"], m["tp"], m["fp"], m["fn"],
                         _fmt(m["precision"]), _fmt(m["recall"]), _fmt(m["ap50"]), _fmt(m["ap50_95"])])
    lines.append(_table(["组", "模型", "目标", "TP", "FP", "FN", "P", "R", "AP50", "AP50–95"], rows))
    lines += ["", "匹配 IoU≥0.5；工作阈值 0.25；AP 使用 conf≥0.001 的完整预测曲线，AP50–95 为 0.50:0.05:0.95。AP 由 Ultralytics `ap_per_class` 的 101 点插值实现计算，三个模型使用同一协议重新推理；旧报告只在 0.25 以上预测上算的 AP 不能直接混比。", ""]
    # Circle tables
    lines += ["## 自动圆心口径", ""]
    for split in SPLITS:
        lines.append(f"### {split}（{manifest['splits'][split]['source_group']}）")
        lines.append("")
        rows = []
        for model in manifest["models"]:
            c = metrics["splits"][split]["center"][model["id"]]
            allm, comp, part = c["all"], c["complete"], c["partial"]
            rows.append([model["label"], f"{allm['tp']}/{allm['fn']}", f"{allm['recall']:.4f}" if allm["recall"] is not None else "—",
                         _fmt(allm["center_error_median_px"]), _fmt(allm["center_error_p95_px"]),
                         _fmt(allm["radius_normalized_median"]), _fmt(allm["radius_normalized_p95"]), allm["equiv_le_3px"],
                         f"{comp['tp']}/{comp['fp']}/{comp['fn']}", _fmt(comp["precision"]), _fmt(comp["recall"]),
                         f"{part['tp']}/{part['fn']}", _fmt(part["recall"])])
        lines.append(_table(["模型", "全部匹配/漏", "全部定位召回", "中位 px", "P95 px", "归一化中位", "归一化 P95", "≤3px 等效", "完整图 TP/FP/FN", "完整图 P", "完整图 R", "部分图 TP/FN", "部分图定位召回"], rows))
        lines.append("")
        s = summary[split]
        lines.append(f"完整图像 {s['complete_images_with_targets']} 张；转换覆盖 {s['converted']}/{s['targets']}；" + _evidence_text(metrics["splits"][split]))
        lines.append("")
    # Common comparisons
    lines += ["## 共同目标上的中心改善", ""]
    rows = []
    for split in SPLITS:
        for old in ("old54", "mixed"):
            c = metrics["splits"][split]["common"][f"circle_vs_{old}"]
            rows.append([split, f"当前圆心 vs {models_by_id[old]['label']}", c["common_matched"],
                         _fmt(c["common_old_median_px"]), _fmt(c["common_new_median_px"]),
                         _fmt(c["common_old_p95_px"]), _fmt(c["common_new_p95_px"]),
                         c["improved"], c["degraded"], c["unchanged"], c["new_only_matched"], c["lost_matched"]])
    lines.append(_table(["组", "比较", "共同", "旧中位", "新中位", "旧P95", "新P95", "改善", "退化", "持平", "新增匹配", "丢失匹配"], rows))
    lines += ["", "新增/丢失匹配是相对同一冻结参考子集、同一工作阈值的结果；参考子集没有按任一模型的检测成功与否筛选。", ""]
    # Group breakdown
    lines += ["## 分组诊断", ""]
    for split in SPLITS:
        lines.append(f"### {split}")
        lines.append("")
        grouped = metrics["splits"][split]["grouped_center"]
        s = summary[split]
        specs = (("aspect", "targets_by_aspect", "converted_by_aspect"),
                 ("size", "targets_by_size", "converted_by_size"),
                 ("neighbor", "targets_by_neighbor", "converted_by_neighbor"))
        for key, target_key, converted_key in specs:
            rows = []
            groups = sorted(set(s.get(target_key, {})) | set(s.get(converted_key, {})))
            for group in groups:
                targets = s.get(target_key, {}).get(group, 0)
                converted = s.get(converted_key, {}).get(group, 0)
                data = grouped[key]["circle"].get(group, {})
                coverage = converted / targets if targets else 0.0
                rows.append([key, group, targets, converted, f"{coverage*100:.1f}%",
                             targets - converted, data.get("matched", "—"), _fmt(data.get("recall")),
                             _fmt(data.get("center_error_median_px")), _fmt(data.get("center_error_p95_px")),
                             data.get("equiv_le_3px", "—")])
            lines.append(_table(["维度", "分组", "原始目标", "成功转换", "覆盖率", "未转换",
                                 "当前匹配", "当前召回", "中位 px", "P95 px", "≤3px"], rows))
            lines.append("")
        lines.append("")
    # Quality
    lines += ["## 转换质量检查", ""]
    if quality:
        lines.append(f"- 检查范围：32 个成功目标 + 16 个失败目标；种子 42；按来源组、原框长宽比、邻近目标与尺寸分层。")
        lines.append(f"- 检查者：{quality.get('reviewer', '执行对话视觉检查')}")
        lines.append(f"- 结论：{quality.get('decision', '未记录')}；明确错认：{len(quality.get('clear_misidentifications', []))}；圆心疑似错误：{len(quality.get('center_errors', []))}。")
        if quality.get("notes"):
            lines.append(f"- 备注：{quality['notes']}")
        lines.append(f"- [成功联系表](conversion/quality/success-sheet-1.jpg) / [失败联系表](conversion/quality/failure-sheet-1.jpg)")
        lines.append("![32 个成功转换的放大检查](conversion/quality/success-sheet-1.jpg)")
        lines.append("![16 个失败目标的放大检查](conversion/quality/failure-sheet-1.jpg)")
    else:
        lines.append("- 质量检查记录尚未写入；不得把本轮转换写成已验证参考。")
    cases = _read(run / "cases/cases.json", {})
    if cases:
        lines.append(f"- 案例联系表：{cases.get('count', 0)} 个案例；" + " / ".join(
            f"[overview-{i}](cases/overview-{i}.jpg)" for i in range(1, (cases.get("count", 0) + 2) // 3 + 1)))
        kinds = Counter(c.get("kind") for c in cases.get("cases", []))
        lines.append("- 案例类型：" + "；".join(f"{key} {value}" for key, value in sorted(kinds.items())) + "。")
        lines.append("![案例并排联系表 1](cases/overview-1.jpg)")
    lines.append("")
    # Integrity
    lines += ["## 完整性核验", ""]
    active = _read(ACTIVE, {})
    lines.append(f"- 当前启用配置：status=`{active.get('status')}`，protocol=`{active.get('protocol')}`，model_sha256=`{active.get('model_sha256')}`；本次评估未修改该文件。")
    lines.append(f"- 原始数据、权重、当前启用配置和人工记录：{'未变' if verification['unchanged'] else '发生变化'}（检查 {verification['checked']} 个文件）。")
    if verification["changed"]:
        lines.append(f"- 变化：{verification['changed']}")
    if verification["missing"]:
        lines.append(f"- 缺失：{verification['missing']}")
    lines += ["", "## 文件", "",
              "- [原始口径逐图 CSV](per-image.csv)",
              "- [逐目标 CSV](per-target.csv)",
              "- [指标 JSON](metrics.json)",
              "- [转换目标 JSON](conversion/targets.json)",
              "- [预测缓存](predictions/)",
              "- [案例与并排联系表](cases/)", ""]
    report_md = "\n".join(lines)
    _write_text(run / "report.md", report_md)
    _write_text(run / "report.html", _html_from_markdown(report_md, run))
    payload = {"version": VERSION, "manifest_digest": manifest["input_digest"],
               "summary": summary, "metrics": metrics, "quality": quality,
               "verification": {k: verification[k] for k in ("checked", "changed", "missing", "unchanged")}}
    store.atomic_json(run / "report.json", payload)
    return payload


def _html_from_markdown(markdown_text: str, run: Path) -> str:
    # Small, dependency-free renderer for the generated report's headings,
    # lists, tables and links.  HTML is escaped before inline links are restored.
    lines = markdown_text.splitlines()
    body = []
    in_table = False
    table_rows = []
    for line in lines:
        if line.startswith("|"):
            table_rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            in_table = True
            continue
        if in_table:
            body.append(_html_table(table_rows))
            table_rows = []
            in_table = False
        if not line.strip():
            body.append("")
            continue
        if line.startswith("### "):
            body.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("- "):
            body.append(f"<p class='li'>• {_inline_html(line[2:])}</p>")
        else:
            body.append(f"<p>{_inline_html(line)}</p>")
    if in_table:
        body.append(_html_table(table_rows))
    css = ("body{background:#0f1720;color:#e8eef6;font:15px/1.65 system-ui,-apple-system,'Segoe UI',sans-serif;"
           "max-width:1500px;margin:auto;padding:28px}h1{color:#8fe3cf}h2{color:#9fd2ff;border-top:1px solid #2a3a4b;padding-top:16px;"
           "margin-top:28px}h3{color:#ffd58a}p{margin:8px 0}.li{margin:4px 0 4px 14px}table{border-collapse:collapse;width:100%;margin:10px 0 18px;"
           "font-size:13px}th,td{border:1px solid #31475c;padding:5px 7px;text-align:right}th{background:#1b2a39;color:#b9e7ff}td:first-child,th:first-child{text-align:left}"
           "a{color:#79dcca}img{max-width:100%;border:1px solid #31475c;margin:10px 0;background:#fff}"
           "code{background:#1b2a39;padding:1px 4px;border-radius:3px}.note{color:#ffcf8a}")
    return ("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>外部头像检测与圆心口径对比</title><style>{css}</style>" + "\n".join(body) + "</html>")


def _inline_html(value: str) -> str:
    escaped = html.escape(value)
    import re
    escaped = re.sub(r"!\[([^]]*)\]\(([^)]+)\)",
                     r'<img alt="\1" src="\2">', escaped)
    return re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)


def _html_table(rows):
    if not rows:
        return ""
    out = ["<table>"]
    body_rows = [row for row in rows if not all(set(cell) <= {"-", ":"} for cell in row)]
    for index, row in enumerate(body_rows):
        tag = "th" if index == 0 else "td"
        out.append("<tr>" + "".join(f"<{tag}>{html.escape(cell)}</{tag}>" for cell in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def report(run: Path | str | None = None, output_root: Path = ROOT) -> dict:
    run = _resolve_run(run, output_root)
    manifest, conversion = _verify_conversion(run)
    metrics = _read(run / "metrics.json")
    if not metrics:
        raise FileNotFoundError("metrics.json missing; run evaluate first")
    result = _write_report(run, manifest, conversion, metrics)
    return result


def verify(run: Path | str | None = None, output_root: Path = ROOT) -> dict:
    run = _resolve_run(run, output_root)
    manifest, _ = _verify_conversion(run)
    _verify_manifest(run, manifest)
    result = _verification_result(run)
    if not result["unchanged"]:
        raise ValueError(f"Protected inputs changed: {result['changed']} {result['missing']}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "convert", "predict", "evaluate", "report", "verify"])
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(args.root), ensure_ascii=False))
    elif args.command == "convert":
        print(json.dumps(convert(args.run, args.root, args.force), ensure_ascii=False))
    elif args.command == "predict":
        print(json.dumps({k: {"images": len(v["images"]), "model": v["model_id"]} for k, v in predict(args.run, args.root, args.force).items()}, ensure_ascii=False))
    elif args.command == "evaluate":
        print(json.dumps(evaluate(args.run, args.root, args.force), ensure_ascii=False)[:2000])
    elif args.command == "report":
        print(json.dumps(report(args.run, args.root), ensure_ascii=False)[:2000])
    else:
        print(json.dumps(verify(args.run, args.root), ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
