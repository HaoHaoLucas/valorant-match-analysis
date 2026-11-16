"""Reproducible single-class avatar fine-tuning and review assistance.

The public 54-class detector remains untouched.  This module freezes the
public labels plus the human-reviewed RIB snapshot, trains one shape-compatible
single-class candidate in an ignored directory, and can expose that candidate
as review assistance without changing packet contents or human annotations.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import sys

from . import store


VERSION = "player-icon-finetune-1"
ASSISTANCE_VERSION = "player-icon-model-assistance-1"
ROOT = store.ROOT / "yolo/player-icons-finetune"
PUBLIC_ROOT = store.ROOT / "yolo/player-icons-public/v7"
PUBLIC_MANIFEST = PUBLIC_ROOT / "grouped-pilot/manifest.json"
PUBLIC_YAML = PUBLIC_ROOT / "raw/data.yaml"
OLD_MODEL = PUBLIC_ROOT / "candidate-model.json"
RIB_BATCH = store.ROOT / "yolo/player-icons-rib/snapshot-sampled/07a0c1b5194690fb4d66"
SNAPSHOT = RIB_BATCH / "snapshots/3356db19cd25cba3d898"
ACTIVE = ROOT / "active.json"
LATEST = ROOT / "latest-prepared.json"
SEALED_WINDOWS = store.ROOT / "yolo/circle-trial/windows.json"

EXPECTED_SPLITS = {"train": 2821, "val": 155, "test": 109}
LOCAL_REPEAT = 20
BOX_SIZE = 18
TRAIN_CONFIG = {
    "epochs": 30,
    "imgsz": 640,
    "seed": 42,
    "deterministic": True,
    "device": 0,
    "workers": 0,
    "amp": False,
    "batch_order": [8, 4, 2],
    "optimizer": "AdamW",
    "lr0": 0.001,
    "cos_lr": True,
    "warmup_epochs": 3.0,
    "patience": 8,
    "mosaic": 0.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "close_mosaic": 0,
    "degrees": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.12,
    "scale": 0.1,
    "translate": 0.02,
    "erasing": 0.0,
    "auto_augment": "none",
}
ASSIST_POLICY = {
    "confidence": 0.25,
    "iou": 0.5,
    "adjustment_confidence": 0.75,
    "adjustment_center_px": 6.0,
    "nearby_rib_px": 24.0,
    "ring_conflict_px": 2.0,
    "box_size_px": BOX_SIZE,
}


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _center(box):
    return ((float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2)


def _fixed_box(cx: float, cy: float, width: int, height: int, size: int = BOX_SIZE):
    if width < size or height < size:
        raise ValueError("Source image is smaller than the fixed avatar box")
    half = size / 2
    x = max(0.0, min(float(width - size), float(cx) - half))
    y = max(0.0, min(float(height - size), float(cy) - half))
    return [x, y, x + size, y + size]


def _valid_box(box, width: int, height: int) -> bool:
    return (isinstance(box, list) and len(box) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def _parse_label(path: Path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label row: {path}:{line_number}")
        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO label value: {path}:{line_number}") from exc
        if class_id < 0 or not all(0 <= value <= 1 for value in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"Out-of-range YOLO label: {path}:{line_number}")
        rows.append({"class_id": class_id, "xywh": [x, y, w, h], "raw": parts})
    return rows


def _mapped_label_text(rows) -> str:
    return "\n".join("0 " + " ".join(row["raw"][1:]) for row in rows)


def _image_size(path: Path):
    from PIL import Image
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return int(image.width), int(image.height)


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if _sha256(target) != _sha256(source):
            raise ValueError(f"Dataset target changed: {target}")
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def cross_split_overlaps(records):
    """Expose image and source-group overlap counts for the frozen split."""
    splits = {split: set() for split in EXPECTED_SPLITS}
    groups = {split: set() for split in EXPECTED_SPLITS}
    for row in records:
        splits[row["split"]].add(row["image_sha256"])
        groups[row["split"]].add(row.get("source_group"))
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    return {
        "image": {f"{a}_vs_{b}": sorted(splits[a] & splits[b]) for a, b in pairs},
        "source_group": {f"{a}_vs_{b}": sorted(group for group in groups[a] & groups[b] if group is not None)
                         for a, b in pairs},
    }


def _public_inputs(public_root: Path, manifest_path: Path, yaml_path: Path):
    import yaml
    manifest = _read(manifest_path)
    if not manifest or manifest.get("version") != "public-icon-pilot-1":
        raise ValueError("Unexpected public avatar manifest")
    names = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    if len(names) != 54 or len(set(names)) != 54 or names != manifest["names"]:
        raise ValueError("Expected the pinned 54-class public label mapping")
    split_counts = dict(Counter(row["split"] for row in manifest["rows"]))
    if split_counts != EXPECTED_SPLITS:
        raise ValueError(f"Unexpected public split counts: {split_counts}")
    records = []
    class_counts = Counter()
    duplicate_hashes = Counter()
    for index, row in enumerate(manifest["rows"]):
        split = row["split"]
        if split not in EXPECTED_SPLITS:
            raise ValueError("Unexpected public split")
        image = Path(row["image"])
        label = Path(row["label"])
        if not image.is_file() or not label.is_file():
            raise ValueError(f"Missing public input: {image} / {label}")
        if _sha256(image) != row["image_sha256"] or _sha256(label) != row["label_sha256"]:
            raise ValueError(f"Public input digest changed: {image}")
        width, height = _image_size(image)
        labels = _parse_label(label)
        if any(item["class_id"] >= 54 for item in labels):
            raise ValueError(f"Public class outside the pinned mapping: {label}")
        class_counts.update(item["class_id"] for item in labels)
        duplicate_hashes[row["image_sha256"]] += 1
        records.append({
            "id": f"public-{split}-{index:04d}",
            "source": "external",
            "split": split,
            "source_image": str(image.resolve()),
            "source_label": str(label.resolve()),
            "image_sha256": row["image_sha256"],
            "label_sha256": row["label_sha256"],
            "width": width,
            "height": height,
            "family": row.get("family"),
            "source_group": row.get("source_group"),
            "boxes": len(labels),
            "class_ids": sorted(set(item["class_id"] for item in labels)),
        })
    if set(class_counts) != set(range(54)):
        raise ValueError("Public training split does not retain all 54 classes")
    overlaps = cross_split_overlaps(records)
    group_overlap = overlaps["source_group"]
    hash_overlap = {key: len(value) for key, value in overlaps["image"].items()}
    duplicate_within = {split: sum(1 for count in Counter(
        row["image_sha256"] for row in records if row["split"] == split).values() if count > 1)
        for split in EXPECTED_SPLITS}
    train_classes = {class_id for row in records if row["split"] == "train" for class_id in row["class_ids"]}
    if train_classes != set(range(54)):
        raise ValueError("Public training split does not cover all 54 classes")
    return {
        "root": str(Path(public_root).resolve()),
        "manifest": str(Path(manifest_path).resolve()),
        "manifest_sha256": _sha256(manifest_path),
        "data_yaml": str(Path(yaml_path).resolve()),
        "data_yaml_sha256": _sha256(yaml_path),
        "names": names,
        "records": records,
        "class_counts": {names[index]: count for index, count in sorted(class_counts.items())},
        "split_counts": split_counts,
        "source_group_overlap": group_overlap,
        "cross_split_image_overlap": hash_overlap,
        "duplicate_hashes_within_split": duplicate_within,
    }


def _snapshot_inputs(snapshot: Path):
    manifest_path = snapshot / "manifest.json"
    manifest = _read(manifest_path)
    if not manifest or manifest.get("version") != "rib-snapshot-training-1":
        raise ValueError("Unexpected frozen avatar snapshot")
    if manifest.get("classes") != ["player_icon"] or manifest.get("split") != "train_only":
        raise ValueError("Frozen avatar snapshot must be single-class train-only")
    if len(manifest.get("rows", [])) != 27:
        raise ValueError("Expected the 27 fully reviewed local frames")
    records = []
    total_boxes = 0
    seen = set()
    for item in manifest["rows"]:
        source, review = item["source"], item["review"]
        frame_id = source["id"]
        if frame_id in seen or source.get("split") != "train" or source.get("map_id") != "270-m1":
            raise ValueError("Invalid or duplicate local training frame")
        seen.add(frame_id)
        if review.get("status") != "confirmed" or not review.get("fully_checked"):
            raise ValueError("Local snapshot contains an unconfirmed frame")
        if int(source.get("round_num")) == 13:
            raise ValueError("R13 is sealed and cannot enter fine-tuning")
        image = snapshot / "images/train" / f"{frame_id}.png"
        label = snapshot / "labels/train" / f"{frame_id}.txt"
        if not image.is_file() or not label.is_file():
            raise ValueError(f"Missing frozen local snapshot file for {frame_id}")
        if _sha256(image) != source["image_sha256"]:
            raise ValueError(f"Frozen local image changed: {frame_id}")
        width, height = _image_size(image)
        if (width, height) != (int(source["width"]), int(source["height"])):
            raise ValueError(f"Frozen local image dimensions changed: {frame_id}")
        labels = _parse_label(label)
        if any(row["class_id"] != 0 for row in labels):
            raise ValueError("Local fine-tuning snapshot is not single-class")
        reviewed = review.get("annotations", [])
        if len(labels) != len(reviewed) or not labels:
            raise ValueError(f"Local snapshot labels do not match reviewed boxes: {frame_id}")
        for row in labels:
            x, y, w, h = row["xywh"]
            px_w, px_h = w * width, h * height
            if abs(px_w - BOX_SIZE) > 0.02 or abs(px_h - BOX_SIZE) > 0.02:
                raise ValueError(f"Local human box is not the fixed 18x18 size: {frame_id}")
        total_boxes += len(labels)
        records.append({
            "id": frame_id,
            "source": "local_human",
            "split": "train",
            "source_image": str(image.resolve()),
            "source_label": str(label.resolve()),
            "image_sha256": source["image_sha256"],
            "label_sha256": _sha256(label),
            "width": width,
            "height": height,
            "boxes": len(labels),
            "video_ms": float(source["video_ms"]),
            "round_num": int(source["round_num"]),
            "map_id": source["map_id"],
        })
    if total_boxes != 270:
        raise ValueError(f"Expected 270 human-reviewed local boxes, found {total_boxes}")
    return {
        "root": str(Path(snapshot).resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
        "selection_sha256": manifest.get("selection_sha256"),
        "records": records,
        "frames": len(records),
        "boxes": total_boxes,
        "rounds": dict(sorted(Counter(row["round_num"] for row in records).items())),
    }


def _old_model_input(candidate_path: Path):
    meta = _read(candidate_path)
    if not meta or len(meta.get("classes", [])) != 54:
        raise ValueError("Unexpected existing 54-class candidate")
    weights = Path(meta["weights"])
    if not weights.is_file() or _sha256(weights) != meta["model_sha256"]:
        raise ValueError("Existing avatar candidate weights changed")
    return {
        "metadata": str(Path(candidate_path).resolve()),
        "metadata_sha256": _sha256(candidate_path),
        "weights": str(weights.resolve()),
        "weights_sha256": _sha256(weights),
        "classes": meta["classes"],
    }


def _protected_hashes():
    paths = {
        "rib_batch_run_manifest": RIB_BATCH / "run-manifest.json",
        "rib_batch_selection": RIB_BATCH / "selection.json",
        "rib_batch_proposals": RIB_BATCH / "proposals.json",
        "rib_batch_human_reviews": RIB_BATCH / "train-human-reviews.json",
        "snapshot_manifest": SNAPSHOT / "manifest.json",
        "snapshot_data_yaml": SNAPSHOT / "data.yaml",
        "sealed_avatar_windows": SEALED_WINDOWS,
    }
    result = {}
    for name, path in paths.items():
        result[name] = {"path": str(path.resolve()), "sha256": _sha256(path) if path.is_file() else None}
    source_batch = _read(RIB_BATCH / "run-manifest.json", {}).get("source_batch")
    if source_batch:
        source = Path(source_batch)
        for name in ("run-manifest.json", "selection.json", "reviews.json"):
            path = source / name
            if path.is_file():
                result[f"trajectory_source_{name.replace('.', '_')}"] = {
                    "path": str(path.resolve()), "sha256": _sha256(path)}
    return result


def _record_summary(records):
    return {
        "unique_images": len(records),
        "splits": dict(Counter(row["split"] for row in records)),
        "boxes": sum(row["boxes"] for row in records),
        "images_by_source": dict(Counter(row["source"] for row in records)),
    }


def prepare(snapshot: Path = SNAPSHOT, public_root: Path = PUBLIC_ROOT,
            manifest_path: Path = PUBLIC_MANIFEST, yaml_path: Path = PUBLIC_YAML,
            candidate_path: Path = OLD_MODEL, output_root: Path = ROOT,
            local_repeat: int = LOCAL_REPEAT):
    if local_repeat != LOCAL_REPEAT:
        raise ValueError("The frozen sampling policy requires exactly 20 local repeats")
    public = _public_inputs(Path(public_root), Path(manifest_path), Path(yaml_path))
    local = _snapshot_inputs(Path(snapshot))
    old_model = _old_model_input(Path(candidate_path))
    records = public["records"] + local["records"]
    config = {
        "version": VERSION,
        "classes": ["player_icon"],
        "box_size_px": BOX_SIZE,
        "local_repeat": local_repeat,
        "train": TRAIN_CONFIG,
        "assistance": ASSIST_POLICY,
        "evaluation": {"confidence": 0.25, "iou": 0.5, "center_scale_width_px": 415,
                       "gate": {"metric_drop_pp": 1.0, "p95_no_worse": True,
                                "recall_gain_pp": 2.0, "median_improvement_fraction": 0.10}},
    }
    local_hashes = {row["image_sha256"] for row in local["records"]}
    external_local_overlap = len({row["image_sha256"] for row in public["records"]} & local_hashes)
    temporal_conflicts = []
    if external_local_overlap:
        temporal_conflicts.append({"kind": "external_local_pixel_overlap", "count": external_local_overlap})
    temporal_conflicts.append({
        "kind": "external_temporal_separation_unverified",
        "reason": "The public export has filename groups but no verified video IDs or frame times. Cross-prefix temporal leakage cannot be excluded.",
    })
    temporal_conflicts.append({
        "kind": "local_training_only",
        "reason": "All 27 local human frames are train-only. R2/R17 share a source video, so they are fitting diagnostics rather than an independent validation split; R13 is sealed.",
    })
    fingerprint = store.digest({
        "version": VERSION,
        "public": {key: value for key, value in public.items() if key != "records"},
        "public_records": public["records"],
        "local": {key: value for key, value in local.items() if key != "records"},
        "local_records": local["records"],
        "old_model": old_model,
        "config": config,
    })
    digest = fingerprint[:20]
    destination = Path(output_root) / digest
    dataset = destination / "dataset"
    train_lines = [row["id"] for row in local["records"]] * local_repeat
    sample_fraction = len(train_lines) / (len(train_lines) + EXPECTED_SPLITS["train"])
    manifest = {
        "version": VERSION,
        "digest": digest,
        "fingerprint": fingerprint,
        "created_at": _now(),
        "config": config,
        "public": public,
        "local": local,
        "old_model": old_model,
        "records": records,
        "dataset": str(dataset.resolve()),
        "sampling": {
            "external_train_unique": EXPECTED_SPLITS["train"],
            "local_train_unique": len(local["records"]),
            "local_repeat": local_repeat,
            "local_train_sample_lines": len(train_lines),
            "train_sample_lines": EXPECTED_SPLITS["train"] + len(train_lines),
            "local_fraction": sample_fraction,
            "policy": "Each local image has one unique record and one unique dataset file; only the train sampling list repeats it 20 times.",
        },
        "leakage": {
            "external_source_group_overlap": public["source_group_overlap"],
            "external_cross_split_image_overlap": public["cross_split_image_overlap"],
            "external_duplicate_hashes_within_split": public["duplicate_hashes_within_split"],
            "external_local_pixel_overlap": external_local_overlap,
            "conflicts": temporal_conflicts,
            "independent_local_accuracy_supported": False,
        },
        "limited_claims": [
            "The external validation/test split is the existing grouped-pilot split by source group (icebox/Pearl), not the raw Roboflow valid/test directory split.",
            "All local human-reviewed frames are training-only; they diagnose fitting only.",
            "External box centers are reference annotations and may not equal broadcast avatar centers.",
        ],
        "protected_hashes_before": _protected_hashes(),
    }
    if destination.exists():
        existing = _read(destination / "manifest.json")
        if not existing or existing.get("fingerprint") != fingerprint:
            raise ValueError("Fine-tuning digest exists with different frozen content")
        verify_prepared(destination)
        store.atomic_json(Path(output_root) / "latest-prepared.json", {"digest": digest, "path": str(destination)})
        return _prepared_summary(destination)
    dataset.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(records):
        suffix = Path(row["source_image"]).suffix.lower()
        stem = (f"p{index:04d}" if row["source"] == "external" else f"l-{row['id']}")
        image_target = dataset / "images" / row["split"] / f"{stem}{suffix}"
        label_target = dataset / "labels" / row["split"] / f"{stem}.txt"
        _link_or_copy(Path(row["source_image"]), image_target)
        labels = _parse_label(Path(row["source_label"]))
        text = _mapped_label_text(labels)
        if label_target.exists() and label_target.read_text(encoding="utf-8") != text:
            raise ValueError(f"Mapped label target changed: {label_target}")
        label_target.write_text(text, encoding="utf-8")
        row["dataset_image"] = str(image_target.resolve())
        row["dataset_image_sha256"] = _sha256(image_target)
        row["dataset_label"] = str(label_target.resolve())
        row["dataset_label_sha256"] = _sha256(label_target)
        row["dataset_boxes"] = len(labels)
    external_train = [row["dataset_image"] for row in public["records"] if row["split"] == "train"]
    local_train = [row["dataset_image"] for row in local["records"]] * local_repeat
    train_order = []
    local_index = 0
    for index, line in enumerate(external_train):
        train_order.append(line)
        target = round((index + 1) * len(local_train) / len(external_train))
        while local_index < target:
            train_order.append(local_train[local_index])
            local_index += 1
    train_order.extend(local_train[local_index:])
    if len(train_order) != EXPECTED_SPLITS["train"] + len(local_train):
        raise ValueError("Unexpected fine-tuning sampling count")
    for split, values in (
        ("train.txt", train_order),
        ("val.txt", [row["dataset_image"] for row in public["records"] if row["split"] == "val"]),
        ("test.txt", [row["dataset_image"] for row in public["records"] if row["split"] == "test"]),
        ("local-fit.txt", [row["dataset_image"] for row in local["records"]]),
    ):
        (dataset / split).write_text("\n".join(values) + "\n", encoding="utf-8")
    import yaml
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": dataset.as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": {0: "player_icon"},
    }, sort_keys=False), encoding="utf-8")
    manifest["dataset_records_sha256"] = store.digest(records)
    manifest["data_yaml_sha256"] = _sha256(data_yaml)
    manifest["train_list_sha256"] = _sha256(dataset / "train.txt")
    store.atomic_json(destination / "manifest.json", manifest)
    store.atomic_json(destination / "prepared.json", _prepared_summary(destination, prior=manifest))
    store.atomic_json(Path(output_root) / "latest-prepared.json", {"digest": digest, "path": str(destination)})
    verify_prepared(destination)
    return _prepared_summary(destination)


def _prepared_summary(destination: Path, prior=None):
    manifest = prior or _read(destination / "manifest.json")
    return {
        "version": VERSION,
        "digest": manifest["digest"],
        "path": str(Path(destination).resolve()),
        "dataset": manifest["dataset"],
        "sampling": manifest["sampling"],
        "public_split_counts": manifest["public"]["split_counts"],
        "local_frames": manifest["local"]["frames"],
        "local_boxes": manifest["local"]["boxes"],
        "leakage": manifest["leakage"],
    }


def verify_prepared(destination: Path):
    manifest = _read(Path(destination) / "manifest.json")
    if not manifest or manifest.get("version") != VERSION:
        raise ValueError("Missing fine-tuning manifest")
    records = manifest["records"]
    for row in records:
        image = Path(row["dataset_image"])
        label = Path(row["dataset_label"])
        if not image.is_file() or not label.is_file():
            raise ValueError(f"Missing frozen dataset file: {row['id']}")
        if _sha256(image) != row["image_sha256"] or _sha256(label) != row["dataset_label_sha256"]:
            raise ValueError(f"Frozen dataset input changed: {row['id']}")
        labels = _parse_label(label)
        if len(labels) != row["dataset_boxes"] or any(item["class_id"] != 0 for item in labels):
            raise ValueError(f"Frozen single-class label changed: {row['id']}")
    train_lines = (Path(destination) / "dataset/train.txt").read_text(encoding="utf-8").splitlines()
    if len(train_lines) != manifest["sampling"]["train_sample_lines"]:
        raise ValueError("Train sampling list changed")
    local_lines = [line for line in train_lines if Path(line).stem.startswith("l-")]
    if len(local_lines) != manifest["local"]["frames"] * LOCAL_REPEAT:
        raise ValueError("Local repeat sampling changed")
    local_counts = Counter(Path(line).stem for line in local_lines)
    expected_local = {Path(row["dataset_image"]).stem for row in manifest["local"]["records"]}
    if set(local_counts) != expected_local or any(value != LOCAL_REPEAT for value in local_counts.values()):
        raise ValueError("Each local image must be repeated exactly 20 times")
    if _sha256(Path(destination) / "dataset/data.yaml") != manifest["data_yaml_sha256"]:
        raise ValueError("Dataset config changed")
    if _sha256(Path(destination) / "dataset/train.txt") != manifest["train_list_sha256"]:
        raise ValueError("Training sampling list changed")
    old_weights = Path(manifest["old_model"]["weights"])
    if _sha256(old_weights) != manifest["old_model"]["weights_sha256"]:
        raise ValueError("Old candidate weights changed")
    if _sha256(Path(manifest["old_model"]["metadata"])) != manifest["old_model"]["metadata_sha256"]:
        raise ValueError("Old candidate metadata changed")
    for name, value in manifest.get("protected_hashes_before", {}).items():
        path = Path(value["path"])
        if value.get("sha256") is None:
            if path.exists():
                raise ValueError(f"Protected absent input changed: {name}")
        elif not path.is_file() or _sha256(path) != value["sha256"]:
            raise ValueError(f"Protected input changed: {name}")
    return True


def resolve_run(run: Path | str | None, output_root: Path = ROOT) -> Path:
    if run in (None, ""):
        latest = _read(Path(output_root) / "latest-prepared.json")
        if not latest:
            raise ValueError("No prepared fine-tuning run; run prepare first")
        path = Path(latest["path"])
    else:
        candidate = Path(run)
        if candidate.is_absolute() and (candidate / "manifest.json").is_file():
            path = candidate
        else:
            path = Path(output_root) / str(run)
    if not (path / "manifest.json").is_file():
        raise ValueError(f"Unknown fine-tuning run: {path}")
    return path.resolve()


def _initial_single_class(destination: Path):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    import torch
    import yaml
    from ultralytics import YOLO
    manifest = _read(destination / "manifest.json")
    old_weights = Path(manifest["old_model"]["weights"])
    if _sha256(old_weights) != manifest["old_model"]["weights_sha256"]:
        raise ValueError("Old candidate weights changed before initialization")
    old = YOLO(str(old_weights))
    if len(old.names) != 54:
        raise ValueError("Expected 54 classes in the existing candidate")
    architecture = copy.deepcopy(old.model.yaml)
    architecture["nc"] = 1
    architecture["names"] = {0: "player_icon"}
    initial_dir = destination / "initial"
    initial_dir.mkdir(parents=True, exist_ok=True)
    # `yaml_model_load` derives channel scale from the filename.  Keep the
    # canonical yolo11s stem so a copied architecture file is not rebuilt as
    # yolo11n while loading it.
    architecture_path = initial_dir / "yolo11s.yaml"
    architecture_path.write_text(yaml.safe_dump(architecture, sort_keys=False), encoding="utf-8")
    initial = YOLO(str(architecture_path))
    initial.model.nc = 1
    initial.model.names = {0: "player_icon"}
    if int(initial.model.yaml["nc"]) != 1 or list(initial.names.values()) != ["player_icon"]:
        raise ValueError("Single-class initial architecture is invalid")
    old_state = old.model.state_dict()
    new_state = initial.model.state_dict()
    loaded_keys, skipped = [], []
    loaded_parameters = 0
    for key, value in old_state.items():
        if key in new_state and tuple(new_state[key].shape) == tuple(value.shape):
            new_state[key].copy_(value.detach().to(device=new_state[key].device, dtype=new_state[key].dtype))
            loaded_keys.append(key)
            loaded_parameters += int(value.numel())
        else:
            skipped.append({"key": key, "reason": "missing or shape-incompatible"})
    initial.model.load_state_dict(new_state)
    initial.model.nc = 1
    initial.model.names = {0: "player_icon"}
    initial_weights = initial_dir / "initial-single-class.pt"
    torch.save({
        "model": initial.model,
        "epoch": -1,
        "best_fitness": None,
        "train_args": {},
        "date": _now(),
        "version": VERSION,
    }, initial_weights)
    loaded = YOLO(str(initial_weights))
    if int(getattr(loaded.model, "nc", loaded.model.yaml.get("nc", 0))) != 1 or list(loaded.names.values()) != ["player_icon"]:
        raise ValueError("Saved single-class initialization did not reload as one class")
    info = {
        "source": str(old_weights.resolve()),
        "source_sha256": manifest["old_model"]["weights_sha256"],
        "initial_weights": str(initial_weights.resolve()),
        "initial_weights_sha256": _sha256(initial_weights),
        "architecture": str(architecture_path.resolve()),
        "architecture_sha256": _sha256(architecture_path),
        "source_classes": 54,
        "output_classes": list(loaded.names.values()),
        "loaded_tensors": len(loaded_keys),
        "skipped_tensors": len(skipped),
        "loaded_parameters": loaded_parameters,
        "skipped": skipped,
        "policy": "Load every shape-compatible state tensor; reinitialize class-specific detection-head tensors for the single class.",
    }
    store.atomic_json(destination / "initial-model.json", info)
    return initial_weights, info


def _is_cuda_oom(exc: BaseException) -> bool:
    return (exc.__class__.__name__ == "OutOfMemoryError" and "cuda" in exc.__class__.__module__.lower())\
        or "out of memory" in str(exc).lower()


def train(run: Path | str | None = None, output_root: Path = ROOT):
    destination = resolve_run(run, output_root)
    verify_prepared(destination)
    manifest = _read(destination / "manifest.json")
    status_path = destination / "training-status.json"
    existing = _read(status_path)
    if existing and existing.get("status") == "completed" and Path(existing.get("weights", "")).is_file():
        candidate = _read(destination / "candidate-model.json")
        if candidate and _sha256(Path(candidate["weights"])) == candidate["model_sha256"]:
            return candidate
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        payload = {"status": "blocked", "reason": "CUDA GPU unavailable; CPU long training was not started.", "updated_at": _now()}
        store.atomic_json(status_path, payload)
        raise RuntimeError(payload["reason"])
    initial_weights, initial_info = _initial_single_class(destination)
    settings = dict(TRAIN_CONFIG)
    settings.pop("batch_order")
    settings.update({
        "data": str(destination / "dataset/data.yaml"),
        "project": str(destination / "runs"),
        "exist_ok": False,
        "plots": False,
        "save_period": 5,
        "cache": False,
    })
    request = {
        "version": VERSION,
        "status": "starting",
        "dataset_digest": manifest["digest"],
        "dataset_manifest_sha256": _sha256(destination / "manifest.json"),
        "initial_model": initial_info,
        "settings": settings,
        "gpu": torch.cuda.get_device_name(0),
        "updated_at": _now(),
    }
    store.atomic_json(status_path, request)
    failures = []
    for batch in TRAIN_CONFIG["batch_order"]:
        attempt = copy.deepcopy(request)
        attempt.update(status="running", batch=batch, oom_attempts=copy.deepcopy(failures), updated_at=_now())
        store.atomic_json(status_path, attempt)
        try:
            model = YOLO(str(initial_weights))
            if int(model.model.nc) != 1 or list(model.names.values()) != ["player_icon"]:
                raise ValueError("Training model must expose exactly player_icon")

            def on_start(trainer):
                if int(trainer.model.nc) != 1 or list(trainer.model.names.values()) != ["player_icon"]:
                    raise ValueError("Trainer output class changed")

            def on_epoch(trainer):
                attempt.update(status="running", epoch=trainer.epoch + 1, epochs=TRAIN_CONFIG["epochs"],
                               run_dir=str(trainer.save_dir), updated_at=_now())
                store.atomic_json(status_path, attempt)

            model.add_callback("on_train_start", on_start)
            model.add_callback("on_fit_epoch_end", on_epoch)
            model.train(**settings, batch=batch, name=f"finetune-e30-b{batch}")
            weights = Path(model.trainer.best)
            if not weights.is_file():
                raise ValueError("Training did not produce best.pt")
            loaded = YOLO(str(weights))
            if int(loaded.model.nc) != 1 or list(loaded.names.values()) != ["player_icon"]:
                raise ValueError("Best checkpoint does not expose exactly player_icon")
            if not all(torch.isfinite(value).all().item() for value in loaded.model.state_dict().values()):
                raise ValueError("Best checkpoint contains non-finite weights")
            candidate = {
                "version": VERSION,
                "role": "player_icon_finetune_candidate",
                "dataset_digest": manifest["digest"],
                "dataset_manifest_sha256": request["dataset_manifest_sha256"],
                "weights": str(weights.resolve()),
                "model_sha256": _sha256(weights),
                "classes": ["player_icon"],
                "nc": 1,
                "settings": settings | {"batch": batch},
                "initial_model": initial_info,
                "gpu": request["gpu"],
                "oom_attempts": failures,
                "validation_metrics": dict(model.trainer.metrics or {}),
                "production_promoted": False,
                "created_at": _now(),
            }
            store.atomic_json(destination / "candidate-model.json", candidate)
            attempt.update(status="completed", weights=str(weights.resolve()), model_sha256=candidate["model_sha256"],
                           run_dir=str(model.trainer.save_dir), updated_at=_now())
            store.atomic_json(status_path, attempt)
            return candidate
        except Exception as exc:
            if _is_cuda_oom(exc):
                failures.append({"batch": batch, "type": exc.__class__.__name__, "reason": str(exc)})
                attempt.update(status="oom_retry", oom_attempts=copy.deepcopy(failures), updated_at=_now())
                store.atomic_json(status_path, attempt)
                try:
                    del model
                except UnboundLocalError:
                    pass
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                continue
            attempt.update(status="failed", error=str(exc), error_type=exc.__class__.__name__, updated_at=_now())
            store.atomic_json(status_path, attempt)
            raise
    payload = {"status": "failed", "reason": "CUDA OOM at all configured batch sizes",
               "oom_attempts": failures, "updated_at": _now()}
    store.atomic_json(status_path, payload)
    raise RuntimeError(payload["reason"])


def _target_boxes(label_path: Path, width: int, height: int):
    result = []
    for row in _parse_label(label_path):
        if row["class_id"] != 0:
            raise ValueError(f"Evaluation target is not single-class: {label_path}")
        x, y, w, h = row["xywh"]
        box = [(x - w / 2) * width, (y - h / 2) * height,
               (x + w / 2) * width, (y + h / 2) * height]
        # Collapsing 54 classes can turn different class rows at the same pixel
        # into duplicate single-class targets.  Ultralytics deduplicates those
        # rows while training, so evaluation does the same here.
        if not any(all(abs(a - b) <= 1e-7 for a, b in zip(box, previous)) for previous in result):
            result.append(box)
    return result


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _match_image(predictions, targets, iou_threshold=0.5):
    used = set()
    matched = []
    flags = []
    errors = []
    ordered = sorted(enumerate(predictions), key=lambda item: (-item[1]["score"], item[0]))
    for prediction_index, prediction in ordered:
        best_index, best_iou = None, -1.0
        for target_index, target in enumerate(targets):
            if target_index in used:
                continue
            value = _iou(prediction["box"], target)
            if value > best_iou:
                best_index, best_iou = target_index, value
        if best_index is not None and best_iou >= iou_threshold:
            used.add(best_index)
            prediction_center, target_center = _center(prediction["box"]), _center(targets[best_index])
            errors.append(math.dist(prediction_center, target_center))
            matched.append({"prediction": prediction_index, "target": best_index, "iou": best_iou})
            flags.append({"score": prediction["score"], "tp": True})
        else:
            flags.append({"score": prediction["score"], "tp": False})
    return matched, flags, len(targets) - len(used), errors


def _ap50(flags, target_count):
    if target_count <= 0:
        return 0.0
    ordered = sorted(flags, key=lambda item: -item["score"])
    tp = fp = 0
    recall, precision = [], []
    for item in ordered:
        if item["tp"]:
            tp += 1
        else:
            fp += 1
        recall.append(tp / target_count)
        precision.append(tp / (tp + fp))
    total = 0.0
    for step in range(101):
        threshold = step / 100
        candidates = [p for r, p in zip(recall, precision) if r >= threshold]
        total += max(candidates) if candidates else 0.0
    return total / 101


def _score_records(records, predictions, iou_threshold=0.5):
    total_tp = total_fp = total_fn = total_targets = 0
    flags_all, errors_all, images = [], [], []
    for row, values in zip(records, predictions):
        targets = _target_boxes(Path(row["dataset_label"]), row["width"], row["height"])
        matched, flags, false_negatives, errors = _match_image(values, targets, iou_threshold)
        total_targets += len(targets)
        total_tp += len(matched)
        total_fp += len(values) - len(matched)
        total_fn += false_negatives
        flags_all.extend(flags)
        errors_all.extend(error * 415 / row["width"] for error in errors)
        images.append({"id": row["id"], "image_sha256": row["image_sha256"],
                       "targets": len(targets), "predictions": len(values),
                       "matches": matched, "false_negatives": false_negatives})
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / total_targets if total_targets else 0.0
    errors_sorted = sorted(errors_all)
    return {
        "images": len(records),
        "targets": total_targets,
        "predictions": total_tp + total_fp,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "map50": _ap50(flags_all, total_targets),
        "center_error_matches": len(errors_sorted),
        "center_error_median_equivalent_px": _percentile(errors_sorted, .5),
        "center_error_p95_equivalent_px": _percentile(errors_sorted, .95),
        "center_error_scale": "Euclidean target-center error scaled to a 415-pixel-wide image; public target centers remain dataset reference coordinates.",
        "per_image": images,
    }


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _predict(model, paths, *, conf=.25, iou=.5, agnostic=True, batch=8):
    import numpy as np
    output = []
    results = model.predict([str(path) for path in paths], imgsz=640, conf=conf, iou=iou,
                            agnostic_nms=agnostic, device=0, batch=batch, max_det=300,
                            verbose=False, stream=True)
    for result in results:
        width, height = result.orig_shape[1], result.orig_shape[0]
        values = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            scores = result.boxes.conf.detach().cpu().numpy()
            for box, score in zip(boxes, scores):
                clipped = [float(max(0, min(width, box[0]))), float(max(0, min(height, box[1]))),
                           float(max(0, min(width, box[2]))), float(max(0, min(height, box[3])))]
                if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
                    values.append({"box": clipped, "score": float(score), "class_name": "player_icon"})
        values.sort(key=lambda item: -item["score"])
        output.append(values)
    if len(output) != len(paths):
        raise ValueError("Prediction count did not match input count")
    return output


def _gate(old, new):
    checks = {}
    for name in ("precision", "recall", "map50"):
        drop = (old[name] - new[name]) * 100
        checks[f"{name}_drop_pp"] = drop
        checks[f"{name}_within_drop"] = drop <= 1.0 + 1e-12
    old_p95 = old["center_error_p95_equivalent_px"]
    new_p95 = new["center_error_p95_equivalent_px"]
    checks["old_p95_equivalent_px"] = old_p95
    checks["new_p95_equivalent_px"] = new_p95
    checks["p95_no_worse"] = (old_p95 is not None and new_p95 is not None
                              and new_p95 <= old_p95 + 1e-12)
    recall_gain = (new["recall"] - old["recall"]) * 100
    checks["recall_gain_pp"] = recall_gain
    checks["recall_gain_at_least_2pp"] = recall_gain >= 2.0 - 1e-12
    old_median = old["center_error_median_equivalent_px"]
    new_median = new["center_error_median_equivalent_px"]
    improvement = ((old_median - new_median) / old_median) if old_median not in (None, 0) and new_median is not None else None
    checks["center_median_improvement_fraction"] = improvement
    checks["center_median_improved_10_percent"] = improvement is not None and improvement >= .10 - 1e-12
    checks["improvement_clause"] = checks["recall_gain_at_least_2pp"] or checks["center_median_improved_10_percent"]
    checks["passed"] = all(checks[key] for key in (
        "precision_within_drop", "recall_within_drop", "map50_within_drop",
        "p95_no_worse", "improvement_clause"))
    return checks


def _select_visual_frames(destination: Path, count: int = 20):
    manifest = _read(destination / "manifest.json")
    local = manifest["local"]["records"]
    preferred_map = local[0]["map_id"]
    source_batch = Path(_read(RIB_BATCH / "run-manifest.json")["source_batch"])
    selection = _read(source_batch / "selection.json")
    if not selection:
        raise ValueError("Missing source trajectory selection for visual checking")
    training_hashes = {row["image_sha256"] for row in local}
    training_times = [row["video_ms"] for row in local]
    pools = {2: [], 17: []}
    seen_hashes = set()
    for row in selection["rows"]:
        if row.get("kind") != "frame" or int(row.get("round_num", 0)) not in pools:
            continue
        image = source_batch / row["image_path"]
        if not image.is_file() or _sha256(image) != row["image_sha256"]:
            continue
        if row["image_sha256"] in training_hashes or row["image_sha256"] in seen_hashes:
            continue
        separation = min(abs(float(row["video_ms"]) - float(value)) for value in training_times)
        if separation < 2000:
            continue
        width, height = _image_size(image)
        if (width, height) != (415, 415):
            continue
        seen_hashes.add(row["image_sha256"])
        pools[int(row["round_num"])].append({
            "source_row": row,
            "map_id": row["map_id"],
            "image": str(image.resolve()),
            "image_sha256": row["image_sha256"],
            "video_ms": float(row["video_ms"]),
            "round_num": int(row["round_num"]),
            "min_training_separation_ms": separation,
        })
    selected = []
    per_round = count // 2
    for round_num in (2, 17):
        # Prefer the already-reviewed 270-m1 when possible, then fill from other
        # non-training maps in the same source batch.
        pool = sorted(pools[round_num], key=lambda row: (
            row["map_id"] != preferred_map, -row["min_training_separation_ms"], row["video_ms"]))
        picked = []
        for row in pool:
            if all(abs(row["video_ms"] - other["video_ms"]) >= 2000 for other in picked):
                picked.append(row)
            if len(picked) >= per_round:
                break
        if len(picked) < per_round:
            raise ValueError(f"Not enough valid R{round_num} visual frames")
        selected.extend(picked)
    if len(selected) < count:
        raise ValueError("Not enough valid non-training visual frames")
    selected = selected[:count]
    if any(row["round_num"] == 13 for row in selected):
        raise ValueError("Sealed R13 cannot enter visual checking")
    for row in selected:
        if min(abs(row["video_ms"] - value) for value in training_times) < 2000:
            raise ValueError("Visual frame is too close to a training frame")
    return selected, source_batch


def _draw_predictions(image, values, color, header):
    import cv2
    canvas = image.copy()
    for item in values:
        x1, y1, x2, y2 = [int(round(value)) for value in item["box"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(canvas, (cx, cy), color, cv2.MARKER_CROSS, 5, 1)
    band = 28
    output = cv2.copyMakeBorder(canvas, band, 0, 0, 0, cv2.BORDER_CONSTANT, value=(13, 20, 28))
    cv2.putText(output, header, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .50, color, 1, cv2.LINE_AA)
    return output


def visual_check(destination: Path):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    manifest = _read(destination / "manifest.json")
    candidate = _read(destination / "candidate-model.json")
    if not candidate:
        raise ValueError("Train the candidate before the visual check")
    if _sha256(Path(candidate["weights"])) != candidate["model_sha256"]:
        raise ValueError("Candidate weights changed before visual check")
    selected, source_batch = _select_visual_frames(destination, 20)
    old = YOLO(manifest["old_model"]["weights"])
    new = YOLO(candidate["weights"])
    paths = [row["image"] for row in selected]
    old_predictions = _predict(old, paths, conf=.25, iou=.5, agnostic=True, batch=8)
    new_predictions = _predict(new, paths, conf=.25, iou=.5, agnostic=True, batch=8)
    output = destination / "visual-check"
    frames = output / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    cards = []
    for index, (row, old_values, new_values) in enumerate(zip(selected, old_predictions, new_predictions)):
        image = cv2.imread(row["image"])
        if image is None:
            raise ValueError(f"Could not read visual frame: {row['image']}")
        left = _draw_predictions(image, old_values, (230, 150, 80),
                                 f"OLD 54->1  {len(old_values)} @0.25")
        right = _draw_predictions(image, new_values, (80, 220, 150),
                                  f"NEW 1-class  {len(new_values)} @0.25")
        panel = np.concatenate([left, right], axis=1)
        title = f"R{row['round_num']}  {row['video_ms']/1000:.3f}s  non-training  sep={row['min_training_separation_ms']/1000:.1f}s"
        panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(13, 20, 28))
        cv2.putText(panel, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 1, cv2.LINE_AA)
        filename = f"frame-{index+1:02d}-r{row['round_num']}.jpg"
        cv2.imwrite(str(frames / filename), panel)
        cards.append({"index": index, "map_id": row["map_id"], "round_num": row["round_num"], "video_ms": row["video_ms"],
                      "image": row["image"], "image_sha256": row["image_sha256"],
                      "min_training_separation_ms": row["min_training_separation_ms"],
                      "old_count": len(old_values), "new_count": len(new_values),
                      "page": str(frames / filename)})
    sheets = []
    for offset in range(0, len(cards), 4):
        group = cards[offset:offset+4]
        images = [cv2.imread(card["page"]) for card in group]
        while len(images) < 4:
            images.append(np.full_like(images[0], 15))
        top = np.concatenate(images[:2], axis=1)
        bottom = np.concatenate(images[2:], axis=1)
        sheet = np.concatenate([top, bottom], axis=0)
        path = output / f"contact-sheet-{offset//4+1}.jpg"
        cv2.imwrite(str(path), sheet)
        sheets.append(str(path.resolve()))
    payload = {
        "version": VERSION,
        "purpose": "Interface usability inspection only; not independent local accuracy.",
        "source_batch": str(source_batch.resolve()),
        "candidate_sha256": candidate["model_sha256"],
        "confidence": .25,
        "iou": .5,
        "criteria": "20 frames from R2/R17 in the source batch, absent from training and at least 2 seconds from every training frame; 270-m1 used when available, R13 excluded.",
        "map_counts": dict(Counter(card["map_id"] for card in cards)),
        "round_counts": dict(Counter(card["round_num"] for card in cards)),
        "frames": cards,
        "contact_sheets": sheets,
        "reviewed": False,
        "review_status": "pending",
    }
    store.atomic_json(output / "manifest.json", payload)
    return payload


def evaluate(run: Path | str | None = None, output_root: Path = ROOT, do_visual_check: bool = True):
    destination = resolve_run(run, output_root)
    verify_prepared(destination)
    manifest = _read(destination / "manifest.json")
    candidate = _read(destination / "candidate-model.json")
    if not candidate:
        raise ValueError("Train the candidate before evaluation")
    if candidate.get("classes") != ["player_icon"] or int(candidate.get("nc", 0)) != 1:
        raise ValueError("Candidate output class is not strictly player_icon")
    if _sha256(Path(candidate["weights"])) != candidate["model_sha256"]:
        raise ValueError("Candidate weights changed before evaluation")
    from ultralytics import YOLO
    old = YOLO(manifest["old_model"]["weights"])
    new = YOLO(candidate["weights"])
    records = manifest["records"]
    external = [row for row in records if row["source"] == "external" and row["split"] == "test"]
    local = [row for row in records if row["source"] == "local_human"]
    if len(external) != 109 or len(local) != 27:
        raise ValueError("Prepared evaluation sets have unexpected counts")
    external_paths = [row["dataset_image"] for row in external]
    local_paths = [row["dataset_image"] for row in local]
    old_external_predictions = _predict(old, external_paths, conf=.25, iou=.5, agnostic=True)
    new_external_predictions = _predict(new, external_paths, conf=.25, iou=.5, agnostic=True)
    old_local_predictions = _predict(old, local_paths, conf=.25, iou=.5, agnostic=True)
    new_local_predictions = _predict(new, local_paths, conf=.25, iou=.5, agnostic=True)
    old_external = _score_records(external, old_external_predictions)
    new_external = _score_records(external, new_external_predictions)
    old_local = _score_records(local, old_local_predictions)
    new_local = _score_records(local, new_local_predictions)
    gate = _gate(old_external, new_external)
    payload = {
        "version": VERSION,
        "created_at": _now(),
        "candidate_sha256": candidate["model_sha256"],
        "old_model_sha256": manifest["old_model"]["weights_sha256"],
        "protocol": {
            "external_test_images": len(external),
            "confidence": .25,
            "nms_iou": .5,
            "old_class_merge": "All 54 classes mapped to player_icon followed by agnostic cross-class NMS.",
            "new_class": "player_icon",
            "matching_iou": .5,
            "ap": "Single-class 101-point interpolated AP50 over confidence-ranked matches.",
            "center_error": "Matched target center error scaled to 415-pixel equivalent width; external centers are dataset reference coordinates.",
        },
        "external_test": {"old": old_external, "new": new_external, "gate": gate},
        "local_train_fit": {
            "old": old_local,
            "new": new_local,
            "role": "training-fit diagnostic only; these 27 frames are all in training and are not independent evidence.",
        },
        "threshold_used_for_selection": False,
        "limitations": manifest["limited_claims"],
    }
    store.atomic_json(destination / "evaluation.json", payload)
    if do_visual_check:
        visual_check(destination)
    return payload


def _ring_hint_index(ring_data):
    result = {}
    for frame_id, frame in (ring_data or {}).get("rows", {}).items():
        for item in frame.get("annotations", []):
            if item.get("annotation_id"):
                result[(frame_id, item["annotation_id"])] = item
    return result


def build_model_assistance(rows, ring_data, predictions, *, model_sha256, policy=None):
    policy = dict(ASSIST_POLICY if policy is None else policy)
    rings = _ring_hint_index(ring_data)
    result_rows = {}
    summary = Counter()
    for row, detections in zip(rows, predictions):
        width, height = int(row["width"]), int(row["height"])
        annotations = []
        rib_centers = []
        for annotation in row.get("annotations", []):
            if annotation.get("annotation_id"):
                rib_centers.append((annotation["annotation_id"], _center(annotation["box"])))
        consumed = set()
        for annotation in row.get("annotations", []):
            annotation_id = annotation.get("annotation_id")
            if not annotation_id:
                continue
            target_center = _center(annotation["box"])
            nearby_ribs = sum(1 for other_id, other in rib_centers
                              if other_id != annotation_id and math.dist(target_center, other) <= policy["nearby_rib_px"])
            high = []
            for index, detection in enumerate(detections):
                distance = math.dist(target_center, _center(detection["box"]))
                if detection["score"] >= policy["adjustment_confidence"] and distance <= policy["adjustment_center_px"]:
                    high.append((distance, index, detection))
            if len(high) != 1 or nearby_ribs:
                summary["not_unique_or_neighbour"] += 1
                continue
            distance, detection_index, detection = high[0]
            consumed.add(detection_index)
            suggested = _fixed_box(*_center(detection["box"]), width, height, policy["box_size_px"])
            ring = rings.get((row["id"], annotation_id))
            ring_adjusted = bool(ring and ring.get("status") == "adjusted" and ring.get("box"))
            conflict = False
            ring_center_distance = None
            if ring_adjusted:
                ring_center_distance = math.dist(_center(ring["box"]), _center(suggested))
                conflict = ring_center_distance > policy["ring_conflict_px"]
            annotations.append({
                "annotation_id": annotation_id,
                "original_box": list(annotation["box"]),
                "model_box": suggested,
                "confidence": detection["score"],
                "center_distance_px": distance,
                "ring_box": list(ring["box"]) if ring_adjusted else None,
                "ring_status": ring.get("status") if ring else None,
                "ring_center_distance_px": ring_center_distance,
                "ring_priority": ring_adjusted,
                "status": "conflict" if conflict else "suggested",
                "reason": ("模型中心与已提出的圆环建议相差超过 2px，保留圆环建议" if conflict
                           else "置信度和唯一性门槛通过；仍待核验"),
            })
            summary["adjustment_conflict" if conflict else "adjustment_suggested"] += 1
        missing = []
        for index, detection in enumerate(detections):
            if detection["score"] < policy["confidence"] or index in consumed:
                continue
            center = _center(detection["box"])
            nearest = min((math.dist(center, target) for _, target in rib_centers), default=None)
            if nearest is not None and nearest <= policy["nearby_rib_px"]:
                continue
            box = _fixed_box(*center, width, height, policy["box_size_px"])
            candidate_id = f"miss:{row['id']}:{index:03d}"
            missing.append({
                "candidate_id": candidate_id,
                "box": box,
                "center": list(_center(box)),
                "confidence": detection["score"],
                "nearest_rib_center_px": nearest,
                "status": "possible_missed",
                "reason": "模型检测附近 24px 内没有 RIB 框；点击后才成为标注框",
            })
            summary["possible_missed"] += 1
        if annotations or missing:
            result_rows[row["id"]] = {"image_sha256": row["image_sha256"],
                                       "width": width, "height": height,
                                       "annotations": annotations, "missing": missing}
    return {
        "version": ASSISTANCE_VERSION,
        "model_sha256": model_sha256,
        "classes": ["player_icon"],
        "policy": policy,
        "rows": result_rows,
        "summary": dict(summary),
        "review_status": "pending",
    }


def _active_page_summary(root: Path):
    from . import player_icon_rib_review as review
    return review.write_pages(root)


def _effective_visual_review(destination: Path):
    return _read(destination / "visual-check/visual-review.json")


def apply(run: Path | str | None = None, output_root: Path = ROOT, revert: bool = False,
          root: Path = RIB_BATCH):
    destination = resolve_run(run, output_root)
    active_path = Path(output_root) / "active.json"
    if revert:
        previous = _read(active_path, {}) or {}
        payload = {"version": VERSION, "status": "reverted", "reverted_at": _now(),
                   "previous": previous, "note": "Restored ring-only assistance; human annotations were not modified."}
        store.atomic_json(active_path, payload)
        try:
            summary = _active_page_summary(root)
        except Exception:
            if previous:
                store.atomic_json(active_path, previous)
            else:
                active_path.unlink(missing_ok=True)
            raise
        payload["pages"] = summary.get("pages", [])
        store.atomic_json(destination / "activation.json", payload)
        return payload
    verify_prepared(destination)
    candidate = _read(destination / "candidate-model.json")
    evaluation = _read(destination / "evaluation.json")
    if not candidate or not evaluation:
        raise ValueError("Candidate and evaluation are required before applying assistance")
    if _sha256(Path(candidate["weights"])) != candidate["model_sha256"]:
        raise ValueError("Candidate weights changed before applying assistance")
    if not evaluation["external_test"]["gate"]["passed"]:
        payload = {"version": VERSION, "status": "not_applied", "decided_at": _now(),
                   "reason": "外部测试接入门槛未通过；继续使用 RIB/圆环预填。",
                   "gate": evaluation["external_test"]["gate"]}
        store.atomic_json(active_path, payload)
        summary = _active_page_summary(root)
        payload["pages"] = summary.get("pages", [])
        store.atomic_json(destination / "activation.json", payload)
        return payload
    visual = _effective_visual_review(destination)
    if not visual or visual.get("status") != "passed":
        payload = {"version": VERSION, "status": "not_applied", "decided_at": _now(),
                   "reason": "界面视觉检查未记录为通过；继续使用 RIB/圆环预填。",
                   "gate": evaluation["external_test"]["gate"]}
        store.atomic_json(active_path, payload)
        summary = _active_page_summary(root)
        payload["pages"] = summary.get("pages", [])
        store.atomic_json(destination / "activation.json", payload)
        return payload
    from ultralytics import YOLO
    proposals = _read(root / "proposals.json")
    rings = _read(root / "visual-assistance.json")
    rows = proposals["rows"]
    for row in rows:
        if _sha256(Path(row["image_path"])) != row["image_sha256"]:
            raise ValueError("Review source pixels changed before model assistance")
    model = YOLO(candidate["weights"])
    predictions = _predict(model, [row["image_path"] for row in rows], conf=.25, iou=.5, agnostic=True)
    assistance = build_model_assistance(rows, rings, predictions, model_sha256=candidate["model_sha256"])
    assistance.update({
        "source": "fine_tuned_player_icon_candidate",
        "dataset_digest": _read(destination / "manifest.json")["digest"],
        "batch_root": str(root.resolve()),
        "selection_sha256": _sha256(root / "selection.json"),
        "proposals_sha256": _sha256(root / "proposals.json"),
        "ring_assistance_sha256": _sha256(root / "visual-assistance.json") if (root / "visual-assistance.json").is_file() else None,
        "created_at": _now(),
    })
    sidecar = destination / "model-assistance.json"
    store.atomic_json(sidecar, assistance)
    assistance_sha = _sha256(sidecar)
    active = {
        "version": VERSION,
        "status": "enabled",
        "run": str(destination.resolve()),
        "dataset_digest": _read(destination / "manifest.json")["digest"],
        "assistance_path": str(sidecar.resolve()),
        "assistance_sha256": assistance_sha,
        "model_sha256": candidate["model_sha256"],
        "evaluation_sha256": _sha256(destination / "evaluation.json"),
        "visual_review_sha256": _sha256(destination / "visual-check/visual-review.json"),
        "applied_at": _now(),
        "revert_command": ".\\.venv-smoke\\Scripts\\python.exe -m src.vod_enrichment.player_icon_finetune apply --revert",
    }
    previous = _read(active_path, {}) or {}
    store.atomic_json(active_path, active)
    try:
        summary = _active_page_summary(root)
    except Exception:
        if previous:
            store.atomic_json(active_path, previous)
        else:
            active_path.unlink(missing_ok=True)
        raise
    active["pages"] = summary.get("pages", [])
    active["summary"] = assistance["summary"]
    store.atomic_json(destination / "activation.json", active)
    return active


def _fmt(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def report(run: Path | str | None = None, output_root: Path = ROOT):
    destination = resolve_run(run, output_root)
    manifest = _read(destination / "manifest.json")
    training = _read(destination / "training-status.json")
    candidate = _read(destination / "candidate-model.json")
    evaluation = _read(destination / "evaluation.json")
    visual = _read(destination / "visual-check/manifest.json")
    visual_review = _read(destination / "visual-check/visual-review.json")
    if visual and visual_review:
        visual = dict(visual)
        visual.update(review_status=visual_review.get("status"),
                      review_notes=visual_review.get("notes"),
                      reviewed_by=visual_review.get("reviewed_by"))
    activation = _read(destination / "activation.json") or _read(Path(output_root) / "active.json")
    if not evaluation:
        raise ValueError("Evaluate the candidate before writing the report")
    old = evaluation["external_test"]["old"]
    new = evaluation["external_test"]["new"]
    gate = evaluation["external_test"]["gate"]
    local = evaluation["local_train_fit"]
    split_counts = manifest["public"]["split_counts"]
    public_manifest = _read(Path(manifest["public"]["manifest"])) or {"rows": []}
    grouped_sources = {split: sorted({row.get("source_group") for row in public_manifest["rows"]
                                      if row["split"] == split and row.get("source_group")})
                       for split in ("train", "val", "test")}
    original_counts = Counter(row.get("original_split") for row in public_manifest["rows"])
    changed_split = sum(row.get("split") != row.get("original_split") for row in public_manifest["rows"])
    raw_root = Path(manifest["public"]["root"]) / "raw"
    raw_counts = {split: sum(1 for path in (raw_root / split / "images").iterdir() if path.is_file())
                  for split in ("train", "valid", "test")}
    median_change = gate["center_median_improvement_fraction"]
    if median_change is None:
        median_change_text = "n/a"
    elif median_change >= 0:
        median_change_text = f"改善 {median_change*100:.2f}%"
    else:
        median_change_text = f"变差 {abs(median_change)*100:.2f}%"
    median_gate_text = ("降低 ≥10%: 通过" if gate["center_median_improved_10_percent"]
                        else "降低 ≥10%: 未通过；" + ("由 Recall 提升满足替代条件"
                                                       if gate["recall_gain_at_least_2pp"] else "替代条件未通过"))
    rows = [
        "# 头像单类微调与接入报告", "",
        f"- 运行目录：`{destination}`",
        f"- 数据摘要：`{manifest['digest']}`",
        f"- 输入：外部训练 {split_counts['train']} / 验证 {split_counts['val']} / 测试 {split_counts['test']}，"
        f"本地 {manifest['local']['frames']} 张 / {manifest['local']['boxes']} 框。",
        f"- 外部验证集来源：`grouped-pilot` 的 `val`，来源组 {grouped_sources['val']}。",
        f"- 外部测试集来源：`grouped-pilot` 的 `test`，来源组 {grouped_sources['test']}。",
        f"- 原始 Roboflow 目录计数：train {raw_counts['train']} / valid {raw_counts['valid']} / test {raw_counts['test']}；"
        f"`grouped-pilot` 记录的原始目录计数为 {dict(original_counts)}，其中 {changed_split} 张与原始目录 split 不同。",
        "- 因而当前评估使用的是现成的 `grouped-pilot` 来源分组划分，不是 Roboflow 原始 `valid/test` 目录划分。",
        f"- 本地重复采样：{manifest['sampling']['local_repeat']} 次，占训练采样 {manifest['sampling']['local_fraction']*100:.1f}%；唯一图片记录仍为 {manifest['sampling']['local_train_unique']} 张。",
        f"- 训练状态：`{training.get('status') if training else 'unknown'}`；batch={training.get('batch') if training else 'n/a'}；OOM 回退={len(training.get('oom_attempts', [])) if training else 0} 次。",
        f"- 输出类别：`{candidate.get('classes') if candidate else '未训练'}`。",
        f"- 权重：`{candidate.get('weights') if candidate else '未训练'}` (`{candidate.get('model_sha256') if candidate else 'n/a'}`)。",
        "",
        "## 冻结训练配置", "",
        "- 30 轮上限，`imgsz=640`，seed 42，deterministic，GPU0，`workers=0`，`amp=False`，batch8；仅 OOM 时按 8→4→2 回退。",
        "- AdamW，`lr0=0.001`，余弦衰减，warmup 3 轮，外部验证集选最佳权重，patience 8。",
        "- 禁用 mosaic、mixup、copy-paste、翻转、旋转、剪切、透视和色相/饱和度变化；仅保留亮度 0.12、缩放 0.1、平移 0.02。",
        f"- 单类初始化实际加载：{candidate.get('initial_model', {}).get('loaded_tensors', 'n/a')} 个形状兼容张量，重建 {candidate.get('initial_model', {}).get('skipped_tensors', 'n/a')} 个类别分支张量。",
        "- 未进行超参数搜索。",
        "",
        "## 外部测试对照", "",
        "统一置信度 0.25、NMS IoU 0.5；旧模型先合并 54 类再做跨类别 NMS。", "",
        "| 指标 | 旧模型 | 新模型 | 变化 | 门槛 |",
        "|---|---:|---:|---:|---|",
        f"| Precision | {_fmt(old['precision'])} | {_fmt(new['precision'])} | {(new['precision']-old['precision'])*100:+.2f} pp | 下降 ≤1 pp: {'通过' if gate['precision_within_drop'] else '未通过'} |",
        f"| Recall | {_fmt(old['recall'])} | {_fmt(new['recall'])} | {(new['recall']-old['recall'])*100:+.2f} pp | 下降 ≤1 pp: {'通过' if gate['recall_within_drop'] else '未通过'} |",
        f"| mAP50 | {_fmt(old['map50'])} | {_fmt(new['map50'])} | {(new['map50']-old['map50'])*100:+.2f} pp | 下降 ≤1 pp: {'通过' if gate['map50_within_drop'] else '未通过'} |",
        f"| 中心误差中位数（415px 等效） | {_fmt(old['center_error_median_equivalent_px'])} | {_fmt(new['center_error_median_equivalent_px'])} | {median_change_text} | {median_gate_text} |",
        f"| 中心误差 P95（415px 等效） | {_fmt(old['center_error_p95_equivalent_px'])} | {_fmt(new['center_error_p95_equivalent_px'])} | — | 不恶化: {'通过' if gate['p95_no_worse'] else '未通过'} |",
        "",
        f"接入门槛：**{'通过' if gate['passed'] else '未通过'}**。测试集仅用于比较，未用于调阈值。",
        "",
        "## 本地训练拟合诊断", "",
        "这 27 张全部在训练集，不能作为独立本地准确率。", "",
        "| 指标 | 旧模型 | 新模型 |",
        "|---|---:|---:|",
        f"| Precision | {_fmt(local['old']['precision'])} | {_fmt(local['new']['precision'])} |",
        f"| Recall | {_fmt(local['old']['recall'])} | {_fmt(local['new']['recall'])} |",
        f"| mAP50 | {_fmt(local['old']['map50'])} | {_fmt(local['new']['map50'])} |",
        f"| 中心误差 P95 | {_fmt(local['old']['center_error_p95_equivalent_px'])} | {_fmt(local['new']['center_error_p95_equivalent_px'])} |",
        "",
    ]
    if visual:
        map_text = " / ".join(f"{key} {value}" for key, value in visual.get("map_counts", {}).items())
        round_text = " / ".join(f"R{key} {value}" for key, value in visual.get("round_counts", {}).items())
        rows += ["## 界面可用性视觉检查", "",
                 f"- 帧数：{len(visual.get('frames', []))}（R2/R17，未进入训练，距训练帧至少 2 秒）。",
                 f"- 地图分布：{map_text}；回合分布：{round_text}。",
                 f"- 状态：{'通过' if visual.get('review_status') == 'passed' else visual.get('review_status', 'pending')}（仅界面可用性）。",
        "- 说明：只检查预测叠图的可用性，不作为独立本地准确率。"]
        rows += [f"- [联系表 {index+1}]({Path(path).as_uri()})" for index, path in enumerate(visual.get("contact_sheets", []))]
        if visual.get("review_notes"):
            rows.append(f"- 检查记录：{visual['review_notes']}")
        rows.append("")
    rows += ["## 接入结论", ""]
    if activation and activation.get("status") == "enabled":
        rows += ["新模型已作为附加建议接入；RIB/圆环预填、人工草稿与已确认记录保持原位。",
                 f"回退：`{activation.get('revert_command')}`", ""]
    else:
        rows += [f"新模型未启用为默认辅助。状态：`{activation.get('status') if activation else 'unknown'}`。",
                 f"原因：{activation.get('reason') if activation else '尚未执行 apply。'}",
                 "标注页继续使用 RIB/圆环预填；如之后通过门槛和视觉检查，可再运行 apply。", ""]
    if activation and activation.get("pages"):
        rows += [f"标注页：[{Path(activation['pages'][0]['page']).name}]({Path(activation['pages'][0]['page']).as_uri()})", ""]
    rows += ["## 数据边界", "",
             "- 外部验证/测试是 `grouped-pilot` 按来源组划分（icebox/Pearl），不是原始 Roboflow `valid/test` 目录划分。",
             "- 来源分组能避免同一来源跨划分，但文件名分组仍不能证明视频或时间分离。",
             "- 27 张本地图全部在训练集，只能做拟合诊断。",
             "- 外部框中心只是该数据集参考，未必等于转播头像中心。"]
    rows += ["", "## 完整性", ""]
    integrity = {}
    for name, value in manifest["protected_hashes_before"].items():
        path = Path(value["path"])
        now = _sha256(path) if path.is_file() else None
        integrity[name] = {"before": value["sha256"], "now": now, "unchanged": now == value["sha256"]}
        rows.append(f"- {name}: {'未变' if now == value['sha256'] else '已变化'} · `{value['sha256']}`")
    rows += ["", "本报告不宣称已证明本地独立准确率，也不改变阶段 0 验收状态。"]
    text = "\n".join(rows) + "\n"
    (destination / "report.md").write_text(text, encoding="utf-8")
    summary = {
        "version": VERSION,
        "digest": manifest["digest"],
        "training": training,
        "candidate": candidate,
        "external_test": evaluation["external_test"],
        "local_train_fit": local,
        "visual_check": visual,
        "activation": activation,
        "protected_hashes_unchanged": all(item["unchanged"] for item in integrity.values()),
        "protected_hashes": integrity,
        "report_markdown": str((destination / "report.md").resolve()),
    }
    store.atomic_json(destination / "report.json", summary)
    body = html.escape(text)
    (destination / "report.html").write_text(
        "<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\">"
        "<title>头像微调与接入报告</title><style>body{background:#101923;color:#e7eef7;font:15px/1.65 system-ui;"
        "max-width:1100px;margin:auto;padding:24px;white-space:pre-wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere}"
        "a{color:#79dcca}</style><h1>头像单类微调与接入报告</h1><pre>" + body + "</pre></html>", encoding="utf-8")
    summary["report_html"] = str((destination / "report.html").resolve())
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Protocol v2 lives in its own module but shares this entry point.  Detect
    # and strip the selector before the v1 argparse choices see v2 commands.
    cleaned = []
    requested_v2 = False
    index = 0
    while index < len(argv):
        if argv[index] == "--protocol":
            value = argv[index + 1] if index + 1 < len(argv) else ""
            if value == "circle-center-v2":
                requested_v2 = True
            index += 2
            continue
        if argv[index] == "circle-center-v2":
            requested_v2 = True
            index += 1
            continue
        cleaned.append(argv[index])
        index += 1
    if requested_v2:
        from . import player_icon_circle_v2
        return player_icon_circle_v2.main(cleaned)
    argv = cleaned
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "evaluate", "apply", "report"])
    parser.add_argument("--run", help="Prepared digest or run directory; defaults to latest prepared")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--public-root", type=Path, default=PUBLIC_ROOT)
    parser.add_argument("--manifest", type=Path, default=PUBLIC_MANIFEST)
    parser.add_argument("--yaml", type=Path, default=PUBLIC_YAML)
    parser.add_argument("--candidate", type=Path, default=OLD_MODEL)
    parser.add_argument("--root", type=Path, default=RIB_BATCH, help="Avatar review batch for apply")
    parser.add_argument("--revert", action="store_true", help="Restore ring-only assistance")
    parser.add_argument("--no-visual-check", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.snapshot, args.public_root, args.manifest, args.yaml,
                         args.candidate, args.output_root)
    elif args.command == "train":
        result = train(args.run, args.output_root)
    elif args.command == "evaluate":
        result = evaluate(args.run, args.output_root, not args.no_visual_check)
    elif args.command == "apply":
        result = apply(args.run, args.output_root, args.revert, args.root)
    else:
        result = report(args.run, args.output_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
