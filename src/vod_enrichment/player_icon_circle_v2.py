"""Circle-center v2: local-only two-fold evaluation and review assistance.

Protocol ``circle-center-v2`` uses only the 27 human-reviewed RIB snapshot
frames (270 boxes).  The external 54-class labels are never training or
evaluation inputs.  Each fold trains from the same verified single-class
initialisation, uses the last epoch checkpoint, and scores the held-out round
with a one-to-one centre-distance match.  Assistance is a display-only sidecar;
human drafts and frozen packets are never rewritten.
"""
from __future__ import annotations

import argparse
import copy
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path

from . import store
from .player_icon_finetune import (
    _center,
    _fixed_box,
    _image_size,
    _link_or_copy,
    _parse_label,
    _percentile,
    _sha256,
    _valid_box,
)

PROTOCOL = "circle-center-v2"
VERSION = "circle-center-v2"
ROOT = store.ROOT / "yolo/player-icons-circle-v2"
RIB_BATCH = store.ROOT / "yolo/player-icons-rib/snapshot-sampled/07a0c1b5194690fb4d66"
SNAPSHOT = RIB_BATCH / "snapshots/3356db19cd25cba3d898"
PROPOSALS = RIB_BATCH / "proposals.json"
SELECTION = RIB_BATCH / "selection.json"
RING = RIB_BATCH / "visual-assistance.json"
HUMAN_REVIEWS = RIB_BATCH / "train-human-reviews.json"
ACTIVE = store.ROOT / "yolo/player-icons-finetune/active.json"
OLD_MODEL = store.ROOT / "yolo/player-icons-public/v7/candidate-model.json"
V1_RUN = store.ROOT / "yolo/player-icons-finetune/b35bdc17056e5d1701b0"
INIT_MODEL = V1_RUN / "initial/initial-single-class.pt"
INIT_META = V1_RUN / "initial-model.json"
SEALED_WINDOWS = store.ROOT / "yolo/circle-trial/windows.json"
SOURCE_BATCH = store.ROOT / "trajectory/stage0/2d2f65234768e1b6f05b"

BOX_SIZE = 18
EXPECTED_FRAMES = 27
EXPECTED_BOXES = 270
EXPECTED_ROUNDS = {2: 14, 17: 13}
FOLD_SPECS = (
    {"id": "r2-train-r17-eval", "train_round": 2, "eval_round": 17},
    {"id": "r17-train-r2-eval", "train_round": 17, "eval_round": 2},
)
FINAL_FOLD = {"id": "final-all-27", "train_round": None, "eval_round": None}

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
    "lr0": 0.0005,
    "cos_lr": True,
    "warmup_epochs": 3.0,
    "patience": 100,
    "val": False,
    "plots": False,
    "save_period": -1,
    "cache": False,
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
    "hsv_v": 0.0,
    "scale": 0.0,
    "translate": 0.0,
    "erasing": 0.0,
    "auto_augment": "none",
}

POLICY = {
    "confidence": 0.25,
    "iou": 0.5,
    "adjustment_confidence": 0.75,
    "adjustment_center_px": 6.0,
    "nearby_rib_px": 24.0,
    "ring_conflict_px": 2.0,
    "box_size_px": BOX_SIZE,
    "match_center_px": 9.0,
    "common_min_targets": 30,
    "p95_slack_px": 0.5,
    "median_fraction": 0.10,
    "median_abs_px": 0.25,
    "extra_fp_per_fold": 1,
    "extra_fn_per_fold": 1,
}

LIMITATIONS = [
    "Human boxes were drawn with RIB and ring prefill assistance enabled; they are human-confirmed but not blind to the existing helper.",
    "Both folds are two rounds of the same map (270-m1, R2/R17); this is same-match development evidence, not cross-match generalisation.",
    "Only 27 reviewed frames and 270 boxes are available; no additional human labels were requested.",
    "External 54-class labels and the mixed v1 checkpoint are not used for training, validation or checkpoint selection.",
    "Possible-missed detections remain display-only candidates until a reviewer clicks them; they are not scored in the assistance gate.",
    "No stage-0 acceptance state, sealed R13 window, packet ID, or human review record is changed.",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _same_box(a, b, tolerance=1e-3) -> bool:
    return (isinstance(a, list) and isinstance(b, list) and len(a) == 4 and len(b) == 4
            and all(abs(float(x) - float(y)) <= tolerance for x, y in zip(a, b)))


def _label_box(row, width: int, height: int):
    x, y, w, h = row["xywh"]
    return [(x - w / 2) * width, (y - h / 2) * height,
            (x + w / 2) * width, (y + h / 2) * height]


def _frame_id_round(frame_id: str) -> int:
    parts = frame_id.split("-")
    for part in parts:
        if part.startswith("r") and part[1:].isdigit():
            return int(part[1:])
    raise ValueError(f"Cannot parse round from frame id: {frame_id}")


def _source_inputs() -> dict:
    """Return the frozen snapshot, ring and human-review provenance."""
    manifest = _read(SNAPSHOT / "manifest.json")
    if not manifest or manifest.get("version") != "rib-snapshot-training-1":
        raise ValueError("Unexpected frozen avatar snapshot")
    if manifest.get("classes") != ["player_icon"] or manifest.get("split") != "train_only":
        raise ValueError("The v2 snapshot must be single-class train-only")
    if len(manifest.get("rows", [])) != EXPECTED_FRAMES:
        raise ValueError("Expected 27 fully reviewed local frames")
    proposals = _read(PROPOSALS)
    selection = _read(SELECTION)
    ring = _read(RING)
    reviews = _read(HUMAN_REVIEWS)
    if not proposals or not selection or not ring or not reviews:
        raise ValueError("Missing frozen local review inputs")
    if ring.get("version") != "avatar-ring-assistance-1":
        raise ValueError("Unexpected ring assistance sidecar")
    if ring.get("proposals_sha256") != _sha256(PROPOSALS):
        raise ValueError("Ring assistance refers to changed proposals")
    if ring.get("selection_sha256") != _sha256(SELECTION):
        raise ValueError("Ring assistance refers to a changed selection")
    ring_rows = ring.get("rows", {})

    records = []
    seen = set()
    all_hashes = set()
    annotation_count = 0
    for item in manifest["rows"]:
        source, review = item["source"], item["review"]
        frame_id = source["id"]
        if frame_id in seen:
            raise ValueError("Duplicate local frame")
        seen.add(frame_id)
        if source.get("split") != "train" or source.get("map_id") != "270-m1":
            raise ValueError("Local v2 frame is outside the admitted snapshot")
        round_num = int(source["round_num"])
        if round_num == 13:
            raise ValueError("R13 is sealed and cannot enter circle-center-v2")
        if _frame_id_round(frame_id) != round_num:
            raise ValueError(f"Frame id and round differ: {frame_id}")
        if review.get("status") != "confirmed" or not review.get("fully_checked"):
            raise ValueError(f"Unconfirmed human frame: {frame_id}")
        image_path = SNAPSHOT / "images/train" / f"{frame_id}.png"
        label_path = SNAPSHOT / "labels/train" / f"{frame_id}.txt"
        if not image_path.is_file() or not label_path.is_file():
            raise ValueError(f"Missing snapshot file: {frame_id}")
        if _sha256(image_path) != source["image_sha256"]:
            raise ValueError(f"Frozen image changed: {frame_id}")
        width, height = _image_size(image_path)
        if (width, height) != (int(source["width"]), int(source["height"])):
            raise ValueError(f"Frozen image dimensions changed: {frame_id}")
        labels = _parse_label(label_path)
        reviewed = review.get("annotations", [])
        if len(labels) != len(reviewed) or not labels:
            raise ValueError(f"Labels and reviewed boxes differ: {frame_id}")
        if len(labels) != 10:
            raise ValueError(f"Expected ten human boxes per reviewed frame: {frame_id}")
        if source["image_sha256"] in all_hashes:
            raise ValueError(f"Duplicate local pixels: {frame_id}")
        all_hashes.add(source["image_sha256"])
        frame_ring = ring_rows.get(frame_id)
        if not frame_ring or frame_ring.get("image_sha256") != source["image_sha256"]:
            raise ValueError(f"Ring assistance source mismatch: {frame_id}")
        ring_annotations = {row.get("annotation_id"): row for row in frame_ring.get("annotations", [])}
        annotations = []
        for index, (label, annotation) in enumerate(zip(labels, reviewed)):
            annotation_id = annotation.get("annotation_id")
            if not annotation_id or annotation_id in {row["annotation_id"] for row in annotations}:
                raise ValueError(f"Missing or duplicate annotation id: {frame_id}:{index}")
            if not annotation_id.startswith(f"rib:{frame_id}:"):
                raise ValueError(f"Unexpected annotation id: {annotation_id}")
            human_box = _label_box(label, width, height)
            if not _same_box(human_box, annotation.get("box"), tolerance=1e-3):
                raise ValueError(f"Label and human box differ: {frame_id}:{annotation_id}")
            if not _valid_box(human_box, width, height):
                raise ValueError(f"Human box outside image: {frame_id}:{annotation_id}")
            ring_item = ring_annotations.get(annotation_id)
            if not ring_item:
                raise ValueError(f"Missing ring assistance for {frame_id}:{annotation_id}")
            rib_box = ring_item.get("original_box")
            ring_box = ring_item.get("box")
            status = ring_item.get("status")
            if not _valid_box(rib_box, width, height) or not _valid_box(ring_box, width, height):
                raise ValueError(f"Invalid ring or RIB box: {frame_id}:{annotation_id}")
            if status not in ("adjusted", "unchanged"):
                raise ValueError(f"Unexpected ring status: {frame_id}:{annotation_id}")
            if status == "unchanged" and not _same_box(rib_box, ring_box):
                raise ValueError(f"Unchanged ring box moved: {frame_id}:{annotation_id}")
            for box in (rib_box, ring_box):
                if abs((box[2] - box[0]) - BOX_SIZE) > 0.05 or abs((box[3] - box[1]) - BOX_SIZE) > 0.05:
                    raise ValueError(f"Ring/RIB box is not 18x18: {frame_id}:{annotation_id}")
            annotations.append({
                "annotation_id": annotation_id,
                "index": index,
                "player_id": annotation.get("rib_player_id"),
                "human_box": [float(value) for value in human_box],
                "human_center": list(_center(human_box)),
                "rib_box": [float(value) for value in rib_box],
                "rib_center": list(_center(rib_box)),
                "ring_box": [float(value) for value in ring_box],
                "ring_center": list(_center(ring_box)),
                "ring_status": status,
                "ring_shift_px": float(ring_item.get("shift_px") or 0.0),
                "ring_reason": ring_item.get("reason"),
                "identity": {
                    "player_id": annotation.get("player_id"),
                    "agent": annotation.get("agent"),
                    "team": annotation.get("team"),
                    "identity_reviewed": bool(annotation.get("identity_reviewed")),
                },
            })
        annotation_count += len(annotations)
        records.append({
            "id": frame_id,
            "map_id": source["map_id"],
            "round_num": round_num,
            "image_path": str(image_path.resolve()),
            "label_path": str(label_path.resolve()),
            "image_sha256": source["image_sha256"],
            "label_sha256": _sha256(label_path),
            "width": width,
            "height": height,
            "video_ms": float(source["video_ms"]),
            "source_action_ms": float(source.get("snapshot_action_ms", source.get("action_ms", 0.0))),
            "annotations": annotations,
        })
    if len(records) != EXPECTED_FRAMES or annotation_count != EXPECTED_BOXES:
        raise ValueError(f"Expected 27 frames / 270 boxes, found {len(records)} / {annotation_count}")
    round_counts = Counter(row["round_num"] for row in records)
    if dict(round_counts) != EXPECTED_ROUNDS:
        raise ValueError(f"Unexpected round counts: {dict(round_counts)}")
    return {
        "snapshot": str(SNAPSHOT.resolve()),
        "snapshot_manifest": str((SNAPSHOT / "manifest.json").resolve()),
        "snapshot_manifest_sha256": _sha256(SNAPSHOT / "manifest.json"),
        "snapshot_data_yaml": str((SNAPSHOT / "data.yaml").resolve()),
        "snapshot_data_yaml_sha256": _sha256(SNAPSHOT / "data.yaml"),
        "selection_sha256": _sha256(SELECTION),
        "proposals_sha256": _sha256(PROPOSALS),
        "ring": str(RING.resolve()),
        "ring_sha256": _sha256(RING),
        "human_reviews": str(HUMAN_REVIEWS.resolve()),
        "human_reviews_sha256": _sha256(HUMAN_REVIEWS),
        "records": records,
        "frames": len(records),
        "boxes": annotation_count,
        "rounds": dict(sorted(round_counts.items())),
    }


def _model_inputs() -> dict:
    old = _read(OLD_MODEL)
    if not old or len(old.get("classes", [])) != 54:
        raise ValueError("Unexpected existing 54-class candidate")
    old_weights = Path(old["weights"])
    if not old_weights.is_file() or _sha256(old_weights) != old["model_sha256"]:
        raise ValueError("Existing 54-class weights changed")
    init_meta = _read(INIT_META)
    if not init_meta or not INIT_MODEL.is_file():
        raise ValueError("Missing verified single-class initialisation")
    if _sha256(INIT_MODEL) != init_meta.get("initial_weights_sha256"):
        raise ValueError("Verified single-class initialisation changed")
    if init_meta.get("source_sha256") != old["model_sha256"]:
        raise ValueError("Single-class initialisation does not come from the 54-class model")
    if init_meta.get("output_classes") != ["player_icon"]:
        raise ValueError("Single-class initialisation output class changed")
    if init_meta.get("source_classes") != 54:
        raise ValueError("Single-class initialisation source class count changed")
    mixed = _read(V1_RUN / "candidate-model.json")
    mixed_sha = _sha256(Path(mixed["weights"])) if mixed and Path(mixed.get("weights", "")).is_file() else None
    return {
        "old": {
            "metadata": str(OLD_MODEL.resolve()),
            "metadata_sha256": _sha256(OLD_MODEL),
            "weights": str(old_weights.resolve()),
            "weights_sha256": _sha256(old_weights),
            "classes": old["classes"],
        },
        "initial": {
            "weights": str(INIT_MODEL.resolve()),
            "weights_sha256": _sha256(INIT_MODEL),
            "metadata": str(INIT_META.resolve()),
            "metadata_sha256": _sha256(INIT_META),
            "source_sha256": init_meta["source_sha256"],
            "loaded_tensors": init_meta.get("loaded_tensors"),
            "skipped_tensors": init_meta.get("skipped_tensors"),
            "policy": init_meta.get("policy"),
        },
        "v1_mixed_candidate": {
            "path": str(V1_RUN.resolve()),
            "weights_sha256": mixed_sha,
            "used_for_crossval": False,
            "reason": "The mixed v1 checkpoint saw all 27 local frames and would leak held-out rounds.",
        },
    }


def _protected_hashes() -> dict:
    paths = {
        "rib_batch_run_manifest": RIB_BATCH / "run-manifest.json",
        "rib_batch_selection": SELECTION,
        "rib_batch_proposals": PROPOSALS,
        "rib_batch_human_reviews": HUMAN_REVIEWS,
        "rib_batch_ring_assistance": RING,
        "snapshot_manifest": SNAPSHOT / "manifest.json",
        "snapshot_data_yaml": SNAPSHOT / "data.yaml",
        "sealed_avatar_windows": SEALED_WINDOWS,
        "source_batch_run_manifest": SOURCE_BATCH / "run-manifest.json",
        "source_batch_selection": SOURCE_BATCH / "selection.json",
        "source_batch_reviews": SOURCE_BATCH / "reviews.json",
        "external_54_class_metadata": OLD_MODEL,
        "external_54_class_weights": Path(_read(OLD_MODEL)["weights"]),
        "verified_single_class_initial": INIT_MODEL,
        "verified_single_class_metadata": INIT_META,
    }
    result = {}
    for name, path in paths.items():
        result[name] = {"path": str(Path(path).resolve()),
                        "sha256": _sha256(path) if Path(path).is_file() else None}
    return result


def _assign_folds(records):
    folds = {}
    for spec in FOLD_SPECS:
        train = [row for row in records if row["round_num"] == spec["train_round"]]
        evaluate = [row for row in records if row["round_num"] == spec["eval_round"]]
        if not train or not evaluate:
            raise ValueError(f"Empty fold: {spec['id']}")
        train_hashes = {row["image_sha256"] for row in train}
        eval_hashes = {row["image_sha256"] for row in evaluate}
        if train_hashes & eval_hashes:
            raise ValueError(f"Pixel leakage between folds: {spec['id']}")
        if any(row["round_num"] in (13,) for row in train + evaluate):
            raise ValueError("Sealed R13 cannot enter a fold")
        folds[spec["id"]] = {
            **spec,
            "train_ids": [row["id"] for row in train],
            "eval_ids": [row["id"] for row in evaluate],
            "train_images": len(train),
            "eval_images": len(evaluate),
            "train_boxes": sum(len(row["annotations"]) for row in train),
            "eval_boxes": sum(len(row["annotations"]) for row in evaluate),
            "train_image_hashes": sorted(train_hashes),
            "eval_image_hashes": sorted(eval_hashes),
            "train_label_hashes": sorted(row["label_sha256"] for row in train),
            "eval_label_hashes": sorted(row["label_sha256"] for row in evaluate),
            "validation_used": False,
            "local_repeat": 1,
        }
    final = [row for row in records]
    folds[FINAL_FOLD["id"]] = {
        **FINAL_FOLD,
        "train_ids": [row["id"] for row in final],
        "eval_ids": [],
        "train_images": len(final),
        "eval_images": 0,
        "train_boxes": sum(len(row["annotations"]) for row in final),
        "eval_boxes": 0,
        "train_image_hashes": sorted(row["image_sha256"] for row in final),
        "eval_image_hashes": [],
        "train_label_hashes": sorted(row["label_sha256"] for row in final),
        "eval_label_hashes": [],
        "validation_used": False,
        "local_repeat": 1,
    }
    return folds


def _make_fold_dataset(destination: Path, fold: dict, records: list[dict], spec: dict) -> dict:
    fold_dir = destination / "folds" / spec["id"]
    dataset = fold_dir / "dataset"
    for split in ("train",):
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
    train_records = [row for row in records if row["id"] in set(fold["train_ids"])]
    eval_records = [row for row in records if row["id"] in set(fold["eval_ids"])]
    lines = []
    copied = []
    for row in train_records:
        image_target = dataset / "images/train" / f"{row['id']}.png"
        label_target = dataset / "labels/train" / f"{row['id']}.txt"
        _link_or_copy(Path(row["image_path"]), image_target)
        _link_or_copy(Path(row["label_path"]), label_target)
        if _sha256(image_target) != row["image_sha256"]:
            raise ValueError("Fold image changed while preparing")
        if _sha256(label_target) != row["label_sha256"]:
            raise ValueError("Fold label changed while preparing")
        lines.append(str(image_target.resolve()))
        copied.append({"id": row["id"], "image": str(image_target.resolve()),
                       "label": str(label_target.resolve()), "image_sha256": row["image_sha256"],
                       "label_sha256": row["label_sha256"], "boxes": len(row["annotations"])})
    if len(lines) != len(train_records):
        raise ValueError("Fold training list has the wrong length")
    (dataset / "train.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import yaml
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": dataset.as_posix(),
        "train": "train.txt",
        "val": "train.txt",
        "names": {0: "player_icon"},
    }, sort_keys=False), encoding="utf-8")
    eval_manifest = {
        "fold": spec["id"],
        "train_round": spec["train_round"],
        "eval_round": spec["eval_round"],
        "train_records": copied,
        "eval_records": [{"id": row["id"], "image": row["image_path"], "label": row["label_path"],
                          "image_sha256": row["image_sha256"], "label_sha256": row["label_sha256"],
                          "boxes": len(row["annotations"]), "round_num": row["round_num"]}
                         for row in eval_records],
        "validation_used": False,
        "val_path_note": "data.yaml keeps val=train.txt only for Ultralytics config parsing; training is called with val=False and no validation dataset is built.",
        "local_repeat": 1,
        "train_sample_lines": len(lines),
    }
    store.atomic_json(fold_dir / "fold.json", eval_manifest)
    return {
        "directory": str(fold_dir.resolve()),
        "dataset": str(dataset.resolve()),
        "data_yaml": str(data_yaml.resolve()),
        "data_yaml_sha256": _sha256(data_yaml),
        "train_list": str((dataset / "train.txt").resolve()),
        "train_list_sha256": _sha256(dataset / "train.txt"),
        "train_records": copied,
        "eval_records": eval_manifest["eval_records"],
        "train_sample_lines": len(lines),
        "validation_used": False,
        "local_repeat": 1,
    }


def prepare(snapshot: Path = SNAPSHOT, ring_path: Path = RING, output_root: Path = ROOT):
    del snapshot, ring_path  # frozen paths are validated by _source_inputs
    data = _source_inputs()
    models = _model_inputs()
    folds = _assign_folds(data["records"])
    config = {
        "protocol": PROTOCOL,
        "box_size_px": BOX_SIZE,
        "train": TRAIN_CONFIG,
        "policy": POLICY,
        "folds": list(folds),
        "checkpoint": "last.pt only; 30 epochs; no best/early-stop/validation selection",
        "validation": "disabled; held-out round labels are read only after training",
        "init": models["initial"],
        "external_labels_used": False,
        "local_repeat": 1,
    }
    fingerprint = store.digest({
        "protocol": PROTOCOL,
        "snapshot": {key: value for key, value in data.items() if key != "records"},
        "records": data["records"],
        "models": models,
        "config": config,
        "folds": folds,
    })
    digest = fingerprint[:20]
    destination = Path(output_root) / digest
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file():
        existing = _read(manifest_path)
        if not existing or existing.get("fingerprint") != fingerprint:
            raise ValueError("Circle-center digest exists with different frozen content")
        verify_prepared(destination)
        store.atomic_json(Path(output_root) / "latest-prepared.json", {"digest": digest, "path": str(destination)})
        return _prepared_summary(destination)
    destination.mkdir(parents=True, exist_ok=True)
    initial_dir = destination / "initial"
    initial_dir.mkdir(parents=True, exist_ok=True)
    initial_target = initial_dir / "initial-single-class.pt"
    _link_or_copy(Path(models["initial"]["weights"]), initial_target)
    if _sha256(initial_target) != models["initial"]["weights_sha256"]:
        raise ValueError("Initial model copy changed")
    fold_manifests = {}
    for spec in (*FOLD_SPECS, FINAL_FOLD):
        fold_manifests[spec["id"]] = _make_fold_dataset(destination, folds[spec["id"]], data["records"], spec)
    manifest = {
        "version": PROTOCOL,
        "protocol": PROTOCOL,
        "digest": digest,
        "fingerprint": fingerprint,
        "created_at": _now(),
        "config": config,
        "models": models,
        "initial_copy": {"path": str(initial_target.resolve()), "sha256": _sha256(initial_target)},
        "data": data,
        "folds": folds,
        "fold_manifests": fold_manifests,
        "protected_hashes_before": _protected_hashes(),
        "limitations": LIMITATIONS,
    }
    store.atomic_json(manifest_path, manifest)
    store.atomic_json(Path(output_root) / "latest-prepared.json", {"digest": digest, "path": str(destination)})
    verify_prepared(destination)
    return _prepared_summary(destination)


def _prepared_summary(destination: Path) -> dict:
    manifest = _read(Path(destination) / "manifest.json")
    return {
        "version": PROTOCOL,
        "digest": manifest["digest"],
        "path": str(Path(destination).resolve()),
        "frames": manifest["data"]["frames"],
        "boxes": manifest["data"]["boxes"],
        "rounds": manifest["data"]["rounds"],
        "folds": {key: {"train_images": fold["train_images"], "eval_images": fold["eval_images"],
                         "train_boxes": fold["train_boxes"], "eval_boxes": fold["eval_boxes"],
                         "validation_used": False, "local_repeat": 1}
                  for key, fold in manifest["folds"].items()},
        "models": manifest["models"],
        "limitations": manifest["limitations"],
    }


def protected_input_audit(destination: Path) -> list[dict]:
    """Record live-file drift without rewriting historical training provenance."""
    manifest = _read(Path(destination) / "manifest.json")
    if not manifest or manifest.get("version") != PROTOCOL:
        raise ValueError("Missing circle-center-v2 manifest")
    rows = []
    for name, value in manifest.get("protected_hashes_before", {}).items():
        path = Path(value["path"])
        actual = _sha256(path) if path.is_file() else None
        rows.append({"name": name, "path": str(path), "expected_sha256": value.get("sha256"),
                     "actual_sha256": actual,
                     "matches": actual == value.get("sha256") and (not path.exists() if value.get("sha256") is None else path.is_file()),
                     "role": "mutable_evaluation_record" if name == "source_batch_reviews" else "protected_source"})
    return rows


def verify_prepared(destination: Path, *, purpose: str = "training") -> bool:
    """Training preserves all protected files; inference audits mutable evaluation reviews.

    Only source_batch_reviews may drift for inference. Frozen images, labels,
    fold datasets, initial weights and every other protected source stay strict.
    The caller must pin the current evaluation snapshot separately.
    """
    if purpose not in ("training", "inference"):
        raise ValueError("Unknown verification purpose")
    manifest = _read(Path(destination) / "manifest.json")
    if not manifest or manifest.get("version") != PROTOCOL:
        raise ValueError("Missing circle-center-v2 manifest")
    data = manifest["data"]
    if data["frames"] != EXPECTED_FRAMES or data["boxes"] != EXPECTED_BOXES:
        raise ValueError("Prepared local counts changed")
    for row in data["records"]:
        if _sha256(Path(row["image_path"])) != row["image_sha256"]:
            raise ValueError(f"Prepared image changed: {row['id']}")
        if _sha256(Path(row["label_path"])) != row["label_sha256"]:
            raise ValueError(f"Prepared label changed: {row['id']}")
    for fold_id, fold in manifest["folds"].items():
        fold_manifest = _read(Path(destination) / "folds" / fold_id / "fold.json")
        if not fold_manifest or fold_manifest.get("validation_used") is not False:
            raise ValueError(f"Fold manifest invalid: {fold_id}")
        if fold_manifest["train_sample_lines"] != len(fold["train_ids"]):
            raise ValueError(f"Fold training list length changed: {fold_id}")
        train_hashes = {row["image_sha256"] for row in fold_manifest["train_records"]}
        eval_hashes = {row["image_sha256"] for row in fold_manifest["eval_records"]}
        if train_hashes & eval_hashes:
            raise ValueError(f"Fold pixel leakage: {fold_id}")
        for row in fold_manifest["train_records"]:
            if _sha256(Path(row["image"])) != row["image_sha256"]:
                raise ValueError(f"Fold image changed: {row['id']}")
            if _sha256(Path(row["label"])) != row["label_sha256"]:
                raise ValueError(f"Fold label changed: {row['id']}")
        dataset = Path(manifest["fold_manifests"][fold_id]["dataset"])
        if _sha256(dataset / "data.yaml") != manifest["fold_manifests"][fold_id]["data_yaml_sha256"]:
            raise ValueError(f"Fold data.yaml changed: {fold_id}")
        if _sha256(dataset / "train.txt") != manifest["fold_manifests"][fold_id]["train_list_sha256"]:
            raise ValueError(f"Fold train list changed: {fold_id}")
    initial = manifest["initial_copy"]
    if _sha256(Path(initial["path"])) != initial["sha256"]:
        raise ValueError("Prepared initial model changed")
    if manifest["models"]["v1_mixed_candidate"]["used_for_crossval"] is not False:
        raise ValueError("Mixed v1 checkpoint is marked for cross-validation")
    for row in protected_input_audit(destination):
        if row["matches"]:
            continue
        if (purpose == "inference" and row["name"] == "source_batch_reviews"
                and row["actual_sha256"] is not None):
            continue
        label = "Protected absent input changed" if row["expected_sha256"] is None else "Protected input changed"
        raise ValueError(f"{label}: {row['name']}")
    return True


def resolve_run(run: Path | str | None = None, output_root: Path = ROOT) -> Path:
    if run in (None, ""):
        latest = _read(Path(output_root) / "latest-prepared.json")
        if not latest:
            raise ValueError("No prepared circle-center-v2 run; run prepare first")
        path = Path(latest["path"])
    else:
        candidate = Path(run)
        if candidate.is_absolute() and (candidate / "manifest.json").is_file():
            path = candidate
        else:
            path = Path(output_root) / str(run)
    if not (path / "manifest.json").is_file():
        raise ValueError(f"Unknown circle-center-v2 run: {path}")
    return path.resolve()


def _is_cuda_oom(exc: BaseException) -> bool:
    return ((exc.__class__.__name__ == "OutOfMemoryError" and "cuda" in exc.__class__.__module__.lower())
            or "out of memory" in str(exc).lower())


def train_fold(run: Path | str | None = None, fold_id: str = "r2-train-r17-eval",
               output_root: Path = ROOT, force: bool = False) -> dict:
    destination = resolve_run(run, output_root)
    verify_prepared(destination)
    manifest = _read(destination / "manifest.json")
    if fold_id not in manifest["folds"]:
        raise ValueError(f"Unknown fold: {fold_id}")
    fold_dir = destination / "folds" / fold_id
    candidate_path = fold_dir / "candidate-model.json"
    status_path = fold_dir / "training-status.json"
    existing = _read(candidate_path)
    if (not force and existing and existing.get("status", "completed") == "completed"
            and Path(existing.get("weights", "")).is_file()):
        if _sha256(Path(existing["weights"])) == existing["model_sha256"]:
            return existing
    fold = manifest["folds"][fold_id]
    initial = manifest["initial_copy"]
    if _sha256(Path(initial["path"])) != initial["sha256"]:
        raise ValueError("Initial model changed before training")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    config_dir = (destination / "ultralytics-config").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    import torch
    from ultralytics import YOLO
    from ultralytics.data import dataset as yolo_dataset
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    if not torch.cuda.is_available():
        payload = {"status": "blocked", "fold": fold_id,
                   "reason": "CUDA GPU unavailable; CPU long training was not started.",
                   "updated_at": _now()}
        store.atomic_json(status_path, payload)
        raise RuntimeError(payload["reason"])
    torch.backends.cudnn.benchmark = False
    # The managed Windows sandbox blocks multiprocessing pipe creation.  The
    # label cache only needs deterministic per-image verification, so run the
    # same worker function sequentially instead of spawning a thread pool.
    class _SequentialPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def imap(self, func, iterable):
            return map(func, iterable)

    yolo_dataset.ThreadPool = _SequentialPool
    if not getattr(BaseTrainer, "_circle_v2_no_validation", False):
        original_dataloader = BaseTrainer.get_dataloader
        original_validator = BaseTrainer.get_validator

        def _dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val" and not self.args.val:
                return []
            return original_dataloader(self, dataset_path, batch_size=batch_size, rank=rank, mode=mode)

        def _validator(self):
            if not self.args.val:
                class _Metrics:
                    keys = []

                class _DummyValidator:
                    metrics = _Metrics()

                return _DummyValidator()
            return original_validator(self)

        def _validate(self):
            self.metrics = {}
            self.fitness = 0.0
            return {}, 0.0

        def _final_eval(self):
            # Strip optimizer state but never call the validator.  final_eval
            # normally validates best.pt even when training validation is off.
            from ultralytics.utils.torch_utils import strip_optimizer
            if self.last.exists():
                strip_optimizer(self.last)
            if self.best.exists():
                strip_optimizer(self.best)

        BaseTrainer.get_dataloader = _dataloader
        BaseTrainer.get_validator = _validator
        BaseTrainer.validate = _validate
        BaseTrainer.final_eval = _final_eval
        BaseTrainer._circle_v2_no_validation = True
        original_detection_dataloader = DetectionTrainer.get_dataloader
        original_detection_validator = DetectionTrainer.get_validator

        def _detection_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val" and not self.args.val:
                return []
            return original_detection_dataloader(self, dataset_path, batch_size, rank, mode)

        def _detection_validator(self):
            if not self.args.val:
                class _Metrics:
                    keys = []

                class _DummyValidator:
                    metrics = _Metrics()

                return _DummyValidator()
            return original_detection_validator(self)

        DetectionTrainer.get_dataloader = _detection_dataloader
        DetectionTrainer.get_validator = _detection_validator
    settings = dict(TRAIN_CONFIG)
    settings.pop("batch_order")
    settings.update({
        "data": str(Path(manifest["fold_manifests"][fold_id]["data_yaml"])),
        "project": str((fold_dir / "runs").resolve()),
        "exist_ok": True,
        "plots": False,
        "save_period": -1,
        "cache": False,
        "val": False,
    })
    request = {
        "version": PROTOCOL,
        "status": "starting",
        "fold": fold_id,
        "train_round": fold["train_round"],
        "eval_round": fold["eval_round"],
        "train_images": fold["train_images"],
        "eval_images": fold["eval_images"],
        "train_boxes": fold["train_boxes"],
        "eval_boxes": fold["eval_boxes"],
        "train_ids": fold["train_ids"],
        "eval_ids": fold["eval_ids"],
        "initial_model": initial,
        "settings": settings,
        "checkpoint_selection": "last.pt",
        "validation_used": False,
        "external_labels_used": False,
        "local_repeat": 1,
        "gpu": torch.cuda.get_device_name(0),
        "updated_at": _now(),
    }
    store.atomic_json(status_path, request)
    failures = []
    for batch in TRAIN_CONFIG["batch_order"]:
        attempt = copy.deepcopy(request)
        attempt.update(status="running", batch=batch, oom_attempts=copy.deepcopy(failures),
                       updated_at=_now())
        store.atomic_json(status_path, attempt)
        model = None
        try:
            model = YOLO(initial["path"])
            if int(model.model.nc) != 1 or list(model.names.values()) != ["player_icon"]:
                raise ValueError("Training model must expose exactly player_icon")
            observed = {"epochs": []}

            def on_start(trainer):
                if int(trainer.model.nc) != 1 or list(trainer.model.names.values()) != ["player_icon"]:
                    raise ValueError("Trainer output class changed")

            def on_epoch(trainer):
                epoch = int(trainer.epoch) + 1
                observed["epochs"].append(epoch)
                attempt.update(status="running", epoch=epoch, epochs=TRAIN_CONFIG["epochs"],
                               run_dir=str(trainer.save_dir), updated_at=_now())
                store.atomic_json(status_path, attempt)

            model.add_callback("on_train_start", on_start)
            model.add_callback("on_fit_epoch_end", on_epoch)
            model.train(**settings, batch=batch, name=f"{fold_id}-e30-b{batch}")
            trainer = model.trainer
            candidates = []
            for value in (getattr(trainer, "last", None), getattr(trainer, "save_dir", None)):
                if value is None:
                    continue
                path = Path(value)
                candidates.append(path if path.name == "last.pt" else path / "weights/last.pt")
            last_path = next((path for path in candidates if path.is_file()), None)
            if last_path is None:
                raise ValueError("Training did not produce last.pt")
            if last_path.name != "last.pt":
                raise ValueError("The selected checkpoint is not last.pt")
            epochs_completed = int(trainer.epoch) + 1
            if epochs_completed != TRAIN_CONFIG["epochs"]:
                raise ValueError(f"Training stopped after {epochs_completed} epochs; the protocol requires 30")
            loaded = YOLO(str(last_path))
            if int(loaded.model.nc) != 1 or list(loaded.names.values()) != ["player_icon"]:
                raise ValueError("Last checkpoint does not expose exactly player_icon")
            if not all(torch.isfinite(value).all().item() for value in loaded.model.state_dict().values()):
                raise ValueError("Last checkpoint contains non-finite weights")
            best_path = Path(trainer.best) if getattr(trainer, "best", None) else None
            cache_path = Path(manifest["fold_manifests"][fold_id]["dataset"]) / "labels/train.cache"
            candidate = {
                "version": PROTOCOL,
                "role": "circle_center_v2_candidate",
                "fold": fold_id,
                "train_round": fold["train_round"],
                "eval_round": fold["eval_round"],
                "train_ids": fold["train_ids"],
                "eval_ids": fold["eval_ids"],
                "train_images": fold["train_images"],
                "eval_images": fold["eval_images"],
                "train_boxes": fold["train_boxes"],
                "eval_boxes": fold["eval_boxes"],
                "train_image_hashes": fold["train_image_hashes"],
                "eval_image_hashes": fold["eval_image_hashes"],
                "train_label_hashes": fold["train_label_hashes"],
                "eval_label_hashes": fold["eval_label_hashes"],
                "dataset_digest": manifest["digest"],
                "dataset_manifest_sha256": _sha256(destination / "manifest.json"),
                "data_yaml_sha256": manifest["fold_manifests"][fold_id]["data_yaml_sha256"],
                "train_list_sha256": manifest["fold_manifests"][fold_id]["train_list_sha256"],
                "label_cache": {"path": str(cache_path.resolve()),
                                "exists": cache_path.is_file(),
                                "sha256": _sha256(cache_path) if cache_path.is_file() else None},
                "initial_model": initial,
                "weights": str(last_path.resolve()),
                "model_sha256": _sha256(last_path),
                "selected_checkpoint": "last.pt",
                "epochs_completed": epochs_completed,
                "epochs_observed": sorted(set(observed["epochs"])),
                "best_checkpoint": str(best_path.resolve()) if best_path and best_path.is_file() else None,
                "best_checkpoint_sha256": _sha256(best_path) if best_path and best_path.is_file() else None,
                "best_checkpoint_used": False,
                "validation_used": False,
                "validation_metrics_ignored": dict(getattr(trainer, "metrics", None) or {}),
                "validation_disabled_by_trainer_adapter": True,
                "classes": ["player_icon"],
                "nc": 1,
                "settings": settings | {"batch": batch},
                "gpu": request["gpu"],
                "oom_attempts": failures,
                "external_labels_used": False,
                "local_repeat": 1,
                "created_at": _now(),
            }
            store.atomic_json(candidate_path, candidate)
            attempt.update(status="completed", weights=str(last_path.resolve()),
                           model_sha256=candidate["model_sha256"],
                           run_dir=str(trainer.save_dir), epochs_completed=epochs_completed,
                           selected_checkpoint="last.pt", validation_used=False,
                           updated_at=_now())
            store.atomic_json(status_path, attempt)
            return candidate
        except Exception as exc:
            if _is_cuda_oom(exc):
                failures.append({"batch": batch, "type": exc.__class__.__name__, "reason": str(exc)})
                attempt.update(status="oom_retry", oom_attempts=copy.deepcopy(failures),
                               updated_at=_now())
                store.atomic_json(status_path, attempt)
                if model is not None:
                    del model
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                continue
            attempt.update(status="failed", error=str(exc), error_type=exc.__class__.__name__,
                           updated_at=_now())
            store.atomic_json(status_path, attempt)
            raise
    payload = {"status": "failed", "fold": fold_id,
               "reason": "CUDA OOM at all configured batch sizes",
               "oom_attempts": failures, "updated_at": _now()}
    store.atomic_json(status_path, payload)
    raise RuntimeError(payload["reason"])


def train(run: Path | str | None = None, fold_id: str = "r2-train-r17-eval",
          output_root: Path = ROOT, force: bool = False) -> dict:
    return train_fold(run, fold_id, output_root, force=force)


def _predict(model, paths, batch: int = 8) -> list[list[dict]]:
    output = []
    results = model.predict([str(path) for path in paths], imgsz=640,
                            conf=POLICY["confidence"], iou=POLICY["iou"],
                            agnostic_nms=True, device=0, batch=batch, max_det=300,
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


def _match_center(predictions, targets, limit: float | None = None) -> dict:
    """One-to-one assignment: maximum cardinality first, then minimum total distance."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    limit = POLICY["match_center_px"] if limit is None else float(limit)
    total_predictions, total_targets = len(predictions), len(targets)
    if not total_predictions or not total_targets:
        return {"tp": 0, "fp": total_predictions, "fn": total_targets,
                "precision": 0.0, "recall": 0.0, "median": None, "p95": None,
                "le3": 0, "matches": [], "target_errors": {}}
    big = 1_000_000.0
    cost = np.full((total_predictions, total_targets), big, dtype=float)
    for i, prediction in enumerate(predictions):
        pc = _center(prediction["box"])
        for j, target in enumerate(targets):
            distance = math.dist(pc, _center(target["box"]))
            if distance <= limit:
                cost[i, j] = distance
    rows, columns = linear_sum_assignment(cost)
    matches = []
    for i, j in zip(rows, columns):
        if cost[i, j] > limit:
            continue
        matches.append({
            "prediction_index": int(i),
            "target_index": int(j),
            "prediction_id": predictions[i].get("id", f"prediction:{i}"),
            "target_id": targets[j].get("id", f"target:{j}"),
            "distance_px": float(cost[i, j]),
            "prediction_box": [float(value) for value in predictions[i]["box"]],
            "target_box": [float(value) for value in targets[j]["box"]],
        })
    errors = [row["distance_px"] for row in matches]
    tp = len(matches)
    return {
        "tp": tp,
        "fp": total_predictions - tp,
        "fn": total_targets - tp,
        "precision": tp / total_predictions if total_predictions else 0.0,
        "recall": tp / total_targets if total_targets else 0.0,
        "median": _percentile(errors, 0.5),
        "p95": _percentile(errors, 0.95),
        "le3": sum(value <= 3.0 for value in errors),
        "matches": matches,
        "target_errors": {row["target_id"]: row["distance_px"] for row in matches},
    }


def _summary_from_counts(tp: int, fp: int, fn: int, errors: list[float]) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "median_center_error_px": _percentile(errors, 0.5),
        "p95_center_error_px": _percentile(errors, 0.95),
        "matched_targets": len(errors),
        "center_error_le_3px": sum(value <= 3.0 for value in errors),
    }


def _assist_frame(record: dict, detections: list[dict]) -> dict:
    """Apply the exact review policy to one held-out frame."""
    annotations = record["annotations"]
    rib_centers = [(row["annotation_id"], row["rib_center"]) for row in annotations]
    baseline, new, hints = [], [], []
    for row in annotations:
        baseline_box = row["ring_box"] if row["ring_status"] == "adjusted" else row["rib_box"]
        baseline.append({"id": row["annotation_id"], "box": list(baseline_box),
                         "score": 1.0, "source": "rib_ring"})
        nearby = sum(1 for other_id, other_center in rib_centers
                     if other_id != row["annotation_id"]
                     and math.dist(row["rib_center"], other_center) <= POLICY["nearby_rib_px"])
        eligible = []
        for index, detection in enumerate(detections):
            if detection["score"] < POLICY["adjustment_confidence"]:
                continue
            if math.dist(_center(detection["box"]), row["rib_center"]) <= POLICY["adjustment_center_px"]:
                eligible.append(index)
        chosen = None
        if len(eligible) == 1 and not nearby:
            index = eligible[0]
            competing = sum(1 for other in annotations
                            if other["annotation_id"] != row["annotation_id"]
                            and math.dist(_center(detections[index]["box"]), other["rib_center"])
                            <= POLICY["adjustment_center_px"])
            if competing == 0:
                proposed = _fixed_box(*_center(detections[index]["box"]), record["width"],
                                      record["height"], POLICY["box_size_px"])
                if math.dist(_center(proposed), _center(detections[index]["box"])) <= 0.01:
                    chosen = index
        ring_adjusted = row["ring_status"] == "adjusted"
        auto_box = list(baseline_box)
        if chosen is not None:
            detection = detections[chosen]
            suggested = _fixed_box(*_center(detection["box"]), record["width"], record["height"],
                                   POLICY["box_size_px"])
            distance = math.dist(_center(suggested), row["rib_center"])
            ring_distance = (math.dist(_center(suggested), row["ring_center"])
                             if ring_adjusted else None)
            conflict = bool(ring_adjusted and ring_distance is not None
                            and ring_distance > POLICY["ring_conflict_px"])
            hint = {
                "annotation_id": row["annotation_id"],
                "original_box": list(row["rib_box"]),
                "model_box": [float(value) for value in suggested],
                "confidence": float(detection["score"]),
                "center_distance_px": float(distance),
                "ring_box": list(row["ring_box"]) if ring_adjusted else None,
                "ring_status": row["ring_status"],
                "ring_center_distance_px": ring_distance,
                "ring_priority": ring_adjusted,
                "status": "conflict" if conflict else "suggested",
                "eligible_detections": 1,
                "nearby_ribs": nearby,
                "reason": ("模型中心与已提出的圆环建议相差超过 2px，保留圆环建议" if conflict
                           else "置信度和唯一性门槛通过；仍待核验"),
            }
            hints.append(hint)
            if not ring_adjusted:
                auto_box = [float(value) for value in suggested]
        new.append({"id": row["annotation_id"], "box": auto_box, "score": 1.0,
                    "source": "rib_ring_model", "hint": next(
                        (item for item in hints if item["annotation_id"] == row["annotation_id"]), None)})
    # Possible-missed detections are display-only; they are not auto-added.
    missing = []
    for index, detection in enumerate(detections):
        if detection["score"] < POLICY["confidence"]:
            continue
        nearest = min((math.dist(_center(detection["box"]), center) for _, center in rib_centers), default=None)
        if nearest is not None and nearest <= POLICY["nearby_rib_px"]:
            continue
        fixed = _fixed_box(*_center(detection["box"]), record["width"], record["height"],
                           POLICY["box_size_px"])
        missing.append({
            "candidate_id": f"miss:{record['id']}:{index:03d}",
            "box": [float(value) for value in fixed],
            "center": list(_center(fixed)),
            "confidence": float(detection["score"]),
            "nearest_rib_center_px": nearest,
            "status": "possible_missed",
            "reason": "模型检测附近 24px 内没有 RIB 框；点击后才成为标注框",
        })
    return {
        "baseline": baseline,
        "new": new,
        "hints": hints,
        "missing": missing,
        "stats": {
            "model_suggestions": len(hints),
            "model_applied": sum(1 for row in new
                                 if row["source"] == "rib_ring_model" and row["hint"]
                                 and row["hint"]["status"] == "suggested"
                                 and row["hint"]["ring_priority"] is False),
            "conflicts": sum(1 for row in hints if row["status"] == "conflict"),
            "ring_priority": sum(1 for row in hints if row["ring_priority"]),
            "possible_missed": len(missing),
        },
    }


def _frame_evaluation(record: dict, old_detections: list[dict], assistance: dict) -> dict:
    targets = [{"id": f"{record['id']}:{row['annotation_id']}",
                "annotation_id": row["annotation_id"],
                "box": list(row["human_box"]),
                "center": list(row["human_center"])}
               for row in record["annotations"]]
    old = _match_center(old_detections, targets)
    baseline = _match_center(assistance["baseline"], targets)
    new = _match_center(assistance["new"], targets)
    common = []
    for target in targets:
        target_id = target["id"]
        if target_id in baseline["target_errors"] and target_id in new["target_errors"]:
            common.append({
                "target_id": target_id,
                "annotation_id": target["annotation_id"],
                "baseline_distance_px": baseline["target_errors"][target_id],
                "new_distance_px": new["target_errors"][target_id],
            })
    gained = sorted(set(new["target_errors"]) - set(baseline["target_errors"]))
    lost = sorted(set(baseline["target_errors"]) - set(new["target_errors"]))
    missing_predictions = [{"id": row["candidate_id"], "box": row["box"],
                            "score": row["confidence"], "source": "possible_missed"}
                           for row in assistance["missing"]]
    missing_match = _match_center(missing_predictions, targets)
    per_target = []
    hint_by_id = {row["annotation_id"]: row for row in assistance["hints"]}
    for target, row in zip(targets, record["annotations"]):
        target_id = target["id"]
        hint = hint_by_id.get(row["annotation_id"])
        per_target.append({
            "target_id": target_id,
            "annotation_id": row["annotation_id"],
            "human_box": list(row["human_box"]),
            "human_center": list(row["human_center"]),
            "rib_box": list(row["rib_box"]),
            "ring_box": list(row["ring_box"]),
            "ring_status": row["ring_status"],
            "baseline_distance_px": baseline["target_errors"].get(target_id),
            "new_distance_px": new["target_errors"].get(target_id),
            "old_distance_px": old["target_errors"].get(target_id),
            "model_hint": hint,
            "model_used": bool(hint and hint["status"] == "suggested" and not hint["ring_priority"]),
        })
    common_baseline = [row["baseline_distance_px"] for row in common]
    common_new = [row["new_distance_px"] for row in common]
    return {
        "id": record["id"],
        "round_num": record["round_num"],
        "image_sha256": record["image_sha256"],
        "targets": len(targets),
        "old": old,
        "baseline": baseline,
        "new": new,
        "common": common,
        "common_count": len(common),
        "common_baseline_median_px": _percentile(common_baseline, 0.5),
        "common_new_median_px": _percentile(common_new, 0.5),
        "common_baseline_p95_px": _percentile(common_baseline, 0.95),
        "common_new_p95_px": _percentile(common_new, 0.95),
        "gained_targets": gained,
        "lost_targets": lost,
        "extra_tp": new["tp"] - baseline["tp"],
        "extra_fp": new["fp"] - baseline["fp"],
        "extra_fn": new["fn"] - baseline["fn"],
        "assistance_stats": assistance["stats"],
        "possible_missed": assistance["missing"],
        "possible_missed_match": {"tp": missing_match["tp"], "fp": missing_match["fp"],
                                  "fn": missing_match["fn"], "matches": missing_match["matches"]},
        "per_target": per_target,
    }


def _aggregate_frames(frames: list[dict]) -> dict:
    def collect(key):
        return [frame[key] for frame in frames]
    baseline_tp = sum(row["baseline"]["tp"] for row in frames)
    baseline_fp = sum(row["baseline"]["fp"] for row in frames)
    baseline_fn = sum(row["baseline"]["fn"] for row in frames)
    new_tp = sum(row["new"]["tp"] for row in frames)
    new_fp = sum(row["new"]["fp"] for row in frames)
    new_fn = sum(row["new"]["fn"] for row in frames)
    old_tp = sum(row["old"]["tp"] for row in frames)
    old_fp = sum(row["old"]["fp"] for row in frames)
    old_fn = sum(row["old"]["fn"] for row in frames)
    baseline_errors = [match["distance_px"] for frame in frames for match in frame["baseline"]["matches"]]
    new_errors = [match["distance_px"] for frame in frames for match in frame["new"]["matches"]]
    old_errors = [match["distance_px"] for frame in frames for match in frame["old"]["matches"]]
    common_baseline = [row["baseline_distance_px"] for frame in frames for row in frame["common"]]
    common_new = [row["new_distance_px"] for frame in frames for row in frame["common"]]
    common_base_median = _percentile(common_baseline, 0.5)
    common_new_median = _percentile(common_new, 0.5)
    improvement = ((common_base_median - common_new_median) / common_base_median
                   if common_base_median not in (None, 0) and common_new_median is not None else None)
    absolute = (common_base_median - common_new_median
                if common_base_median is not None and common_new_median is not None else None)
    return {
        "frames": len(frames),
        "targets": sum(row["targets"] for row in frames),
        "old": _summary_from_counts(old_tp, old_fp, old_fn, old_errors),
        "baseline": _summary_from_counts(baseline_tp, baseline_fp, baseline_fn, baseline_errors),
        "new": _summary_from_counts(new_tp, new_fp, new_fn, new_errors),
        "common": {
            "targets": len(common_baseline),
            "baseline_median_px": common_base_median,
            "new_median_px": common_new_median,
            "baseline_p95_px": _percentile(common_baseline, 0.95),
            "new_p95_px": _percentile(common_new, 0.95),
            "p95_increase_px": ((_percentile(common_new, 0.95) - _percentile(common_baseline, 0.95))
                                 if common_baseline and common_new else None),
            "median_improvement_fraction": improvement,
            "median_absolute_improvement_px": absolute,
        },
        "extra_tp": new_tp - baseline_tp,
        "extra_fp": new_fp - baseline_fp,
        "extra_fn": new_fn - baseline_fn,
        "per_frame": frames,
    }


def _gate(aggregate: dict, per_fold: dict) -> dict:
    common = aggregate["common"]
    checks = {
        "aggregate_tp_not_decreased": aggregate["new"]["tp"] >= aggregate["baseline"]["tp"],
        "aggregate_fp_not_increased": aggregate["new"]["fp"] <= aggregate["baseline"]["fp"],
        "common_matches": common["targets"],
        "common_at_least_30": common["targets"] >= POLICY["common_min_targets"],
        "common_baseline_p95_px": common["baseline_p95_px"],
        "common_new_p95_px": common["new_p95_px"],
        "common_p95_increase_px": common["p95_increase_px"],
        "common_p95_within_0_5": (common["p95_increase_px"] is not None
                                   and common["p95_increase_px"] <= POLICY["p95_slack_px"] + 1e-9),
        "tp_increase": aggregate["new"]["tp"] > aggregate["baseline"]["tp"],
        "median_improvement_fraction": common["median_improvement_fraction"],
        "median_absolute_improvement_px": common["median_absolute_improvement_px"],
        "median_clause": (common["median_improvement_fraction"] is not None
                          and common["median_improvement_fraction"] >= POLICY["median_fraction"] - 1e-9
                          and common["median_absolute_improvement_px"] is not None
                          and common["median_absolute_improvement_px"] >= POLICY["median_abs_px"] - 1e-9),
        "folds": {},
    }
    per_fold_ok = True
    for fold_id, fold in per_fold.items():
        extra_fp = fold["extra_fp"]
        extra_fn = fold["extra_fn"]
        fold_ok = (extra_fp <= POLICY["extra_fp_per_fold"]
                   and extra_fn <= POLICY["extra_fn_per_fold"])
        per_fold_ok = per_fold_ok and fold_ok
        checks["folds"][fold_id] = {
            "extra_fp": extra_fp,
            "extra_fn": extra_fn,
            "extra_fp_within_1": extra_fp <= POLICY["extra_fp_per_fold"],
            "extra_fn_within_1": extra_fn <= POLICY["extra_fn_per_fold"],
            "passed": fold_ok,
        }
    checks["improvement_clause"] = checks["tp_increase"] or checks["median_clause"]
    checks["passed"] = all([
        checks["aggregate_tp_not_decreased"],
        checks["aggregate_fp_not_increased"],
        checks["common_at_least_30"],
        checks["common_p95_within_0_5"],
        checks["improvement_clause"],
        per_fold_ok,
    ])
    failures = []
    if not checks["aggregate_tp_not_decreased"]:
        failures.append("汇总 TP 减少")
    if not checks["aggregate_fp_not_increased"]:
        failures.append("汇总 FP 增加")
    if not checks["common_at_least_30"]:
        failures.append("共同匹配不足 30 个目标")
    if not checks["common_p95_within_0_5"]:
        failures.append("共同匹配 P95 增加超过 0.5px")
    if not checks["improvement_clause"]:
        failures.append("TP 未增加，且中心误差中位数未同时下降 ≥10% 与 ≥0.25px")
    if not per_fold_ok:
        failures.append("某一折额外误检或漏检超过 1 个")
    checks["failure_reasons"] = failures
    return checks


def _candidate_for_fold(destination: Path, fold_id: str, manifest: dict) -> dict:
    fold_dir = destination / "folds" / fold_id
    candidate = _read(fold_dir / "candidate-model.json")
    if not candidate:
        raise ValueError(f"Train fold {fold_id} before evaluation")
    if candidate.get("fold") != fold_id:
        raise ValueError(f"Candidate fold mismatch: {fold_id}")
    if candidate.get("selected_checkpoint") != "last.pt" or candidate.get("epochs_completed") != 30:
        raise ValueError("Candidate was not selected as the 30-epoch last checkpoint")
    if candidate.get("validation_used") is not False:
        raise ValueError("Candidate used validation")
    if candidate.get("best_checkpoint_used") is not False:
        raise ValueError("Candidate used a best checkpoint")
    if candidate.get("initial_model", {}).get("path") != manifest["initial_copy"]["path"]:
        raise ValueError("Candidate used a different initial model")
    if candidate.get("initial_model", {}).get("sha256") != manifest["initial_copy"]["sha256"]:
        raise ValueError("Candidate initial model digest mismatch")
    if _sha256(Path(candidate["weights"])) != candidate["model_sha256"]:
        raise ValueError("Candidate weights changed before evaluation")
    fold = manifest["folds"][fold_id]
    if candidate.get("train_ids") != fold["train_ids"] or candidate.get("eval_ids") != fold["eval_ids"]:
        raise ValueError("Candidate fold records changed")
    return candidate


def evaluate_fold(run: Path | str | None = None, fold_id: str = "r2-train-r17-eval",
                  output_root: Path = ROOT, write: bool = True) -> dict:
    destination = resolve_run(run, output_root)
    verify_prepared(destination)
    manifest = _read(destination / "manifest.json")
    if fold_id not in {spec["id"] for spec in FOLD_SPECS}:
        raise ValueError("Evaluation is only defined for the two held-out folds")
    candidate = _candidate_for_fold(destination, fold_id, manifest)
    fold = manifest["folds"][fold_id]
    eval_records = [row for row in manifest["data"]["records"] if row["id"] in set(fold["eval_ids"])]
    if len(eval_records) != fold["eval_images"]:
        raise ValueError("Held-out frame count changed")
    if {row["id"] for row in eval_records} & set(fold["train_ids"]):
        raise ValueError("Held-out frame appears in training")
    from ultralytics import YOLO
    old = YOLO(manifest["models"]["old"]["weights"])
    new = YOLO(candidate["weights"])
    paths = [row["image_path"] for row in eval_records]
    old_predictions = _predict(old, paths)
    new_predictions = _predict(new, paths)
    frames = []
    for record, old_detections, detections in zip(eval_records, old_predictions, new_predictions):
        assistance = _assist_frame(record, detections)
        frames.append(_frame_evaluation(record, old_detections, assistance))
    aggregate = _aggregate_frames(frames)
    per_fold = {fold_id: {"extra_fp": aggregate["extra_fp"], "extra_fn": aggregate["extra_fn"]}}
    gate = _gate(aggregate, per_fold)
    payload = {
        "version": PROTOCOL,
        "created_at": _now(),
        "run": str(destination),
        "digest": manifest["digest"],
        "fold": fold_id,
        "train_round": fold["train_round"],
        "eval_round": fold["eval_round"],
        "train_ids": fold["train_ids"],
        "eval_ids": fold["eval_ids"],
        "candidate_weights": candidate["weights"],
        "candidate_sha256": candidate["model_sha256"],
        "initial_model": candidate["initial_model"],
        "protocol": {
            "confidence": POLICY["confidence"],
            "nms_iou": POLICY["iou"],
            "match_center_px": POLICY["match_center_px"],
            "matching": "one-to-one centre-distance assignment; maximum cardinality, then minimum total distance",
            "baseline": "RIB box, replaced by the ring-box prefill when ring status is adjusted",
            "new": "baseline plus unique high-confidence model centre adjustments; possible-missed candidates remain display-only",
            "validation_used": False,
            "best_checkpoint_used": False,
        },
        "aggregate": aggregate,
        "gate": gate,
        "per_frame": frames,
        "limitations": LIMITATIONS,
    }
    if write:
        store.atomic_json(destination / "folds" / fold_id / "evaluation.json", payload)
    return payload


def _crossval_summary(destination: Path, fold_evaluations: dict) -> dict:
    frames = [frame for evaluation in fold_evaluations.values() for frame in evaluation["per_frame"]]
    if len(frames) != EXPECTED_FRAMES:
        raise ValueError("Cross-validation did not score all 27 held-out frames")
    if len({frame["id"] for frame in frames}) != len(frames):
        raise ValueError("Cross-validation scored a frame twice")
    aggregate = _aggregate_frames(frames)
    per_fold = {fold_id: {"extra_fp": evaluation["aggregate"]["extra_fp"],
                          "extra_fn": evaluation["aggregate"]["extra_fn"]}
                for fold_id, evaluation in fold_evaluations.items()}
    gate = _gate(aggregate, per_fold)
    payload = {
        "version": PROTOCOL,
        "created_at": _now(),
        "run": str(destination),
        "digest": _read(destination / "manifest.json")["digest"],
        "folds": fold_evaluations,
        "aggregate": aggregate,
        "gate": gate,
        "per_frame": frames,
        "limitations": LIMITATIONS,
        "conclusion": "passed" if gate["passed"] else "failed",
    }
    output = destination / "crossval"
    output.mkdir(parents=True, exist_ok=True)
    store.atomic_json(output / "evaluation.json", payload)
    store.atomic_json(output / "per-frame.json", {"version": PROTOCOL, "frames": frames})
    with (output / "per-target.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_id", "round_num", "annotation_id", "target_id",
                         "rib_box", "ring_box", "ring_status", "human_box",
                         "baseline_distance_px", "new_distance_px", "old_distance_px",
                         "model_used", "model_confidence", "model_box", "model_status"])
        for frame in frames:
            for row in frame["per_target"]:
                hint = row.get("model_hint") or {}
                writer.writerow([frame["id"], frame["round_num"], row["annotation_id"], row["target_id"],
                                 json.dumps(row["rib_box"]), json.dumps(row["ring_box"]), row["ring_status"],
                                 json.dumps(row["human_box"]), row["baseline_distance_px"],
                                 row["new_distance_px"], row["old_distance_px"], row["model_used"],
                                 hint.get("confidence"), json.dumps(hint.get("model_box")),
                                 hint.get("status")])
    with (output / "per-frame.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_id", "round_num", "targets", "old_tp", "old_fp", "old_fn",
                         "baseline_tp", "baseline_fp", "baseline_fn", "new_tp", "new_fp", "new_fn",
                         "common", "common_baseline_median_px", "common_new_median_px",
                         "common_p95_increase_px", "model_suggestions", "model_applied", "conflicts",
                         "possible_missed"])
        for frame in frames:
            stats = frame["assistance_stats"]
            writer.writerow([frame["id"], frame["round_num"], frame["targets"],
                             frame["old"]["tp"], frame["old"]["fp"], frame["old"]["fn"],
                             frame["baseline"]["tp"], frame["baseline"]["fp"], frame["baseline"]["fn"],
                             frame["new"]["tp"], frame["new"]["fp"], frame["new"]["fn"],
                             frame["common_count"], frame["common_baseline_median_px"],
                             frame["common_new_median_px"],
                             (frame["common_new_p95_px"] - frame["common_baseline_p95_px"]
                              if frame["common_baseline_p95_px"] is not None else None),
                             stats["model_suggestions"], stats["model_applied"], stats["conflicts"],
                             stats["possible_missed"]])
    return payload


def evaluate(run: Path | str | None = None, fold_id: str | None = None,
             output_root: Path = ROOT) -> dict:
    destination = resolve_run(run, output_root)
    verify_prepared(destination)
    if fold_id:
        return evaluate_fold(destination, fold_id, output_root)
    evaluations = {spec["id"]: evaluate_fold(destination, spec["id"], output_root)
                   for spec in FOLD_SPECS}
    return _crossval_summary(destination, evaluations)


def crossval(run: Path | str | None = None, output_root: Path = ROOT, force: bool = False) -> dict:
    if run:
        destination = resolve_run(run, output_root)
    else:
        prepare(output_root=output_root)
        destination = resolve_run(None, output_root)
    for spec in FOLD_SPECS:
        train_fold(destination, spec["id"], output_root, force=force)
    return evaluate(destination, None, output_root)


def _review_record(row: dict, ring_data: dict) -> dict:
    frame_id = row.get("id")
    frame_ring = (ring_data.get("rows") or {}).get(frame_id)
    if not frame_ring or frame_ring.get("image_sha256") != row.get("image_sha256"):
        raise ValueError(f"Ring assistance does not match review frame: {frame_id}")
    ring_by_id = {item.get("annotation_id"): item for item in frame_ring.get("annotations", [])}
    annotations = []
    for annotation in row.get("annotations", []):
        annotation_id = annotation.get("annotation_id")
        if not annotation_id and annotation.get("rib_player_id") is not None:
            annotation_id = f"rib:{frame_id}:{annotation['rib_player_id']}"
        ring_item = ring_by_id.get(annotation_id)
        if not annotation_id or not ring_item:
            raise ValueError(f"Missing ring annotation: {frame_id}:{annotation_id}")
        rib_box = ring_item.get("original_box")
        ring_box = ring_item.get("box")
        if not _same_box(annotation.get("box"), rib_box, tolerance=1e-3):
            raise ValueError(f"Review box and ring original differ: {frame_id}:{annotation_id}")
        if not _valid_box(rib_box, row["width"], row["height"]):
            raise ValueError(f"Invalid RIB box: {frame_id}:{annotation_id}")
        if not _valid_box(ring_box, row["width"], row["height"]):
            raise ValueError(f"Invalid ring box: {frame_id}:{annotation_id}")
        status = ring_item.get("status")
        if status == "unchanged" and not _same_box(rib_box, ring_box):
            raise ValueError(f"Unchanged ring box moved: {frame_id}:{annotation_id}")
        annotations.append({
            "annotation_id": annotation_id,
            "player_id": annotation.get("rib_player_id"),
            "rib_box": list(rib_box),
            "rib_center": list(_center(rib_box)),
            "ring_box": list(ring_box),
            "ring_center": list(_center(ring_box)),
            "ring_status": status,
        })
    return {"id": frame_id, "width": int(row["width"]), "height": int(row["height"]),
            "annotations": annotations}


def build_model_assistance(rows, ring_data, predictions, *, model_sha256: str,
                           policy: dict | None = None) -> dict:
    policy = dict(POLICY if policy is None else policy)
    result_rows = {}
    summary = Counter()
    for row, detections in zip(rows, predictions):
        record = _review_record(row, ring_data)
        assistance = _assist_frame(record, detections)
        if not assistance["hints"] and not assistance["missing"]:
            continue
        result_rows[row["id"]] = {
            "image_path": row.get("image_path"),
            "image_sha256": row["image_sha256"],
            "width": int(row["width"]),
            "height": int(row["height"]),
            "annotations": assistance["hints"],
            "missing": assistance["missing"],
        }
        summary.update(assistance["stats"])
    return {
        "version": "player-icon-model-assistance-1",
        "protocol": PROTOCOL,
        "model_sha256": model_sha256,
        "classes": ["player_icon"],
        "policy": policy,
        "rows": result_rows,
        "summary": dict(summary),
        "review_status": "pending",
    }


def _select_visual_frames(manifest: dict, count: int = 20) -> tuple[list[dict], dict]:
    source_selection = _read(SOURCE_BATCH / "selection.json")
    if not source_selection:
        raise ValueError("Missing source batch selection for visual check")
    training = manifest["data"]["records"]
    training_times = [float(row["video_ms"]) for row in training]
    training_hashes = {row["image_sha256"] for row in training}
    blind_times = [float(row["video_ms"]) for row in source_selection.get("rows", [])
                   if row.get("map_id") == "270-m1" and row.get("round_num") in (2, 17)
                   and row.get("review_group") == "blind"]
    candidates = []
    for row in source_selection.get("rows", []):
        if (row.get("map_id") != "270-m1" or row.get("round_num") not in (2, 17)
                or row.get("kind") != "frame" or row.get("split") != "train"):
            continue
        if row.get("review_group") == "blind" or row.get("training_use") == "permanently_excluded":
            continue
        image = SOURCE_BATCH / row["image_path"]
        if not image.is_file() or _sha256(image) != row.get("image_sha256"):
            continue
        if (int(row.get("width", 0)), int(row.get("height", 0))) != (415, 415):
            continue
        if row["image_sha256"] in training_hashes:
            continue
        separation = min(abs(float(row["video_ms"]) - value) for value in training_times)
        blind_separation = min((abs(float(row["video_ms"]) - value) for value in blind_times), default=1e9)
        if separation < 2000.0 or blind_separation < 2000.0:
            continue
        candidates.append({
            "source_row": row,
            "id": row["id"],
            "map_id": row["map_id"],
            "round_num": int(row["round_num"]),
            "video_ms": float(row["video_ms"]),
            "image": str(image.resolve()),
            "image_sha256": row["image_sha256"],
            "min_training_separation_ms": separation,
            "min_blind_separation_ms": blind_separation,
        })
    candidates.sort(key=lambda row: (row["round_num"], row["video_ms"]))
    selected = []
    per_round_cap = max(1, count // 2)
    for round_num in (2, 17):
        pool = [row for row in candidates if row["round_num"] == round_num]
        picked = []
        for row in pool:
            if any(abs(row["video_ms"] - other["video_ms"]) < 2000.0 for other in picked):
                continue
            picked.append(row)
            if len(picked) >= per_round_cap:
                break
        selected.extend(picked)
    if len(selected) < count:
        for row in candidates:
            if row in selected:
                continue
            if any(abs(row["video_ms"] - other["video_ms"]) < 2000.0 for other in selected):
                continue
            selected.append(row)
            if len(selected) >= count:
                break
    selected.sort(key=lambda row: (row["round_num"], row["video_ms"]))
    if any(row["round_num"] == 13 for row in selected):
        raise ValueError("Sealed R13 cannot enter visual checking")
    if any(row["image_sha256"] in training_hashes for row in selected):
        raise ValueError("Visual frame overlaps training pixels")
    criteria = {
        "map_id": "270-m1",
        "rounds": [2, 17],
        "max_frames": count,
        "actual_frames": len(selected),
        "min_training_separation_ms": 2000.0,
        "min_blind_reference_separation_ms": 2000.0,
        "sealed_round_excluded": 13,
        "independent_holdout_map": "272-m1",
        "independent_holdout_frames_used": 0,
        "other_maps_used": 0,
        "source_batch": str(SOURCE_BATCH.resolve()),
        "source_selection_sha256": _sha256(SOURCE_BATCH / "selection.json"),
        "training_frame_hashes": sorted(training_hashes),
    }
    return selected, criteria


def _draw_visual(image, detections, header):
    import cv2
    canvas = image.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item["box"]]
        color = (80, 220, 150) if item["score"] >= 0.75 else (230, 160, 70)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(canvas, (cx, cy), color, cv2.MARKER_CROSS, 5, 1)
    band = 28
    output = cv2.copyMakeBorder(canvas, band, 0, 0, 0, cv2.BORDER_CONSTANT, value=(13, 20, 28))
    cv2.putText(output, header, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1, cv2.LINE_AA)
    return output


def visual_check(destination: Path, candidate: dict, count: int = 20) -> dict:
    import cv2
    import numpy as np
    from ultralytics import YOLO
    manifest = _read(destination / "manifest.json")
    selected, criteria = _select_visual_frames(manifest, count)
    if not selected:
        raise ValueError("No eligible non-training visual frames")
    model = YOLO(candidate["weights"])
    predictions = _predict(model, [row["image"] for row in selected])
    output = destination / "visual-check"
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for index, (row, detections) in enumerate(zip(selected, predictions)):
        image = cv2.imread(row["image"])
        if image is None:
            raise ValueError(f"Could not read visual frame: {row['image']}")
        panel = _draw_visual(image, detections,
                             f"R{row['round_num']}  {row['video_ms']/1000:.3f}s  det={len(detections)}")
        title = (f"R{row['round_num']}  {row['video_ms']/1000:.3f}s  non-training  "
                 f"sep={row['min_training_separation_ms']/1000:.1f}s  blind={row['min_blind_separation_ms']/1000:.1f}s")
        panel = cv2.copyMakeBorder(panel, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(13, 20, 28))
        cv2.putText(panel, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1, cv2.LINE_AA)
        filename = f"frame-{index+1:02d}-r{row['round_num']}.jpg"
        cv2.imwrite(str(frames_dir / filename), panel)
        cards.append({
            "index": index,
            "id": row["id"],
            "map_id": row["map_id"],
            "round_num": row["round_num"],
            "video_ms": row["video_ms"],
            "image": row["image"],
            "image_sha256": row["image_sha256"],
            "min_training_separation_ms": row["min_training_separation_ms"],
            "min_blind_separation_ms": row["min_blind_separation_ms"],
            "detections": len(detections),
            "high_confidence": sum(item["score"] >= 0.75 for item in detections),
            "page": str((frames_dir / filename).resolve()),
        })
    sheets = []
    for offset in range(0, len(cards), 4):
        group = cards[offset:offset + 4]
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
        "version": PROTOCOL,
        "purpose": "Interface and overlay usability inspection only; not independent local accuracy.",
        "accuracy_claim": False,
        "training_labels_created": False,
        "candidate_sha256": candidate["model_sha256"],
        "criteria": criteria,
        "map_counts": dict(Counter(card["map_id"] for card in cards)),
        "round_counts": dict(Counter(card["round_num"] for card in cards)),
        "frames": cards,
        "contact_sheets": sheets,
        "reviewed": False,
        "review_status": "pending",
        "reviewed_by": None,
        "reviewed_at": None,
        "review_notes": "",
    }
    store.atomic_json(output / "manifest.json", payload)
    links = ''.join(f'<li><a href="{Path(path).name}">{html.escape(Path(path).name)}</a></li>' for path in sheets)
    rows = ''.join(f'<tr><td>{html.escape(card["id"])}</td><td>R{card["round_num"]}</td>'
                   f'<td>{card["video_ms"]/1000:.3f}s</td><td>{card["detections"]}</td>'
                   f'<td>{card["high_confidence"]}</td></tr>' for card in cards)
    _atomic_text(output / "review.html",
                 '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width,initial-scale=1">'
                 '<title>Circle-center v2 visual check</title>'
                 '<style>body{background:#101923;color:#e7eef7;font:15px/1.6 system-ui;max-width:1200px;margin:auto;padding:24px}'
                 'a{color:#79dcca}img{max-width:100%;border:1px solid #2d4055}table{border-collapse:collapse;width:100%}'
                 'td,th{border-bottom:1px solid #2d4055;padding:4px;text-align:left}</style>'
                 '<h1>Circle-center v2 · 额外画面叠图检查</h1>'
                 f'<p>实际可用额外画面 {len(cards)} 张，仅用于界面与叠图检查；不产生人工参考，不计算准确率。</p>'
                 f'<ul>{links}</ul><table><tr><th>帧</th><th>回合</th><th>时间</th><th>检测</th><th>≥0.75</th></tr>{rows}</table>'
                 '</html>')
    return payload


def mark_visual_reviewed(destination: Path, notes: str,
                         reviewer: str = "codex-visual-inspection") -> dict:
    path = Path(destination) / "visual-check/manifest.json"
    payload = _read(path)
    if not payload:
        raise ValueError("Generate the visual check before marking it reviewed")
    if payload.get("accuracy_claim") is not False:
        raise ValueError("Visual check must remain an interface-only inspection")
    payload.update(reviewed=True, review_status="passed", reviewed_by=reviewer,
                   reviewed_at=_now(), review_notes=notes)
    store.atomic_json(path, payload)
    return payload


def _page_summary(root: Path) -> dict:
    from . import player_icon_rib_review as review
    return review.write_pages(root)


def _final_candidate(destination: Path, manifest: dict) -> dict:
    fold_id = FINAL_FOLD["id"]
    candidate_path = destination / "folds" / fold_id / "candidate-model.json"
    if not candidate_path.is_file():
        raise ValueError("The final all-27 model has not been trained")
    candidate = _read(candidate_path)
    if candidate.get("fold") != fold_id:
        raise ValueError("Final candidate fold mismatch")
    if candidate.get("selected_checkpoint") != "last.pt" or candidate.get("epochs_completed") != 30:
        raise ValueError("Final candidate is not the 30-epoch last checkpoint")
    if candidate.get("validation_used") is not False or candidate.get("best_checkpoint_used") is not False:
        raise ValueError("Final candidate used validation or a best checkpoint")
    if candidate.get("train_ids") != manifest["folds"][fold_id]["train_ids"]:
        raise ValueError("Final candidate did not train on all 27 frames")
    if candidate.get("initial_model", {}).get("sha256") != manifest["initial_copy"]["sha256"]:
        raise ValueError("Final candidate initial model mismatch")
    if _sha256(Path(candidate["weights"])) != candidate["model_sha256"]:
        raise ValueError("Final candidate weights changed")
    return candidate


def _gate_failure_reason(gate: dict) -> str:
    reasons = gate.get("failure_reasons") or []
    return "两折开发门槛未通过：" + ("；".join(reasons) if reasons else "未满足全部接入条件")


def apply(run: Path | str | None = None, output_root: Path = ROOT, root: Path = RIB_BATCH,
          do_visual_check: bool = True) -> dict:
    destination = resolve_run(run, output_root)
    verify_prepared(destination)
    manifest = _read(destination / "manifest.json")
    crossval_path = destination / "crossval/evaluation.json"
    crossval = _read(crossval_path)
    if not crossval:
        raise ValueError("Run the two-fold evaluation before apply")
    gate = crossval["gate"]
    active_path = Path(ACTIVE)
    previous = _read(active_path)
    if not gate.get("passed"):
        payload = {
            "version": "player-icon-finetune-1",
            "protocol": PROTOCOL,
            "status": "not_applied",
            "decided_at": _now(),
            "reason": _gate_failure_reason(gate),
            "gate": gate,
            "crossval_evaluation": str(crossval_path.resolve()),
            "note": "继续使用 RIB/圆环预填；未训练最终全量模型，未改变人工记录或 packet ID。",
        }
        store.atomic_json(active_path, payload)
        try:
            summary = _page_summary(root)
        except Exception:
            if previous:
                store.atomic_json(active_path, previous)
            else:
                active_path.unlink(missing_ok=True)
            raise
        payload["pages"] = summary.get("pages", [])
        store.atomic_json(destination / "activation.json", payload)
        return payload

    final_path = destination / "folds" / FINAL_FOLD["id"] / "candidate-model.json"
    if not final_path.is_file():
        train_fold(destination, FINAL_FOLD["id"], output_root)
    candidate = _final_candidate(destination, manifest)
    visual_path = destination / "visual-check/manifest.json"
    visual = _read(visual_path)
    if not visual or visual.get("candidate_sha256") != candidate["model_sha256"]:
        if do_visual_check:
            visual = visual_check(destination, candidate, 20)
        else:
            raise ValueError("A reviewed visual check is required before enabling assistance")
    if visual.get("reviewed") is not True or visual.get("accuracy_claim") is not False:
        raise ValueError("Visual check is not recorded as reviewed")
    proposals = _read(root / "proposals.json")
    ring = _read(root / "visual-assistance.json")
    if not proposals or not ring:
        raise ValueError("Review batch proposals or ring assistance is missing")
    rows = proposals.get("rows", [])
    for row in rows:
        if _sha256(Path(row["image_path"])) != row["image_sha256"]:
            raise ValueError("Review source pixels changed before model assistance")
    from ultralytics import YOLO
    model = YOLO(candidate["weights"])
    predictions = _predict(model, [row["image_path"] for row in rows])
    assistance = build_model_assistance(rows, ring, predictions, model_sha256=candidate["model_sha256"])
    assistance.update({
        "source": "circle_center_v2_final_all_27",
        "protocol": PROTOCOL,
        "dataset_digest": manifest["digest"],
        "final_model": {
            "weights": candidate["weights"],
            "sha256": candidate["model_sha256"],
            "epochs_completed": candidate["epochs_completed"],
            "selected_checkpoint": candidate["selected_checkpoint"],
            "training_frames": len(candidate["train_ids"]),
            "training_boxes": candidate["train_boxes"],
            "initial_sha256": candidate["initial_model"]["sha256"],
        },
        "gate": {key: gate.get(key) for key in (
            "aggregate_tp_not_decreased", "aggregate_fp_not_increased", "common_matches",
            "common_p95_increase_px", "median_improvement_fraction",
            "median_absolute_improvement_px", "improvement_clause", "passed", "failure_reasons")},
        "crossval_evaluation_sha256": _sha256(crossval_path),
        "batch_root": str(Path(root).resolve()),
        "selection_sha256": _sha256(Path(root) / "selection.json"),
        "proposals_sha256": _sha256(Path(root) / "proposals.json"),
        "ring_assistance_sha256": _sha256(Path(root) / "visual-assistance.json"),
        "source_inputs": {
            "snapshot_manifest_sha256": manifest["data"]["snapshot_manifest_sha256"],
            "human_reviews_sha256": manifest["data"]["human_reviews_sha256"],
            "external_model_sha256": manifest["models"]["old"]["weights_sha256"],
            "initial_model_sha256": manifest["models"]["initial"]["weights_sha256"],
            "mixed_v1_sha256_not_used": manifest["models"]["v1_mixed_candidate"]["weights_sha256"],
        },
        "created_at": _now(),
    })
    sidecar = destination / "model-assistance.json"
    store.atomic_json(sidecar, assistance)
    assistance_sha = _sha256(sidecar)
    active = {
        "version": "player-icon-finetune-1",
        "protocol": PROTOCOL,
        "status": "enabled",
        "run": str(destination.resolve()),
        "dataset_digest": manifest["digest"],
        "assistance_path": str(sidecar.resolve()),
        "assistance_sha256": assistance_sha,
        "model_sha256": candidate["model_sha256"],
        "evaluation_sha256": _sha256(crossval_path),
        "visual_review_sha256": _sha256(visual_path) if visual_path.is_file() else None,
        "applied_at": _now(),
        "revert_command": ".\\.venv-smoke\\Scripts\\python.exe -m src.vod_enrichment.player_icon_circle_v2 rollback",
    }
    store.atomic_json(active_path, active)
    try:
        summary = _page_summary(root)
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


def rollback(run: Path | str | None = None, output_root: Path = ROOT, root: Path = RIB_BATCH) -> dict:
    active_path = Path(ACTIVE)
    previous = _read(active_path, {}) or {}
    payload = {
        "version": "player-icon-finetune-1",
        "protocol": PROTOCOL,
        "status": "reverted",
        "reverted_at": _now(),
        "previous": previous,
        "note": "Restored ring-only assistance; human annotations and packet IDs were not modified.",
        "revert_command": ".\\.venv-smoke\\Scripts\\python.exe -m src.vod_enrichment.player_icon_circle_v2 rollback",
    }
    store.atomic_json(active_path, payload)
    try:
        summary = _page_summary(root)
    except Exception:
        if previous:
            store.atomic_json(active_path, previous)
        else:
            active_path.unlink(missing_ok=True)
        raise
    payload["pages"] = summary.get("pages", [])
    destination = None
    if run:
        try:
            destination = resolve_run(run, output_root)
        except ValueError:
            destination = None
    target = (destination / "rollback.json") if destination else (Path(output_root) / "rollback.json")
    store.atomic_json(target, payload)
    return payload


def _fmt(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _object_row(label, metrics):
    return (f"| {label} | {metrics['tp']} | {metrics['fp']} | {metrics['fn']} | "
            f"{_fmt(metrics['precision'])} | {_fmt(metrics['recall'])} | "
            f"{_fmt(metrics['median_center_error_px'])} | {_fmt(metrics['p95_center_error_px'])} | "
            f"{metrics['center_error_le_3px']} |")


def report(run: Path | str | None = None, output_root: Path = ROOT) -> dict:
    destination = resolve_run(run, output_root)
    manifest = _read(destination / "manifest.json")
    crossval = _read(destination / "crossval/evaluation.json")
    if not crossval:
        raise ValueError("Run the two-fold evaluation before writing the report")
    visual = _read(destination / "visual-check/manifest.json")
    activation = _read(destination / "activation.json") or _read(ACTIVE)
    gate = crossval["gate"]
    aggregate = crossval["aggregate"]
    lines = [
        "# 头像圆心微调 v2 · 两折开发评估与接入报告", "",
        f"- 协议：`{PROTOCOL}`",
        f"- 运行目录：`{destination}`",
        f"- 数据摘要：`{manifest['digest']}`",
        f"- 本地数据：{manifest['data']['frames']} 张 / {manifest['data']['boxes']} 框；"
        f"回合 {manifest['data']['rounds']}。",
        f"- 外部 54 类标签：未用于训练或评估。",
        f"- 初始化：`{manifest['models']['initial']['weights_sha256']}`（来源 `{manifest['models']['old']['weights_sha256']}`）。",
        f"- 混训 v1 权重：`{manifest['models']['v1_mixed_candidate']['weights_sha256']}`，"
        f"`used_for_crossval=False`（已看全部 27 张，禁止用于交叉评估）。",
        "",
        "## 结论", "",
        f"两折接入门槛：**{'通过' if gate['passed'] else '未通过'}**。",
    ]
    if gate["passed"]:
        lines.append("最终 27 张模型可作为附加中心建议启用；RIB/圆环预填、人工草稿和 packet ID 保持不变。")
    else:
        lines.append(f"{_gate_failure_reason(gate)}。继续使用现有 RIB/圆环预填，不训练最终全量模型。")
    lines += ["", "## 冻结配置", "",
              "- 30 轮，固定使用 `last.pt`；不使用 best、提前停止或留出回合选轮次。",
              "- `imgsz=640`、AdamW、`lr0=0.0005`、warmup 3 轮、余弦衰减、seed 42、确定性；GPU0、`workers=0`、`amp=False`、batch8（仅 OOM 回退 4/2）。",
              "- 禁用 mosaic、mixup、copy-paste、翻转、旋转、剪切、透视、颜色和随机缩放/平移增强；保留正常输入缩放。",
              "- 每张本地图只出现一次；取消 v1 的 20 次重复采样。",
              "- 训练时的验证数据加载与评分被关闭；留出标签只在训练结束后读取。",
              "", "## 输入与来源", ""]
    lines += ["| 输入 | SHA-256 |", "|---|---|"]
    for name, value in manifest.get("protected_hashes_before", {}).items():
        lines.append(f"| {name} | `{value.get('sha256') or 'absent'}` |")
    lines += ["", "### 每折来源", "", "| 折 | 训练/评估帧 | 初始模型 | 标签缓存 | 采用权重 |", "|---|---:|---|---|---|"]
    for fold_id in ("r2-train-r17-eval", "r17-train-r2-eval", "final-all-27"):
        fold = manifest["folds"][fold_id]
        candidate_path = destination / "folds" / fold_id / "candidate-model.json"
        candidate = _read(candidate_path) or {}
        cache = candidate.get("label_cache") or {}
        lines.append(f"| {fold_id} | {fold['train_images']} / {fold['eval_images']} | "
                     f"`{candidate.get('initial_model', {}).get('sha256', 'n/a')}` | "
                     f"`{cache.get('sha256') or 'n/a'}` | `{candidate.get('model_sha256', 'n/a')}` |")
    lines += ["", "## 两折结果", "",
              "匹配口径：置信度 0.25、跨类别 NMS IoU 0.5；按中心距离一对一匹配，优先最大匹配数，再最小化总距离；距离 ≤9 原生像素才计为 TP。",
              "", "| 折 | 训练 → 评估 | 帧/框 | 对象 | TP | FP | FN | P | R | 中位误差 | P95 | ≤3px |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fold_id, evaluation in crossval["folds"].items():
        fold = manifest["folds"][fold_id]
        lines.append(f"| {fold_id} | R{fold['train_round']} → R{fold['eval_round']} | "
                     f"{fold['eval_images']}/{fold['eval_boxes']} | old 54→1 | {evaluation['aggregate']['old']['tp']} | "
                     f"{evaluation['aggregate']['old']['fp']} | {evaluation['aggregate']['old']['fn']} | "
                     f"{_fmt(evaluation['aggregate']['old']['precision'])} | "
                     f"{_fmt(evaluation['aggregate']['old']['recall'])} | "
                     f"{_fmt(evaluation['aggregate']['old']['median_center_error_px'])} | "
                     f"{_fmt(evaluation['aggregate']['old']['p95_center_error_px'])} | "
                     f"{evaluation['aggregate']['old']['center_error_le_3px']} |")
        for object_name in ("baseline", "new"):
            metrics = evaluation["aggregate"][object_name]
            lines.append(f"| {fold_id} | R{fold['train_round']} → R{fold['eval_round']} | "
                         f"{fold['eval_images']}/{fold['eval_boxes']} | "
                         f"{'RIB+圆环' if object_name == 'baseline' else 'RIB+圆环+模型'} | "
                         f"{metrics['tp']} | {metrics['fp']} | {metrics['fn']} | {_fmt(metrics['precision'])} | "
                         f"{_fmt(metrics['recall'])} | {_fmt(metrics['median_center_error_px'])} | "
                         f"{_fmt(metrics['p95_center_error_px'])} | {metrics['center_error_le_3px']} |")
    lines += ["", "### 汇总", "",
              "| 对象 | TP | FP | FN | P | R | 中位误差 | P95 | ≤3px |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, key in (("原外部 54 类模型（合并）", "old"),
                       ("当前 RIB＋圆环预填", "baseline"),
                       ("RIB＋圆环＋新模型", "new")):
        lines.append(_object_row(label, aggregate[key]))
    common = aggregate["common"]
    lines += ["", f"共同匹配目标：{common['targets']} 个；共同目标中位误差 "
              f"{_fmt(common['baseline_median_px'])} → {_fmt(common['new_median_px'])}px；"
              f"P95 {_fmt(common['baseline_p95_px'])} → {_fmt(common['new_p95_px'])}px"
              f"（变化 {_fmt(common['p95_increase_px'])}px）。",
              f"新增匹配目标：{sum(len(frame['gained_targets']) for frame in crossval['per_frame'])} 个；"
              f"丢失匹配目标：{sum(len(frame['lost_targets']) for frame in crossval['per_frame'])} 个。",
              "", "## 接入门槛", "", "| 检查 | 值 | 结果 |", "|---|---:|---|"]
    checks = [
        ("汇总 TP 不减少", f"{aggregate['baseline']['tp']} → {aggregate['new']['tp']}", gate["aggregate_tp_not_decreased"]),
        ("汇总 FP 不增加", f"{aggregate['baseline']['fp']} → {aggregate['new']['fp']}", gate["aggregate_fp_not_increased"]),
        ("共同匹配 ≥30", gate["common_matches"], gate["common_at_least_30"]),
        ("共同匹配 P95 增加 ≤0.5px", _fmt(gate["common_p95_increase_px"]), gate["common_p95_within_0_5"]),
        ("TP 增加或中位误差达标", f"TP +{aggregate['extra_tp']}; 中位改善 {_fmt(common['median_improvement_fraction'], 4)} / {_fmt(common['median_absolute_improvement_px'])}px", gate["improvement_clause"]),
    ]
    for name, value, passed in checks:
        lines.append(f"| {name} | {value} | {'通过' if passed else '未通过'} |")
    for fold_id, fold_gate in gate["folds"].items():
        lines.append(f"| {fold_id} 额外 FP/FN ≤1 | {fold_gate['extra_fp']} / {fold_gate['extra_fn']} | "
                     f"{'通过' if fold_gate['passed'] else '未通过'} |")
    fold_improvements = []
    for fold_id, evaluation in crossval["folds"].items():
        common_fold = evaluation["aggregate"]["common"]
        fold_improvements.append(
            f"{fold_id}: 中位 {_fmt(common_fold['baseline_median_px'])}→{_fmt(common_fold['new_median_px'])}px，"
            f"改善 {_fmt((common_fold['median_improvement_fraction'] or 0) * 100, 2)}% / "
            f"{_fmt(common_fold['median_absolute_improvement_px'])}px，额外 FP/FN "
            f"{evaluation['aggregate']['extra_fp']}/{evaluation['aggregate']['extra_fn']}")
    lines += ["", "分折说明：" + "；".join(fold_improvements) + "。协议对汇总中位数要求 ≥10% 且 ≥0.25px，"
              "对每折只额外约束 FP/FN ≤1；因此单折未达中位数条件不直接否决汇总，但已在报告中保留。"]
    lines += ["", "## 逐帧对照", "",
              "| 帧 | 回合 | 目标 | 旧 TP/FP/FN | RIB+圆环 TP/FP/FN | 新 TP/FP/FN | 共同 | 中位 基线→新 | P95 变化 | 建议/采用/冲突/漏标 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for frame in crossval["per_frame"]:
        stats = frame["assistance_stats"]
        lines.append(f"| {frame['id']} | R{frame['round_num']} | {frame['targets']} | "
                     f"{frame['old']['tp']}/{frame['old']['fp']}/{frame['old']['fn']} | "
                     f"{frame['baseline']['tp']}/{frame['baseline']['fp']}/{frame['baseline']['fn']} | "
                     f"{frame['new']['tp']}/{frame['new']['fp']}/{frame['new']['fn']} | {frame['common_count']} | "
                     f"{_fmt(frame['common_baseline_median_px'])}→{_fmt(frame['common_new_median_px'])} | "
                     f"{_fmt(frame['common_new_p95_px'] - frame['common_baseline_p95_px'])} | "
                     f"{stats['model_suggestions']}/{stats['model_applied']}/{stats['conflicts']}/{stats['possible_missed']} |")
    if visual:
        lines += ["", "## 额外画面检查", "",
                  f"- 实际可用额外画面：{len(visual.get('frames', []))} 张；仅用于叠图与界面检查。",
                  f"- 回合分布：{visual.get('round_counts')}；地图：{visual.get('map_counts')}。",
                  f"- 排除：训练帧 ±2s、盲参考帧 ±2s、R13 封存、独立 holdout 272-m1；未跨地图补数。",
                  f"- 状态：{'已检查' if visual.get('reviewed') else '未检查'}；不据此计算准确率。"]
        if visual.get("review_notes"):
            lines.append(f"- 检查记录：{visual['review_notes']}")
        lines += [f"- [联系表 {index+1}]({Path(path).as_uri()})" for index, path in enumerate(visual.get("contact_sheets", []))]
    else:
        lines += ["", "## 额外画面检查", "", "- 未生成（仅在门槛通过并训练最终模型后执行）。"]
    lines += ["", "## 接入与回退", ""]
    if activation and activation.get("status") == "enabled":
        lines += ["- 状态：`enabled`。新模型仅提供中心候选；身份、生命状态和确认状态仍由人工填写。",
                  f"- 回退：`{activation.get('revert_command')}`"]
    elif activation and activation.get("status") == "not_applied":
        lines += ["- 状态：`not_applied`。继续使用 RIB/圆环预填。",
                  f"- 原因：{activation.get('reason')}"]
    else:
        lines += ["- 尚未执行 apply。"]
    if activation and activation.get("pages"):
        page = Path(activation["pages"][0]["page"])
        lines.append(f"- 标注页：[{page.name}]({page.as_uri()})")
    lines += ["", "## 数据边界", ""] + [f"- {item}" for item in LIMITATIONS]
    lines.append("- 最终 27 张模型的启用页覆盖其训练过的同一批 27 帧；页面上的提示是训练拟合演示，"
                 "不能当作独立准确率；接入门槛结论只来自两折留出预测。")
    integrity = {}
    for name, value in manifest.get("protected_hashes_before", {}).items():
        path = Path(value["path"])
        now = _sha256(path) if path.is_file() else None
        integrity[name] = {"before": value["sha256"], "now": now, "unchanged": now == value["sha256"]}
    lines += ["", "## 完整性", ""]
    for name, item in integrity.items():
        lines.append(f"- {name}: {'未变' if item['unchanged'] else '已变化'} · `{item['before']}`")
    lines += ["", "本报告不改变阶段 0 验收状态，也不进入阶段 1。"]
    text = "\n".join(lines) + "\n"
    (destination / "report.md").write_text(text, encoding="utf-8")
    body = html.escape(text)
    (destination / "report.html").write_text(
        "<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\">"
        "<title>头像圆心微调 v2 报告</title><style>body{background:#101923;color:#e7eef7;font:15px/1.65 system-ui;"
        "max-width:1200px;margin:auto;padding:24px;white-space:pre-wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere}"
        "a{color:#79dcca}</style><h1>头像圆心微调 v2 报告</h1><pre>" + body + "</pre></html>", encoding="utf-8")
    summary = {
        "version": PROTOCOL,
        "digest": manifest["digest"],
        "conclusion": crossval.get("conclusion"),
        "gate": gate,
        "aggregate": aggregate,
        "folds": crossval["folds"],
        "source_inputs": {name: value.get("sha256")
                          for name, value in manifest.get("protected_hashes_before", {}).items()},
        "fold_sources": {
            fold_id: {
                "train_ids": fold["train_ids"],
                "eval_ids": fold["eval_ids"],
                "train_images": fold["train_images"],
                "eval_images": fold["eval_images"],
                "weights": (_read(destination / "folds" / fold_id / "candidate-model.json") or {}).get("weights"),
                "weights_sha256": (_read(destination / "folds" / fold_id / "candidate-model.json") or {}).get("model_sha256"),
                "label_cache": (_read(destination / "folds" / fold_id / "candidate-model.json") or {}).get("label_cache"),
            }
            for fold_id, fold in manifest["folds"].items()
        },
        "visual_check": visual,
        "activation": activation,
        "protected_hashes": integrity,
        "protected_hashes_unchanged": all(item["unchanged"] for item in integrity.values()),
        "report_markdown": str((destination / "report.md").resolve()),
        "report_html": str((destination / "report.html").resolve()),
        "per_frame_csv": str((destination / "crossval/per-frame.csv").resolve()),
        "per_target_csv": str((destination / "crossval/per-target.csv").resolve()),
    }
    store.atomic_json(destination / "report.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Circle-center v2 local two-fold evaluation and assistance")
    parser.add_argument("command", choices=["prepare", "crossval", "train", "evaluate", "apply",
                                             "report", "rollback", "mark-visual"])
    parser.add_argument("--run", help="Prepared digest or run directory")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--fold", help="Fold id for train/evaluate")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--root", type=Path, default=RIB_BATCH, help="Review batch for apply/rollback")
    parser.add_argument("--no-visual-check", action="store_true")
    parser.add_argument("--notes", default="Inspected generated contact sheets and review page; interface-only check.")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(output_root=args.output_root)
    elif args.command == "crossval":
        result = crossval(args.run, args.output_root, args.force)
    elif args.command == "train":
        if not args.fold:
            parser.error("train requires --fold")
        result = train(args.run, args.fold, args.output_root, args.force)
    elif args.command == "evaluate":
        result = evaluate(args.run, args.fold, args.output_root)
    elif args.command == "apply":
        result = apply(args.run, args.output_root, args.root, not args.no_visual_check)
    elif args.command == "report":
        result = report(args.run, args.output_root)
    elif args.command == "mark-visual":
        result = mark_visual_reviewed(resolve_run(args.run, args.output_root), args.notes)
    else:
        result = rollback(args.run, args.output_root, args.root)
    if args.command in ("crossval", "evaluate") and isinstance(result, dict) and "aggregate" in result:
        compact = {
            "run": result.get("run"),
            "conclusion": result.get("conclusion", "passed" if result.get("gate", {}).get("passed") else "failed"),
            "gate": result.get("gate"),
            "aggregate": {key: result["aggregate"][key] for key in ("baseline", "new", "old", "common")
                          if key in result["aggregate"]},
            "folds": {key: {"gate": value.get("gate"),
                            "baseline": value.get("aggregate", {}).get("baseline"),
                            "new": value.get("aggregate", {}).get("new")}
                      for key, value in (result.get("folds") or {}).items()},
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
