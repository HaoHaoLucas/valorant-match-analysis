"""Refit the linear readability head of a frozen route-camera portrait package."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from .agent_identity_bundle_loader import compact_square_rgb128_v1


def training_crops(manifest_path):
    import torch

    rows = json.loads(manifest_path.read_bytes())
    groups = {"train": set(), "test": set()}
    pixels = {"train": set(), "test": set()}
    supervised = {}
    images, labels = [], []
    for row in rows:
        split = row["split"]
        if split not in groups or not row["series"]:
            raise ValueError("Each crop requires a known series and train/test split")
        groups[split].add(str(row["series"]))
        with Image.open(manifest_path.parent / row["path"]) as source:
            image = source.convert("RGB")
            if image.width != image.height:
                raise ValueError("Expected a native square crop")
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest != row["digest"]:
                raise ValueError("Native crop no longer matches its manifest")
            pixels[split].add(digest)
            if split != "train" or row["label"] is None:
                continue
            label = row["label"]
            if label not in (0, 1):
                raise ValueError("Expected 0, 1, or null for readability")
            if digest in supervised:
                if supervised[digest] != label:
                    raise ValueError("Conflicting readability labels for identical pixels")
                continue
            supervised[digest] = label
            standard = np.array(compact_square_rgb128_v1(image))
            images.append(torch.from_numpy(standard).permute(2, 0, 1))
            labels.append(label)
    if not groups["test"] or groups["train"] & groups["test"] or pixels["train"] & pixels["test"]:
        raise ValueError("A disjoint held-out series and crop set are required")
    if set(labels) != {0, 1}:
        raise ValueError("Training requires both readable and unreadable crops")
    return images, labels


def fit_readability(parent, manifest_path, output, *, device="cpu"):
    import torch
    from sklearn.linear_model import LogisticRegression

    images, labels = training_crops(manifest_path)
    extra = {"metadata.json": ""}
    model = torch.jit.load(str(parent), map_location=device, _extra_files=extra).eval()
    meta = json.loads(extra["metadata.json"])
    if meta["format"] != "route-camera-portraits-v1":
        raise ValueError("Unsupported portrait model")
    features = []
    with torch.inference_mode():
        for start in range(0, len(images), 64):
            batch = torch.stack(images[start:start + 64]).to(device).float() / 255
            features.append(model.agent.backbone((batch - model.mean) / model.std).cpu().numpy())
    estimator = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000)
    estimator.fit(np.concatenate(features), labels)
    head = model.agent.readability_head
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(estimator.coef_))
        head.bias.copy_(torch.from_numpy(estimator.intercept_))
    parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    # The agent digest identifies the upstream checkpoint containing the original head.
    # Record the overlay separately so readers can identify both components.
    meta["readability_refit"] = {
        "parent_portraits_sha256": parent_hash,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "train_crops": len(labels),
        "readable_crops": sum(labels),
        "estimator": "balanced logistic regression, C=0.05",
    }
    if output.resolve() == parent.resolve():
        raise ValueError("Specify a separate output for the experiment")
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        torch.jit.save(model, str(staging), _extra_files={"metadata.json": json.dumps(meta)})
        if os.name == "nt":
            # Windows rename fails if the destination already exists, including on exFAT.
            staging.rename(output)
        else:
            os.link(staging, output)
    finally:
        staging.unlink(missing_ok=True)
    return meta["readability_refit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(fit_readability(args.parent, args.manifest, args.output, device=args.device)))


if __name__ == "__main__":
    main()
