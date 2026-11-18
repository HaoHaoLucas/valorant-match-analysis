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


def training_crops(manifest_path, *, retain_bindings=False):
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
            retain = retain_bindings and row.get("retain") is True
            if split != "train" or (row["label"] is None and not retain):
                continue
            label = row["label"]
            if retain and label is not None:
                raise ValueError("Binding retention requires an unlabeled training crop")
            if not retain and label not in (0, 1):
                raise ValueError("Expected 0, 1, or null for readability")
            if digest in supervised:
                index = supervised[digest]
                if labels[index] is None:
                    labels[index] = label
                elif label is not None and labels[index] != label:
                    raise ValueError("Conflicting readability labels for identical pixels")
                continue
            supervised[digest] = len(labels)
            standard = np.array(compact_square_rgb128_v1(image))
            images.append(torch.from_numpy(standard).permute(2, 0, 1))
            labels.append(label)
    if not groups["test"] or groups["train"] & groups["test"] or pixels["train"] & pixels["test"]:
        raise ValueError("A disjoint held-out series and crop set are required")
    if not {0, 1}.issubset(labels):
        raise ValueError("Training requires both readable and unreadable crops")
    return images, labels


def retention_fit(features, labels, weight, bias):
    """Penalize parameter changes and violations of the training logit margins.

    A null target here denotes an explicitly retained binding. Only those
    already accepted at probability 0.80 contribute a one-sided penalty.
    Reviewed positive and negative targets take precedence over retention.
    """
    from scipy.optimize import minimize

    data = np.column_stack((features, np.ones(len(features))))
    parent = np.append(weight, bias)
    old = data @ parent
    labels = np.array([np.nan if label is None else label for label in labels])
    retain = np.isnan(labels) & (old >= np.log(4.0))
    positive = labels == 1
    negative = labels == 0
    sign = np.where(negative, -1.0, 1.0)
    target = np.where(negative, 2.0, 5.5)
    target[retain] = np.clip(old[retain], 4.5, 7.0)
    importance = 3.0 * positive + negative + retain

    def objective(delta):
        deficit = np.maximum(0, target - sign * (old + data @ delta))
        penalty = importance * deficit
        return (np.dot(delta, delta) + 0.5 * np.dot(penalty, deficit),
                2 * delta - data.T @ (sign * penalty))

    fit = minimize(objective, np.zeros_like(parent), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000})
    if not fit.success:
        raise RuntimeError(f"Readability optimization failed: {fit.message}")
    result = parent + fit.x
    return result[:-1][None, :], result[-1:], int(retain.sum())


def fit_readability(parent, manifest_path, output, *, device="cpu", retain_bindings=False):
    import torch

    images, labels = training_crops(manifest_path, retain_bindings=retain_bindings)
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
    features = np.concatenate(features)
    head = model.agent.readability_head
    if retain_bindings:
        coef, intercept, retained = retention_fit(
            features, labels, head.weight.detach().cpu().numpy(), head.bias.detach().cpu().numpy())
        method = "parent-anchored squared hinge with binding retention"
    else:
        from sklearn.linear_model import LogisticRegression

        estimator = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000)
        estimator.fit(features, labels)
        coef, intercept = estimator.coef_, estimator.intercept_
        method, retained = "balanced logistic regression, C=0.05", 0
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(coef))
        head.bias.copy_(torch.from_numpy(intercept))
    parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    # The agent digest identifies the upstream checkpoint containing the original head.
    # Record the overlay separately so readers can identify both components.
    meta["readability_refit"] = {
        "parent_portraits_sha256": parent_hash,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "train_crops": labels.count(0) + labels.count(1) + retained,
        "readable_crops": labels.count(1),
        "binding_retention_crops": retained,
        "estimator": method,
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
    parser.add_argument("--retain-bindings", action="store_true",
                        help="Fit around the parent head using unlabeled crops explicitly marked retain=true")
    args = parser.parse_args()
    print(json.dumps(fit_readability(args.parent, args.manifest, args.output,
                                     device=args.device, retain_bindings=args.retain_bindings)))


if __name__ == "__main__":
    main()
