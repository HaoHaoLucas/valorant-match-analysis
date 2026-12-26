"""Detector input coordinates and class-dependent visual registration."""

import hashlib
import json
from math import pi

import numpy as np

from src.vod_enrichment.trajectory_upstream import detector_options

SCHEMA = "trajectory-visual-calibration-v1"
MAX_SHIFT = 0.15


def spatial_digest(profile):
    """Bind learned residuals to the geometry used to compute them."""
    geometry = {k: profile[k] for k in ("schema", "center_sha256", "maps")}
    data = json.dumps(geometry, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def features(names, agents, centers, scores):
    """Direct observations in crop fractions, before any map correction."""
    labels = np.asarray(agents)[:, None] == np.asarray(names)[None, :]
    confidence = np.clip(10 * (np.asarray(scores) - 0.9), -2, 2)
    phase = np.asarray(centers) * (2 * pi * detector_options()["imgsz"] / 8)
    return np.column_stack(
        [
            labels,
            confidence,
            np.sin(phase),
            np.cos(phase),
            np.sin(phase / 2),
            np.cos(phase / 2),
        ]
    )


def parameters(profile):
    visual = profile.get("visual")
    if not isinstance(visual, dict) or visual.get("schema") != SCHEMA:
        raise ValueError("Expected a visual calibration profile")
    names = visual.get("agents")
    if (
        visual.get("spatial_digest") != spatial_digest(profile)
        or visual.get("image_size") != detector_options()["imgsz"]
        or not isinstance(names, list)
        or not names
        or any(not isinstance(s, str) or not s for s in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Incompatible visual calibration profile")
    weights = np.asarray(visual.get("weights"))
    if (
        weights.shape != (len(names) + 9, 2)
        or weights.dtype.kind not in "fiu"
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Invalid visual calibration weights")
    return names, weights


def limit(values):
    length = np.linalg.norm(values, axis=1)
    return values * (MAX_SHIFT / np.maximum(MAX_SHIFT, length))[:, None]


def predict(model, agent, positions, confidence):
    names, weights = model
    if agent not in names:
        return np.zeros_like(positions, dtype=float)
    design = features(
        names, [agent] * len(positions), np.asarray(positions) / 100, confidence
    )
    offsets = design @ weights
    if not np.isfinite(offsets).all():
        raise ValueError("Non-finite visual offset")
    return limit(offsets)
