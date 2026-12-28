"""Attach a pinned visibility head to detached observations for offline analysis."""

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from src.vod_enrichment import trajectory_observations as visual
from src.vod_enrichment.trajectory_pipeline import encode
from .visibility_audit import READABILITY, VISIBILITY


SCHEMA = "trajectory-visibility-v1"


def _header(observations_sha256, model_sha256):
    for digest in (observations_sha256, model_sha256):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Expected a SHA-256 digest")
    return dict(schema=SCHEMA, observations_sha256=observations_sha256, model_sha256=model_sha256)


def _probabilities(values, classes):
    if values is None:
        return None
    if (not isinstance(values, dict) or set(values) != set(classes.values())
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in values.values())
            or abs(sum(values.values()) - 1) > 1e-4):
        raise ValueError("Invalid auxiliary probabilities")
    return values


def _validated(detection, rows):
    row = next(rows, None)
    if (not isinstance(row, dict) or row.get("detection_id") != detection["detection_id"]
            or type(row.get("video_pts_ms")) not in (float, int)
            or row["video_pts_ms"] != detection["video_pts_ms"]):
        raise ValueError("Missing or misaligned auxiliary measurement")
    if set(row) != {"detection_id", "video_pts_ms", "visibility", "readability"}:
        raise ValueError("Expected visibility and readability measurements only")
    _probabilities(row["visibility"], VISIBILITY)
    _probabilities(row["readability"], READABILITY)
    return row


def _complete(rows):
    end = object()
    if next(rows, end) is not end:
        raise ValueError("Extra auxiliary measurement")


def seal(output, archive, observations_sha256, predictions, *, model_sha256):
    """Write one record per original detection, in order. Explicit nulls mean unavailable.

    The input head must be evaluated on the exact native crops for this archive.
    Retain the inference receipt and the returned digest outside the new file.
    """
    header = _header(observations_sha256, model_sha256)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = iter(predictions)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        path = Path(directory) / "visibility.gz"
        with path.open("xb") as dest, gzip.GzipFile(
                filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=2) as stream:
            stream.write(encode(header) + b"\n")
            for frame in visual.frames(archive, observations_sha256):
                for det in frame["detections"]:
                    stream.write(encode(_validated(det, rows)) + b"\n")
            _complete(rows)
        with path.open("rb") as source:
            pin = hashlib.file_digest(source, "sha256").hexdigest()
        if os.name == "nt":
            path.rename(output)
        else:
            output.hardlink_to(path)
    return pin


def frames(archive, observations_sha256, predictions, predictions_sha256):
    """Yield detached display rows. Original scores, geometry and solver input stay intact."""
    with Path(predictions).open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != predictions_sha256:
            raise ValueError("Auxiliary measurement digest mismatch")
        src.seek(0)
        with gzip.GzipFile(fileobj=src, mode="rb") as stream:
            header = json.loads(stream.readline())
            if header != _header(observations_sha256, header["model_sha256"]):
                raise ValueError("Auxiliary measurements belong to another observation archive")
            rows = (json.loads(line) for line in stream)
            for frame in visual.frames(archive, observations_sha256):
                for det in frame["detections"]:
                    row = _validated(det, rows)
                    values = row["visibility"]
                    best = None
                    if values:
                        rank = sorted(values, key=values.get, reverse=True)
                        if not math.isclose(values[rank[0]], values[rank[1]], abs_tol=1e-8):
                            best = rank[0]
                    det.update(visibility=best, visibility_probabilities=values,
                               auxiliary_readability_probabilities=row["readability"],
                               visibility_model_sha256=header["model_sha256"])
                yield frame
            _complete(rows)
