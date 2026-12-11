"""Trace one player at a native PTS through a recorded round, optionally around a reviewed pixel."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from .trajectory_native_evidence import iter_native_batches
from .trajectory_pipeline import thaw
from .trajectory_reconstruction import read, sha


def _before_nms(batch, index, xy, roi):
    """Map the centre of the square/letterboxed detector input back into the registered crop."""
    height, width = batch["input_hw"]
    w, h = roi[2:]
    scale = min(height / h, width / w)
    left = round((width - round(w * scale)) / 2 - .1)
    top = round((height - round(h * scale)) / 2 - .1)
    preds = batch["pre_nms"][index]
    xs = (preds[0] - left) / scale
    ys = (preds[1] - top) / scale
    near = np.flatnonzero(np.hypot(xs - xy[0], ys - xy[1]) <= 4.)
    confidence = preds[4:].max(axis=0)
    return dict(within_4px=len(near), above_threshold=int((confidence[near] > batch["detector_policy"]["conf"]).sum()),
                best_score=float(confidence[near].max()) if len(near) else None)


def explain(run, uid, video_ms, *, xy=None, capture=None):
    run = Path(run)
    source = Path(capture) if capture is not None else run
    receipt = read(run / "receipt.json")
    pin = read(source / "receipt.json")["evidence_sha256"]
    if source != run and read(run / "comparison.json")["source_evidence_sha256"] != pin:
        raise ValueError("Replay and initial observations belong to different captures")
    decisions = run / "decisions.jsonl.gz"
    if (not receipt.get("decisions_sha256") or sha(decisions) != receipt["decisions_sha256"]
            or sha(run / "routes.json") != receipt["routes_sha256"]):
        raise ValueError("Missing or modified trace or routes")
    raw, context = thaw(source / "evidence", pin)
    if uid not in {p["player_uid"] for p in raw["roster"]}:
        raise ValueError("Unknown player")
    exact = [f["video_ms"] for f in raw["frames"] if abs(f["video_ms"] - video_ms) < 1e-6]
    if len(exact) != 1:
        raise ValueError("Expected exact native PTS")
    video_ms, = exact
    if xy is not None and not all(math.isfinite(x) for x in xy):
        raise ValueError("Invalid review coordinates")
    # State deltas refer to exact slots, never hold through an unreviewed frame.
    changes = []
    ids = set()
    with gzip.open(decisions, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["kind"] == "state" and row["video_ms"] == video_ms
                    and row["player"]["player_uid"] == uid):
                changes.append(row)
                for key in ("observation_ids", "support_ids", "identity_support_ids"):
                    ids.update(row["player"].get(key, ()))
    if not changes:
        raise ValueError("No captured state at this timestamp")
    sample = next((o for o in raw["observations"] if o["video_ms"] == video_ms), None)
    nearby, before = [], None
    if xy is not None and sample and sample["view_valid"] and not sample.get("cut"):
        native = source / "native-evidence"
        if read(native / "manifest.json")["raw_sha256"] != context["raw_sha256"]:
            raise ValueError("Measurements belong to a different round")
        for batch in iter_native_batches(native):
            index = next((i for i, o in enumerate(batch["observations"]) if o["video_ms"] == video_ms), None)
            if index is None:
                continue
            before = _before_nms(batch, index, xy, sample["roi_px"])
            for d in sample["detections"]:
                if math.dist(xy, d["center_px"]) <= 4:
                    ids.add(d["detection_id"])
                    nearby.append(d["detection_id"])
            break
    if before is None:
        location = "not_reviewed_or_not_sampled"
    elif nearby:
        location = "retained_center"
    elif before["above_threshold"]:
        location = "candidate_not_retained"
    else:
        location = "no_above_threshold_center"
    tracks = []
    with gzip.open(decisions, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "assignment" and ids.intersection(row["ids"]):
                if uid == row["owner"]:
                    verdict = "selected"
                elif uid in row["utilities"]:
                    verdict = "not_selected"
                else:
                    verdict = row["rejected"][uid]
                tracks.append(dict(row, verdict=verdict))
    detections = [dict(d, video_ms=o["video_ms"]) for o in raw["observations"]
                  for d in o["detections"] if d["detection_id"] in ids]
    return dict(uid=uid, video_ms=video_ms, location=location, before_nms=before, nearby_ids=nearby,
                detections=detections, tracks=tracks, changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("uid")
    parser.add_argument("video_ms", type=float)
    parser.add_argument("--xy", type=float, nargs=2)
    parser.add_argument("--capture", type=Path)
    print(json.dumps(explain(**vars(parser.parse_args())), ensure_ascii=False))


if __name__ == "__main__":
    main()
