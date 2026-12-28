"""Score one frozen set of detected portrait crops independently of player assignment.

Run python -m experiments.trajectory_corridor.portrait_audit labels.jsonl scores.jsonl model.json.
Use one time alignment per call. Each detection must have an explicit reference, including
unresolved reads with identity_weight=0. Both sides use the native BGR crop_sha256 and pts.
The model manifest specifies class_order, checkpoint_sha256 and identity_policy. Keep the
full unconditioned distribution, including non-player mass. Geometric proximity never
supplies a missing identity. The caller is responsible for independently verifying labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

from src.vod_enrichment.agent_names import agent_key


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _probability(value):
    if not _finite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite probability")
    return value


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def _index(rows):
    result = {}
    for row in rows:
        key = row["detection_id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("Expected one row per unique detection ID")
        if not _finite(row["pts"]) or row["pts"] < 0:
            raise ValueError("Expected native PTS")
        _digest(row["crop_sha256"])
        result[key] = row
    return result


def _target(label, classes):
    source, weight, uid = label["identity_source"], label["identity_weight"], label["identity_target"]
    if type(weight) is not int or weight not in (0, 1):
        raise ValueError("Expected a binary identity mask")
    if not weight:
        if source is not None or uid is not None or not label["ignore_reason"]:
            raise ValueError("Unresolved reads need a reason and no target or identity source")
        return None  # A raw RIB agent may still be present as position metadata.
    if (source not in ("review_agreement", "rib_isolated_weak")
            or not isinstance(uid, str) or not uid.strip() or label.get("ignore_reason")
            or label.get("player_uid", uid) != uid or label.get("negative_supervision")
            or label.get("readability") not in (None, "readable")
            or label.get("visibility") not in (None, "clear", "partial", "severe")):
        raise ValueError("Expected a verified, unmasked identity target")
    if source == "rib_isolated_weak" and (label["geometry"] != "isolated" or label.get("nearest_mismatch")):
        raise ValueError("Weak RIB supervision is restricted to isolated portraits")
    agent = agent_key(label["agent"])
    if agent not in classes or agent in ("unknown", "non_player"):
        raise ValueError("The identity target must have a supported agent class")
    return agent


def score_portraits(labels, predictions, *, class_order, checkpoint_sha256, identity_policy):
    """Join sealed scores with a complete, series-disjoint evaluation panel.

    Supply one label per detection. 'cohort' designates a partition such as fit,
    calibration or dev. The output contains unconditioned hero scores only. The
    evidence gate excludes background classes and does not bind a player.
    """
    checkpoint = _digest(checkpoint_sha256)
    if (not isinstance(class_order, (list, tuple)) or len(class_order) < 3
            or not all(isinstance(k, str) and k for k in class_order)
            or len({agent_key(k) for k in class_order}) != len(class_order)):
        raise ValueError("Expected unique agent classes for Top-3 scoring")
    classes = [agent_key(k) for k in class_order]
    if "non_player" not in classes:
        raise ValueError("Include non-player mass in the complete class distribution")
    score, margin, readable = (
        _probability(identity_policy[k]) for k in ("score_threshold", "margin_threshold", "readability_threshold")
    )
    refs, scores = _index(labels), _index(predictions)
    if not refs or refs.keys() != scores.keys():
        raise ValueError("Missing or extra predictions in the frozen panel")
    series, crops, rows = {}, {}, []
    if len({r.get("batch") for r in refs.values()}) != 1:
        raise ValueError("Score each time alignment separately")
    for key, label in refs.items():
        pred = scores[key]
        group, sid, digest = label["cohort"], label["series"], label["crop_sha256"]
        if not all(isinstance(v, str) and v for v in (group, sid, label["geometry"])):
            raise ValueError("Missing partition, series or geometry")
        if series.setdefault(sid, group) != group or crops.setdefault(digest, group) != group:
            raise ValueError("Series or identical crops shared across partitions")
        if (pred["checkpoint_sha256"] != checkpoint or pred["pts"] != label["pts"]
                or pred["crop_sha256"] != digest
                or any(pred.get(k) != label.get(k) for k in ("batch", "k"))):
            raise ValueError("Mismatched model, PTS or native crop")
        prob = pred["identity_probabilities"]
        if not isinstance(prob, dict) or set(prob) != set(class_order):
            raise ValueError("Incomplete class distribution")
        mass = {agent_key(k): _probability(prob[k]) for k in class_order}
        if abs(math.fsum(mass.values()) - 1) > 1e-5:
            raise ValueError("Expected unconditioned class probabilities summing to one")
        best = sorted(classes, key=mass.get, reverse=True)  # Fixed class order resolves ties.
        winner = best[0]
        confidence = mass[winner]
        readability = _probability(pred["readability_probability"])
        gate = (winner not in ("unknown", "non_player") and confidence >= score
                and confidence - mass[best[1]] >= margin and readability >= readable)
        target = _target(label, classes)
        rows.append(dict(
            detection_id=key, series=sid, cohort=group, geometry=label["geometry"],
            identity_source=label["identity_source"], target=target, top3_agents=best[:3],
            confidence=confidence, readability=readability, passed_gate=gate,
            top1=winner == target if target else None, top3=target in best[:3] if target else None,
            nll=-math.log(max(mass[target], 1e-12)) if target else None,
            brier=math.fsum((v - (k == target)) ** 2 for k, v in mass.items()) if target else None,
        ))
    return rows


def summarize(rows):
    """Summarize a single evidence tier. Never score a masked read as a wrong guess."""
    if len({(r["cohort"], r["identity_source"]) for r in rows}) > 1:
        raise ValueError("Report each partition and evidence source separately")
    known = [r for r in rows if r["target"] is not None]
    passed = [r for r in known if r["passed_gate"]]
    n = len(known)
    bins = defaultdict(list)
    for r in known:
        bins[min(9, int(10 * r["confidence"]))].append(r)
    reliability = []
    for index, subset in sorted(bins.items()):
        reliability.append(dict(
            bin_index=index, count=len(subset),
            accuracy=sum(r["top1"] for r in subset) / len(subset),
            confidence=math.fsum(r["confidence"] for r in subset) / len(subset),
        ))
    return dict(
        observations=len(rows), series=len({r["series"] for r in rows}), labelled=n,
        top1=sum(r["top1"] for r in known), top3=sum(r["top3"] for r in known),
        nll=math.fsum(r["nll"] for r in known) / n if n else None,
        brier=math.fsum(r["brier"] for r in known) / n if n else None,
        ece=math.fsum(abs(b["accuracy"] - b["confidence"]) * b["count"] for b in reliability) / n if n else None,
        reliability=reliability, gate_accepted=len(passed), gate_errors=sum(not r["top1"] for r in passed),
        unverified_gate_passes=sum(r["passed_gate"] and r["target"] is None for r in rows),
    )


def grouped_scores(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["identity_source"], row["geometry"]].append(row)
    return [dict(cohort=c, identity_source=s, geometry=g, **summarize(part))
            for (c, s, g), part in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("labels", "predictions", "model"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_bytes())

    def records(path):
        with path.open("rb") as stream:
            for line in stream:
                yield json.loads(line)

    rows = score_portraits(
        records(args.labels), records(args.predictions), class_order=model["class_order"],
        checkpoint_sha256=model["checkpoint_sha256"], identity_policy=model["identity_policy"],
    )
    print(json.dumps(grouped_scores(rows), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
