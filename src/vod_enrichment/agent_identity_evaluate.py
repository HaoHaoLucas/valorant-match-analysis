"""Fail-closed, series-clustered evaluation of frozen agent predictions.

No test-time fitting or threshold selection is performed here. Counts are always
reported alongside rates; undefined rates and missing evidence remain None.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

VERSION = "agent-identity-evaluation-1"
LAYERS = ("gt_crop", "detected_crop", "trajectory_segment")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_sha256(value):
    # Same serialization as training packages (artifact files may be pretty printed).
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _ratio(a, b):
    return a / b if b else None


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values and all(v is not None for v in values) else None


def _readable(row):
    return row.get("readability") == "readable" or row.get("readable") is True


def _verified(row):
    return row.get("review_state", row.get("review_status")) in ("human_verified", "external_reviewed")


def _metrics(rows, classes):
    # Positive recall denominator is every readable, verified known player;
    # rejection cannot improve recall. Accepted precision includes negative FPs.
    positives = [r for r in rows if r["eligible"] and r["readable"]]
    accepted = [r for r in rows if r["accepted"]]
    negatives = [r for r in rows if r["negative"]]
    per_class = {}
    for agent in classes:
        truth = [r for r in positives if r["agent"] == agent]
        predicted = [r for r in accepted if r["prediction"] == agent]
        correct = sum(r["prediction"] == agent for r in truth)
        reliable = sum(r["accepted"] and r["prediction"] == agent for r in truth)
        per_class[agent] = dict(count=len(truth), top1_recall=_ratio(correct, len(truth)),
            accepted_count=len(predicted), accepted_precision=_ratio(sum(r["correct"] for r in predicted), len(predicted)),
            reliable_coverage=_ratio(reliable, len(truth)),
            accepted_coverage=_ratio(sum(r["accepted"] for r in truth), len(truth)))
    correct_top1 = sum(r["prediction"] == r["agent"] for r in positives)
    return dict(count=len(rows), positive_count=len(positives), accepted_count=len(accepted),
        top1_accuracy=_ratio(correct_top1, len(positives)),
        macro_top1=_mean(v["top1_recall"] for v in per_class.values()),
        min_class_recall=min((v["top1_recall"] for v in per_class.values()), default=None)
            if all(v["top1_recall"] is not None for v in per_class.values()) else None,
        accepted_precision=_ratio(sum(r["correct"] for r in accepted), len(accepted)),
        reliable_coverage=_ratio(sum(r["accepted"] and r["prediction"] == r["agent"] for r in positives), len(positives)),
        macro_reliable_coverage=_mean(v["reliable_coverage"] for v in per_class.values()),
        accepted_coverage=_ratio(len(accepted), len(rows)),
        min_class_reliable_coverage=min((v["reliable_coverage"] for v in per_class.values()), default=None)
            if all(v["reliable_coverage"] is not None for v in per_class.values()) else None,
        negative_count=len(negatives), negative_false_accept_count=sum(r["accepted"] for r in negatives),
        negative_false_accept_rate=_ratio(sum(r["accepted"] for r in negatives), len(negatives)),
        unresolved_accepted_count=sum(r["accepted"] and not r["eligible"] and not r["negative"] for r in rows),
        per_class=per_class)


def grouped_bootstrap(rows, classes, *, seed=1729, replicates=1000):
    """Resample series, retaining all correlated frames within each drawn series."""
    keys = ("macro_top1", "accepted_precision", "reliable_coverage", "macro_reliable_coverage",
            "min_class_recall", "min_class_reliable_coverage", "negative_false_accept_rate")
    groups = defaultdict(list)
    for row in rows:
        if not row.get("series_id"):
            return dict(method="series_grouped_bootstrap", seed=seed, replicates=replicates,
                        series_count=None, intervals=None, reason="missing_series_id")
        groups[row["series_id"]].append(row)
    ids = sorted(groups)
    if len(ids) < 2 or replicates < 1:
        return dict(method="series_grouped_bootstrap", seed=seed, replicates=replicates,
                    series_count=len(ids), intervals=None, reason="need_two_series_and_replicates")
    rng = random.Random(seed)
    draws = {k: [] for k in keys}
    per_class_draws = {agent: {k: [] for k in ("top1_recall", "reliable_coverage", "accepted_precision")} for agent in classes}
    for _ in range(replicates):
        sample = [r for _ in ids for r in groups[rng.choice(ids)]]
        metrics = _metrics(sample, classes)
        for k in keys:
            if metrics[k] is not None:
                draws[k].append(metrics[k])
        for agent in classes:
            for k in per_class_draws[agent]:
                value = metrics["per_class"][agent][k]
                if value is not None:
                    per_class_draws[agent][k].append(value)
    def interval(values):
        # Do not silently condition on replicates omitting a class/denominator.
        if len(values) != replicates:
            return dict(low=None, high=None, valid_replicates=len(values))
        values = sorted(values)
        return dict(low=values[int(.025 * (len(values) - 1))],
                    high=values[math.ceil(.975 * (len(values) - 1))], valid_replicates=len(values))
    return dict(method="series_grouped_bootstrap", seed=seed, replicates=replicates,
        series_count=len(ids), intervals={k: interval(v) for k, v in draws.items()},
        per_class={a: {k: interval(v) for k, v in values.items()} for a, values in per_class_draws.items()},
        caveat="Percentile cluster intervals; few series and all-success samples can give degenerate intervals. Not a 99% guarantee.")


def _point_gate(metrics):
    targets = dict(macro_top1=.97, min_class_recall=.90, accepted_precision=.99,
                   macro_reliable_coverage=.85, min_class_reliable_coverage=.70)
    result = {k: None if metrics[k] is None else metrics[k] >= target for k, target in targets.items()}
    value = metrics["negative_false_accept_rate"]
    result["negative_false_accept_rate"] = None if value is None else value <= .01
    return result


def _ci_gate(ci):
    targets = dict(macro_top1=.97, min_class_recall=.90, accepted_precision=.99,
                   macro_reliable_coverage=.85, min_class_reliable_coverage=.70)
    result = {}
    for key, target in targets.items():
        low = (ci.get("intervals") or {}).get(key, {}).get("low")
        result[key] = None if low is None else low >= target
    high = (ci.get("intervals") or {}).get("negative_false_accept_rate", {}).get("high")
    result["negative_false_accept_rate"] = None if high is None else high <= .01
    return result


def evaluate(predictions, manifest, *, classes=None, split="independent_test", seed=1729, replicates=1000):
    if classes is None:
        from .agent_identity_data import MODEL_AGENTS
        classes = list(MODEL_AGENTS)
    classes = list(classes)
    if len(set(classes)) != len(classes) or not classes:
        raise ValueError("classes must be nonempty and unique")
    samples = manifest["samples"]
    by_id = {r["sample_id"]: r for r in samples}
    if len(by_id) != len(samples):
        raise ValueError("duplicate reference sample_id")
    items = predictions["predictions"] if isinstance(predictions, dict) else predictions
    predicted = {r["sample_id"]: r for r in items}
    if len(predicted) != len(items):
        raise ValueError("duplicate prediction sample_id")
    selected = [r for r in samples if r.get("split") == split]
    selected_ids = {r["sample_id"] for r in selected}
    if set(predicted) - selected_ids:
        raise ValueError("prediction outside requested reference partition")
    blockers = []
    missing = selected_ids - set(predicted)
    if missing:
        blockers.append(dict(reason="missing_predictions", count=len(missing)))
    rows = []
    for ref in selected:
        p = predicted.get(ref["sample_id"], {})
        prediction = p.get("predicted_agent")
        requested = p.get("accepted") is True
        # Invalid/unknown predictions fail closed, and attempted accepts remain
        # counted as false positives (cannot disappear from precision).
        eligible = _verified(ref) and ref.get("identity_eligible") is True and ref.get("agent") in classes and ref.get("is_player") is True
        negative = _verified(ref) and ref.get("is_player") is False
        accepted = requested
        if requested and prediction not in classes:
            blockers.append(dict(reason="unsupported_accepted_prediction", sample_id=ref["sample_id"]))
        rows.append(dict(sample_id=ref["sample_id"], agent=ref.get("agent"), prediction=prediction,
            accepted=accepted, correct=eligible and prediction == ref["agent"], eligible=eligible,
            negative=negative, readable=_readable(ref), series_id=ref.get("series_id"),
            layer=ref.get("evaluation_layer", "gt_crop"), readability=ref.get("readability", "unknown")))
    # Leakage audit is on the whole manifest, not just selected examples.
    for field in ("series_id", "source_family", "group_id", "parent_frame", "pixel_sha256", "source_image_sha256", "image_pixel_sha256"):
        partitions = defaultdict(set)
        for ref in samples:
            if ref.get(field):
                partitions[str(ref[field])].add(ref.get("split"))
        overlap = sorted(k for k, parts in partitions.items() if split in parts and len(parts) > 1)
        if overlap:
            blockers.append(dict(reason="partition_leakage", field=field, count=len(overlap)))
    for ref in selected:
        absent = [f for f in ("series_id", "source_family", "pixel_sha256", "image_sha256") if not ref.get(f)]
        if absent or not _verified(ref) or ref.get("prediction_seen") is not False or ref.get("previously_used") is not False or ref.get("augmentation"):
            blockers.append(dict(reason="ineligible_independent_reference", sample_id=ref["sample_id"], missing=absent))
    quotas = {}
    for agent in classes:
        test = [r for r in selected if r.get("agent") == agent and _verified(r) and _readable(r) and r.get("identity_eligible") is True and r.get("is_player") is True and not r.get("augmentation") and r.get("previously_used") is False and r.get("label_source") == "human_video" and r.get("prediction_seen") is False]
        val = [r for r in samples if r.get("split") == "validation" and r.get("agent") == agent and _verified(r) and _readable(r) and r.get("identity_eligible") is True and r.get("is_player") is True and not r.get("augmentation") and r.get("previously_used") is False and r.get("label_source") == "human_video"]
        series = {r["series_id"] for r in test if r.get("series_id")}
        nt = len({r.get("pixel_sha256") for r in test if r.get("pixel_sha256")})
        nv = len({r.get("pixel_sha256") for r in val if r.get("pixel_sha256") and r.get("series_id")})
        quotas[agent] = dict(test_count=nt, heldout_series=len(series), validation_count=nv,
                             met=nt >= 100 and len(series) >= 2 and nv >= 60)
    if len(classes) != 29:
        blockers.append(dict(reason="requires_all_29_classes"))
    if not all(q["met"] for q in quotas.values()):
        blockers.append(dict(reason="per_class_statistical_quota_not_met"))
    if split != "independent_test":
        blockers.append(dict(reason="development_or_validation_is_not_independent_test"))
    layers = {}
    for layer in LAYERS:
        subset = [r for r in rows if r["layer"] == layer]
        metrics = _metrics(subset, classes)
        ci = grouped_bootstrap(subset, classes, seed=seed, replicates=replicates)
        layers[layer] = dict(metrics=metrics, strata={s: _metrics([r for r in subset if r["readability"] == s], classes)
            for s in ("readable", "unreadable", "unknown")}, bootstrap=ci,
            point_estimate_gates=_point_gate(metrics), confidence_interval_gates=_ci_gate(ci))
    # An evaluator cannot authenticate isolation by trusting a prediction flag.
    blockers.append(dict(reason="independent_protocol_and_artifact_verification_required"))
    return dict(schema_version=VERSION, split=split, class_count=len(classes), layers=layers,
        statistical_readiness=quotas, blockers=blockers, formal_acceptance=None,
        interpretation="Crop, detector and trajectory layers are separate. Missing evidence is null. Frame counts do not establish independent trajectory capability.")


def freeze_predictions(path, receipt):
    """Exclusive receipt creation must precede loading references in evaluate CLI."""
    payload = dict(schema_version=VERSION, predictions_sha256=sha256(path))
    with Path(receipt).open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2)
    return payload


def calibrate_validation(predictions, manifest, *, classes=None, min_per_class=60):
    """Fit only validation: temperature NLL, then precision-constrained coverage.

    class_scores must be *uncalibrated* softmax probabilities. log(p)/T is
    equivalent to logits/T up to an additive constant; p/T is not equivalent.
    """
    if classes is None:
        from .agent_identity_data import MODEL_AGENTS
        classes = list(MODEL_AGENTS)
    names = list(classes) + ["non_player"]
    items = predictions["predictions"] if isinstance(predictions, dict) else predictions
    refs = {r["sample_id"]: r for r in manifest["samples"]}
    if len(refs) != len(manifest["samples"]) or len({p["sample_id"] for p in items}) != len(items):
        raise ValueError("duplicate calibration sample id")
    validation_ids = {r["sample_id"] for r in refs.values() if r.get("split") == "validation"}
    missing_predictions = validation_ids - {p["sample_id"] for p in items}
    if missing_predictions:
        raise ValueError("missing validation predictions; subset calibration is prohibited")
    rows, support, negatives = [], {a: 0 for a in classes}, 0
    seen_pixels = set()
    for p in items:
        ref = refs.get(p["sample_id"])
        if ref is None or ref.get("split") != "validation":
            raise ValueError("calibration accepts validation predictions only")
        if not _verified(ref):
            continue
        pixel = ref.get("pixel_sha256")
        if not pixel or pixel in seen_pixels:
            raise ValueError("missing or duplicate validation crop pixel hash")
        seen_pixels.add(pixel)
        negative = ref.get("is_player") is False
        eligible = ref.get("is_player") is True and ref.get("identity_eligible") is True and _readable(ref) and ref.get("agent") in classes
        if eligible:
            support[ref["agent"]] += 1
        if negative:
            negatives += 1
        scores = p.get("class_scores", {})
        if set(scores) != set(names) or not all(isinstance(scores[k], (int, float)) and math.isfinite(scores[k]) and 0 < scores[k] <= 1 for k in names) or abs(sum(scores.values()) - 1) > 1e-4:
            raise ValueError("calibration requires complete finite uncalibrated class probabilities")
        readability = p.get("readability")
        if not isinstance(readability, (int, float)) or not math.isfinite(readability) or not 0 <= readability <= 1:
            raise ValueError("invalid predicted readability probability")
        rows.append(dict(ref=ref, scores=scores, readable=readability, eligible=eligible, negative=negative))
    invalid = [a for a, count in support.items() if count < min_per_class]
    base = dict(schema_version="agent-identity-calibration-1", fitted_on="validation",
        class_support=support, negative_support=negatives, min_per_class=min_per_class,
        selection="precision>=0.99 then macro_correct_coverage then minimum_class_coverage; runtime compared across packages",
        status="no_valid_policy")
    if invalid or not negatives:
        return dict(base, reason="missing_class_or_negative_support", missing_classes=invalid)
    def probabilities(scores, temperature):
        logits = [math.log(scores[k]) / temperature for k in names]
        highest = max(logits)
        values = [math.exp(v - highest) for v in logits]
        total = sum(values)
        return dict(zip(names, (v / total for v in values)))
    temperatures = (.5, .75, 1., 1.5, 2., 3., 5.)
    losses = {}
    labelled = [r for r in rows if r["eligible"] or r["negative"]]
    for temperature in temperatures:
        losses[str(temperature)] = sum(-math.log(max(1e-300, probabilities(r["scores"], temperature)["non_player" if r["negative"] else r["ref"]["agent"]])) for r in labelled) / len(labelled)
    temperature = min(temperatures, key=lambda t: (losses[str(t)], t))
    best, candidates = None, []
    for threshold in (.5, .6, .7, .8, .9, .95, .97, .98, .99):
        accepted, correct, by_class = 0, 0, {a: 0 for a in classes}
        for row in rows:
            scores = probabilities(row["scores"], temperature)
            agent = max(classes, key=lambda a: scores[a])
            accept = scores[agent] >= threshold and scores["non_player"] <= .5 and row["readable"] >= .5
            accepted += accept
            good = accept and row["eligible"] and agent == row["ref"]["agent"]
            correct += good
            if good:
                by_class[agent] += 1
        precision = _ratio(correct, accepted)
        coverage = [by_class[a] / support[a] for a in classes]
        candidate = dict(min_confidence=threshold, accepted_precision=precision,
            macro_reliable_coverage=sum(coverage) / len(coverage), min_class_reliable_coverage=min(coverage), accepted_count=accepted)
        candidates.append(candidate)
        if precision is not None and precision >= .99:
            key = (candidate["macro_reliable_coverage"], candidate["min_class_reliable_coverage"], -threshold)
            if best is None or key > best[0]:
                best = key, candidate
    if best is None:
        return dict(base, reason="no_threshold_meets_precision", temperature=temperature, temperature_nll=losses, candidates=candidates)
    result = dict(base, temperature=temperature, temperature_nll=losses, min_confidence=best[1]["min_confidence"],
        max_non_player=.5, min_readability=.5, validation_selection_metrics=best[1], candidates=candidates)
    result["status"] = "calibrated"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--predictions", required=True)
    freeze.add_argument("--receipt", required=True)
    readiness = sub.add_parser("readiness", help="Audit real references without inventing predictions or accuracy")
    readiness.add_argument("--manifest", required=True)
    readiness.add_argument("--output", required=True)
    calibrate = sub.add_parser("calibrate", help="Fit temperature and rejection threshold using validation only")
    for name in ("predictions", "metadata", "manifest", "model", "output"):
        calibrate.add_argument("--" + name, required=True)
    run = sub.add_parser("evaluate")
    for name in ("predictions", "receipt", "manifest", "model", "classes", "policy", "output"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--metadata", help="Training predict freeze.json companion for list predictions")
    run.add_argument("--split", default="independent_test")
    run.add_argument("--seed", type=int, default=1729)
    run.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        freeze_predictions(args.predictions, args.receipt)
        return
    if args.command == "readiness":
        from .agent_identity_data import audit_manifest
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        report = dict(schema_version=VERSION, manifest_sha256=sha256(args.manifest),
            data_audit=audit_manifest(manifest, formal=True),
            measured_accuracy=None, formal_acceptance=None,
            layer_readiness={layer: dict(verified_samples=sum(_verified(r) and r.get("evaluation_layer", "gt_crop") == layer for r in manifest["samples"]),
                independent_protocol_verified=False) for layer in LAYERS},
            blockers=["No frozen predictions evaluated", "Independent protocol and three evaluation layers require verification"],
            interpretation="Pending public labels are candidates; no measured precision or coverage is available.")
        with Path(args.output).open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        return
    if args.command == "calibrate":
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
        if metadata.get("split") != "validation" or metadata.get("model_sha256") != sha256(args.model) or metadata.get("manifest_sha256") != sha256(args.manifest) or metadata.get("predictions_sha256") != sha256(args.predictions):
            raise ValueError("calibration input split or artifact hash mismatch")
        # Inputs must come from an uncalibrated package; do not refit already
        # temperature-scaled scores while calling them raw logits.
        uncalibrated = dict(status="uncalibrated", temperature=1., fitted_on=None)
        if metadata.get("calibration_sha256") != object_sha256(uncalibrated):
            raise ValueError("calibration needs uncalibrated probabilities")
        predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        from .agent_identity_data import audit_manifest
        audit = audit_manifest(manifest)
        if audit["errors"]:
            raise ValueError("calibration manifest invalid: " + str(audit["errors"]))
        policy = calibrate_validation(predictions, manifest)
        policy.update(manifest_sha256=sha256(args.manifest), model_sha256=sha256(args.model),
            validation_predictions_sha256=sha256(args.predictions))
        with Path(args.output).open("x", encoding="utf-8") as out:
            json.dump(policy, out, indent=2, allow_nan=False)
        return
    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    if receipt.get("predictions_sha256") != sha256(args.predictions):
        raise ValueError("frozen predictions digest mismatch")
    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8")) if args.metadata else (predictions.get("metadata", {}) if isinstance(predictions, dict) else {})
    if args.metadata and metadata.get("predictions_sha256") != sha256(args.predictions):
        raise ValueError("prediction metadata digest mismatch")
    classes_artifact = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    classes_value = classes_artifact.get("classes") if isinstance(classes_artifact, dict) else classes_artifact
    policy_artifact = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    policy_value = policy_artifact.get("calibration", policy_artifact)
    hashes = dict(manifest_sha256=sha256(args.manifest), model_sha256=sha256(args.model),
        classes_sha256=object_sha256(classes_value), calibration_sha256=object_sha256(policy_value))
    mismatched = [key for key, value in hashes.items() if metadata.get(key) != value]
    if isinstance(classes_artifact, dict):
        if metadata.get("package_sha256") != sha256(args.classes):
            mismatched.append("package_sha256")
        if metadata.get("preprocessing_sha256") != object_sha256(classes_artifact.get("preprocessing")):
            mismatched.append("preprocessing_sha256")
    if mismatched:
        raise ValueError("prediction artifact hash mismatch: " + ", ".join(mismatched))
    # First reference read occurs only after frozen prediction and artifact checks.
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = evaluate(predictions, manifest, split=args.split, seed=args.seed, replicates=args.bootstrap)
    from .agent_identity_data import MODEL_AGENTS, audit_manifest
    if classes_value != list(MODEL_AGENTS) + ["non_player"]:
        raise ValueError("class artifact must contain ordered 29 agents and non_player")
    report["data_audit"] = audit_manifest(manifest, formal=True)
    report["artifact_hashes"] = dict(hashes, predictions_sha256=sha256(args.predictions))
    report["freeze_receipt_verified"] = True
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
