"""Score locked observer tracks only after verifying the video and both replay streams.

The clock receipt is written before binding snapshots. Neither decision uses
positions. Re-running in the same directory must reproduce both receipts.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import orjson

from experiments.trajectory_attribution.validation import reference_samples
from src.vod_enrichment.trajectory_clock import FrameIndex
from .adaptive import _load
from .countdown_audit import _bind, _reference, freeze_clocks
from .evidence_io import publish
from .expanded import expire, retained, sha
from .matched_archive import check_timeline, frozen_candidate, matched, summarize
from .paired import _cells
from .reference_rows import bind_snapshots, scoring_round
from .archive_contract import verify_predictions
from .route_audit import _stats, native_audit, stress
from .series_effects import analyze


def _save(path, content):
    return publish(path, content, resume=True)


def freeze_rows(references, freeze, clocks, output, *, links=None):
    """Pin independent row choices without loading any trajectory or coordinate."""
    config = freeze.read_bytes()
    pins = orjson.loads(config)
    payload = clocks.read_bytes()
    timing = orjson.loads(payload)
    raw = links.read_bytes() if links else None
    if (
        not pins
        or timing["freeze"] != sha(config)
        or pins.keys() != timing["rounds"].keys()
        or timing["links_sha256"] != (sha(raw) if raw is not None else None)
    ):
        raise ValueError("Mismatched clock or round receipt")
    mapping = orjson.loads(raw) if raw is not None else {}
    indices, records, claims, sources = {}, {}, set(), {}
    for key, pin in pins.items():
        mid, suffix = key.split("-r")
        number = int(suffix)
        row = timing["rounds"][key]
        check = row["check"]
        if (
            check["media_sha256"] != pin["media"]
            or check["round_uid"] != key
            or sources.setdefault(mid, pin["replay"]) != pin["replay"]
        ):
            raise ValueError("Changed source of " + key)
        if mid not in indices:
            rep, _ = _reference(references, key, pin)
            rows = rep["rounds"]
            order, _ = _bind(
                key, rows, SimpleNamespace(media_sha256=pin["media"]), mapping
            )
            indices[mid] = order, bind_snapshots(rows, order)
            del rep, rows
        order, bindings = indices[mid]
        expected = (
            order.video_round(number)
            if order.shift is not None and number in order.usable
            else None
        )
        if (row["round_shift"], row["video_round"]) != (order.shift, expected):
            raise ValueError("Changed video round " + key)
        if (
            mid in mapping
            and expected is not None
            and mapping[mid]["video_rounds"].get(key) != expected
        ):
            raise ValueError("Missing video round receipt " + key)
        binding = bindings[number]
        if binding.snapshot_row is not None:
            claim = mid, binding.snapshot_row
            if claim in claims:
                raise ValueError("Duplicate snapshot stream")
            claims.add(claim)
        records[key] = binding
    receipt = dict(
        freeze=sha(config),
        clocks=sha(payload),
        rounds={k: asdict(v) for k, v in records.items()},
    )
    _save(output, orjson.dumps(receipt))
    return records


def _compare(samples, base, trial, sync):
    before = _cells(samples, FrameIndex(base["frames"]), sync, 0)
    after = (
        before
        if trial is base
        else _cells(samples, FrameIndex(trial["frames"]), sync, 0)
    )
    return {
        name: matched({"verified": (a, b)})
        for name, a, b in zip(("early", "main"), before, after, strict=True)
    }


def _score_panel(samples, original, trial, sync, source):
    """Keep visual timer estimates out of both kill-anchored phases."""
    if sync and source not in {"feed", "countdown"}:
        raise ValueError("Unknown clock source")
    feed = sync if source == "feed" else None
    timer = sync if source == "countdown" else None
    common = _compare(samples, original, trial, feed)
    bounded = samples
    if timer:
        bounded = [row for row in samples if timer["first"] <= row[1] <= timer["last"]]
        extra = _compare(bounded, original, trial, timer)["main"]["verified"]
    else:
        extra = matched({"countdown": ([], [])})["countdown"]
    common["supplement"] = {"countdown": extra}
    comparisons, distances = stress(bounded, original, trial, sync)
    if timer:
        comparisons = {
            f"countdown/{label.split('/')[1]}": counts
            for label, counts in comparisons.items()
        }
        distances = {"countdown": distances.get("anchored", [])}
    arms = dict(verified=dict(sync=feed), countdown=dict(sync=timer))
    return common, arms, comparisons, distances


def _baseline(folder, selection, protocol, expected_code):
    """Bind a second replay to the exact same inputs before reading any labels."""
    if folder is None:
        if expected_code is not None:
            raise ValueError("Baseline code requires baseline predictions")
        return None, None
    payload = (folder / "predictions.json").read_bytes()
    protocol_id, info = verify_predictions(
        folder, selection, payload, expected_code=expected_code
    )
    if info["selection"] != protocol["selection"]:
        raise ValueError("Prediction inputs differ between replays")
    return orjson.loads(payload), dict(
        freeze=sha(payload),
        protocol=protocol_id,
        prediction_code=info["code"],
        selection=info["selection"],
        experiments=info["experiments"],
        same_libraries=info["libraries"] == protocol["libraries"],
    )


def _pair(key, captured, predictions, pin, baseline, old_pins):
    """Always resolve unchanged outputs against the original captured route."""
    trial = frozen_candidate(predictions, key, pin, captured)
    check_timeline(key, captured, trial)
    if old_pins is None:
        return captured, trial
    previous = old_pins[key]
    if previous != dict(pin, candidate=previous["candidate"]):
        raise ValueError("Different replay inputs for " + key)
    before = (
        trial
        if previous["candidate"] == pin["candidate"]
        else frozen_candidate(baseline, key, previous, captured)
    )
    check_timeline(key, captured, before)
    return before, trial


def run(
    archive,
    capture,
    references,
    timers,
    predictions,
    output,
    *,
    scoreboards,
    selection,
    links=None,
    expected_code=None,
    baseline_predictions=None,
    expected_baseline_code=None,
    event_precision=False,
):
    freeze = predictions / "predictions.json"
    config = freeze.read_bytes()
    protocol_id, protocol = verify_predictions(
        predictions, selection, config, expected_code=expected_code
    )
    pins = orjson.loads(config)
    old_pins, old_info = _baseline(
        baseline_predictions, selection, protocol, expected_baseline_code
    )
    output.mkdir(exist_ok=True, parents=True)
    clocks = output / "clocks.json"
    with TemporaryDirectory(dir=output) as work:
        temp = Path(work) / "clocks.json"
        freeze_clocks(
            archive,
            capture,
            references,
            timers,
            freeze,
            None,
            temp,
            links=links,
            scoreboards=scoreboards,
            event_precision=event_precision,
        )
        clock_digest = _save(clocks, temp.read_bytes())
    rows = output / "reference_rows.json"
    bindings = freeze_rows(references, freeze, clocks, rows, links=links)
    data = clocks.read_bytes()
    if sha(data) != clock_digest or freeze.read_bytes() != config:
        raise ValueError("Inputs changed during verification")
    timing = orjson.loads(data)
    coverage, native, reasons = Counter(), Counter(), Counter()
    stress_counts, errors = defaultdict(Counter), defaultdict(list)
    records, groups, audits = {}, defaultdict(list), {}
    for key, pin in pins.items():
        item = timing["rounds"][key]
        decision = item["decision"]
        binding = bindings[key]
        original, _, _, raw = _load(archive, capture, key, pin)
        del raw
        original, trial = _pair(
            key, original, predictions, pin, baseline_predictions, old_pins
        )
        record = native_audit(original, trial)
        native.update(record["counts"])
        for route in (original,) if original is trial else (original, trial):
            expire(route, retained(route))
        samples = []
        if binding.snapshot_row is not None:
            rep, _ = _reference(references, key, pin)
            rnd = scoring_round(rep["rounds"], binding)
            samples = list(reference_samples(rep, rnd))
            del rep, rnd
        sync = decision["sync"] if binding.snapshot_row is not None else None
        common, arms, comparisons, distances = _score_panel(
            samples, original, trial, sync, decision["source"]
        )
        count = sum(
            common[phase]["verified"]["counts"]["eligible"]
            for phase in ("early", "main")
        )
        supplement = common["supplement"]["countdown"]["counts"]["eligible"]
        coverage.update(
            rounds=1,
            raw_snapshots=binding.raw_snapshots,
            selected_snapshots=binding.selected_snapshots,
            raw_duplicates=binding.duplicates,
            verified_ordinals=int(timing["scoreboards"][key]["status"] == "verified"),
            accepted_clocks=int(bool(decision["sync"])),
            verified_references=int(binding.snapshot_row is not None),
            scored_rounds=int(count > 0),
            snapshots=len(samples),
            paired_snapshots=count,
            countdown_rounds=int(supplement > 0),
            countdown_snapshots=supplement,
        )
        reasons[binding.reason] += 1
        for label, counts in comparisons.items():
            stress_counts[label].update(counts)
        for phase, pairs in distances.items():
            errors[phase].extend(pairs)
        audits[key] = dict(record, stress=comparisons)
        records[key] = dict(
            media_sha256=pin["media"],
            common=common,
            coverage=arms,
            reference=asdict(binding),
            eligible_snapshots=len(samples),
            video_round=item["video_round"],
            clock=decision,
        )
        groups[key.split("-")[0]].append(records[key])
    totals = dict(
        freeze=sha(config),
        selection=protocol["selection"],
        protocol=protocol_id,
        prediction_code=protocol["code"],
        clocks=clock_digest,
        references=sha(rows.read_bytes()),
        rounds=records,
        summary=summarize(records.values()),
        series={k: summarize(v) for k, v in groups.items()},
        coverage=coverage,
        reasons=reasons,
        challenge=timing["challenge"],
    )
    if old_info is not None:
        if (
            sha((baseline_predictions / "predictions.json").read_bytes())
            != old_info["freeze"]
        ):
            raise ValueError("Baseline changed during comparison")
        totals["baseline"] = old_info
    if (
        freeze.read_bytes() != config
        or sha(selection.read_bytes()) != protocol["selection"]
    ):
        raise ValueError("Predictions or selection changed during comparison")
    score_digest = _save(output / "scores.json", orjson.dumps(totals))
    effect = analyze(totals)
    _save(
        output / "effects.json", orjson.dumps(dict(effect, score_sha256=score_digest))
    )
    audit = dict(
        freeze=sha(config),
        score_sha256=score_digest,
        native=native,
        stress=stress_counts,
        errors={k: _stats(v) for k, v in errors.items()},
        rounds=audits,
    )
    _save(output / "audit.json", orjson.dumps(audit))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "capture", "references", "timers", "predictions", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--expected-code")
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        help="Verified replay of the same selection to use as the before arm",
    )
    parser.add_argument("--expected-baseline-code")
    parser.add_argument("--links", type=Path)
    parser.add_argument("--scoreboards", type=Path, required=True)
    parser.add_argument(
        "--event-precision",
        action="store_true",
        help="Record an independent HUD offset for replay events",
    )
    result = run(**vars(parser.parse_args()))
    print(orjson.dumps(result["coverage"]).decode())
