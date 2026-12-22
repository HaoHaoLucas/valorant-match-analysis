"""Replay a captured V2 round without rerunning HUD, OCR or detector inference."""
import argparse
import json
from pathlib import Path
import tempfile

from .media_digest import media_sha256
from .trajectory_observer_paths import BASELINE_REQUIRED, BOUNDARY_STAGES, CROWD_STAGES, EXPERIMENTS, OPENING_STAGES, PRESETS, REACQUIRE_STAGES, RELINK_STAGES, expand_experiments
from .trajectory_pipeline import Options, audit_log, thaw
from .trajectory_reconstruction import read, sha
from .trajectory_v2 import minimap_players
from .trajectory_video_recovery import recover_with_reference, _write_round


def replay(run, output, *, video=None, audit=True, verify_native=False, experiments=()):
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError(output)
    receipt = read(run / "receipt.json")
    if not receipt.get("evidence_sha256") or sha(run / "routes.json") != receipt["routes_sha256"]:
        raise ValueError("A captured round and its original route receipt are required")
    raw, meta = thaw(run / "evidence", receipt["evidence_sha256"])
    scope = minimap_players(raw)
    captured = meta.get("observer_experiments", [])
    if captured and captured != sorted(PRESETS["observer-continuity"]):
        raise ValueError("Unsupported captured observer policy")
    experiments = expand_experiments(experiments or captured, scope)
    if verify_native:
        from .trajectory_native_evidence import replay_native_evidence
        if replay_native_evidence(run / "native-evidence") != raw:
            raise ValueError("Native measurements disagree with frozen observations")
    source, pins = meta["source"], meta["pins"]
    path = Path(video or source["media_path"]).resolve()
    if media_sha256(path) != pins["media_sha256"]:
        raise ValueError("Original broadcast required for pixel-level repairs")
    source["media_path"] = str(path)
    if source.setdefault("media_sha256", pins["media_sha256"]) != pins["media_sha256"]:
        raise ValueError("Source video binding disagrees with captured media")
    if receipt["round_uid"] != meta["round_uid"] or any(receipt[k] != v for k, v in pins.items()):
        raise ValueError("Captured provenance disagrees with receipt")
    # JSON object keys are strings, but the live HUD reader uses native timestamps.
    bundle = {"spike_carrier_samples": {float(k): v for k, v in raw["spike_carrier_samples"].items()}}
    # Older captures contain an original V2 reference. A continuity output
    # must never be used as its own reference, even for explicit experiments.
    baseline = None
    if not captured and BASELINE_REQUIRED.intersection(experiments):
        baseline = read(run / "routes.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "replay"
        stage.mkdir()
        with audit_log(stage, raw, audit) as log:
            routes, events, result = recover_with_reference(
                raw, source=source, scope=scope, colors=meta["colors"],
                feed=meta["feed"], returns=meta["returns"], bundle=bundle,
                options=Options(**meta["options"]), pins=pins, audit=log, experiments=experiments, baseline=baseline,
            )
        _write_round(stage, raw, routes, source, meta["feed"], events, result)
        check = dict(experiments=sorted(set(experiments)), source_evidence_sha256=receipt["evidence_sha256"],
                     expected_routes_sha256=receipt["routes_sha256"],
                     routes_sha256=result["routes_sha256"],
                     identical=result["routes_sha256"] == receipt["routes_sha256"])
        for field in ("static_marks", "decoy_reviews", "disputed_death_locations", "continuity", "sustained", "reacquisition", "overlap_recovery", "overlap_chain", "hidden_teammate", "anchor_recovery",
                      "yoru_tracks", "candidate_paths", "companion_gaps",
                      *(stage.replace("-", "_") for stage in RELINK_STAGES + OPENING_STAGES + CROWD_STAGES + REACQUIRE_STAGES + BOUNDARY_STAGES)):
            if field in result:
                check[field] = result[field]
        (stage / "comparison.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
        stage.rename(output)
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--audit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-native", action="store_true")
    parser.add_argument("--experiment", action="append", dest="experiments", default=[],
                        choices=sorted(EXPERIMENTS.union(PRESETS)))
    args = parser.parse_args()
    result = replay(**vars(args))
    print(json.dumps(result))
    if not result["identical"] and not args.experiments:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
