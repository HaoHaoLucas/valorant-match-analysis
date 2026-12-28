"""Replay a captured V2 round without rerunning HUD, OCR or detector inference."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile

from .media_digest import media_sha256
from .trajectory_observer_paths import BASELINE_REQUIRED, BOUNDARY_STAGES, CROWD_STAGES, EXPERIMENTS, OPENING_STAGES, PRESETS, REACQUIRE_STAGES, RELINK_STAGES, expand_experiments
from .trajectory_pipeline import Options, audit_log, thaw
from .trajectory_reconstruction import map_image, read, sha
from .trajectory_v2 import minimap_players
from .trajectory_video_recovery import recover_with_reference, _write_round


def _observation_input(path, expected, context_digest, meta, initial):
    """Accept only the measured input of this capture, before any route repairs."""
    from .trajectory_observations import solver_input

    raw, feed, manifest = solver_input(path, expected)
    pins = dict(context=context_digest, initial=meta["raw_sha256"])
    if "native_manifest_sha256" in meta:
        pins["native"] = meta["native_manifest_sha256"]
    if (manifest["source_hashes"] != pins or manifest["round_uid"] != meta["round_uid"]
            or feed != meta["feed"]):
        raise ValueError("Observation archive and capture disagree")
    # JSON object keys become strings in thaw(), whereas solver_input restores PTS.
    original = dict(initial)
    if "spike_carrier_samples" in original:
        original["spike_carrier_samples"] = {
            float(k): v for k, v in original["spike_carrier_samples"].items()
        }
    if raw != original:
        raise ValueError("Observation archive differs from the original measurements")
    return raw


def replay(run, output, *, video=None, audit=True, verify_native=False, experiments=(),
           bare=False, capture_observations=None, observations=None, observations_sha256=None,
           capture_pixels=None, pixels=None, pixels_sha256=None):
    if bare and experiments:
        raise ValueError("Bare V2 cannot include observer experiments")
    if ((observations is None) != (observations_sha256 is None)
            or (capture_observations is not None and observations is not None)):
        raise ValueError("Choose capture_observations or supply both observations and its SHA-256")
    if ((pixels is None) != (pixels_sha256 is None)
            or (capture_pixels is not None and pixels is not None)):
        raise ValueError("Choose capture_pixels or supply both pixels and its SHA-256")
    run, output = Path(run), Path(output)
    destinations = [Path(p).resolve() for p in (output, capture_pixels, capture_observations)
                    if p is not None]
    if any(x == y or x in y.parents or y in x.parents
           for i, x in enumerate(destinations) for y in destinations[i + 1:]):
        raise ValueError("Specify separate destinations for the replay and archives")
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
    experiments = expand_experiments(() if bare else (experiments or captured), scope)
    if verify_native:
        from .trajectory_native_evidence import replay_native_evidence
        if replay_native_evidence(run / "native-evidence") != raw:
            raise ValueError("Native measurements disagree with frozen observations")
    source, pins = meta["source"], meta["pins"]
    # A missing overview silently disables surface-dependent comparisons.
    if (source.get("registration") or {}).get("overview_sha256") and map_image(source) is None:
        raise ValueError("Registered minimap artwork missing or changed in web/public/minimaps")
    path = Path(video or source["media_path"]).resolve()
    if media_sha256(path) != pins["media_sha256"]:
        raise ValueError("Original broadcast required for pixel-level repairs")
    source["media_path"] = str(path)
    if source.setdefault("media_sha256", pins["media_sha256"]) != pins["media_sha256"]:
        raise ValueError("Source video binding disagrees with captured media")
    if receipt["round_uid"] != meta["round_uid"] or any(receipt[k] != v for k, v in pins.items()):
        raise ValueError("Captured provenance disagrees with receipt")
    if capture_observations is not None:
        from .trajectory_observations import seal_capture

        observations = capture_observations
        observations_sha256 = seal_capture(run, observations, receipt["evidence_sha256"])
    if observations is not None:
        raw = _observation_input(observations, observations_sha256, receipt["evidence_sha256"], meta, raw)
    # JSON object keys are strings, but the live HUD reader uses native timestamps.
    bundle = {"spike_carrier_samples": {float(k): v for k, v in raw["spike_carrier_samples"].items()}}
    # Older captures contain an original V2 reference. A continuity output
    # must never be used as its own reference, even for explicit experiments.
    baseline = None
    if not captured and BASELINE_REQUIRED.intersection(experiments):
        baseline = read(run / "routes.json")
    pixel_context = nullcontext()
    if capture_pixels is not None or pixels is not None:
        from . import trajectory_replay_pixels

        if capture_pixels is not None:
            pixels = capture_pixels
            pixels_sha256 = trajectory_replay_pixels.capture(pixels, raw, source)
        pixel_context = trajectory_replay_pixels.use(pixels, pixels_sha256, raw, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "replay"
        stage.mkdir()
        with pixel_context as cache, audit_log(stage, raw, audit) as log:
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
        if cache is not None:
            check.update(pixels_sha256=pixels_sha256, native_patch_reads=cache.reads)
        if observations is not None:
            check["observations_sha256"] = observations_sha256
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
    observations = parser.add_mutually_exclusive_group()
    observations.add_argument("--capture-observations", type=Path, help="Seal the original observations")
    observations.add_argument("--observations", type=Path, help="Use a sealed archive of this capture")
    parser.add_argument("--observations-sha256", help="External SHA-256 required with --observations")
    pixels = parser.add_mutually_exclusive_group()
    pixels.add_argument("--capture-pixels", type=Path, help="Save registered pixels once, then solve from them")
    pixels.add_argument("--pixels", type=Path, help="Replay from a sealed native pixel archive")
    parser.add_argument("--pixels-sha256", help="External SHA-256 required with --pixels")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--bare", action="store_true", help="Run V2 with all optional observer switches off")
    policy.add_argument("--experiment", action="append", dest="experiments", default=[],
                        choices=sorted(EXPERIMENTS.union(PRESETS)))
    args = parser.parse_args()
    result = replay(**vars(args))
    print(json.dumps(result))
    if not result["identical"] and not (args.experiments or args.bare):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
