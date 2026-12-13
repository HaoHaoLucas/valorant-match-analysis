"""Replay older post-detection native captures, or evaluate final proposals on frozen routes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_gap_regions import propose_gap_regions
from src.vod_enrichment.trajectory_local_overlap import resolve_local_overlaps
from src.vod_enrichment.trajectory_pipeline import Options
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_video_recovery import recover_positions


def canonical_digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def initial(folder):
    context = json.loads((folder / "context.json").read_bytes())
    payload = gzip.decompress((folder / "raw.json.gz").read_bytes())
    if hashlib.sha256(payload).hexdigest() != context.pop("initial_sha256"):
        raise ValueError("Changed checkpoint")
    context["bundle"] = {"spike_carrier_samples": {float(k): v for k, v in context.pop("spike").items()}}
    if context["scope"] is not None:
        context["scope"] = set(context["scope"])
    options = Options(**{k: context.pop(k) for k in Options.__dataclass_fields__})
    return json.loads(payload), context, options


def run(folder, output, baseline=None, experiments=()):
    raw, context, options = initial(folder)
    key = folder.name
    if raw["frames"][0]["round_uid"] != key:
        raise ValueError("Checkpoint round mismatch")
    if baseline is None:
        routes, events, receipt = recover_positions(raw, options=options, experiments=experiments, **context)
        result = dict(frames=len(routes["frames"]),
                      events=canonical_digest(events), raw=canonical_digest(raw))
        if experiments:
            result["experiments"] = receipt["experiments"]
            result["temporal_history"] = receipt.get("temporal_solve_history", [])
            result["decisions"] = receipt["alternative_decisions"]
    else:
        if experiments:
            raise ValueError("Final proposal comparison cannot replay solver interventions")
        routes = json.loads(gzip.decompress((baseline / (key + ".routes.json.gz")).read_bytes()))
        if [f["video_ms"] for f in raw["frames"]] != [f["video_ms"] for f in routes["frames"]] or (
                routes["frames"][0]["round_uid"] != key or routes["roster"] != raw["roster"]):
            raise ValueError("Unpaired routes and observations")
        surface = load(context["source"], raw["frames"])
        result = Decisions(routes, None).alternatives({
            "overlap": resolve_local_overlaps(raw, routes, surface=surface),
            "regions": propose_gap_regions(raw, routes, surface=surface),
        })
    result["routes"] = canonical_digest(routes)
    with (output / (key + ".routes.json.gz")).open("xb") as f:
        f.write(gzip.compress(json.dumps(routes, separators=(",", ":")).encode(), compresslevel=1, mtime=0))
    with (output / (key + ".json")).open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--final-only", type=Path)
    parser.add_argument("--experiment", action="append", default=[], choices=("temporal", "regions", "overlap"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    keys = args.keys or sorted(p.parent.name for p in args.inputs.glob("*/raw.json.gz"))
    if not keys:
        parser.error("No frozen rounds found")
    for name in keys:
        print(name, run(args.inputs / name, args.output, args.final_only, args.experiment), flush=True)
