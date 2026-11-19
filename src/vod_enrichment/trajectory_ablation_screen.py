"""Screen solver interventions on frozen upstream evidence, one complete round per case."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from . import trajectory_routes as solver
from . import trajectory_route_native_motion as native
from . import trajectory_route_surface as surface
from .store import atomic_json
from .trajectory_ablation_metrics import compare
from .trajectory_reconstruction import read, sha
from .trajectory_route_export import select_round, measure

ARMS = (
    "baseline",
    "repeat",
    "no_flow",
    "no_gallery",
    "no_residual",
    "no_overlap",
    "no_surface",
    "no_native_seeds",
    "no_flow_no_gallery",
    "no_flow_no_residual",
)


def checked(spec):
    path = Path(spec["path"])
    if sha(path) != spec["sha256"]:
        raise ValueError(f"Frozen input changed: {path.name}")
    return read(path)


def replay(bundle, appearance, centers, events, flow, terrain, seeds, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown intervention {arm}")
    gallery = (
        appearance
        if arm not in ("no_gallery", "no_flow_no_gallery")
        else dict(appearance, frames=[])
    )
    with ExitStack() as stack:
        if arm == "no_overlap":
            stack.enter_context(patch.object(solver, "refine", lambda *args: None))
        return solver.recover(
            bundle,
            gallery,
            centers=None if arm in ("no_residual", "no_flow_no_residual") else centers,
            events=events,
            surface=None if arm == "no_surface" else terrain,
            flow=[]
            if arm in ("no_flow", "no_flow_no_gallery", "no_flow_no_residual")
            else flow,
            native_centers={} if arm == "no_native_seeds" else seeds,
        )


def screen(case_path, output, arms=ARMS):
    case = read(case_path)
    rid = case["round_uid"]
    bundle = select_round(checked(case["raw"]), rid)
    source = checked(case["config"])["sources"][bundle["map_uid"]]
    receipt = checked(case["receipt"])
    if (
        receipt["round_uid"] != rid
        or receipt["inputs"]["reconstruction_sha256"] != case["raw"]["sha256"]
        or receipt["inputs"]["config_sha256"] != case["config"]["sha256"]
    ):
        raise ValueError("Producer receipt belongs to another case")
    folder = Path(case["receipt"]["path"]).parent
    provenance = receipt["provenance"]

    def artifact(name, field):
        return checked(dict(path=folder / name, sha256=provenance[field]))

    gallery = artifact("appearance.json", "appearance_sha256")
    centers = artifact("team-centers.json", "team_centers_sha256")
    events = artifact("movement-events.json", "movements_sha256")
    flow = artifact("native-flow.json", "flow_sha256")
    corrections = {
        (c["video_ms"], c["player_uid"]): c
        for c in provenance["supplementary"].get("center_corrections", [])
    }
    for frame in bundle["frames"]:
        for state in frame["players"]:
            change = corrections.get((frame["video_ms"], state["player_uid"]))
            if change:
                if state.get("observation_ids") != [change["previous_id"]]:
                    raise ValueError("Correction does not match its seed")
                state.update(
                    position=change["position"],
                    observation_ids=[change["detection_id"]],
                )
    terrain = surface.load(source, bundle["frames"])
    if case["proposals"] is not None:
        rows = checked(case["proposals"])
        proposals = {(r["video_ms"], r["player_uid"]): r for r in rows}
        if len(proposals) != len(rows):
            raise ValueError("Duplicate native proposal")
        seeds = native.distinct_centers(bundle, source, proposals)
    else:
        seeds = {}
    baseline = None
    elapsed = {}
    output.mkdir(parents=True, exist_ok=True)
    for arm in dict.fromkeys(("baseline", *arms)):
        start = perf_counter()
        routes = replay(bundle, gallery, centers, events, flow, terrain, seeds, arm)
        elapsed[arm] = perf_counter() - start
        # Freeze predictions before opening position references.
        encoded = json.dumps(
            routes["frames"], allow_nan=False, separators=(",", ":")
        ).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        del encoded
        if baseline is None:
            baseline = routes
            baseline_digest = digest
        if arm == "repeat" and digest != baseline_digest:
            raise ValueError("Baseline A/A player states changed")
        refs = checked(case["references"])
        result = compare(baseline, routes, refs)
        result.update(
            round_uid=rid,
            stage="solver_before_killfeed_and_final_fusion",
            arm=arm,
            case_sha256=sha(case_path),
            solver_sha256=sha(Path(solver.__file__)),
            baseline_digest=baseline_digest,
            digest=digest,
            baseline_seconds=elapsed["baseline"],
            seconds=elapsed[arm],
            measurement=measure(routes),
            native_seed_count=len(seeds),
        )
        atomic_json(output / (arm + ".json"), result)
        print(
            rid,
            arm,
            result["counts"]["coordinates_changed"],
            round(elapsed[arm], 2),
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    screen(args.case, args.output, args.arms)


if __name__ == "__main__":
    main()
