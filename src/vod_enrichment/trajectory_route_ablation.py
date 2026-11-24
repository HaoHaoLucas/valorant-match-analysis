"""Run one isolated intervention through the normal native route exporter.

Input JSON contains reconstruction, config and the keyword arguments accepted by
trajectory_route_export.run under options. The normal receipts still apply.
The evaluator consumes the two completed exports separately.
"""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import trajectory_route_export as export
from . import trajectory_route_native_fusion as fusion
from . import trajectory_route_native_motion as pixels
from .store import atomic_json
from .trajectory_reconstruction import read, sha


@contextmanager
def staged_output(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ablation-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        yield stage
        stage.rename(output)


@contextmanager
def intervention(disabled):
    """Only call in a dedicated process. Always restore the real implementations."""

    def no_correction(bundle, *args, **kwargs):
        return bundle, []

    def no_final(routes, source, proposed, surface):
        return dict(
            status="disabled_for_ablation",
            proposed_centers=len(proposed),
            applied={},
            centers=[],
        )

    recover = export.trajectory_routes.recover

    # Multiple changes to the solver arguments are composed in a single wrapper.
    def solver_variant(bundle, appearance, **kwargs):
        if "native_seeds" in disabled:
            kwargs.pop("native_centers", None)
        if "residual" in disabled:
            kwargs.pop("centers", None)
        if "gallery_matches" in disabled:
            appearance = dict(appearance, frames=[])
        return recover(bundle, appearance, **kwargs)

    points = {
        "centers": (
            export.trajectory_route_competing_centers,
            "resolve",
            no_correction,
        ),
        "flow": (export.trajectory_route_flow, "search", lambda *a: []),
        "overlap": (export.trajectory_routes, "refine", lambda *a: None),
        "occluded": (export.trajectory_route_occluded_portrait, "scan", lambda *a: []),
        "motion_curve": (
            export.trajectory_route_motion_curve,
            "apply",
            lambda *a: None,
        ),
        "overlay": (export.trajectory_route_overlay, "apply", lambda *a: None),
        "velocity": (export.trajectory_route_bridge_motion, "apply", lambda *a: []),
        "camera": (export.trajectory_route_camera_gap, "apply", lambda *a, **k: []),
        "pixel_motion": (pixels, "read_motion", lambda *a: {}),
        "final_fusion": (fusion, "place", no_final),
        "map_surface": (export.trajectory_route_surface, "load", lambda *a: None),
    }
    solver_args = {"native_seeds", "gallery_matches", "residual"}
    unknown = set(disabled) - points.keys() - solver_args - {"historical_prior"}
    if unknown:
        raise ValueError(f"Unknown ablation components: {sorted(unknown)}")
    with ExitStack() as stack:
        for name in sorted(set(disabled) & points.keys()):
            module, attr, fn = points[name]
            stack.enter_context(patch.object(module, attr, fn))
        if solver_args.intersection(disabled):
            stack.enter_context(
                patch.object(export.trajectory_routes, "recover", solver_variant)
            )
        yield


def run(case, output, disabled=()):
    manifest = read(case)
    options = dict(manifest.get("options", {}))
    if options.setdefault("pipeline", "legacy") != "legacy":
        raise ValueError("Legacy stage ablations require the legacy route pipeline")
    if "historical_prior" in disabled:
        options.pop("route_prior", None)
    # A cache of an already corrected image search cannot be used with a different seed.
    if "centers" in disabled:
        options.pop("cached", None)
        options.pop("cache_sha256", None)
    with staged_output(output) as stage:
        with intervention(disabled):
            receipt = export.run(
                manifest["reconstruction"], manifest["config"], stage, **options
            )
        atomic_json(
            stage / "ablation.json",
            dict(
                disabled=sorted(set(disabled)),
                case_sha256=sha(case),
                harness_sha256=sha(Path(__file__)),
                reference_labels_read=False,
            ),
        )
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable", nargs="*", default=[])
    args = parser.parse_args(argv)
    run(args.case, args.output, args.disable)


if __name__ == "__main__":
    main()
