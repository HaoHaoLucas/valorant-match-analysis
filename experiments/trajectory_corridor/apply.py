"""Export a separate candidate from a frozen V2 capture. No RIB inputs."""

import argparse
from pathlib import Path
import json
import tempfile

from src.vod_enrichment.trajectory_pipeline import thaw
from src.vod_enrichment.trajectory_reconstruction import sha
from src.vod_enrichment.trajectory_route_export import write_viewer
from .repair import repair


def export(run, output, *, revised=False, discontinuities=False):
    if output.exists():
        raise FileExistsError(output)
    receipt = json.loads((run / "receipt.json").read_bytes())
    route = run / "routes.json"
    if receipt.get("pipeline") != "v2" or sha(route) != receipt.get("routes_sha256"):
        raise ValueError("Expected unmodified V2 output")
    raw, meta = thaw(run / "evidence", receipt["evidence_sha256"])
    raw["visual_relocations"] = meta["returns"]
    data = route.read_bytes()
    candidate = json.loads(data)
    if (
        receipt["round_uid"] != meta["round_uid"]
        or candidate["provenance"]["upstream"] != raw["provenance"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
    ):
        raise ValueError("Inconsistent capture")
    if revised:
        from .revised import refine

        audit = repair(raw, candidate)
        audit.extend(
            refine(
                raw,
                candidate,
                meta["source"],
                base=json.loads(data),
                shared=audit,
                detectors=True,
            )
        )
    else:
        audit = repair(raw, candidate, source=meta["source"])
    if discontinuities:
        from .discontinuity import repair_discontinuities

        audit.extend(repair_discontinuities(raw, candidate, meta["source"]))
    n = sum(a["status"] == "applied" for a in audit)
    pin = dict(
        base_sha256=receipt["routes_sha256"],
        evidence_sha256=receipt["evidence_sha256"],
        method="motion" if revised else "visual_team_corridor",
        windows=n,
    )
    if discontinuities:
        pin["discontinuities"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        if n:
            candidate["provenance"]["experimental_repair"] = pin.copy()
            write_viewer(
                stage / "comparison.html", json.loads(data), candidate, meta["source"]
            )
            data = json.dumps(
                candidate, separators=(",", ":"), allow_nan=False
            ).encode()
        (stage / "routes.json").write_bytes(data)
        pin["candidate_sha256"] = sha(stage / "routes.json")
        (stage / "audit.json").write_text(
            json.dumps(dict(pin=pin, windows=audit), indent=2), encoding="utf-8"
        )
        stage.rename(output)
    return pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--revised",
        action="store_true",
        help="Use the experimental motion and detector checks.",
    )
    parser.add_argument(
        "--discontinuities",
        action="store_true",
        help="Check unsupported motion across abrupt visual relocations.",
    )
    print(json.dumps(export(**vars(parser.parse_args()))))
