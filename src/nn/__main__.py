"""CLI: sequence CV + one-layer fusion. Does not rebuild split_manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="nn")
    parser.add_argument(
        "--stage",
        choices=["sequence", "fusion", "all", "residual"],
        default="all",
        help="sequence trains TCN/GRU OOF; fusion fits logit fusion; residual is tree-logit residual",
    )
    parser.add_argument("--force", action="store_true", help="retrain even if tcn/gru parquet exists")
    parser.add_argument("--tcn-only", action="store_true")
    parser.add_argument("--force-tcn", action="store_true", help="train residual TCN even if L0 mean is not negative")
    args = parser.parse_args()
    from nn.pipeline import run_fusion, run_phase45, run_residual, run_sequence_models, load_sequence_frame

    kinds = ("set_tcn",) if args.tcn_only else ("set_tcn", "set_gru")
    if args.stage == "residual":
        payload = run_residual(force=args.force, force_tcn=args.force_tcn)
    elif args.stage == "all":
        payload = run_phase45(force=args.force, kinds=kinds)
    elif args.stage == "sequence":
        train, _locked = load_sequence_frame()
        payload = run_sequence_models(train, kinds=kinds, force=args.force)
    else:
        train, _locked = load_sequence_frame()
        payload = run_fusion(train)
    clean = {k: v for k, v in payload.items() if not str(k).startswith("_")}
    print(json.dumps(clean, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
