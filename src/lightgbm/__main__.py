from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="lightgbm")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-dataset", help="Filter illegal rounds, write audit + snapshots.parquet")
    write_m = sub.add_parser(
        "write-manifest",
        help="Write date-atomic split_manifest.json from parquet/catalog without training",
    )
    write_m.add_argument("--rebuild", action="store_true")
    sub.add_parser("train", help="Train baselines and LightGBM win-probability models")
    sub.add_parser("evaluate", help="Calibration, SHAP, round curves")
    sub.add_parser(
        "slice-report",
        help="Nested VCT slice scores for a candidate and reference OOF model",
    )
    args, rest = parser.parse_known_args()
    if args.cmd == "build-dataset":
        from lightgbm.build_dataset import build

        stats = build()
        print(
            json.dumps(
                {
                    "dropped_rounds": stats["dropped_rounds"],
                    "usable_rounds": stats["usable_rounds"],
                    "timeExpired": stats["win_type_counts"].get("timeExpired"),
                    "playerstates_11": stats["playerstates_11"],
                    "long_freeze_rounds": stats["long_freeze_rounds"],
                    "rows": stats["snapshot_rows"],
                    "audit": "exports/winprob/lightgbm/audit.md",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.cmd == "write-manifest":
        from lightgbm.map_meta import write_split_manifest

        payload = write_split_manifest(rebuild=args.rebuild)
        n = len(payload.get("series") or [])
        n_dev = sum(1 for s in payload["series"] if s.get("role") == "development")
        print(
            json.dumps(
                {
                    "cutoff_date": payload["cutoff_date"],
                    "n_folds": payload["n_folds"],
                    "n_series": n,
                    "n_series_dev": n_dev,
                    "path": "exports/winprob/lightgbm/split_manifest.json",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.cmd == "train":
        import runpy

        sys.argv = [str(Path(__file__).with_name("train.py")), *rest]
        runpy.run_path(str(Path(__file__).with_name("train.py")), run_name="__main__")
    elif args.cmd == "evaluate":
        import runpy

        runpy.run_path(str(Path(__file__).with_name("evaluate.py")), run_name="__main__")
    elif args.cmd == "slice-report":
        from lightgbm.slice_report import main as slice_report_main

        sys.argv = [str(Path(__file__).with_name("slice_report.py")), *rest]
        slice_report_main()


if __name__ == "__main__":
    main()
