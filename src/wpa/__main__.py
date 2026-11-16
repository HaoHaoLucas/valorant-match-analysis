from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wpa.build import build


def main() -> None:
    parser = argparse.ArgumentParser(prog="wpa")
    sub = parser.add_subparsers(dest="cmd", required=True)
    build_p = sub.add_parser("build", help="Predict curves and write WPA fact parquet")
    build_p.add_argument("--model", default=None, help="Model id (default: serving enhanced)")
    args = parser.parse_args()
    if args.cmd == "build":
        summary = build(model_id=args.model)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
