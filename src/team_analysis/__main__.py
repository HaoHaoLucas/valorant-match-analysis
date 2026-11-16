from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from team_analysis.build_facts import build


def main() -> None:
    parser = argparse.ArgumentParser(prog="team_analysis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-facts", help="Write rounds.parquet and positions.parquet")
    args = parser.parse_args()
    if args.cmd == "build-facts":
        summary = build()
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
