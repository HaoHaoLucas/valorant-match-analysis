import argparse
from pathlib import Path
from .build import build
from .store import data_root

parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest="command", required=True)
cmd = sub.add_parser("build")
cmd.add_argument("--data-root", type=Path, default=data_root())
cmd.add_argument("--out", type=Path)
args = parser.parse_args()
print(build(args.data_root, args.out))
