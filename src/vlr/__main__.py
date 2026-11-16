from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vlr.fetch import run_fetch
from vlr.store import DEFAULT_DB, connect, init_db


def main() -> None:
    parser = argparse.ArgumentParser(prog="vlr")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prepare_p = sub.add_parser("prepare-api", help="Apply additive serving indexes and enable WAL")
    prepare_p.add_argument("--db", type=Path, default=DEFAULT_DB)

    fetch_p = sub.add_parser("fetch", help="Discover and store 2026 VCT match stats from vlr.gg")
    fetch_p.add_argument("--db", type=Path, default=DEFAULT_DB)
    fetch_p.add_argument("--delay", type=float, default=1.0, help="Base delay between requests (seconds)")
    fetch_p.add_argument("--refresh", action="store_true", help="Re-download and rewrite stored matches")
    fetch_p.add_argument("--limit", type=int, default=None, help="Stop after N newly stored matches")
    fetch_p.add_argument(
        "--match-id",
        type=int,
        action="append",
        dest="match_ids",
        help="Only process these vlr match ids (repeatable)",
    )

    args = parser.parse_args()
    if args.cmd == "prepare-api":
        if not args.db.exists():
            parser.error(f"database does not exist: {args.db}")
        conn = connect(args.db)
        try:
            init_db(conn)
            conn.execute("ANALYZE")
            conn.commit()
            conn.execute("PRAGMA optimize")
            print(json.dumps({"database": str(args.db), "journal_mode": conn.execute(
                "PRAGMA journal_mode").fetchone()[0], "indexes_ready": True}))
        finally:
            conn.close()
    if args.cmd == "fetch":
        summary = run_fetch(
            db_path=args.db,
            delay_s=args.delay,
            refresh=args.refresh,
            limit=args.limit,
            match_ids=args.match_ids,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
