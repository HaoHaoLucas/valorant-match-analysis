"""Repeatable HTTP load smoke test for the read-only player API (stdlib only).

Run against a dedicated API process, never against an unapproved remote service.
This measures this machine and dataset; it is not a production capacity guarantee.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen


def percentile(values: list[float], p: float) -> float:
    return round(sorted(values)[max(0, math.ceil(len(values) * p) - 1)], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--cold", action="store_true", help="Skip prewarming; include diverse event/agent queries")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1:
        parser.error("requests and concurrency must be positive")
    base = args.base.rstrip("/")

    def read(path: str) -> dict:
        with urlopen(base + path, timeout=30) as response:
            return json.load(response)

    filters = read("/api/vlr/player-filters")
    directory = read("/api/vlr/player-directory?page_size=24")
    if not directory["players"]:
        raise SystemExit("No player rows available")
    players = directory["players"][:12]
    paths = ["/api/vlr/player-filters", "/api/vlr/player-directory?page_size=24"]
    paths += [f"/api/vlr/player-directory?event_id={e['event_id']}&page_size=24" for e in filters["events"]]
    paths += [f"/api/vlr/players/{p['player_id']}/profile?recent_limit=20" for p in players]
    if args.cold:
        paths += [f"/api/vlr/player-directory?event_id={event['event_id']}&agent={agent}&page_size=24"
                  for event in filters["events"] for agent in filters["agents"]]
    cold: list[float] = []
    for path in ([] if args.cold else paths):
        started = perf_counter()
        read(path)
        cold.append((perf_counter() - started) * 1000)

    def request(i: int) -> tuple[float, str | None, int]:
        started = perf_counter()
        try:
            with urlopen(base + paths[i % len(paths)], timeout=30) as response:
                body = response.read()
                json.loads(body)
                size = len(body)
            return (perf_counter() - started) * 1000, None, size
        except Exception as error:
            return (perf_counter() - started) * 1000, str(error), 0

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(request, range(args.requests)))
    elapsed = perf_counter() - started
    latencies = [row[0] for row in results]
    failures = [row[1] for row in results if row[1]]
    report = {
        "base": base,
        "coverage": {key: filters[key] for key in ("players", "maps", "matches", "date_min", "date_max")},
        "requests": args.requests,
        "concurrency": args.concurrency,
        "distinct_paths": min(len(paths), args.requests),
        "warmup_path_latency_ms": {"p50": percentile(cold, .5), "p95": percentile(cold, .95)} if cold else None,
        "elapsed_seconds": round(elapsed, 3),
        "requests_per_second": round(args.requests / elapsed, 1),
        "latency_ms": {"p50": percentile(latencies, .5), "p95": percentile(latencies, .95), "p99": percentile(latencies, .99)},
        "max_response_bytes": max(row[2] for row in results),
        "errors": len(failures),
        "error_examples": list(dict.fromkeys(failures))[:5],
        "scope": f"Local HTTP smoke test, {'without prewarming; diverse filters' if args.cold else 'warm cache'}, current dataset; not a production SLA",
    }
    content = json.dumps(report, ensure_ascii=False, indent=2)
    print(content)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
