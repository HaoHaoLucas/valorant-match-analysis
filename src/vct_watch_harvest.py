"""Harvest new CDP replay dumps as they appear in the browser-logs folder."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vct_harvest_bundle import harvest

LOG_DIR = Path.home() / ".cursor" / "browser-logs"
SEEN = Path(__file__).resolve().parents[1] / "exports" / "vct_2026" / "_harvested_dumps.txt"


def load_seen() -> set[str]:
    if not SEEN.exists():
        return set()
    return {line.strip() for line in SEEN.read_text(encoding="utf-8").splitlines() if line.strip()}


def mark_seen(name: str) -> None:
    SEEN.parent.mkdir(parents=True, exist_ok=True)
    with SEEN.open("a", encoding="utf-8") as handle:
        handle.write(name + "\n")


def main() -> None:
    seen = load_seen()
    if LOG_DIR.exists():
        for path in LOG_DIR.glob("cdp-response-Runtime.evaluate-*.json"):
            if path.stat().st_size < 80_000:
                seen.add(path.name)
    print(f"watching {LOG_DIR} already={len(seen)}", flush=True)
    while True:
        if LOG_DIR.exists():
            for path in sorted(LOG_DIR.glob("cdp-response-Runtime.evaluate-*.json")):
                if path.name in seen:
                    continue
                if path.stat().st_size < 80_000:
                    seen.add(path.name)
                    continue
                time.sleep(0.4)
                try:
                    summary = harvest(path)
                    print(f"harvested {path.name} count={summary['count']}", flush=True)
                except Exception as exc:
                    print(f"skip {path.name}: {exc}", flush=True)
                seen.add(path.name)
                mark_seen(path.name)
        time.sleep(1)


if __name__ == "__main__":
    main()
