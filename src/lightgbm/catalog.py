from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from .constants import ROOT, VCT_DIR


def load_catalog_rows() -> list[dict[str, Any]]:
    path = VCT_DIR / "catalog.jsonl"
    by_map_id: dict[str, dict[str, Any]] = {}
    duplicate_counts: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            map_id = str(row.get("map_id") or "")
            if not map_id:
                continue
            if map_id in by_map_id:
                duplicate_counts[map_id] = duplicate_counts.get(map_id, 0) + 1
            by_map_id[map_id] = row
    rows = list(by_map_id.values())
    for row in rows:
        map_id = str(row.get("map_id") or "")
        row["_catalog_duplicate_of"] = None
        if map_id in duplicate_counts:
            row["_catalog_duplicates"] = [map_id] * duplicate_counts[map_id]
    return rows


def resolve_map_path(row: dict[str, Any]) -> Path | None:
    rel = row.get("rel_path")
    if isinstance(rel, str) and rel:
        candidate = VCT_DIR / rel.replace("\\", "/")
        if candidate.exists():
            return candidate
    details = row.get("details_file")
    if isinstance(details, str) and details:
        candidate = ROOT / details.replace("\\", "/")
        if candidate.exists():
            return candidate
    return None


def iter_maps() -> Iterator[tuple[dict[str, Any], Path, dict[str, Any]]]:
    for row in load_catalog_rows():
        path = resolve_map_path(row)
        if path is None:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        replay = payload.get("replayData") if isinstance(payload, dict) else None
        if not isinstance(replay, dict):
            continue
        yield row, path, replay
