"""Turn a large CDP Runtime.evaluate dump into hierarchical VCT replay files."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "exports" / "vct_2026"
CATALOG = OUT_DIR / "catalog.jsonl"


def slug(value: str, fallback: str = "unknown") -> str:
    text = re.sub(r'[<>:"/\\|?*]+', "", (value or "").strip())
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._")
    return text[:80] or fallback


def load_cdp_value(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    node = obj.get("result", obj)
    if isinstance(node, dict) and "value" in node:
        node = node["value"]
    if isinstance(node, dict) and "result" in node and isinstance(node["result"], dict) and "value" in node["result"]:
        node = node["result"]["value"]
    if isinstance(node, str):
        return json.loads(node)
    return node


def write_match_sidecar(rel: str, catalog: dict) -> None:
    dest = OUT_DIR / rel
    match_json = dest.parent / "match.json"
    maps = []
    if match_json.exists():
        try:
            current = json.loads(match_json.read_text(encoding="utf-8"))
            maps = list(current.get("maps") or [])
        except json.JSONDecodeError:
            current = {}
    else:
        current = {}
    entry = {
        "map_id": catalog.get("map_id"),
        "map_name": catalog.get("map_name"),
        "rounds": catalog.get("rounds"),
        "rel_path": rel,
    }
    maps = [item for item in maps if item.get("map_id") != entry["map_id"]]
    maps.append(entry)
    maps.sort(key=lambda item: str(item.get("map_id") or ""))
    current.update(
        {
            "event_id": catalog.get("event_id"),
            "event_name": catalog.get("event_name"),
            "circuit": catalog.get("circuit"),
            "tier": catalog.get("tier"),
            "vlr_url": catalog.get("vlr_url"),
            "stage": catalog.get("stage"),
            "match_id": catalog.get("series_id"),
            "match_name": catalog.get("match_name"),
            "teams": catalog.get("teams"),
            "start_date": catalog.get("start_date"),
            "source_url": (catalog.get("source_url") or "").split("?")[0],
            "maps": maps,
        }
    )
    match_json.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


def harvest(dump_path: Path) -> dict:
    payload = load_cdp_value(dump_path)
    items = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError(f"unexpected dump shape: {type(payload)}")
    saved = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for item in items:
        rel = item["rel"].replace("\\", "/")
        dest = OUT_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = gzip.decompress(base64.b64decode(item["gz_b64"]))
        dest.write_bytes(raw)
        catalog = item.get("catalog") or {}
        catalog["details_file"] = str(dest.relative_to(ROOT)).replace("\\", "/")
        catalog["rel_path"] = rel
        with CATALOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(catalog, ensure_ascii=False) + "\n")
        write_match_sidecar(rel, catalog)
        saved.append({"rel": rel, "bytes": len(raw), "map_id": catalog.get("map_id")})
        print(f"saved {rel} ({len(raw)} bytes)", flush=True)
    return {"count": len(saved), "saved": saved}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dump")
    args = parser.parse_args()
    summary = harvest(Path(args.dump))
    print(json.dumps({"count": summary["count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
