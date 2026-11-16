import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def normalize_path(path: str) -> str:
    return path.replace("[]", "[*]")


def walk(obj: Any, path: str, value_map: dict[str, set[str]], type_map: dict[str, set[str]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            next_path = f"{path}.{k}" if path else k
            walk(v, next_path, value_map, type_map)
        return
    if isinstance(obj, list):
        next_path = f"{path}[]"
        if not obj:
            type_map[normalize_path(next_path)].add("empty_list")
        for item in obj:
            walk(item, next_path, value_map, type_map)
        return

    p = normalize_path(path)
    t = type(obj).__name__
    type_map[p].add(t)

    # Keep scalar values only; cap uniqueness to avoid huge files.
    if obj is None:
        value_map[p].add("null")
    elif isinstance(obj, (str, int, float, bool)):
        if len(value_map[p]) < 500:
            value_map[p].add(str(obj))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract variable paths and possible values from match details JSON")
    parser.add_argument("--input", required=True, help="Input JSON file path")
    parser.add_argument("--out", default="exports/variable_values.json", help="Output summary JSON")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    value_map: dict[str, set[str]] = defaultdict(set)
    type_map: dict[str, set[str]] = defaultdict(set)

    walk(payload, "", value_map, type_map)

    summary = {
        "source_file": args.input,
        "variables": [
            {
                "path": p,
                "types": sorted(type_map.get(p, set())),
                "unique_values_count": len(value_map.get(p, set())),
                "sample_values": sorted(value_map.get(p, set()))[:100],
            }
            for p in sorted(set(type_map.keys()) | set(value_map.keys()))
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved_to": str(out), "variable_count": len(summary["variables"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
