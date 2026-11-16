import argparse
import json
from pathlib import Path
from typing import Any


METADATA_FIELDS = ("match_name", "map_name", "event_name", "teams")


def load_records(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict) and isinstance(data.get("matches"), list):
        records = data["matches"]
    else:
        raise ValueError(f"Unsupported manifest format: {path}")
    return [record for record in records if isinstance(record, dict)]


def is_nullish(value: Any) -> bool:
    return value is None or value == [] or value == ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize null metadata fields in a match manifest")
    parser.add_argument("--manifest", default="exports/match_manifest.json")
    args = parser.parse_args()

    path = Path(args.manifest)
    records = load_records(path)
    total_records = len(records)
    field_stats = {}

    for field in METADATA_FIELDS:
        null_records = [
            record.get("details_file") or record.get("match_id")
            for record in records
            if is_nullish(record.get(field))
        ]
        null_count = len(null_records)
        field_stats[field] = {
            "null_count": null_count,
            "non_null_count": total_records - null_count,
            "null_ratio": (null_count / total_records) if total_records else None,
            "null_records": null_records,
        }

    print(
        json.dumps(
            {
                "manifest": str(path),
                "total_records": total_records,
                "fields": field_stats,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
