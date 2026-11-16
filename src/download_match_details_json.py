import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests


DETAILS_ENDPOINT = "https://be-prod.rib.gg/v1/matches/{match_id}/details"
SERIES_ENDPOINT = "https://be-prod.rib.gg/v1/series/{series_id}"


def parse_replay_url(url: str) -> tuple[int, int, int]:
    parsed = urlparse(url)
    m = re.search(r"/2d/series/(\d+)/map/(\d+)", parsed.path)
    if not m:
        raise ValueError(f"Unsupported replay URL path: {parsed.path}")
    series_id = int(m.group(1))
    map_number = int(m.group(2))
    round_number = int(parse_qs(parsed.query).get("round", ["1"])[0])
    return series_id, map_number, round_number


def fetch_json(url: str, timeout: int = 30) -> dict:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def resolve_match_id(series_id: int, map_number: int) -> tuple[int, dict[str, Any] | None]:
    # Some replay URLs use match_id in the "series" segment.
    try:
        fetch_json(DETAILS_ENDPOINT.format(match_id=series_id))
        return series_id, None
    except Exception:
        pass

    series_data = fetch_json(SERIES_ENDPOINT.format(series_id=series_id))
    matches = series_data.get("matches", [])
    idx = map_number - 1
    if idx < 0 or idx >= len(matches):
        raise ValueError(f"map_number={map_number} out of range. matches={len(matches)}")
    return int(matches[idx]["id"]), series_data


def clean_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return value or None


def name_from_value(value: Any) -> str | None:
    if isinstance(value, str):
        return clean_string(value)
    if isinstance(value, dict):
        for key in ("name", "displayName", "title", "shortName", "slug"):
            name = clean_string(value.get(key))
            if name:
                return name
    return None


def first_name(data: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        name = name_from_value(data.get(key))
        if name:
            return name
    return None


def nested_name(data: dict[str, Any], paths: tuple[tuple[str, ...], ...]) -> str | None:
    for path in paths:
        value: Any = data
        for key in path:
            if not isinstance(value, dict):
                value = None
                break
            value = value.get(key)
        name = name_from_value(value)
        if name:
            return name
    return None


def find_match(series_data: dict[str, Any], match_id: int, map_number: int) -> dict[str, Any] | None:
    matches = series_data.get("matches", [])
    if not isinstance(matches, list):
        return None

    for match in matches:
        if not isinstance(match, dict):
            continue
        try:
            if int(match.get("id")) == match_id:
                return match
        except (TypeError, ValueError):
            pass

    idx = map_number - 1
    if 0 <= idx < len(matches) and isinstance(matches[idx], dict):
        return matches[idx]
    return None


def extract_team_names(series_data: dict[str, Any]) -> list[str] | None:
    teams: list[str] = []

    raw_teams = series_data.get("teams")
    if isinstance(raw_teams, list):
        for team in raw_teams:
            name = name_from_value(team)
            if name:
                teams.append(name)

    for key in ("team1", "team2", "teamOne", "teamTwo", "homeTeam", "awayTeam"):
        name = name_from_value(series_data.get(key))
        if name:
            teams.append(name)

    deduped = list(dict.fromkeys(teams))
    return deduped or None


def extract_metadata(
    series_data: dict[str, Any] | None,
    match_id: int,
    map_number: int,
) -> dict[str, Any]:
    metadata = {
        "metadata_source": "unavailable",
        "match_name": None,
        "map_name": None,
        "event_name": None,
        "teams": None,
    }
    if series_data is None:
        return metadata

    match_data = find_match(series_data, match_id, map_number)
    teams = extract_team_names(series_data)
    match_name = first_name(series_data, ("matchName", "seriesName", "name", "title"))
    if match_name is None and teams and len(teams) >= 2:
        match_name = f"{teams[0]} vs {teams[1]}"

    map_name = None
    if match_data is not None:
        map_name = first_name(match_data, ("mapName", "map_name", "map", "gameMap"))
        if map_name is None:
            map_name = nested_name(
                match_data,
                (
                    ("map", "name"),
                    ("map", "displayName"),
                    ("gameMap", "name"),
                    ("gameMap", "displayName"),
                ),
            )

    event_name = first_name(series_data, ("eventName", "tournamentName", "leagueName"))
    if event_name is None:
        event_name = nested_name(
            series_data,
            (
                ("event", "name"),
                ("event", "displayName"),
                ("tournament", "name"),
                ("league", "name"),
            ),
        )

    metadata.update(
        {
            "metadata_source": "rib",
            "match_name": match_name,
            "map_name": map_name,
            "event_name": event_name,
            "teams": teams,
        }
    )
    return metadata


def build_manifest_record(
    replay_url: str,
    series_id: int,
    map_number: int,
    round_number: int,
    match_id: int,
    details_file: Path,
    series_data: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "source_replay_url": replay_url,
        "series_id": series_id,
        "map_number": map_number,
        "round_number": round_number,
        "match_id": match_id,
        "details_file": str(details_file),
        **extract_metadata(series_data, match_id, map_number),
    }


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"matches": []}

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"matches": data}
    if isinstance(data, dict) and isinstance(data.get("matches"), list):
        return data
    raise ValueError(f"Unsupported manifest format: {path}")


def write_manifest(path: Path, record: dict[str, Any]) -> None:
    manifest = load_manifest(path)
    records = manifest["matches"]
    details_file = record["details_file"]

    for idx, existing in enumerate(records):
        if isinstance(existing, dict) and existing.get("details_file") == details_file:
            records[idx] = record
            break
    else:
        records.append(record)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RIB match details JSON from replay URL")
    parser.add_argument("--replay-url", required=True)
    parser.add_argument("--out", default="exports/match_details.json")
    parser.add_argument("--manifest", default="exports/match_manifest.json")
    args = parser.parse_args()

    try:
        series_id, map_number, round_number = parse_replay_url(args.replay_url)
        match_id, series_data = resolve_match_id(series_id, map_number)
        payload = fetch_json(DETAILS_ENDPOINT.format(match_id=match_id))
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        error = {
            "error": "rib_api_request_failed",
            "message": str(exc),
            "status_code": response.status_code if response is not None else None,
            "url": response.url if response is not None else None,
            "body_preview": " ".join(response.text[:300].split()) if response is not None else None,
            "next_step": "Run `python src/check_rib_status.py` and retry after the RIB API returns JSON.",
        }
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = Path(args.manifest)
    manifest_record = build_manifest_record(
        args.replay_url,
        series_id,
        map_number,
        round_number,
        match_id,
        out,
        series_data,
    )
    write_manifest(manifest, manifest_record)

    print(
        json.dumps(
            {
                "saved_to": str(out),
                "manifest_saved_to": str(manifest),
                "series_id": series_id,
                "map_number": map_number,
                "round_number": round_number,
                "match_id": match_id,
                "metadata_source": manifest_record["metadata_source"],
                "top_keys": sorted(payload.keys()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
