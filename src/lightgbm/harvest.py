"""Read-only validation for downloaded RIB replay maps and catalog rows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ReplayValidation:
    map_id: str
    path: str
    valid: bool
    issues: tuple[str, ...]


def last_catalog_rows(path: Path) -> list[dict[str, Any]]:
    """Read catalog JSONL with the dump's documented last-map_id-wins rule."""
    by_map: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid catalog JSON at line {line_no}") from exc
            map_id = str(row.get("map_id") or "").strip()
            if map_id:
                by_map[map_id] = row
    return list(by_map.values())


def validate_replay_payload(
    catalog: dict[str, Any],
    payload: object,
    *,
    path: str = "<payload>",
) -> ReplayValidation:
    """Validate one decoded replay payload without writing it to disk."""
    map_id = str(catalog.get("map_id") or "")
    issues: list[str] = []
    replay = payload.get("replayData") if isinstance(payload, dict) else None
    if not isinstance(replay, dict):
        issues.append("missing_replayData")
        return ReplayValidation(map_id, path, False, tuple(issues))
    agents = replay.get("agents")
    roster = replay.get("roster")
    if not isinstance(agents, dict) or len(agents) != 10:
        issues.append("agents_not_10")
    if not isinstance(roster, dict) or len(roster) < 10:
        issues.append("roster_under_10")
    if isinstance(agents, dict) and isinstance(roster, dict):
        missing = set(map(str, agents)) - set(map(str, roster))
        if missing:
            issues.append("agent_missing_roster")
    rounds = replay.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        issues.append("rounds_missing")
    else:
        for rnd in rounds:
            if not isinstance(rnd, dict) or not isinstance(rnd.get("roundNum"), (int, float)):
                issues.append("invalid_round")
                break
            if str(rnd.get("winner") or "") not in {"A", "B"}:
                issues.append("invalid_round_winner")
                break
            if str(rnd.get("attackerTeam") or "") not in {"A", "B"}:
                issues.append("invalid_round_attacker")
                break
    start_date = str(catalog.get("start_date") or "")[:10]
    try:
        date.fromisoformat(start_date)
    except ValueError:
        issues.append("catalog_invalid_start_date")
    series_id = str(catalog.get("series_id") or "")
    map_number = catalog.get("map_number")
    if series_id and isinstance(map_number, int) and map_id != f"{series_id}-m{map_number}":
        issues.append("catalog_map_id_mismatch")
    return ReplayValidation(map_id, path, not issues, tuple(issues))


def validate_replay(catalog: dict[str, Any], path: Path) -> ReplayValidation:
    """Validate structural replay requirements without writing the source file."""
    map_id = str(catalog.get("map_id") or "")
    if not path.exists():
        return ReplayValidation(map_id, str(path), False, ("missing_file",))
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ReplayValidation(map_id, str(path), False, ("invalid_json",))
    return validate_replay_payload(catalog, payload, path=str(path))


def validate_catalog_replays(rows: Iterable[dict[str, Any]], root: Path) -> list[ReplayValidation]:
    """Validate catalog rows using rel_path; does not rewrite replay or catalog files."""
    results: list[ReplayValidation] = []
    for row in rows:
        rel = str(row.get("rel_path") or "").replace("\\", "/")
        path = root / rel if rel else root / "__missing_rel_path__"
        results.append(validate_replay(row, path))
    return results


def write_harvest_audit(
    path: Path,
    validations: Iterable[ReplayValidation],
    failures: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Write a Phase 2 audit for completed and failed fetches, never source data.

    ``failures`` accepts browser-harvest records such as ``{"series_id": "1",
    "map_id": "1-m1", "status": 404}`` or a parser failure description.
    """
    checked = [
        {"map_id": item.map_id, "path": item.path, "valid": item.valid, "issues": list(item.issues)}
        for item in validations
    ]
    supplied = [dict(item) for item in failures]
    payload = {
        "checked_maps": len(checked),
        "valid_maps": sum(item["valid"] for item in checked),
        "invalid_maps": [item for item in checked if not item["valid"]],
        "harvest_failures": supplied,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
