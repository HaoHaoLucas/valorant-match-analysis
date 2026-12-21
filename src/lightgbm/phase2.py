"""Independent, date-atomic Phase 2 experiment contracts.

Phase 2 must never mutate the frozen Phase 1 split manifest.  A run owns its
own manifest and may only append later, wholly-new calendar days as holdout.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable


PHASE2_SCHEMA_VERSION = 1
DEVELOPMENT = "development"
HOLDOUT = "holdout"


@dataclass(frozen=True)
class Phase2Series:
    series_id: str
    start_date: str
    tier: str = "VCT"


def phase2_root(base: Path, run_id: str) -> Path:
    """Return a versioned Phase 2 root without creating or modifying it."""
    clean = str(run_id).strip()
    if not clean or clean in {".", ".."} or "/" in clean or "\\" in clean:
        raise ValueError("run_id must be a single non-empty path component")
    return base / "phase2" / clean


def _normalise(records: Iterable[Phase2Series | dict[str, Any]]) -> list[Phase2Series]:
    seen: dict[str, Phase2Series] = {}
    for raw in records:
        row = raw if isinstance(raw, Phase2Series) else Phase2Series(
            series_id=str(raw.get("series_id") or "").strip(),
            start_date=str(raw.get("start_date") or "").strip()[:10],
            tier=str(raw.get("tier") or "VCT").strip().upper(),
        )
        try:
            date.fromisoformat(row.start_date)
        except ValueError:
            raise ValueError(f"invalid Phase 2 series record: {raw!r}") from None
        if not row.series_id:
            raise ValueError(f"invalid Phase 2 series record: {raw!r}")
        prior = seen.get(row.series_id)
        if prior is not None and prior != row:
            raise ValueError(f"conflicting Phase 2 series_id {row.series_id}")
        seen[row.series_id] = row
    return sorted(seen.values(), key=lambda r: (r.start_date, r.series_id))


def select_latest_vct_holdout(records: Iterable[Phase2Series | dict[str, Any]], minimum_vct_series: int = 30) -> tuple[list[Phase2Series], list[Phase2Series]]:
    """Split a set into a date-atomic development prefix and newest VCT suffix.

    Every series on a selected calendar day is held out, including VCL.  The
    suffix is the shortest newest date suffix with at least ``minimum_vct_series``.
    """
    if minimum_vct_series <= 0:
        raise ValueError("minimum_vct_series must be positive")
    rows = _normalise(records)
    by_day: dict[str, list[Phase2Series]] = {}
    for row in rows:
        by_day.setdefault(row.start_date, []).append(row)
    selected: set[str] = set()
    count = 0
    for day in sorted(by_day, reverse=True):
        selected.add(day)
        count += sum(row.tier == "VCT" for row in by_day[day])
        if count >= minimum_vct_series:
            break
    if count < minimum_vct_series:
        raise ValueError(f"need at least {minimum_vct_series} VCT series for Phase 2 holdout; found {count}")
    development = [row for row in rows if row.start_date not in selected]
    holdout = [row for row in rows if row.start_date in selected]
    if not development:
        raise ValueError("Phase 2 holdout would leave no development series")
    return development, holdout


def select_new_series_holdout(
    records: Iterable[Phase2Series | dict[str, Any]],
    *,
    baseline_series_ids: Iterable[str],
    minimum_vct_series: int = 30,
) -> tuple[list[Phase2Series], list[Phase2Series], str]:
    """Select a date-atomic holdout from new series only.

    Baseline series always remain development. New series on or before the last
    baseline day are also development so a later final holdout cannot train on
    future data. If fewer than the requested number of new VCT series remain,
    return a development-only contract rather than fabricating an evaluation.
    """
    if minimum_vct_series <= 0:
        raise ValueError("minimum_vct_series must be positive")
    rows = _normalise(records)
    baseline_ids = {str(series_id) for series_id in baseline_series_ids}
    known = {row.series_id for row in rows}
    unknown = sorted(baseline_ids - known)
    if unknown:
        raise ValueError(f"baseline series absent from Phase 2 records: {unknown[:10]}")
    baseline = [row for row in rows if row.series_id in baseline_ids]
    new = [row for row in rows if row.series_id not in baseline_ids]
    if not baseline:
        # A run without a previous input has no distinct Phase 2 baseline.
        return select_latest_vct_holdout(rows, minimum_vct_series) + ("holdout_ready",)
    last_baseline_day = max(row.start_date for row in baseline)
    eligible = [row for row in new if row.start_date > last_baseline_day]
    eligible_vct = sum(row.tier == "VCT" for row in eligible)
    if eligible_vct < minimum_vct_series:
        return rows, [], "development_only_insufficient_new_vct"
    # All selected days are strictly after every development baseline day.
    by_day: dict[str, list[Phase2Series]] = {}
    for row in eligible:
        by_day.setdefault(row.start_date, []).append(row)
    selected_days: set[str] = set()
    count = 0
    for day in sorted(by_day, reverse=True):
        selected_days.add(day)
        count += sum(row.tier == "VCT" for row in by_day[day])
        if count >= minimum_vct_series:
            break
    holdout = [row for row in rows if row.start_date in selected_days]
    development = [row for row in rows if row.start_date not in selected_days]
    return development, holdout, "holdout_ready"


def _fingerprint(rows: Iterable[Phase2Series]) -> str:
    content = "\n".join(f"{r.series_id}|{r.start_date}|{r.tier}" for r in rows).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def create_phase2_manifest(
    root: Path,
    records: Iterable[Phase2Series | dict[str, Any]],
    *,
    minimum_vct_series: int = 30,
    baseline_series_ids: Iterable[str] = (),
    development_only_on_insufficient: bool = False,
) -> dict[str, Any]:
    """Create an immutable Phase 2 split. Refuses to overwrite an existing run."""
    manifest_path = root / "split_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Phase 2 split already exists: {manifest_path}")
    rows = _normalise(records)
    baseline_ids = tuple(str(value) for value in baseline_series_ids)
    if baseline_ids:
        dev, holdout, status = select_new_series_holdout(
            rows, baseline_series_ids=baseline_ids, minimum_vct_series=minimum_vct_series,
        )
    else:
        try:
            dev, holdout = select_latest_vct_holdout(rows, minimum_vct_series)
            status = "holdout_ready"
        except ValueError:
            if not development_only_on_insufficient:
                raise
            dev, holdout, status = rows, [], "development_only_insufficient_new_vct"
    payload = {
        "schema_version": PHASE2_SCHEMA_VERSION,
        "policy": {
            "atomic_key": "start_date calendar day",
            "holdout": "shortest newest date suffix containing minimum_vct_series VCT series",
            "holdout_candidates": "new series strictly after the latest baseline series date",
            "new_series": "append-only holdout, strictly later dates only",
            "minimum_vct_series": minimum_vct_series,
        },
        "status": status,
        # A holdout-ready split permits one evaluation; it never authorizes a
        # production switch before the separate bootstrap and slice gates.
        "online_replacement_eligible": False,
        "final_holdout_evaluation_eligible": status == "holdout_ready",
        "baseline_series_ids": sorted(baseline_ids),
        "input_sha256": _fingerprint(rows),
        "series": [
            {"series_id": row.series_id, "start_date": row.start_date, "tier": row.tier, "role": DEVELOPMENT}
            for row in dev
        ] + [
            {"series_id": row.series_id, "start_date": row.start_date, "tier": row.tier, "role": HOLDOUT}
            for row in holdout
        ],
    }
    root.mkdir(parents=True, exist_ok=False)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_phase2_manifest(root: Path) -> dict[str, Any]:
    path = root / "split_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PHASE2_SCHEMA_VERSION:
        raise ValueError(f"unsupported Phase 2 manifest version: {payload.get('schema_version')}")
    return payload


def validated_split(root: Path) -> dict[str, Any]:
    """Recreate this independent study's day-atomic assignment before exposing row labels."""
    payload = load_phase2_manifest(root)
    entries = payload.get("series")
    required = {"series_id", "tier", "role", "start_date"}
    if (not isinstance(entries, list) or not entries or any(
            not isinstance(row, dict) or not required.issubset(row)
            or row["tier"] not in {"VCT", "VCL"} or row["role"] not in {DEVELOPMENT, HOLDOUT}
            for row in entries)):
        raise ValueError("invalid Phase 2 series manifest")
    rows = _normalise(entries)
    if (len(rows) != len(entries) or _fingerprint(rows) != payload.get("input_sha256")
            or any(str(row["series_id"]).strip() != row["series_id"]
                   or len(str(row["start_date"])) != 10 for row in entries)):
        raise ValueError("Phase 2 manifest identities or dates changed")
    minimum = payload.get("policy", {}).get("minimum_vct_series")
    if type(minimum) is not int or minimum <= 0:
        raise ValueError("missing Phase 2 series threshold")
    baseline = payload.get("baseline_series_ids")
    if not isinstance(baseline, list):
        raise ValueError("missing Phase 2 baseline exclusion set")
    if not baseline and sum(r.tier == "VCT" for r in rows) < minimum:
        dev, holdout, status = rows, [], "development_only_insufficient_new_vct"
    else:
        dev, holdout, status = select_new_series_holdout(
            rows, baseline_series_ids=baseline, minimum_vct_series=minimum,
        )
    expected = {r.series_id: DEVELOPMENT for r in dev} | {r.series_id: HOLDOUT for r in holdout}
    if (payload.get("status") != status
            or payload.get("final_holdout_evaluation_eligible") is not (status == "holdout_ready")
            or {r["series_id"]: r["role"] for r in entries} != expected):
        raise ValueError("Phase 2 manifest does not match its date-atomic assignment")
    return payload


def append_later_holdout(root: Path, records: Iterable[Phase2Series | dict[str, Any]]) -> list[dict[str, str]]:
    """Append newly acquired, strictly later dates to a Phase 2 holdout ledger.

    Existing manifest rows are never altered. New series sharing any base or
    previously appended date are rejected because their date-atomic role cannot
    be established safely after the run has been frozen.
    """
    payload = load_phase2_manifest(root)
    rows = _normalise(records)
    known = {str(row["series_id"]) for row in payload["series"]}
    ledger = root / "holdout_append.jsonl"
    appended: list[dict[str, str]] = []
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                appended.append(item)
                known.add(str(item["series_id"]))
    base_days = {str(row["start_date"]) for row in payload["series"]}
    appended_days = {str(row["start_date"]) for row in appended}
    latest = max(base_days | appended_days)
    new = [row for row in rows if row.series_id not in known]
    duplicate = [row.series_id for row in rows if row.series_id in known]
    if duplicate:
        raise ValueError(f"Phase 2 append includes known series: {duplicate[:10]}")
    bad_days = sorted({row.start_date for row in new if row.start_date <= latest})
    if bad_days:
        raise ValueError(f"Phase 2 append requires dates strictly later than {latest}; got {bad_days[:10]}")
    entries = [{"series_id": r.series_id, "start_date": r.start_date, "tier": r.tier, "role": HOLDOUT} for r in new]
    if entries:
        with ledger.open("a", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entries
