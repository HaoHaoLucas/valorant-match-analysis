"""Reproducible Phase 2 inputs, built without changing replays or Phase 1 files.

Run with ``python -m lightgbm.phase2_experiment``.  The command writes one new
``phase2/<run_id>`` directory containing a frozen split, read-only harvest
audit, source audit, and the four requested ablation input tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
DEFAULT_PHASE1_SELECTION = ROOT / "exports" / "winprob" / "lightgbm" / "phase1_selection.json"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from .harvest import last_catalog_rows, validate_catalog_replays, write_harvest_audit
    from .history import (
        MapHistoryFeatures, MapResult, SideRound, TeamAlias, causal_history_features,
        merge_results_with_audit, rib_map_result,
    )
    from .map_meta import _attach_alive_sequences, _attach_weapon_sequences
    from .phase2 import Phase2Series, create_phase2_manifest, phase2_root
except ImportError:
    from lightgbm.harvest import last_catalog_rows, validate_catalog_replays, write_harvest_audit
    from lightgbm.history import (
        MapHistoryFeatures, MapResult, SideRound, TeamAlias, causal_history_features,
        merge_results_with_audit, rib_map_result,
    )
    from lightgbm.map_meta import _attach_alive_sequences, _attach_weapon_sequences
    from lightgbm.phase2 import Phase2Series, create_phase2_manifest, phase2_root


ABLATIONS = ("baseline", "replay_only", "history_only", "combined")
HISTORY_COLUMNS = (
    "atk_pre_elo", "def_pre_elo", "pre_elo_diff",
    "atk_pre_map_attack_rate", "def_pre_map_defense_rate",
    "atk_pre_effective_rounds", "def_pre_effective_rounds",
    "atk_pre_roster_continuity", "def_pre_roster_continuity",
    "atk_pre_roster_missing", "def_pre_roster_missing",
    "history_missing",
)


def phase1_feature_contract(
    *,
    selection_path: Path | None = None,
    feature_columns: Iterable[str] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Freeze the Phase 1 winner's approved features into a Phase 2 run."""
    if feature_columns is not None:
        columns = [str(column) for column in feature_columns]
        if not columns or not all(columns):
            raise ValueError("explicit Phase 1 feature columns must be non-empty strings")
        return {
            "schema_version": 1,
            "model_id": str(model_id or "explicit_phase1_contract"),
            "feature_columns": columns,
            "history_columns": list(HISTORY_COLUMNS),
            "source": "explicit",
        }
    path = selection_path or DEFAULT_PHASE1_SELECTION
    if not path.is_file():
        raise ValueError(f"missing frozen Phase 1 selection: {path}")
    try:
        selection = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid frozen Phase 1 selection: {path}") from exc
    winner = str(selection.get("winner") or "").strip()
    columns = selection.get("feature_columns")
    if not winner or not isinstance(columns, list) or not columns or not all(
        isinstance(column, str) and column for column in columns
    ):
        raise ValueError(f"frozen Phase 1 selection has no winner feature contract: {path}")
    return {
        "schema_version": 1,
        "model_id": winner,
        "feature_columns": columns,
        "history_columns": list(HISTORY_COLUMNS),
        "feature_schema_version": selection.get("feature_schema_version"),
        "phase1_input_sha256": selection.get("input_sha256"),
        "selection_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selection_source": str(path),
    }


def attach_frozen_phase1_categories(
    snapshots: pd.DataFrame, *, phase1: dict[str, Any]
) -> pd.DataFrame:
    """Recreate Phase 1 slot IDs from its frozen artifact vocabularies.

    Snapshots intentionally retain raw agent and weapon names.  The training
    pipeline derives categorical slot IDs later, so Phase 2 must do the same
    from the *frozen Phase 1* pools.  Building them from the refreshed catalog
    would leak vocabulary choices from new-series holdout data.
    """
    columns = {str(column) for column in phase1.get("feature_columns", ())}
    needs_agents = any("_alive_id_" in column for column in columns)
    needs_weapons = any("_weapon_id_" in column for column in columns)
    if not (needs_agents or needs_weapons):
        return snapshots

    source = str(phase1.get("selection_source") or "").strip()
    if not source:
        raise ValueError("frozen Phase 1 slot features require a selection artifact path")
    artifact_root = Path(source).parent
    out = snapshots.copy()

    if needs_agents:
        agent_path = artifact_root / "agent_pool.json"
        if not agent_path.is_file():
            raise ValueError(f"missing frozen Phase 1 agent vocabulary: {agent_path}")
        agents = json.loads(agent_path.read_text(encoding="utf-8"))
        if not isinstance(agents, list) or not all(isinstance(value, str) for value in agents):
            raise ValueError(f"invalid frozen Phase 1 agent vocabulary: {agent_path}")
        _attach_alive_sequences(out, agents)

    if needs_weapons:
        weapon_path = artifact_root / "weapon_pool.json"
        if not weapon_path.is_file():
            raise ValueError(f"missing frozen Phase 1 weapon vocabulary: {weapon_path}")
        weapons = json.loads(weapon_path.read_text(encoding="utf-8"))
        if not isinstance(weapons, list) or not all(isinstance(value, str) for value in weapons):
            raise ValueError(f"invalid frozen Phase 1 weapon vocabulary: {weapon_path}")
        _attach_weapon_sequences(out, weapons)
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL {path}:{line_no}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"JSONL row must be an object: {path}:{line_no}")
        rows.append(item)
    return rows


def load_aliases(path: Path | None) -> list[TeamAlias]:
    if path is None:
        return []
    aliases: list[TeamAlias] = []
    for row in _read_jsonl(path):
        source = str(row.get("source_name") or "").strip()
        canonical = str(row.get("canonical_name") or "").strip()
        if not source or not canonical:
            raise ValueError(f"alias requires source_name and canonical_name: {row!r}")
        aliases.append(TeamAlias(source, canonical))
    return aliases


def _side_rounds(raw: object) -> tuple[SideRound, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[SideRound] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        team, side = str(item.get("team") or ""), str(item.get("side") or "")
        if team and side in {"attack", "defense"}:
            out.append(SideRound(team, side, bool(item.get("won"))))
    return tuple(out)


def load_vlr_results(path: Path | None) -> list[MapResult]:
    """Load explicit VLR map-result JSONL; malformed rows fail before training."""
    if path is None:
        return []
    results: list[MapResult] = []
    required = ("map_id", "series_id", "start_date", "map_name", "team_a", "team_b", "winner")
    for row in _read_jsonl(path):
        missing = [name for name in required if not str(row.get(name) or "").strip()]
        if missing:
            raise ValueError(f"VLR result missing {missing}: {row!r}")
        results.append(MapResult(
            map_id=str(row["map_id"]), series_id=str(row["series_id"]), start_date=str(row["start_date"])[:10],
            map_name=str(row["map_name"]), team_a=str(row["team_a"]), team_b=str(row["team_b"]), winner=str(row["winner"]),
            tier=str(row.get("tier") or "VCT").upper(), roster_a=tuple(map(str, row.get("roster_a") or ())),
            roster_b=tuple(map(str, row.get("roster_b") or ())), side_rounds=_side_rounds(row.get("side_rounds")), source="VLR",
        ))
    return results


def collect_rib_results(catalog_path: Path, replay_root: Path) -> tuple[list[MapResult], list[Any]]:
    """Parse only structurally valid final catalog rows into RIB map results."""
    catalog_rows = last_catalog_rows(catalog_path)
    validations = validate_catalog_replays(catalog_rows, replay_root)
    valid_by_id = {item.map_id: item for item in validations if item.valid}
    results: list[MapResult] = []
    for catalog in catalog_rows:
        verdict = valid_by_id.get(str(catalog.get("map_id") or ""))
        if verdict is None:
            continue
        replay_path = Path(verdict.path)
        payload = json.loads(replay_path.read_text(encoding="utf-8"))
        result = rib_map_result(catalog, payload["replayData"])
        if result is not None:
            results.append(result)
    return results, validations


def baseline_series_for_maps(catalog_rows: Iterable[dict[str, Any]], baseline_map_ids: set[str]) -> set[str]:
    """Resolve baseline maps to complete series so no old series enters holdout."""
    found: dict[str, str] = {}
    for row in catalog_rows:
        map_id = str(row.get("map_id") or "")
        series_id = str(row.get("series_id") or "")
        if map_id in baseline_map_ids and series_id:
            found[map_id] = series_id
    missing = sorted(baseline_map_ids - set(found))
    if missing:
        raise ValueError(f"baseline map_ids absent from final catalog rows: {missing[:10]}")
    return set(found.values())


def attach_history_features(snapshots: pd.DataFrame, features: dict[str, MapHistoryFeatures]) -> pd.DataFrame:
    """Attach numeric pre-match features in each snapshot's attacker/defender orientation."""
    required = {"map_id", "attacker"}
    missing = required - set(snapshots.columns)
    if missing:
        raise ValueError(f"snapshots missing columns: {sorted(missing)}")
    out = snapshots.copy()
    values: dict[str, list[float]] = {name: [] for name in HISTORY_COLUMNS}
    for map_id, attacker in zip(out["map_id"].astype(str), out["attacker"].astype(str)):
        item = features.get(map_id)
        if item is None:
            for name in HISTORY_COLUMNS:
                values[name].append(1.0 if name == "history_missing" else 0.0)
            continue
        atk, defender = (item.team_b, item.team_a) if attacker == "B" else (item.team_a, item.team_b)
        values["atk_pre_elo"].append(atk.elo)
        values["def_pre_elo"].append(defender.elo)
        values["pre_elo_diff"].append(atk.elo - defender.elo)
        values["atk_pre_map_attack_rate"].append(atk.map_attack_rate)
        values["def_pre_map_defense_rate"].append(defender.map_defense_rate)
        values["atk_pre_effective_rounds"].append(atk.effective_rounds)
        values["def_pre_effective_rounds"].append(defender.effective_rounds)
        values["atk_pre_roster_continuity"].append(atk.roster_continuity)
        values["def_pre_roster_continuity"].append(defender.roster_continuity)
        values["atk_pre_roster_missing"].append(float(atk.roster_missing))
        values["def_pre_roster_missing"].append(float(defender.roster_missing))
        values["history_missing"].append(0.0)
    for name, column in values.items():
        out[name] = column
    return out


def ablation_inputs(snapshots: pd.DataFrame, *, baseline_map_ids: set[str], history: dict[str, MapHistoryFeatures]) -> dict[str, pd.DataFrame]:
    """Build the four fixed input tables without altering the supplied snapshot table."""
    if "map_id" not in snapshots.columns:
        raise ValueError("snapshots missing map_id")
    baseline = snapshots.loc[snapshots["map_id"].astype(str).isin(baseline_map_ids)].copy()
    all_rows = snapshots.copy()
    return {
        "baseline": baseline,
        "replay_only": all_rows,
        "history_only": attach_history_features(baseline, history),
        "combined": attach_history_features(all_rows, history),
    }


def attach_phase2_roles(
    snapshots: pd.DataFrame,
    *,
    map_to_series: dict[str, str],
    manifest: dict[str, Any],
) -> pd.DataFrame:
    """Attach this run's independent role and date, deriving series from map_id."""
    if "map_id" not in snapshots.columns:
        raise ValueError("snapshots missing map_id")
    manifest_rows = {str(row["series_id"]): row for row in manifest["series"]}
    out = snapshots.copy()
    if "series_id" in out.columns:
        series = out["series_id"].astype(str)
    else:
        series = out["map_id"].astype(str).map(map_to_series).fillna("")
    out["phase2_series_id"] = series
    out["phase2_role"] = series.map(lambda value: manifest_rows.get(str(value), {}).get("role", "unmapped"))
    out["phase2_start_date"] = series.map(lambda value: manifest_rows.get(str(value), {}).get("start_date", ""))
    return out


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_phase2_experiment(
    *,
    output_base: Path,
    run_id: str,
    catalog_path: Path,
    replay_root: Path,
    snapshots_path: Path,
    baseline_map_ids_path: Path,
    aliases_path: Path | None = None,
    vlr_path: Path | None = None,
    harvest_failures_path: Path | None = None,
    minimum_vct_series: int = 30,
    phase1_selection_path: Path | None = None,
    phase1_feature_columns: Iterable[str] | None = None,
    phase1_model_id: str | None = None,
) -> Path:
    """Materialize one reproducible Phase 2 experiment directory."""
    root = phase2_root(output_base, run_id)
    baseline_ids = {line.strip() for line in baseline_map_ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not baseline_ids:
        raise ValueError("baseline map-id file is empty")
    catalog_rows = last_catalog_rows(catalog_path)
    baseline_series_ids = baseline_series_for_maps(catalog_rows, baseline_ids)
    rib, validations = collect_rib_results(catalog_path, replay_root)
    vlr = load_vlr_results(vlr_path)
    merged, merge_audit = merge_results_with_audit(rib, vlr, load_aliases(aliases_path))
    if not merged:
        raise ValueError("no usable RIB/VLR map results")
    phase1 = phase1_feature_contract(
        selection_path=phase1_selection_path,
        feature_columns=phase1_feature_columns,
        model_id=phase1_model_id,
    )
    snapshots = attach_frozen_phase1_categories(pd.read_parquet(snapshots_path), phase1=phase1)
    missing_features = [column for column in phase1["feature_columns"] if column not in snapshots.columns]
    if missing_features:
        raise ValueError(f"snapshots missing frozen Phase 1 features: {missing_features[:10]}")
    # The experiment split governs snapshot rows, so it must be derived from
    # the final catalog rather than only from history results.  A structurally
    # valid replay can contribute snapshots while being unusable for a
    # pre-match-history result (for example, incomplete team metadata).  If we
    # used ``merged`` here, baseline snapshot series could become "unmapped"
    # and falsely block the append-only split.
    catalog_series = [
        Phase2Series(str(row["series_id"]), str(row["start_date"])[:10], str(row.get("tier") or "VCT"))
        for row in catalog_rows
        if str(row.get("series_id") or "").strip() and str(row.get("start_date") or "").strip()
    ]
    manifest = create_phase2_manifest(
        root, catalog_series,
        minimum_vct_series=minimum_vct_series, baseline_series_ids=baseline_series_ids,
        development_only_on_insufficient=True,
    )
    failures = _read_jsonl(harvest_failures_path) if harvest_failures_path is not None else []
    write_harvest_audit(root / "harvest_audit.json", validations, failures)
    _write_jsonl(root / "history_results.jsonl", [asdict(row) for row in merged])
    (root / "history_audit.json").write_text(json.dumps(asdict(merge_audit), ensure_ascii=False, indent=2), encoding="utf-8")
    map_to_series = {
        str(row["map_id"]): str(row["series_id"])
        for row in catalog_rows
        if str(row.get("map_id") or "").strip() and str(row.get("series_id") or "").strip()
    }
    snapshots = attach_phase2_roles(snapshots, map_to_series=map_to_series, manifest=manifest)
    history = causal_history_features(merged)
    for name, frame in ablation_inputs(snapshots, baseline_map_ids=baseline_ids, history=history).items():
        frame.to_parquet(root / f"{name}.parquet", index=False)
    (root / "phase1_contract.json").write_text(
        json.dumps(phase1, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a read-only Phase 2 win-probability experiment")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--baseline-map-ids", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    parser.add_argument("--aliases", type=Path)
    parser.add_argument("--vlr-results", type=Path)
    parser.add_argument("--harvest-failures", type=Path)
    parser.add_argument("--phase1-selection", type=Path)
    parser.add_argument("--minimum-vct-series", type=int, default=30)
    args = parser.parse_args()
    root = build_phase2_experiment(
        output_base=args.output_base, run_id=args.run_id, catalog_path=args.catalog, replay_root=args.replay_root,
        snapshots_path=args.snapshots, baseline_map_ids_path=args.baseline_map_ids, aliases_path=args.aliases,
        vlr_path=args.vlr_results, harvest_failures_path=args.harvest_failures, minimum_vct_series=args.minimum_vct_series,
        phase1_selection_path=args.phase1_selection,
    )
    print(root)


if __name__ == "__main__":
    main()
