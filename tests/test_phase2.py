from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from lightgbm.harvest import last_catalog_rows, validate_replay, write_harvest_audit
from lightgbm.history import (
    ELO_INITIAL,
    MapResult,
    SideRound,
    TeamAlias,
    TeamHistoryFeatures,
    MapHistoryFeatures,
    causal_history_features,
    merge_results,
    rib_map_result,
    supplemental_vlr_result,
)
from lightgbm.phase2 import (
    append_later_holdout, create_phase2_manifest, phase2_root,
    select_latest_vct_holdout, select_new_series_holdout, validated_split,
)
from lightgbm.phase2_experiment import (
    ablation_inputs,
    attach_frozen_phase1_categories,
    attach_history_features,
    baseline_series_for_maps,
    build_phase2_experiment,
    phase1_feature_contract,
)


def _series(n: int, day: int, tier: str = "VCT") -> dict[str, str]:
    return {"series_id": str(n), "start_date": f"2026-08-{day:02d}", "tier": tier}


def test_phase2_latest_date_suffix_is_atomic_and_has_30_vct():
    records = [_series(i, 1) for i in range(1, 6)]
    records += [_series(i, 2) for i in range(6, 31)]
    records += [_series(31, 2, "VCL")] + [_series(i, 3) for i in range(32, 37)]
    dev, holdout = select_latest_vct_holdout(records, 30)
    assert {r.start_date for r in holdout} == {"2026-08-02", "2026-08-03"}
    assert len([r for r in holdout if r.tier == "VCT"]) == 30
    assert {r.start_date for r in dev} == {"2026-08-01"}


def test_phase2_refuses_insufficient_vct_and_appends_only_later_dates(tmp_path):
    records = [_series(i, 1) for i in range(1, 6)] + [_series(i, 2) for i in range(6, 36)]
    root = phase2_root(tmp_path, "phase2-a")
    create_phase2_manifest(root, records, minimum_vct_series=30)
    with pytest.raises(FileExistsError):
        create_phase2_manifest(root, records, minimum_vct_series=30)
    added = append_later_holdout(root, [_series(99, 3)])
    assert added[0]["role"] == "holdout"
    with pytest.raises(ValueError, match="strictly later"):
        append_later_holdout(root, [_series(100, 2)])
    with pytest.raises(ValueError, match="need at least"):
        select_latest_vct_holdout([_series(1, 1)], 30)


def test_phase2_holdout_uses_only_new_series_and_insufficient_new_is_dev_only(tmp_path):
    rows = [_series(1, 1), _series(2, 2), _series(3, 3), _series(4, 3)]
    development, holdout, status = select_new_series_holdout(rows, baseline_series_ids={"1"}, minimum_vct_series=2)
    assert status == "holdout_ready"
    assert {row.series_id for row in holdout} == {"3", "4"}
    assert {row.series_id for row in development} == {"1", "2"}
    root = phase2_root(tmp_path, "too-few-new")
    payload = create_phase2_manifest(root, rows, minimum_vct_series=30, baseline_series_ids={"1"})
    assert payload["status"] == "development_only_insufficient_new_vct"
    assert payload["online_replacement_eligible"] is False
    assert {row["role"] for row in payload["series"]} == {"development"}
    ready_root = phase2_root(tmp_path, "ready-but-not-publishable")
    ready = create_phase2_manifest(ready_root, rows, minimum_vct_series=2, baseline_series_ids={"1"})
    assert ready["final_holdout_evaluation_eligible"] is True
    assert ready["online_replacement_eligible"] is False


def test_baseline_map_resolves_to_its_full_series_or_fails():
    rows = [
        {"map_id": "old-m1", "series_id": "old"},
        {"map_id": "old-m2", "series_id": "old"},
        {"map_id": "new-m1", "series_id": "new"},
    ]
    assert baseline_series_for_maps(rows, {"old-m1"}) == {"old"}
    with pytest.raises(ValueError, match="absent"):
        baseline_series_for_maps(rows, {"unknown"})


def test_catalog_last_row_wins_and_replay_validation_is_read_only(tmp_path):
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(
        "\n".join([
            json.dumps({"map_id": "x", "start_date": "2026-01-01", "v": 1}),
            json.dumps({"map_id": "x", "start_date": "2026-01-02", "v": 2}),
        ]), encoding="utf-8",
    )
    assert last_catalog_rows(catalog)[0]["v"] == 2
    replay = tmp_path / "m.json"
    payload = {"replayData": {"agents": {str(i): "jett" for i in range(10)}, "roster": {str(i): {"team": "A" if i < 5 else "B"} for i in range(10)}, "rounds": [{"roundNum": 1, "winner": "A", "attackerTeam": "A"}]}}
    replay.write_text(json.dumps(payload), encoding="utf-8")
    before = replay.read_bytes()
    verdict = validate_replay({"map_id": "x", "start_date": "2026-01-02"}, replay)
    assert verdict.valid
    assert replay.read_bytes() == before


def _result(map_id: str, day: str, winner: str, *, tier: str = "VCT", roster_a: tuple[str, ...] = ("a1",), roster_b: tuple[str, ...] = ("b1",)) -> MapResult:
    return MapResult(map_id, map_id, day, "sunset", "A", "B", winner, tier, roster_a, roster_b, (SideRound("A", "attack", winner == "A"), SideRound("B", "defense", winner == "A")))


def test_history_is_pre_day_causal_and_vcl_has_lower_elo_weight():
    same_day = [_result("m1", "2026-01-01", "A"), _result("m2", "2026-01-01", "A")]
    first = causal_history_features(same_day)
    assert first["m1"].team_a.elo == ELO_INITIAL
    assert first["m2"].team_a.elo == ELO_INITIAL
    next_day = causal_history_features(same_day + [_result("m3", "2026-01-02", "A")])
    assert next_day["m3"].team_a.elo > ELO_INITIAL
    vct = causal_history_features([_result("vct", "2026-01-01", "A"), _result("after", "2026-01-02", "A")])
    vcl = causal_history_features([_result("vcl", "2026-01-01", "A", tier="VCL"), _result("after", "2026-01-02", "A")])
    assert vct["after"].team_a.elo > vcl["after"].team_a.elo
    assert next_day["m3"].team_a.map_attack_rate > 0.5


def test_aliases_are_explicit_rib_precedes_vlr_and_roster_flags():
    raw = _result("same", "2026-01-01", "A")
    vlr = MapResult("same", "same", "2026-01-01", "sunset", "Alpha Old", "B", "Alpha Old")
    unknown = MapResult("unknown", "unknown", "2026-01-01", "sunset", "No Match", "B", "No Match")
    aliases = [TeamAlias("Alpha Old", "A")]
    assert supplemental_vlr_result(vlr, aliases, known_teams={"A", "B"}).team_a == "A"
    assert supplemental_vlr_result(unknown, [], known_teams={"A", "B"}) is None
    merged = merge_results([raw], [vlr, unknown], aliases)
    assert len(merged) == 1 and merged[0].source == "RIB"
    histories = causal_history_features([raw, _result("later", "2026-01-02", "A", roster_a=("a1", "a2"))])
    assert histories["same"].team_a.roster_missing == 1
    assert histories["later"].team_a.roster_missing == 0
    assert histories["later"].team_a.roster_continuity == 0.5


def test_rib_result_uses_catalog_side_names():
    catalog = {"map_id": "m", "series_id": "s", "start_date": "2026-01-01", "teams": ["Org A", "Org B"], "tier": "VCT"}
    replay = {"map": "sunset", "agents": {"1": "jett", "2": "omen"}, "roster": {"1": {"name": "p1", "team": "A"}, "2": {"name": "p2", "team": "B"}}, "rounds": [{"winner": "A", "attackerTeam": "A"}, {"winner": "A", "attackerTeam": "B"}]}
    result = rib_map_result(catalog, replay)
    assert result is not None
    assert result.winner == "Org A"
    assert result.side_rounds[0].team == "Org A"


def test_history_features_follow_snapshot_attacker_and_four_ablations():
    frame = __import__("pandas").DataFrame({"map_id": ["m", "m"], "attacker": ["A", "B"], "x": [1, 2]})
    features = {
        "m": MapHistoryFeatures(
            TeamHistoryFeatures(1600, 0.7, 0.4, 10, 0.8, 0),
            TeamHistoryFeatures(1400, 0.6, 0.3, 5, 0.5, 1),
        )
    }
    attached = attach_history_features(frame, features)
    assert list(attached["pre_elo_diff"]) == [200.0, -200.0]
    assert list(attached["atk_pre_map_attack_rate"]) == [0.7, 0.6]
    tables = ablation_inputs(frame, baseline_map_ids={"m"}, history=features)
    assert set(tables) == {"baseline", "replay_only", "history_only", "combined"}
    assert "atk_pre_elo" not in tables["baseline"]
    assert "atk_pre_elo" in tables["combined"]


def test_explicit_phase1_feature_contract_is_frozen_without_derived_columns():
    contract = phase1_feature_contract(feature_columns=["live_feature", "map"], model_id="enhanced")
    assert contract["model_id"] == "enhanced"
    assert contract["feature_columns"] == ["live_feature", "map"]
    assert "terminal_t" not in contract["feature_columns"]


def test_phase2_recreates_slot_ids_from_frozen_artifact_vocabularies(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "agent_pool.json").write_text(json.dumps(["jett"]), encoding="utf-8")
    (artifact / "weapon_pool.json").write_text(json.dumps(["vandal"]), encoding="utf-8")
    selection = artifact / "phase1_selection.json"
    selection.write_text("{}", encoding="utf-8")
    snapshots = __import__("pandas").DataFrame({
        "atk_alive_agents": ["jett,unknown-agent"],
        "def_alive_agents": [""],
        "atk_weapon_1": ["vandal"],
        "def_weapon_1": ["unknown-weapon"],
    })
    out = attach_frozen_phase1_categories(snapshots, phase1={
        "selection_source": str(selection),
        "feature_columns": ["atk_alive_id_1", "def_alive_id_1", "atk_weapon_id_1", "def_weapon_id_1"],
    })
    assert int(out.loc[0, "atk_alive_id_1"]) == 2
    assert int(out.loc[0, "atk_alive_id_2"]) == 1
    assert int(out.loc[0, "def_alive_id_1"]) == 0
    assert int(out.loc[0, "atk_weapon_id_1"]) == 2
    assert int(out.loc[0, "def_weapon_id_1"]) == 1


def test_phase2_builder_writes_isolated_audits_and_inputs(tmp_path):
    pd = __import__("pandas")
    replay_root = tmp_path / "replays"
    (replay_root / "maps").mkdir(parents=True)
    catalog = tmp_path / "catalog.jsonl"
    rows = []
    for i, day in ((1, "2026-01-01"), (2, "2026-01-02")):
        replay_path = replay_root / "maps" / f"m{i}.json"
        payload = {
            "replayData": {
                "map": "sunset", "agents": {str(n): "jett" for n in range(10)},
                "roster": {str(n): {"name": f"p{n}", "team": "A" if n < 5 else "B"} for n in range(10)},
                "rounds": [{"roundNum": 1, "winner": "A", "attackerTeam": "A"}],
            }
        }
        replay_path.write_text(json.dumps(payload), encoding="utf-8")
        rows.append({"map_id": f"m{i}", "series_id": f"s{i}", "start_date": day, "tier": "VCT", "teams": ["A", "B"], "rel_path": f"maps/m{i}.json"})
    catalog.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    snapshots = tmp_path / "snapshots.parquet"
    pd.DataFrame({"map_id": ["m1", "m2"], "attacker": ["A", "B"], "x": [1.0, 2.0]}).to_parquet(snapshots, index=False)
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("m1\n", encoding="utf-8")
    failures = tmp_path / "failures.jsonl"
    failures.write_text(json.dumps({"map_id": "missing", "status": 404}) + "\n", encoding="utf-8")
    root = build_phase2_experiment(
        output_base=tmp_path, run_id="trial", catalog_path=catalog, replay_root=replay_root,
        snapshots_path=snapshots, baseline_map_ids_path=baseline, harvest_failures_path=failures,
        phase1_feature_columns=("x",), phase1_model_id="phase1-test",
    )
    assert (root / "split_manifest.json").exists()
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "development_only_insufficient_new_vct"
    assert manifest["online_replacement_eligible"] is False
    assert next(row for row in manifest["series"] if row["series_id"] == "s1")["role"] == "development"
    assert (root / "harvest_audit.json").exists()
    contract = json.loads((root / "phase1_contract.json").read_text(encoding="utf-8"))
    assert contract["model_id"] == "phase1-test"
    assert contract["feature_columns"] == ["x"]
    assert json.loads((root / "harvest_audit.json").read_text(encoding="utf-8"))["harvest_failures"][0]["status"] == 404
    assert len(pd.read_parquet(root / "baseline.parquet")) == 1
    assert len(pd.read_parquet(root / "replay_only.parquet")) == 2
    assert "pre_elo_diff" in pd.read_parquet(root / "combined.parquet")
    assert "phase2_role" in pd.read_parquet(root / "combined.parquet")


def test_harvest_audit_records_bad_file_input(tmp_path):
    dest = tmp_path / "audit.json"
    payload = write_harvest_audit(dest, [], [{"map_id": "x", "status": "bad-file"}])
    assert payload["harvest_failures"] == [{"map_id": "x", "status": "bad-file"}]
    assert dest.exists()


def test_phase2_status_or_edited_assignment_cannot_authorize_scoring(tmp_path):
    rows = [_series(1, 1)] + [_series(i, 2) for i in range(2, 32)]
    root = tmp_path / "run"
    manifest = create_phase2_manifest(root, rows, baseline_series_ids=["1"])
    assert validated_split(root) == manifest
    for change in ({"role": "development"}, {"start_date": "2026-11-01"}, {"tier": "VCL"}):
        edited = {**manifest, "series": [*manifest["series"][:-1], {**manifest["series"][-1], **change}]}
        (root / "split_manifest.json").write_text(json.dumps(edited), encoding="utf-8")
        with pytest.raises(ValueError, match="manifest"):
            validated_split(root)
    (root / "split_manifest.json").write_text('{"status":"holdout_ready"}', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        validated_split(root)


def test_phase2_evaluator_selects_on_development_and_scores_final_holdout_once(tmp_path):
    pd = __import__("pandas")
    run = tmp_path / "phase2" / "eval"
    create_phase2_manifest(
        run,
        [{"series_id": f"base-{i}", "start_date": f"2026-01-0{i}", "tier": "VCT"} for i in range(1, 4)]
        + [{"series_id": f"new-{i}", "start_date": "2026-09-01", "tier": "VCT"} for i in range(30)],
        baseline_series_ids=["base-1", "base-2", "base-3"],
    )
    base_rows = []
    for day in range(1, 4):
        for i in range(4):
            base_rows.append({
                "map_id": f"base-{day}", "round_num": i + 1, "y": i % 2, "x": float(i), "terminal_t": 999.0, "tier": "VCT",
                "phase2_role": "development", "phase2_series_id": f"base-{day}", "phase2_start_date": f"2026-01-0{day}",
            })
    final_rows = []
    for sid in range(30):
        for i in range(2):
            final_rows.append({
                "map_id": f"new-{sid}", "round_num": i + 1, "y": (sid + i) % 2, "x": float(i), "terminal_t": 999.0, "tier": "VCT",
                "phase2_role": "holdout", "phase2_series_id": f"new-{sid}", "phase2_start_date": "2026-09-01",
            })
    baseline = pd.DataFrame(base_rows)
    replay = pd.DataFrame(base_rows + final_rows)
    for frame in (baseline, replay):
        frame["t"] = 0.
        frame["is_main_eval"] = True
        frame["sample_kind"] = "grid"
        frame["is_terminal"] = False
        frame["history_missing"] = 0.0
        frame["atk_pre_elo"] = 1500.0
    # Zero-weight events were still influencing the unweighted score.
    extra = replay.tail(1).copy()
    extra["sample_kind"] = "event"
    terminal = extra.assign(sample_kind="grid", is_terminal=True, is_main_eval=False)
    replay = pd.concat([replay, extra, terminal], ignore_index=True)
    baseline.drop(columns=["history_missing", "atk_pre_elo"]).to_parquet(run / "baseline.parquet", index=False)
    replay.drop(columns=["history_missing", "atk_pre_elo"]).to_parquet(run / "replay_only.parquet", index=False)
    baseline.to_parquet(run / "history_only.parquet", index=False)
    replay.iloc[::-1].to_parquet(run / "combined.parquet", index=False)
    (run / "phase1_contract.json").write_text(
        json.dumps(
            {
                "model_id": "phase1-test",
                "feature_columns": ["x"],
                "history_columns": ["history_missing", "atk_pre_elo"],
            }
        ),
        encoding="utf-8",
    )
    script = Path(__file__).parents[1] / "src" / "lightgbm" / "phase2_eval.py"
    command = [sys.executable, str(script), "--run-dir", str(run)]
    source = run / "baseline.parquet"
    base = pd.read_parquet(source)
    for invalid, message in (
        (base.assign(phase2_start_date="2026-01-04"), "split manifest"),
        (base.assign(phase2_series_id="new-2"), "split manifest"),
        (base.assign(tier="VCL"), "split manifest"),
        (base.drop(columns="tier"), "missing Phase 2 columns"),
    ):
        invalid.to_parquet(source, index=False)
        rejected = subprocess.run(command, capture_output=True, text=True)
        assert rejected.returncode and message in rejected.stderr
        assert not (run / "frozen_selection.json").exists()
    base.to_parquet(source, index=False)
    first = subprocess.run(command, capture_output=True, text=True, check=True)
    result = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    assert first.returncode == 0
    assert result["final_holdout_scored"] is True
    assert result["final_holdout"]["n_series"] == 30
    assert result["final_holdout"]["n"] == 60
    frozen = json.loads((run / "frozen_selection.json").read_text(encoding="utf-8"))
    assert frozen["winner"] == result["winner"] and "final_holdout" not in frozen
    assert frozen["protocol"]["upper_ci95"]["pistol"] == .002
    ledger = pd.read_parquet(run / "final_predictions.parquet")
    assert len(ledger) == 60 and not ledger.duplicated(["map_id", "round_num", "t"]).any()
    assert ledger.candidate_p.between(0, 1).all()
    assert all("terminal_t" not in row["features"] for row in result["development"].values())
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode != 0
    assert "already scored" in second.stderr
    # Acceptance cannot silently generate a new candidate when the old scores are lost.
    reference = tmp_path / "artifact"
    (reference / "models").mkdir(parents=True)
    (reference / "models" / "enhanced.pkl").touch()
    accept = [sys.executable, str(script.with_name("phase2_acceptance.py")),
              "--run-dir", str(run), "--artifact", str(reference)]
    ledger.assign(candidate_p=.73).to_parquet(run / "final_predictions.parquet", index=False)
    failed = subprocess.run(accept, capture_output=True, text=True)
    assert failed.returncode and "modified final prediction ledger" in failed.stderr
    (run / "frozen_selection.json").write_text("{}", encoding="utf-8")
    failed = subprocess.run(accept, capture_output=True, text=True)
    assert failed.returncode and "frozen Phase 2 selection" in failed.stderr
