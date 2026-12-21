"""No scoring until a single candidate, unchanged rules and a complete unseen cohort are sealed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fixtures import make_round, snapshot

from experiments.winprob import blind
from experiments.winprob.acquire import compatible, eligible, event_spec, replay_profile
from experiments.winprob.data import read, write
from experiments.winprob.inventory import eligibility, independent_snapshots

PREVIOUS = [{"series_id": "1", "start_date": "2026-08-31"}]


@pytest.mark.parametrize("first", ["repository", "distribution"])
def test_serving_import_keeps_sibling_source_packages_available(first):
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
from pathlib import Path
import lightgbm

src = Path('src').resolve()
if sys.argv[1] == 'distribution':
    assert hasattr(lightgbm, 'Booster')
    sys.path.insert(0, str(src))
else:
    assert Path(lightgbm.__file__).resolve().parent == src / 'lightgbm'

from api.local_lightgbm import local_lightgbm_module
from api.models.lightgbm import _import_train
trainer = _import_train()
assert hasattr(trainer.lgb, 'Booster')
for name in ('map_meta', 'splits'):
    assert Path(local_lightgbm_module(name).__file__).resolve() == src / 'lightgbm' / (name + '.py')
assert sys.modules['lightgbm'] is trainer.lgb
assert str(src) in sys.path
import crosswalk.store as cw
assert Path(cw.__file__).resolve().parent == src / 'crosswalk'
from src.lightgbm.phase2_eval import lgb
assert lgb is trainer.lgb and str(src) in sys.path
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script, first],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src") if first == "repository" else ""},
        check=True,
    )


def new_map():
    return {
        "map_id": "2-m1",
        "map_number": 1,
        "series_maps": 1,
        "event_id": 7,
        "teams": ["A", "B"],
        "series_id": 2,
        "tier": "VCT",
        "completed": True,
        "start_date": "2026-09-01",
    }


def test_inventory_excludes_seen_and_same_day_and_rejects_partial_series():
    new = {"id": "2", "dayId": "2026-09-01", "status": "completed", "scoreA": 2, "scoreB": 1}
    matches = [
        new,
        {**new, "id": "1"},
        {**new, "id": "3", "dayId": "2026-08-31"},
        {**new, "id": "4", "status": "live"},
    ]
    assert list(eligible(matches, PREVIOUS)) == ["2"]
    row = new_map()
    assert eligibility([row], PREVIOUS) == ("2026-08-31", 1)
    for edit in (
        {"series_id": 1},
        {"series_id": "01", "map_id": "01-m1"},
        {"start_date": "2026-08-31"},
        {"tier": "VCL"},
        {"completed": False},
        {"series_maps": 3},
        {"map_id": "3-m1"},
    ):
        with pytest.raises(ValueError):
            eligibility([{**row, **edit}], PREVIOUS)
    with pytest.raises(ValueError):
        eligibility([row, row], PREVIOUS)


def test_event_only_replay_cannot_supply_action_clock():
    payload = {
        "replayData": {
            "source": "riot",
            "rounds": [
                {
                    "winner": "B",
                    "attackerTeam": "B",
                    "winType": "opponentEliminated",
                    "events": [{"t": 4, "type": "kill"}, {"t": 4, "type": "snapshot"}],
                }
            ],
        }
    }
    profile = replay_profile(payload)
    assert profile["usable"] == profile["with_freeze"] == 0 and profile["snapshots"] == 1
    assert independent_snapshots(payload) == 0
    assert not compatible(new_map(), payload)


@pytest.mark.parametrize(
    "when,changes",
    [
        (500, {}),
        (2000, {}),
        (2500, {}),
        (3000, {}),
        (4000, {}),
        (1100, {"actorId": None}),
        (1100, {"actorId": "substitute"}),
        (1100, {"pos": None}),
        (1100, {"pos": {"x": float("nan"), "y": 1}}),
        (1100, {"pos": {"x": 50000, "y": 1}}),
    ],
)
def test_only_a_real_independent_observation_visible_before_terminal_can_qualify(when, changes):
    rnd, replay = make_round(freeze=1000, winType="bombDefused", winner="B")
    sample = snapshot(when, "1", 15, 25)
    rnd["events"] = [
        {**sample, **changes},
        {"t": 2000, "type": "plant", "actorId": "0"},
        {"t": 3000, "type": "defuse", "actorId": "6"},
    ]
    payload = {"replayData": replay}
    assert not compatible(new_map(), payload)
    rnd["events"][0] = snapshot(1100, "1", 15, 25)
    assert compatible(new_map(), payload)
    # A discrete snapshot can replace the independent position before it is ever read.
    rnd["events"].append(snapshot(2000, "1", 34, 25))
    assert not compatible(new_map(), payload)


def test_dead_or_missing_player_cannot_qualify_a_blind_map():
    rnd, replay = make_round(freeze=1000, winType="bombDefused")
    rnd["events"] = [
        {"type": "kill", "t": 1050, "targetId": "1", "actorId": "6"},
        snapshot(1100, "1", 15, 25),
        {"type": "defuse", "t": 3000, "actorId": "6"},
    ]
    payload = {"replayData": replay}
    assert not compatible(new_map(), payload)
    rnd["events"][1]["actorId"] = "2"
    assert compatible(new_map(), payload)
    rnd["playerStates"]["reserve"] = rnd["playerStates"].pop("2")
    assert not compatible(new_map(), payload)


def test_future_event_catalog_requires_valid_vct_metadata():
    next_event = {
        "event_id": 500,
        "tier": "VCT",
        "circuit": "Valorant Champions Tour 2027",
        "event_name": "VCT 2027",
        "slug": "vct-2027",
    }
    assert event_spec(500, [], next_event) == ("VCT 2027", "vct-2027", next_event["circuit"])
    for change in ({"event_id": 1}, {"tier": "VCL"}, {"slug": "../segment"}):
        with pytest.raises(ValueError, match="VCT"):
            event_spec(500, [], {**next_event, **change})


def test_insufficient_series_does_not_even_predict_then_one_shot(tmp_path, monkeypatch):
    root = tmp_path / "blind"
    write(root / "freeze.json", {"winner": {"name": "example", "passes": True}})
    monkeypatch.setattr(blind, "verify", lambda *_: read(root / "freeze.json"))
    state = {"enough": False, "batches": {}, "complete_series": 29}
    monkeypatch.setattr(blind, "inventory", lambda *_: (state, [new_map()]))
    calls = []

    def predict(*_):
        calls.append(1)
        f = pd.DataFrame(
            {
                "map_id": [f"{i}-m1" for i in range(30)],
                "series_id": [str(i) for i in range(30)],
                "round_num": 1,
                "t": 0.0,
                "y": [1, 0] * 15,
                "action_ms": 0.0,
                "planted": [0, 1] * 15,
                "atk_alive": 5,
                "def_alive": 5,
                "map": "sunset",
                "reference": 0.5,
                "candidate": [0.75, 0.25] * 15,
            }
        )
        return f, {"candidate": 0.1, "reference": 0.1}

    monkeypatch.setattr(blind, "predict_records", predict)
    insufficient = blind.score(tmp_path, tmp_path)
    assert not insufficient["scored"] and not calls and not (root / "cohort.json").exists()
    state.update(enough=True, complete_series=30)
    with pytest.raises(ValueError, match="insufficient distinct"):
        blind.score(tmp_path, tmp_path)
    assert not (root / "cohort.json").exists() and not calls
    monkeypatch.setattr(blind, "check_cohort_inputs", lambda *_: None)
    # A crash just after sealing both predictions must never cause another prediction call.
    real_compare = blind.compare

    def interrupted(*_):
        raise InterruptedError

    monkeypatch.setattr(blind, "compare", interrupted)
    with pytest.raises(InterruptedError):
        blind.score(tmp_path, tmp_path)
    assert (root / "ledger" / "receipt.json").exists() and len(calls) == 1
    monkeypatch.setattr(blind, "compare", real_compare)
    result = blind.score(tmp_path, tmp_path)
    assert len(calls) == 1 and result["scored"] and result["recommend_switch"]
    assert not result["automatic_switch"] and read(root / "final.json")["predicted_ticks"] == 30
    with pytest.raises(FileExistsError):
        blind.score(tmp_path, tmp_path)
    assert len(calls) == 1


def test_seal_is_exclusive_and_changed_rules_invalidate_trial(tmp_path, monkeypatch):
    root = tmp_path / "blind"
    blind.seal(root / "freeze.json", {"rules": {}})
    with pytest.raises(FileExistsError):
        blind.seal(root / "freeze.json", {"rules": blind.rules()})
    with pytest.raises(ValueError, match="frozen trial"):
        blind.verify(tmp_path, tmp_path)


def test_all_maps_must_project_before_freezing_cohort(tmp_path, monkeypatch):
    from types import SimpleNamespace

    root = tmp_path / "blind"
    write(root / "freeze.json", {"winner": {"name": "example", "passes": True}})
    write(root / "candidate.json", {"categories": {}})
    records = [
        {**new_map(), "series_id": i, "map_id": f"{i}-m1", "batch": "event-7", "rel_path": f"{i}-m1.json"}
        for i in range(2, 32)
    ]
    for record in records:
        path = root / record["batch"] / record["rel_path"]
        write(path, {"replayData": {}})
        record["sha256"] = blind.file_digest(path)
    state = {"enough": True, "complete_series": 30, "batches": {}}
    monkeypatch.setattr(blind, "verify", lambda *_: read(root / "freeze.json"))
    monkeypatch.setattr(blind, "inventory", lambda *_: (state, records))
    calls = []

    def project(record, *_):
        calls.append(record["map_id"])
        frame = pd.DataFrame(
            [dict(map_id=record["map_id"], series_id=record["series_id"], tier="VCT", round_num=1, t=1000)]
        )
        return SimpleNamespace(rows=frame if len(calls) < 30 else frame.iloc[:0])

    monkeypatch.setattr(blind, "project", project)
    monkeypatch.setattr(blind, "predict_records", lambda *_: pytest.fail("predicted before eligibility"))
    with pytest.raises(ValueError, match="action grid"):
        blind.score(tmp_path, tmp_path)
    assert len(calls) == 30
    assert not (root / "cohort.json").exists() and not (root / "ledger").exists()


def test_selection_checks_actual_intervals_provenance_and_parents(tmp_path):
    from src.lightgbm.protocol import file_digest

    (tmp_path / "oof").mkdir()
    write(tmp_path / "manifest.json", {})
    default = tmp_path / "oof/enhanced.parquet"
    default.write_bytes(b"historical")

    def save(name, score, pistol, prior="", overall=-0.001):
        path = tmp_path / "oof" / f"{name}.parquet"
        path.write_bytes(name.encode())
        info = {
            "config": {"seeds": [0, 1, 2], "inputs": {"recipe": {"prior": prior}}},
            "metrics": {"brier_round_macro": score},
            "oof_sha256": file_digest(path),
            "scope": "development",
        }
        write(tmp_path / "results" / f"{name}.json", info)
        slices = {
            key: {"n": 100, "series": 10, "ci95": [-0.002, -0.001], "pass": True} for key in blind.LIMITS
        }
        slices["pistol"].update(ci95=[0.0, pistol], **{"pass": pistol <= 0.002})
        slices["overall"].update(ci95=[-0.002, overall], **{"pass": overall < 0})
        slices["overall"]["candidate"] = info["metrics"]
        report = {
            "slices": slices,
            "passes": pistol <= 0.002 and overall < 0,
            "limits": blind.LIMITS,
            "bootstrap": {"series_resamples": blind.RESAMPLES, "seed": blind.SEED},
            "candidate_sha256": file_digest(path),
            "scope": "development",
            "model": name,
            "reference": "enhanced",
            "reference_sha256": file_digest(default),
            "prediction_missing": 0,
            "manifest": file_digest(tmp_path / "manifest.json"),
        }
        write(tmp_path / "paired/enhanced" / f"{name}.json", report)

    save("v5_bad", 0.12, 0.00201)
    save("v5_ok", 0.13, 0.002)
    save("v5_extra", 0.10, 0.001, "vlr")
    save("v5_uncertain", 0.11, 0.001, overall=0.00001)
    assert blind.choose(tmp_path, ["v5_uncertain", "v5_ok"])[0]["name"] == "v5_ok"
    assert not blind.choose(tmp_path, ["v5_uncertain"])[0]["passes"]
    assert blind.choose(tmp_path, ["v5_ok", "v5_bad"])[0]["name"] == "v5_ok"
    with pytest.raises(ValueError, match="RIB-only"):
        blind.choose(tmp_path, ["v5_extra"])
    stale = tmp_path / "paired/enhanced/v5_bad.json"
    data = read(stale)
    data["slices"]["pistol"]["pass"] = True
    write(stale, data)
    with pytest.raises(ValueError, match="inconsistent paired"):
        blind.choose(tmp_path, ["v5_bad"])
    default.write_bytes(b"drifted")
    with pytest.raises(ValueError, match="stale paired"):
        blind.choose(tmp_path, ["v5_ok"])


def test_init_score_must_be_added_exactly_once_after_serialization():
    # Use an isolated process so the local lightgbm package cannot mask the installed library.
    script = """
from experiments.winprob.tree import fit, probability
from src.lightgbm.train import lgb
import numpy as np
from scipy.special import expit
rng = np.random.default_rng(9)
x = rng.normal(size=(600, 4))
prior = np.tanh(x[:, 0])
y = (rng.random(len(x)) < expit(prior + x[:, 1])).astype(int)
ids = np.arange(len(x))
params = dict(objective="binary", metric="None", num_threads=1, verbosity=-1, seed=42)
m, rounds = fit(x, y, np.ones(len(x)), [], ids, ids[:500], ids[500:], params, prior)
loaded = lgb.Booster(model_str=m.model_to_string())
actual = probability(loaded, x, prior, threads=1)
margin = m.predict(x, raw_score=True, num_threads=1)
np.testing.assert_allclose(actual, expit(margin + prior), atol=1e-12, rtol=0.)
assert not np.allclose(actual, expit(margin))
assert not np.allclose(actual, expit(margin + 2 * prior))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=True,
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )


def test_artifact_projection_matches_all_columns_needed_for_serving(tmp_path):
    from api.local_lightgbm import local_lightgbm_module
    from api.models.lightgbm import _artifact_frame

    map_meta = local_lightgbm_module("map_meta")
    manifest_version = local_lightgbm_module("splits").MANIFEST_VERSION

    raw = pd.DataFrame(
        {
            "map_id": ["1-m1", "1-m1", "2-m1"],
            "series_id": [1, 1, 2],
            "tier": "VCT",
            "round_num": [1, 2, 3],
            "t": [0.0, 10.0, 20.0],
            "action_ms": [0.0, 10.0, 20.0],
            "atk_alive_agents": ["iso,omen", "iso", "cypher"],
            "atk_weapon_1": ["op", "vandal", "vandal"],
            "atk_pid_1": ["15", "16", "17"],
            "is_main_eval": [True, False, True],
            "sample_kind": "grid",
            "terminal_t": 10.0,
            "is_terminal": [False, True, False],
            "y": [1, 1, 0],
            "planted": [0, 1, 0],
            "replay_ms_since_plant": [-1, 2000, -1],
            "loadout_diff": [1.0, 2000.0, 3.0],
            "unused": "not requested",
            **{f"x_{i}": [2 * i, i, i + 1] for i in range(24)},
        }
    )
    path = tmp_path / "small.parquet"
    raw.to_parquet(path, index=False)
    paths = {
        f"{k}_path": tmp_path / (k + (".parquet" if k == "meta" else ".json"))
        for k in ("meta", "manifest", "agent", "weapon", "pid")
    }
    series = [
        {
            "series_id": str(i),
            "tier": "VCT",
            "start_date": f"2026-01-0{i}",
            "role": "development",
            "validation_fold": i,
        }
        for i in (1, 2)
    ]
    pd.DataFrame({"map_id": ["1-m1", "2-m1"], "start_date": [r["start_date"] for r in series]}).to_parquet(
        paths["meta_path"], index=False
    )
    write(
        paths["manifest_path"],
        {"series": series, "schema_version": manifest_version, "n_folds": 2, "cutoff_date": "2026-01-03"},
    )
    for key, vocab in [("agent", ["iso", "omen"]), ("weapon", ["vandal"]), ("pid", ["15"])]:
        write(paths[key + "_path"], vocab)
    full, _ = map_meta.attach_time_and_agents(raw, **paths)
    features = [
        "atk_alive_id_1",
        "atk_weapon_id_1",
        "atk_pid_id_1",
        "spike_ms_left",
        "loadout_diff",
        "planted",
        *[f"x_{i}" for i in range(24)],
    ]
    projected = _artifact_frame(path, features, map_meta, paths)
    assert "unused" not in projected.columns and set(features) <= set(projected)
    pd.testing.assert_frame_equal(projected, full[projected.columns])
