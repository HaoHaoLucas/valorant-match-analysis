"""Regressions for the action-only evaluation and causal replay inputs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fixtures import make_round, snapshot

from experiments.winprob.evaluation import compare, paired_interval
from experiments.winprob.ultimate import cast_features
from src.lightgbm.features import features_at, position_class
from src.lightgbm.map_geometry import geometry_for
from src.lightgbm.protocol import (
    cache_contract,
    checked_oof,
    expected_oof,
    grid_mask,
    read_cached_oof,
    seal_oof,
)
from src.lightgbm.state import collapse_player_states, state_at_or_before


def tiny():
    return pd.DataFrame(
        {
            "series_id": ["1", "1", "2", "3"],
            "map_id": ["1-m1", "1-m1", "2-m1", "3-m1"],
            "round_num": [1, 1, 13, 13],
            "t": [0, 1000, 0, 0],
            "y": [1, 1, 0, 1],
            "tier": "VCT",
            "validation_fold": [1, 1, 2, 2],
            "role": "development",
            "map": "sunset",
            "action_ms": [0, 1000, 0, 0],
            "planted": [0, 1, 0, 1],
            "atk_alive": 5,
            "def_alive": 5,
            "train_weight": [0.5, 0.5, 1.0, 1.0],
        }
    )


def predictions(frame):
    df = expected_oof(frame)
    df["raw_p"] = np.linspace(0.1, 0.7, len(df))
    df["nested_calibrated_p"] = df.raw_p
    return df


def test_grid_is_preterminal_including_coincident_events_once():
    df = pd.DataFrame(
        {
            "is_main_eval": [True] * 6 + [False],
            "sample_kind": ["grid", "grid_and_event", "event", "grid", "grid", "grid", "grid"],
            "is_terminal": [False] * 5 + [True, False],
            "terminal_t": 5,
            "t": [1, 2, 3, 5, 0, 4, 4],
            "action_ms": [0, 1, 2, 4, -1, 3, 3],
        }
    )
    assert grid_mask(df).tolist() == [True, True, False, False, False, False, False]
    with pytest.raises(ValueError, match="action-grid"):
        grid_mask(df.drop(columns=["is_terminal"]))


@pytest.mark.parametrize(
    "issue",
    ["label", "tier", "fold", "series", "missing", "extra", "duplicate", "key", "nan", "probability", "role"],
)
def test_pairing_fails_closed(issue):
    frame = tiny()
    other = predictions(frame)
    if issue in ("label", "tier", "fold", "series", "key", "nan", "probability"):
        key, value = {
            "label": ("y", 0),
            "tier": ("tier", "VCL"),
            "fold": ("fold", 2),
            "series": ("series_id", "4"),
            "key": ("t", 50),
            "nan": ("raw_p", np.nan),
            "probability": ("raw_p", 1.2),
        }[issue]
        other.loc[0, key] = value
    elif issue == "duplicate":
        other.loc[0, "t"] = 1000
    elif issue == "missing":
        other = other.iloc[1:]
    elif issue == "extra":
        other = pd.concat([other, other.iloc[[0]].assign(t=5000)])
    else:
        frame.loc[0, "role"] = "locked"
    with pytest.raises(ValueError):
        checked_oof(expected_oof(frame), other, ["raw_p"])


def test_cache_contract_and_order(tmp_path):
    import json

    path = tmp_path / "p.parquet"
    frame = tiny()
    p = predictions(frame)
    p.iloc[::-1].to_parquet(path, index=False)
    config = dict(schema=5, model="tcn", config={"window": 21})
    contract = cache_contract(frame, **config)
    with pytest.raises(ValueError, match="unversioned"):
        read_cached_oof(path, frame, contract)
    seal_oof(path, contract, "raw")
    paired = read_cached_oof(path, frame, contract, aligned=True)
    np.testing.assert_array_equal(paired.raw_p, p.raw_p)
    sidecar = path.with_suffix(".contract.json")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    sidecar.write_text(json.dumps({**record, "calibrator": "beta"}), encoding="utf-8")
    with pytest.raises(ValueError, match="cache mismatch"):
        read_cached_oof(path, frame, contract)
    seal_oof(path, contract, "raw")
    for changed in (frame.assign(y=1), frame.assign(validation_fold=4), frame.assign(t=50)):
        with pytest.raises(ValueError, match="cache mismatch"):
            read_cached_oof(path, frame, cache_contract(changed, **config))
    for field in ("protocol", "schema", "calibration_policy", "model", "config"):
        with pytest.raises(ValueError, match="cache mismatch"):
            read_cached_oof(path, frame, {**contract, field: "changed"})
    p.loc[2, "nested_calibrated_p"] = 0.9
    p.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="cache mismatch"):
        read_cached_oof(path, frame, contract)
    seal_oof(path, contract, "raw")
    with pytest.raises(ValueError, match="raw calibration"):
        read_cached_oof(path, frame, contract)


def test_strict_overall_and_inclusive_guard_boundaries():
    from src.lightgbm.protocol import LIMITS, passes_gate

    for scope, limit in LIMITS.items():
        assert passes_gate(scope, 30, limit) is (scope != "overall")
        assert passes_gate(scope, 30, np.nextafter(limit, -np.inf))
        assert not passes_gate(scope, 30, np.nextafter(limit, np.inf))
        assert not passes_gate(scope, 1, -0.5)
        assert not passes_gate(scope, 30, np.nan)


def test_bootstrap_weights_each_round_once_and_guards_are_independent():
    frame = tiny()
    perfect = frame.y.to_numpy(float)
    reference = np.full(4, 0.5)
    partial = perfect.copy()
    partial[:2] = 0.5
    interval = paired_interval(frame, partial, reference)
    assert interval["rounds"] == 3 and interval["delta"] == pytest.approx(-0.5 / 3)
    assert interval == paired_interval(frame, partial, reference)
    assert compare(frame, perfect, reference)["passes"]
    equal = compare(frame, reference, reference)
    assert not equal["passes"] and equal["slices"]["pistol"]["pass"]
    assert not compare(frame.assign(planted=0), perfect, reference)["passes"]
    with pytest.raises(ValueError):
        compare(frame, np.array([0.0, 0.0, np.nan, 0.0]), reference)


def test_first_state_is_never_backfilled_and_unknown_life_is_explicit():
    first = {"t": 10, "health": 10, "money": 300, "weapon": "vandal", "alive": True}
    for timeline in ([], collapse_player_states([first])):
        row = state_at_or_before(timeline, 9)
        assert not row["state_known"]
        assert all(row[key] is None for key in ("health", "hp", "money", "weapon", "alive"))
    assert state_at_or_before(collapse_player_states([first]), 10)["hp"] == 10
    rnd, replay = make_round(freeze=0)
    rnd["playerStates"]["0"][0]["t"] = 1000
    before = features_at(rnd, replay, 0, spatial_v5=True)
    assert before["atk_alive"] == 4 and np.isnan(before["atk_alive_1"])
    assert np.isnan(before["atk_hp_1"])
    assert features_at(rnd, replay, 1000, spatial_v5=True)["atk_alive"] == 5


def test_death_requires_an_explicit_later_life_observation():
    rnd, replay = make_round(freeze=0)
    states = rnd["playerStates"]["5"]
    states[1:] = [
        {"t": 4000, "alive": True},
        {"t": 5000, "money": 200},
        {"t": 6000, "alive": True},
        {"t": 6000, "health": 75},
        {"t": 7000, "armor": 25},
    ]
    assert features_at(rnd, replay, 5000)["def_alive"] == 4
    assert features_at(rnd, replay, 6000)["def_alive"] == 5
    revived = features_at(rnd, replay, 7000)
    assert revived["def_alive"] == 5 and revived["def_hp_sum"] == 4 * 85 + 75


def test_duel_is_causal_and_excluded_from_motion_on_both_boundaries():
    assert position_class(None, 10, [5]) == "unknown"
    assert position_class((0.0, 1.0), 10, []) == "normal"
    assert position_class((1.04, 0.5), 10, [5]) == "anomaly"
    assert position_class((1.4, 0.5), 10, [11]) == "anomaly"
    assert position_class((1.4, 0.5), 25_000, [0]) == "anomaly"
    rnd, replay = make_round(
        freeze=0,
        extra_events=[
            {"type": "ability", "actorId": "0", "t": 2500, "ability": "kill-contract"},
            snapshot(3000, "0", 25_000, 0),
            snapshot(4000, "0", 5, 0),
            snapshot(5000, "0", 6, 0),
        ],
    )
    duel = features_at(rnd, replay, 3000, spatial_v5=True)
    assert duel["atk_alive"] == 5 and duel["atk_position_class_1"] == "duel"
    for stem in ("x", "y", "speed", "dist_site_min", "pos_age"):
        assert np.isnan(duel[f"atk_{stem}_1"])
    assert np.isnan(features_at(rnd, replay, 4000, spatial_v5=True)["atk_speed_1"])
    assert features_at(rnd, replay, 5000, spatial_v5=True)["atk_speed_1"] > 0
    assert features_at(rnd, replay, 3000)["atk_x_1"] > 1


def test_abyss_is_opt_in():
    assert not geometry_for("abyss").sites
    geom = geometry_for("abyss", spatial_v5=True)
    assert set(geom.site_labels) == {"A", "B"}
    assert geom.atk_spawn and geom.def_spawn
    for xy in (*geom.sites, geom.atk_spawn, geom.def_spawn):
        assert position_class(geom.norm_pair(xy), 0, []) == "normal"


def test_no_future_ultimate_or_readiness_and_caster_life_can_change():
    t = np.array([0, 1_000, 2_000, 12_000])
    life = np.ones((4, 5), bool)
    life[2, 1] = False
    events = [
        SimpleNamespace(ability="kill-contract", slot=1, action_ms=1000),
        SimpleNamespace(ability="dark-cover", slot=2, action_ms=0),
    ]
    out = cast_features(t, life, events)
    assert np.isnan(out[0, 1]) and np.isnan(out[0, 4])
    np.testing.assert_equal(out[:, 0], [0, 1, 1, 1])
    np.testing.assert_equal(out[:, 2], [0, 1, 1, 0])
    np.testing.assert_equal(out[:, 3], [0, 1, 0, 1])
    np.testing.assert_equal(out[1:, 4], [1, 0, 1])
