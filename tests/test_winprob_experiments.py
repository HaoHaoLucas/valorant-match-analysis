from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from experiments.winprob.data import BASE
from experiments.winprob.frozen import calibrate, calibrator
from experiments.winprob.hud import matched, project_round
from experiments.winprob.mixture import forward
from experiments.winprob.prior import day_features, previous, rolling
from experiments.winprob.revival import correct, legacy_drops
from experiments.winprob.tactical import (
    UNIT,
    approach,
    callouts,
    formation,
    region_features,
)
from experiments.winprob.vlr import duplicates, identity_dates, side_history
from src.lightgbm.history import MapResult, SideRound
from src.team_analysis.event_regions import UNKNOWN, assign_xy, definitions


def history(n, day):
    r = MapResult(
        f"{n}-m1",
        str(n),
        day,
        "sunset",
        "A",
        "B",
        "A",
        roster_a=tuple("abcde"),
        roster_b=tuple("fghij"),
        side_rounds=(SideRound("A", "attack", True), SideRound("B", "defense", False)),
    )
    return {"result": asdict(r), "players": {"a": [3, 1, 5]}}


def test_history_coverage_is_keyed_and_requires_the_same_attack_and_date():
    from experiments.winprob.sources import match_coverage, population

    frame = pd.DataFrame(
        {
            "map_id": ["a", "b", "a"],
            "series_id": ["1", "2", "1"],
            "round_num": 1,
            "attacker": "A",
            "start_date": "2026-01-02",
        }
    )
    ledger = frame.iloc[[1, 0]].assign(supplement_teams=[1, 2])
    counts = match_coverage(frame, ledger)
    assert counts.tolist() == [2, 1, 2]
    assert population(frame, counts == 2) == {"ticks": 2, "series": 1, "rounds": 1}
    for bad in (
        ledger.assign(attacker="B"),
        ledger.assign(start_date="2026-01-03"),
        ledger.assign(supplement_teams=3),
    ):
        with pytest.raises(ValueError, match="coverage"):
            match_coverage(frame, bad)


def test_ensemble_members_are_predeclared_and_cost_matched():
    from experiments.winprob.ensemble import GROUPS, tree_config, validate_group

    for name, members in GROUPS.items():
        cfg = {"method": "equal_mean", "components": list(members), "parents": dict.fromkeys(members)}
        assert validate_group(name, cfg) and len(members) == 3
        assert not validate_group(name, {**cfg, "components": members[::-1]})
        assert not validate_group(name, {**cfg, "parents": {}})
    tree = {"seeds": [3, 4, 5], "inputs": {"recipe": {"prior": ""}}}
    assert tree_config("v5_seeds_345", tree) and not tree_config("v5_enhanced", tree)


def test_postplant_experiment_switches_only_on_observed_plants():
    from experiments.winprob.ensemble import route

    pre = np.array([0.2, 0.3, 0.4, 0.5])
    post = 1.0 - pre
    a = route([0, 0, 1, 1], pre, post)
    b = route([0, 0, 0, 0], pre, np.ones(4))
    np.testing.assert_array_equal(a[:2], b[:2])
    np.testing.assert_array_equal(a[2:], post[2:])
    for flags in ([0, 0, np.nan, 1], [0, 1], [1, 1, 0, 2]):
        with pytest.raises(ValueError, match="plant"):
            route(flags, pre, post)


def test_plant_step_never_pairs_gaps_or_round_boundaries():
    from experiments.winprob.stability import leave_one_out, plant_step

    frame = pd.DataFrame(
        {
            "series_id": ["1", "1", "1", "2", "2"],
            "map_id": ["a", "a", "a", "b", "b"],
            "round_num": [1, 1, 2, 1, 1],
            "t": [0, 1000, 0, 0, 2000],
            "action_ms": [0, 1000, 0, 0, 2000],
            "planted": [0, 1, 1, 0, 1],
            "y": 1,
        }
    )
    p = np.array([0.2, 0.7, 0.9, 0.2, 0.8])
    ref = np.full_like(p, 0.5)
    result = plant_step(frame, p, ref)
    assert result["transitions"] == 1 and result["candidate"]["mean_abs"] == pytest.approx(0.5)
    assert result["reference"]["mean_abs"] == 0.0
    stats = leave_one_out(frame, p, ref)
    assert stats["min"] == pytest.approx(((0.64 + 0.09) / 2 + 0.01) / 2 - 0.25)
    assert stats["max"] == pytest.approx((0.64 + 0.04) / 2 - 0.25)


def test_causal_prior_excludes_same_day_scores_and_late_player_links():
    past = [history(0, "2026-04-01"), history(1, "2026-04-02"), history(2, "2026-04-03")]
    past[0]["player_known_after"] = {"a": "2026-04-02"}
    rows, players = previous(past, "2026-04-02")
    assert len(rows) == 1 and not rows[0].roster_a and "a" not in players
    assert previous(past, "2026-04-03")[1]["a"][0] == 6
    target = replace(rows[0], map_id="x-m1", start_date="2026-04-02")
    x = day_features(past, [target], "2026-04-02")
    past[1]["players"]["a"][0] += 1000
    y = day_features(past, [replace(target, winner="B", side_rounds=())], "2026-04-02")
    for key in x:
        np.testing.assert_array_equal(x[key], y[key])
    past[0]["known_after"] = "2026-04-04"
    assert not previous(past, "2026-04-02")[0]


def test_prior_rolling_never_fits_on_target_day():
    days = ["2026-04-01", "2026-04-02", "2026-04-02", "2026-04-03"]
    maps = [history(i, day) for i, day in enumerate(days)]
    f = pd.DataFrame(
        {
            "map_id": np.repeat([m["result"]["map_id"] for m in maps], 2),
            "start_date": np.repeat(days, 2),
            "tier": "VCT",
            "attacker": ["A", "B"] * 4,
            "y": [1, 0] * 4,
        }
    )
    prior, _, fit = rolling(f, maps)
    f.loc[2:, "y"] = 0
    changed, _, _ = rolling(f, maps)
    np.testing.assert_equal(prior[:6], changed[:6])
    assert [d["fit_rounds"] for d in fit["days"]] == [0, 2, 6]
    assert prior[0] == prior[1] == 0.0
    f["validation_fold"] = [None, None, 1, 1, 1, 1, 1, 1]
    _, _, held = rolling(f, maps)
    assert [d["fit_rounds"] for d in held["days"]] == [0, 2, 2]
    assert held["days"][-1]["last_fit"] == "2026-04-01"


def test_vlr_identity_and_duplicate_controls_are_conservative():
    entry = {
        "rib_start_date": "2026-04-02",
        "vlr_played_at": "2026-04-03T01:00:00",
        "rib_teams": ["A", "B"],
        "players": {"a": {"vlr_player_id": 1}, "b": {"vlr_player_id": 2}},
    }
    cw = {
        "maps": {"a": entry, "locked": {**entry, "rib_teams": ["C", "D"]}},
        "vlr_to_rib_players": {"1": "a", "2": "b"},
        "team_order_conflicts": [],
        "player_conflicts": ["b"],
        "conflicting_map_players": [],
    }
    teams, players = identity_dates(cw, {"a"})
    assert teams == {"A": "2026-04-03", "B": "2026-04-03"} and players == {"a": "2026-04-03"}
    rec = MapResult("a", "1", "2026-04-02", "sunset", "B", "A", "A")
    assert duplicates([rec]) == {(f"2026-04-0{d}", "A", "B") for d in [1, 2, 3]}
    econ = [
        {"team": "a", "won": 1, "round_num": 1, "side": "atk"},
        {"team": "b", "won": 0, "round_num": 1, "side": None},
    ]
    assert len(side_history(econ, {"a": "A", "b": "B"}, {"A": 1, "B": 0})) == 2
    assert not side_history(econ, {"a": "A", "b": "B"}, {"B": 1})
    assert not side_history(econ * 2, {"a": "A", "b": "B"}, {"A": 2})


def test_polygon_batches_match_repository_assignment_including_unknown_and_bounds():
    rng = np.random.default_rng(27)
    xy = np.vstack([rng.random((32, 2)), [[0.0, 0.0], [1.0, 1.0], [np.nan, 0.7], [1.1, 0.3]]])
    for name, config in definitions()["maps"].items():
        regions, _ = callouts(name, xy)
        labels = [config["regions"][r]["id"] if r >= 0 else UNKNOWN for r in regions]
        expected = [assign_xy(point, {"map_name": name, "bounds": UNIT}) for point in xy]
        assert labels == expected, name
    assert (callouts("unknown", xy)[0] == -1).all()


def test_tactical_features_are_invariant_and_never_bridge_position_gaps():
    rng = np.random.default_rng(17)
    xy = rng.random((12, 2, 5, 2))
    hp = rng.random((12, 2, 5)) * 100
    equipment = rng.random((12, 2, 5)) * 4000
    plant = rng.random((12, 2))
    xy[2, 0] = np.nan
    rounds, times = np.repeat([1, 2], 6), np.arange(len(xy)) * 1000.0

    def calculate(points, health, load):
        return {
            **formation(points, health, load, plant),
            **region_features("sunset", points, load),
            **approach("sunset", points, rounds, times),
        }

    a = calculate(xy, hp, equipment)
    b = calculate(xy[:, :, ::-1], hp[:, :, ::-1], equipment[:, :, ::-1])
    for key, v in a.items():
        np.testing.assert_allclose(v, b[key], equal_nan=True)
    assert np.isnan(a["atk_site_approach"][:11]).all()
    assert np.isfinite(a["atk_site_approach"][11])
    assert np.isfinite(a["def_site_approach"][5])


def test_repaired_drop_uses_earlier_revived_hp_and_preserves_historical_control():
    time = np.arange(12) * 1000.0
    frame = pd.DataFrame(
        {"map_id": "x", "round_num": 1, "action_ms": time, "t": time, "pause_ms_removed": 0.0}
    )
    hp = np.array([100, 0, 0, 100, 100, 100, 100, 100, 20, 20, 20, 20])
    x = np.zeros((len(frame), len(BASE)))
    for side in ("atk", "def"):
        frame[f"{side}_hp_sum"] = hp
        x[:, BASE.index(f"{side}_hp_sum")] = hp
        for j in range(1, 6):
            frame[f"{side}_hp_{j}"] = hp if j == 1 else 0.0
    replay = {
        "rounds": [
            {"roundNum": 1, "attackerTeam": "A", "events": [{"type": "kill", "targetId": "x", "t": 1000.0}]}
        ]
    }
    legacy = legacy_drops(frame, {"A": ["x"], "B": ["other"]}, replay, frame)
    assert legacy["atk_hp_drop_5s"][8] == 0 and legacy["def_hp_drop_5s"][8] == 80
    correct(frame, x)
    assert x[8, BASE.index("atk_hp_drop_5s")] == 80
    with pytest.raises(ValueError, match="one-second"):
        correct(frame.drop(index=3), np.delete(x, 3, axis=0))


def test_hud_never_backfills_or_guesses_ambiguous_or_unbounded_values():
    rows = pd.DataFrame({"attacker": "A", "action_ms": [0.0, 1000.0, 2000.0, 5000.0]})
    player = {
        "player_uid": "p",
        "team_uid": "a",
        "rib_team": "A",
        "agent": "omen",
        "roster_status": "sources_agree",
    }
    slot = {
        **player,
        "identity_method": "roster",
        "ultimate": {"points": 4, "required": 8, "ready": False, "confidence": 0.99},
    }
    reading = {
        "phase": "live",
        "slots": [slot],
        "action_window": {"action_ms": 900.0, "error_ms": 200.0, "end_ms": 1100.0},
    }
    doc = {
        "alignment": {"latency_uncertainty_ms": 50.0, "same_layout_replay_fully_verified": True},
        "roster": [player],
        "timeline": [reading],
    }
    x = project_round(doc, rows, Counter())
    assert np.isnan(x[[0, 1, 3]]).all()
    assert x[2, 0] == 0.5 and x[2, 1] == 1 and x[2, 2] == 0 and x[2, 3] == 1
    for changed in (
        {"phase": "replay"},
        {"slots": [slot, slot]},
        {"action_window": None},
        {"slots": [{**slot, "correction": "derived"}]},
        {"slots": [{**slot, "identity_method": "mixed_team_conflict"}]},
        {
            "slots": [
                {
                    **slot,
                    "identity_method": "name_exact",
                    "differences": [
                        {"field": "agent", "status": "pending", "video": "sage", "rib": "omen"},
                    ],
                }
            ]
        },
        {"slots": [{**slot, "differences": [{"field": "identity", "status": "pending"}]}]},
        {"action_window": {**reading["action_window"], "clock_fit_error_ms": 170}},
    ):
        bad = {**doc, "timeline": [{**reading, **changed}]}
        assert np.isnan(project_round(bad, rows, Counter())).all()
    assert np.isnan(project_round({**doc, "roster": [player, player]}, rows, Counter())).all()
    doc["alignment"]["clock_fit_error_ms"] = 300.0
    assert np.isnan(project_round(doc, rows, Counter())).all()
    doc["alignment"]["clock_fit_error_ms"] = 150.0
    doc["alignment"]["segments"] = [
        {
            "video_start_ms": 5000,
            "video_end_ms": 8000,
            "action_start_ms": 0,
            "action_end_ms": 3000,
            "clock_fit_error_ms": 150,
            "latency_uncertainty_ms": 50,
            "error_ms": 200,
        }
    ]
    reading["video_ms"] = 5900
    np.testing.assert_equal(project_round(doc, rows, Counter()), x)
    reading["video_ms"] = 5850
    assert np.isnan(project_round(doc, rows, Counter())).all()
    reading["video_ms"] = 5900
    doc["alignment"]["segments"][0]["error_ms"] = 230
    assert np.isnan(project_round(doc, rows, Counter())).all()
    del doc["alignment"]["segments"]
    doc["alignment"]["latency_uncertainty_ms"] = None
    assert np.isnan(project_round(doc, rows, Counter())).all()


def test_hud_and_prior_fusion_fit_only_earlier_folds_and_same_grid():
    f = pd.DataFrame(
        {
            "validation_fold": [1, 1, 2, 2, 3, 3],
            "tier": "VCT",
            "start_date": pd.date_range("2026-04-01", periods=6),
            "y": [1, 0] * 3,
            "map_id": list("abcdef"),
            "round_num": 1,
            "train_weight": 1.0,
            "planted": 0,
            "atk_alive": 5,
            "def_alive": 5,
        }
    )
    tree = np.full(len(f), 0.5)
    prior = np.asarray([1.0, -1.0] * 3)
    a = forward(f, tree, prior)[0]
    x = prior[:, None].copy()
    x[3, 0] = np.nan
    hud, _ = matched(f, tree, x)
    f.loc[2:, "y"] = 0
    b = forward(f, tree, prior)[0]
    hud2, _ = matched(f, tree, x)
    np.testing.assert_equal(a[:4], b[:4])
    np.testing.assert_equal(hud[:4], hud2[:4])
    assert a[0] == 0.5 and a[2] > 0.5
    assert np.isnan(hud[[0, 1, 3]]).all() and hud[2] > 0.5
    assert np.isnan(matched(f.assign(validation_fold=5), tree, x)[0]).all()


@pytest.mark.parametrize("name", ["beta", "raw", "blend_beta_0.5"])
def test_serialized_calibration_is_consistent(name):
    frame = pd.DataFrame({"tier": "VCT", "train_weight": 1.0, "planted": 0, "y": [0, 1] * 10})
    p = expit(np.arange(len(frame)) - 10)
    spec = calibrator(name, frame, p)
    assert np.isfinite(calibrate(spec, p)).all()
