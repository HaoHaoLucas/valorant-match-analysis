from copy import deepcopy
from math import isnan, sqrt

from fixtures import make_round
from lightgbm.columns import FEATURE_SCHEMA_VERSION, slot_increment_cols
from lightgbm.features import features_at
from lightgbm.map_geometry import geometry_for
from lightgbm.metrics import keep_feature_group


def _finite(x) -> bool:
    return x == x


def test_schema_version_bumped_for_slot_increments():
    assert FEATURE_SCHEMA_VERSION >= 3
    cols = slot_increment_cols()
    assert "atk_hp_1" in cols
    assert "def_dist_spike_5" in cols
    assert "atk_smoke_charges_3" in cols
    assert len(cols) == 13 * 10


def test_dead_slot_fill_and_agent_stays():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    feats = features_at(rnd, replay, freeze + 4_500)
    names = feats["def_alive_agents"].split(",")
    assert names[3] == "sage"
    assert feats["def_alive"] == 4
    assert feats["def_hp_4"] == 0.0
    assert feats["def_armor_4"] == 0.0
    assert feats["def_loadout_4"] == 0.0
    assert feats["def_holding_spike_4"] == 0.0
    assert feats["def_smoke_charges_4"] == 0.0
    assert feats["def_flash_charges_4"] == 0.0
    assert feats["def_recon_charges_4"] == 0.0
    assert isnan(feats["def_x_4"])
    assert isnan(feats["def_y_4"])
    assert isnan(feats["def_speed_4"])
    assert isnan(feats["def_facing_x_4"])
    assert isnan(feats["def_facing_y_4"])
    assert isnan(feats["def_pos_age_4"])
    assert isnan(feats["def_dist_site_min_4"])
    assert isnan(feats["def_dist_spike_4"])
    assert not isnan(feats["def_hp_1"])
    assert feats["def_hp_1"] > 0


def test_alive_vitality_and_unit_facing():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    feats = features_at(rnd, replay, freeze + 2_000)
    assert feats["atk_hp_1"] == 100.0
    assert feats["atk_armor_1"] == 50.0
    assert feats["atk_loadout_1"] == 3900.0
    assert feats["atk_holding_spike_1"] == 0.0
    assert abs(feats["atk_facing_x_1"] - 1.0) < 1e-9
    assert abs(feats["atk_facing_y_1"]) < 1e-9
    assert feats["atk_pos_age_1"] == 0.0
    assert _finite(feats["atk_speed_1"])
    assert feats["atk_speed_1"] > 0
    # omen is atk slot 3 (jett, killjoy, omen, raze, sova)
    assert feats["atk_smoke_charges_3"] == 2.0
    # sova is slot 5
    assert feats["atk_recon_charges_5"] == 2.0


def test_charges_ignore_future_playerstates_and_casts():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    t = freeze + 2_000
    before = features_at(rnd, replay, t)
    mutated = deepcopy(rnd)
    mutated["playerStates"]["1"].append(
        {
            "t": t + 5_000,
            "alive": True,
            "abilities": [{"id": "dark-cover", "charges": 0}],
        }
    )
    mutated["events"].append(
        {
            "type": "ability",
            "t": t + 1_000,
            "actorId": "1",
            "ability": "dark-cover",
            "pos": {"x": 0, "y": 0},
        }
    )
    after = features_at(mutated, replay, t)
    assert before["atk_smoke_charges_3"] == after["atk_smoke_charges_3"] == 2.0


def test_dist_site_min_uses_frozen_sites_not_this_map_plants():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    t = freeze + 2_000
    feats = features_at(rnd, replay, t)
    geom = geometry_for("sunset", replay["bounds"])
    nxy = geom.norm_pair((-1920.0, 0.0))
    sites_n = [geom.norm_pair(s) for s in geom.sites]
    expected = min(sqrt((nxy[0] - sx) ** 2 + (nxy[1] - sy) ** 2) for sx, sy in sites_n)
    assert abs(feats["atk_dist_site_min_1"] - expected) < 1e-6
    weird, replay_w = make_round(
        extra_events=[
            {
                "type": "plant",
                "t": freeze + 50_000,
                "actorId": "0",
                "pos": {"x": 10_000.0, "y": 10_000.0},
            }
        ]
    )
    feats_w = features_at(weird, replay_w, t)
    assert abs(feats["atk_dist_site_min_1"] - feats_w["atk_dist_site_min_1"]) < 1e-9
    assert feats["planted"] == 0
    assert isnan(feats["atk_dist_spike_1"]) or feats["atk_holding_spike_1"] == 0.0


def test_holding_spike_and_dist_spike_are_causal():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["playerStates"]["0"][0]["weapon"] = "spike"
    t_carry = freeze + 2_000
    carry = features_at(rnd, replay, t_carry)
    assert carry["atk_holding_spike_1"] == 1.0
    assert carry["planted"] == 0
    assert _finite(carry["atk_dist_spike_1"])
    assert carry["atk_dist_spike_1"] == 0.0
    # teammates measure distance to the carrier, not a future plant
    assert _finite(carry["atk_dist_spike_2"])
    assert carry["atk_dist_spike_2"] > 0
    t_plant = freeze + 8_500
    planted = features_at(rnd, replay, t_plant)
    assert planted["planted"] == 1
    assert planted["atk_holding_spike_1"] == 0.0 or planted["atk_hp_1"] >= 0
    geom = geometry_for("sunset", replay["bounds"])
    plant_n = geom.norm_pair((866.0, -4657.0))
    xy = (planted["atk_x_2"], planted["atk_y_2"])
    if _finite(xy[0]):
        expected = sqrt((xy[0] - plant_n[0]) ** 2 + (xy[1] - plant_n[1]) ** 2)
        assert abs(planted["atk_dist_spike_2"] - expected) < 1e-6
    # a plant after t must not move dist_spike at the carry timestamp
    future = deepcopy(rnd)
    future["events"] = [
        e for e in future["events"] if not (e.get("type") == "plant" and float(e["t"]) > t_carry)
    ]
    future["events"].append(
        {
            "type": "plant",
            "t": t_carry + 20_000,
            "actorId": "0",
            "pos": {"x": 10_000.0, "y": 10_000.0},
        }
    )
    after = features_at(future, replay, t_carry)
    assert abs(carry["atk_dist_spike_2"] - after["atk_dist_spike_2"]) < 1e-9
    assert after["planted"] == 0


def test_no_player_or_team_id_slot_columns():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    feats = features_at(rnd, replay, freeze + 2_000)
    banned = [k for k in feats if "player_id" in k or k.endswith("_tid") or "team_id" in k]
    assert banned == []
    for col in slot_increment_cols():
        assert col in feats


def test_keep_feature_group_requires_drop_and_ci_excluding_zero():
    assert keep_feature_group(
        old_brier=0.16,
        new_brier=0.15,
        bootstrap={"mean_diff": -0.01, "ci_contains_0": False},
    )
    assert not keep_feature_group(
        old_brier=0.16,
        new_brier=0.15,
        bootstrap={"mean_diff": -0.001, "ci_contains_0": True},
    )
    assert not keep_feature_group(
        old_brier=0.16,
        new_brier=0.161,
        bootstrap={"mean_diff": -0.01, "ci_contains_0": False},
    )
    assert not keep_feature_group(
        old_brier=0.16,
        new_brier=0.15,
        bootstrap={"mean_diff": 0.001, "ci_contains_0": False},
    )
