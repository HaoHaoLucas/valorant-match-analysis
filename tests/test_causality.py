from copy import deepcopy

from fixtures import make_round
from lightgbm.features import features_at
from lightgbm.map_geometry import geometry_for


CAUSAL_KEYS = [
    "atk_alive",
    "def_alive",
    "atk_hp_sum",
    "planted",
    "atk_min_dist_to_site",
    "def_min_dist_to_site",
    "atk_cx",
    "atk_x_1",
    "atk_hp_1",
    "atk_dist_site_min_1",
    "atk_dist_spike_1",
    "atk_smoke_charges_3",
    "ms_since_kill_atk",
    "kills_5s_atk",
    "last_kill_side",
    "atk_smoke_charges",
    "score_atk",
    "nearest_enemy_dist",
]


def test_future_events_do_not_change_features_at_t():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    t = freeze + 2_000
    before = features_at(rnd, replay, t)
    mutated = deepcopy(rnd)
    mutated["events"].extend(
        [
            {
                "type": "kill",
                "t": t + 8_000,
                "actorId": "0",
                "targetId": "6",
                "pos": {"x": 1, "y": 1},
            },
            {
                "type": "plant",
                "t": t + 9_000,
                "actorId": "0",
                "pos": {"x": 9999.0, "y": 9999.0},
            },
            {
                "type": "ability",
                "t": t + 3_000,
                "actorId": "1",
                "ability": "dark-cover",
                "pos": {"x": 0, "y": 0},
            },
            {
                "type": "damage",
                "t": t + 4_000,
                "actorId": "2",
                "targetId": "7",
                "pos": {"x": 0, "y": 0},
            },
            {
                "type": "snapshot",
                "t": t + 1_000,
                "actorId": "0",
                "pos": {"x": 5000.0, "y": 5000.0},
                "viewVector": {"x": 0, "y": 1},
            },
        ]
    )
    mutated["playerStates"]["1"].append(
        {
            "t": t + 5_000,
            "alive": True,
            "health": 1,
            "abilities": [{"id": "dark-cover", "charges": 0}],
        }
    )
    replay2 = deepcopy(replay)
    replay2["rounds"] = [mutated, deepcopy(mutated)]
    replay2["rounds"][1]["roundNum"] = 2
    replay2["rounds"][1]["events"].append(
        {"type": "plant", "t": freeze + 1_000, "actorId": "0", "pos": {"x": -9999.0, "y": -9999.0}}
    )
    after = features_at(mutated, replay2, t)
    for key in CAUSAL_KEYS:
        av, bv = before[key], after[key]
        if av != av and bv != bv:
            continue
        assert av == bv, key


def test_site_distance_uses_frozen_geometry_not_current_plants():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    t = freeze + 2_000
    feats = features_at(rnd, replay, t)
    geom = geometry_for("sunset", replay["bounds"])
    assert geom.sites
    # Current-match plants include the later plant at the A-site-ish coord; features at t
    # are unplanted and must still use frozen sites, not the future plant.
    assert feats["planted"] == 0
    assert feats["atk_min_dist_to_site"] == feats["atk_min_dist_to_site"]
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
    assert abs(feats["atk_min_dist_to_site"] - feats_w["atk_min_dist_to_site"]) < 1e-9


def test_slots_keep_dead_agent_identity():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    # After the defender kill of pid 5 (sage).
    feats = features_at(rnd, replay, freeze + 4_500)
    names = feats["def_alive_agents"].split(",")
    assert "sage" in names
    assert feats["def_alive"] == 4
