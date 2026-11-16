from copy import deepcopy

from fixtures import make_round
from lightgbm.columns import FEATURE_SCHEMA_VERSION, WAVE2_FORM_COLS
from lightgbm.features import features_at
from lightgbm.form_kd import add_kills_from_events


def _two_round_replay():
    rnd1, replay = make_round()
    rnd2, _ = make_round(roundNum=2)
    replay["rounds"] = [rnd1, rnd2]
    return rnd1, rnd2, replay


def test_schema_bumped_for_pid_rebuild():
    assert FEATURE_SCHEMA_VERSION == 4
    assert "atk_map_kills" in WAVE2_FORM_COLS
    assert "atk_pid_1" in WAVE2_FORM_COLS
    assert "def_round_kills_5" in WAVE2_FORM_COLS
    assert "atk_map_kills_3" in WAVE2_FORM_COLS
    assert not any("assist" in c for c in WAVE2_FORM_COLS)


def test_previous_round_kills_in_map_totals_this_round_after_t_excluded():
    rnd1, rnd2, replay = _two_round_replay()
    freeze = float(rnd2["freezetimeEndT"])
    t_before = freeze + 2_000
    t_after = freeze + 4_500

    before = features_at(rnd2, replay, t_before)
    after = features_at(rnd2, replay, t_after)

    for col in WAVE2_FORM_COLS:
        assert col in before
        assert col in after
    assert not any("assist" in k.lower() for k in before)

    # Slot order (agent, pid): jett/0, killjoy/4, omen/1, raze/3, sova/2
    assert before["atk_pid_1"] == "0"
    assert after["atk_pid_1"] == "0"
    # Dead sage keeps slot 4 / pid 5 after the this-round kill.
    assert after["def_alive"] == 4
    assert after["def_pid_4"] == "5"
    assert after["def_hp_4"] == 0.0

    # Round 1 already finished: pid 0 killed pid 5. This-round copy of that kill is at freeze+4000.
    assert before["atk_round_kills_1"] == 0.0
    assert before["atk_map_kills_1"] == 1.0
    assert before["atk_map_kills"] == 1.0
    assert before["def_map_deaths"] == 1.0
    assert before["def_map_kills"] == 0.0
    assert before["atk_map_deaths"] == 0.0

    assert after["atk_round_kills_1"] == 1.0
    assert after["atk_map_kills_1"] == 2.0
    assert after["atk_map_kills"] == 2.0
    assert after["def_map_deaths"] == 2.0

    # Later-round kills must not leak into round 1.
    r1 = features_at(rnd1, replay, t_before)
    assert r1["atk_map_kills"] == 0.0
    assert r1["atk_round_kills_1"] == 0.0


def test_future_kill_and_damage_do_not_create_assists_or_map_kd():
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
                "actorId": "6",
                "targetId": "0",
                "pos": {"x": 1, "y": 1},
            },
            {
                "type": "damage",
                "t": t + 100,
                "actorId": "7",
                "targetId": "1",
                "pos": {"x": 0, "y": 0},
            },
        ]
    )
    after = features_at(mutated, replay, t)
    assert after["atk_map_kills"] == before["atk_map_kills"] == 0.0
    assert after["def_map_kills"] == 0.0
    assert after["atk_map_deaths"] == 0.0
    assert not any("assist" in k.lower() for k in after)


def test_build_dataset_accumulate_matches_replay_priors():
    rnd1, rnd2, replay = _two_round_replay()
    map_kills: dict[str, float] = {}
    map_deaths: dict[str, float] = {}
    add_kills_from_events(map_kills, map_deaths, rnd1["events"])
    later = features_at(rnd2, replay, float(rnd2["freezetimeEndT"]) + 2_000)
    passed = features_at(
        rnd2,
        replay,
        float(rnd2["freezetimeEndT"]) + 2_000,
        map_kills=map_kills,
        map_deaths=map_deaths,
    )
    assert passed["atk_map_kills"] == later["atk_map_kills"] == 1.0
    assert passed["atk_map_kills_1"] == later["atk_map_kills_1"] == 1.0
    assert passed["atk_round_kills_1"] == 0.0
