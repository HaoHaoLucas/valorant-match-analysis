"""Time-slice life state, telemetry freshness, and round-boundary regressions."""

from __future__ import annotations

import pandas as pd

from fixtures import make_round, snapshot
from team_analysis.stances import build_stances


def scenario(seconds=12):
    rnd, replay = make_round()
    freeze = rnd["freezetimeEndT"]
    rnd["durationMs"] = freeze + seconds * 1000
    rnd["events"] = [
        snapshot(freeze + second * 1000, str(pid), float(second), float(pid))
        for second in range(seconds + 1) for pid in range(10)
    ]
    rnd["playerStates"] = {str(pid): [{"t": freeze, "alive": True}] for pid in range(10)}
    return rnd, replay, freeze


def payload_for(replay, *, is_atk=True):
    sample = pd.DataFrame([
        {"map_id": "1-m1", "round_num": 1, "is_atk": is_atk, "focal_side": "A", "map_name": "sunset"}
    ])
    return build_stances(sample, "sunset", replay_loader=lambda _mid: replay)


def player_rows(payload, key, pid="1"):
    return [row for row in payload[key] if payload["players"][row["player_idx"]]["player_id"] == pid]


def kill(freeze, seconds, target="1", actor="6"):
    return {
        "type": "kill", "t": freeze + seconds * 1000, "actorId": actor, "targetId": target,
        "pos": {"x": 10, "y": 20}, "targetPos": {"x": 30, "y": 40},
    }


def test_life_states_include_state_only_deaths_and_revives():
    rnd, replay, freeze = scenario()
    rnd["playerStates"]["1"].extend([
        {"t": freeze + 3500, "alive": False},
        {"t": freeze + 6000, "health": 80},
        {"t": freeze + 8500, "alive": True},
    ])
    payload = payload_for(replay)
    assert [(s["t"], s["alive"]) for s in player_rows(payload, "life_states")] == [
        (0, True), (3.5, False), (8.5, True),
    ]
    assert [r["t"] for r in player_rows(payload, "rows")] == [0, 1, 2, 3, 9, 10, 11, 12]
    assert payload["deaths"] == []  # Life counts do not depend on a located kill marker.


def test_kill_wins_same_time_alive_state_and_supports_second_life():
    rnd, replay, freeze = scenario()
    rnd["events"].extend([kill(freeze, 3.5), kill(freeze, 10.25)])
    rnd["playerStates"]["1"].extend([
        {"t": freeze + 3500, "alive": True},
        {"t": freeze + 7000, "health": 100},
        {"t": freeze + 8500, "alive": True},
    ])
    payload = payload_for(replay)
    assert [(s["t"], s["alive"]) for s in player_rows(payload, "life_states")] == [
        (0, True), (3.5, False), (8.5, True), (10.25, False),
    ]
    assert [r["t"] for r in player_rows(payload, "rows")] == [0, 1, 2, 3, 9, 10]
    assert [r["t"] for r in player_rows(payload, "deaths")] == [3.5, 10.25]


def test_stale_positions_are_missing_while_life_remains_alive():
    rnd, replay, freeze = scenario()
    rnd["events"] = [e for e in rnd["events"] if e["actorId"] != "1" or e["t"] == freeze]
    payload = payload_for(replay)
    assert payload["position_max_age_ms"] == 2000
    assert [r["t"] for r in player_rows(payload, "rows")] == [0, 1, 2]
    assert [(s["t"], s["alive"]) for s in player_rows(payload, "life_states")] == [(0, True)]


def test_death_state_does_not_hide_kill_marker_and_duplicate_kill_is_ignored():
    rnd, replay, freeze = scenario()
    rnd["events"].extend([kill(freeze, 3.5), kill(freeze, 3.5)])
    rnd["playerStates"]["1"].append({"t": freeze + 3500, "alive": False})
    payload = payload_for(replay)
    assert [r["t"] for r in player_rows(payload, "deaths")] == [3.5]
    assert [(s["t"], s["alive"]) for s in player_rows(payload, "life_states")] == [(0, True), (3.5, False)]


def test_revive_needs_new_position_not_previous_life_snapshot():
    rnd, replay, freeze = scenario(5)
    rnd["events"] = [e for e in rnd["events"] if e["actorId"] != "1" or e["t"] in {freeze + 2000, freeze + 4000}]
    rnd["events"].append(kill(freeze, 2.1))
    rnd["playerStates"]["1"].append({"t": freeze + 2500, "alive": True})
    payload = payload_for(replay)
    assert [r["t"] for r in player_rows(payload, "rows")] == [2, 4, 5]


def test_defense_sample_and_postplant_seconds_after_ninety_are_available():
    rnd, replay, freeze = scenario(125)
    rnd["winType"] = "bombDefused"
    rnd["events"].append({"type": "defuse", "t": freeze + 120500, "actorId": "6"})
    payload = payload_for(replay, is_atk=False)
    assert payload["rounds"][0]["side"] == "def"
    assert payload["lineups"][0]["n_rounds"] == 1
    assert payload["t_max"] == 120
    assert max(row["t"] for row in payload["rows"]) == 120


def test_team_wipe_ends_slice_without_dropping_fractional_final_kill():
    rnd, replay, freeze = scenario()
    rnd["events"].extend(kill(freeze, 3.4, target=str(pid), actor="0") for pid in range(5, 10))
    payload = payload_for(replay)
    assert payload["t_max"] == 3
    assert max(row["t"] for row in payload["rows"]) == 3
    assert len(payload["kills"]) == 5
    assert all(row["t"] == 3.4 for row in payload["kills"])


def test_pre_freeze_death_is_initial_state_and_future_state_does_not_leak():
    rnd, replay, freeze = scenario()
    rnd["playerStates"]["1"] = [{"t": freeze - 1000, "alive": False}, {"t": freeze + 5000, "alive": True}]
    payload = payload_for(replay)
    assert [(s["t"], s["alive"]) for s in player_rows(payload, "life_states")] == [(0, False), (5, True)]
    assert min(row["t"] for row in player_rows(payload, "rows")) == 5


def test_compact_map_cache_reuses_prepared_rounds(monkeypatch):
    from team_analysis import stances

    _rnd, replay, _freeze = scenario()
    calls = []
    monkeypatch.setattr(stances, "load_replay", lambda map_id: calls.append(map_id) or replay)
    stances._prepared_map.cache_clear()
    try:
        sample = pd.DataFrame([
            {"map_id": "1-m1", "round_num": 1, "is_atk": True, "focal_side": "A", "map_name": "sunset"}
        ])
        first = build_stances(sample, "sunset")
        second = build_stances(sample.assign(is_atk=False), "sunset")
        assert first["rows"] == second["rows"]
        assert second["rounds"][0]["side"] == "def"
        assert calls == ["1-m1"]
    finally:
        stances._prepared_map.cache_clear()
