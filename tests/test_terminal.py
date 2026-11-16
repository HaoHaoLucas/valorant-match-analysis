from copy import deepcopy

from fixtures import make_round
from lightgbm.sample import (
    attack_clock_end_t,
    first_zero_alive_kill_t,
    sample_times,
    terminal_event_t,
)


def test_pre_freeze_kills_do_not_end_the_round():
    freeze = 28_500
    extra = []
    for i in range(5, 10):
        extra.append(
            {
                "type": "kill",
                "t": freeze - 500,
                "actorId": "0",
                "targetId": str(i),
                "pos": {"x": 0, "y": 0},
            }
        )
    rnd, replay = make_round(freeze=freeze, extra_events=extra)
    wipe = first_zero_alive_kill_t(rnd["events"], replay, "A", freeze)
    assert wipe is None or wipe >= freeze
    rows = sample_times(rnd, replay)
    assert any(r["is_main_eval"] for r in rows)


def test_time_expired_uses_attack_clock():
    freeze = 28_500
    rnd, replay = make_round(freeze=freeze, winType="timeExpired", winner="B")
    # Keep recording well past 100s of action.
    rnd["events"].append(
        {
            "type": "snapshot",
            "t": freeze + 150_000,
            "actorId": "0",
            "pos": {"x": 0, "y": 0},
            "viewVector": {"x": 1, "y": 0},
        }
    )
    terminal = terminal_event_t(rnd, replay)
    assert terminal == attack_clock_end_t(rnd)
    assert abs(terminal - (freeze + 100_000)) < 1e-6
    rows = sample_times(rnd, replay)
    main = [r for r in rows if r["is_main_eval"]]
    assert main
    assert max(r["t"] for r in main) < terminal
    assert not any(r["t"] >= freeze + 100_000 and r["is_main_eval"] for r in rows)


def test_post_terminal_grid_is_not_main_eval():
    freeze = 28_500
    rnd, replay = make_round(freeze=freeze)
    # Wipe attackers at freeze+5000 by killing 0-4 after the existing defender kill.
    extra_kills = [
        {
            "type": "kill",
            "t": freeze + 5_000,
            "actorId": "6",
            "targetId": str(i),
            "pos": {"x": 0, "y": 0},
        }
        for i in range(5)
    ]
    rnd["events"].extend(extra_kills)
    rnd["winType"] = "opponentEliminated"
    rnd["winner"] = "B"
    rows = sample_times(rnd, replay)
    terminal = terminal_event_t(rnd, replay)
    assert terminal is not None
    assert all((not r["is_main_eval"]) or r["t"] < terminal for r in rows)


def test_mutated_round_copy_does_not_change_original_terminal():
    rnd, replay = make_round()
    t0 = terminal_event_t(rnd, replay)
    other = deepcopy(rnd)
    other["events"].append({"type": "explode", "t": 999_999, "actorId": "0", "pos": {"x": 0, "y": 0}})
    assert terminal_event_t(rnd, replay) == t0
