from __future__ import annotations

import pandas as pd
import pytest

from fixtures import make_round
from wpa.aggregate import filter_frame, leaderboard, review_queue, wpa_breakdown
from wpa.delta import HIGH_LEVERAGE, audit_round, p_before_after, side_dwp, side_p
from wpa.region import infer_region, infer_stage_class, infer_tier


def test_api_tier_default_is_vct():
    from api.wpa import _norm_tier

    assert _norm_tier(None) == "VCT"
    assert _norm_tier("all") is None
    assert _norm_tier("VCL") == "VCL"


def test_audit_round_accepts_numpy_curve():
    import numpy as np

    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    times = np.array([freeze, freeze + 4_000, freeze + 8_000], dtype=float)
    probs = np.array([0.50, 0.68, 0.80], dtype=float)
    out = audit_round(rnd, replay, times, probs)
    assert out["events"]
    assert out["player_rounds"]


def test_region_from_event_name():
    assert infer_region("VCT 2026: Americas Stage 1") == "americas"
    assert infer_region("VCT 2026: EMEA Stage 2") == "emea"
    assert infer_region("VCT 2026: Pacific Stage 2") == "pacific"
    assert infer_region("VCT 2026: China Stage 2") == "china"
    assert infer_region("Challengers 2026: LATAM North ACE Stage 2") == "latam_north"
    assert infer_region("Challengers 2026: LATAM South ACE Stage 2") == "latam_south"
    assert infer_region("Challengers 2026: North America ACE Stage 3") == "north_america"
    assert infer_region("Challengers 2026: Brazil Gamers Club Stage 2") == "brazil"
    assert infer_region("VCL 26: Latin America Finals") == "latin_america"
    assert infer_region("mystery invitational") == "unknown"


def test_tier_and_stage_class():
    assert infer_tier("VCT 2026: Americas Stage 1", raw_tier=None) == "VCT"
    assert infer_tier("Challengers 2026: EMEA Stage 3") == "VCL"
    assert infer_tier("VCL 26: Americas Last Chance Qualifier") == "VCL"
    assert infer_tier("anything", raw_tier="VCT") == "VCT"
    assert infer_stage_class("Group Stage") == "group"
    assert infer_stage_class("Playoffs") == "playoffs"
    assert infer_stage_class("Play-Ins: Lower Final") == "qualifier"
    assert infer_stage_class("Group Stage", "VCL 26: Americas Last Chance Qualifier") == "qualifier"
    assert infer_stage_class("Swiss Stage") == "group"


def test_p_before_after_uses_event_sample_as_after():
    times = [28_500.0, 32_500.0, 36_500.0]
    probs = [0.50, 0.68, 0.80]
    before, after = p_before_after(times, probs, 32_500.0)
    assert before == 0.50
    assert after == 0.68


def test_side_dwp_flips_for_defense():
    assert side_dwp(0.2, "A", "A") == 0.2
    assert side_dwp(0.2, "B", "A") == -0.2
    assert side_p(0.2, "B", "A") == 0.8


def test_kill_credits_actor_and_debits_victim():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    times = [freeze, freeze + 4_000, freeze + 8_000, freeze + 12_000]
    probs = [0.50, 0.68, 0.80, 1.0]
    out = audit_round(rnd, replay, times, probs, team_a="Alpha", team_b="Bravo")
    kills = [e for e in out["events"] if e["type"] == "kill"]
    actor = next(e for e in kills if e["role"] == "actor")
    target = next(e for e in kills if e["role"] == "target")
    assert actor["player_id"] == "0"
    assert actor["dwp"] == pytest.approx(0.18)
    assert actor["team"] == "Alpha"
    assert target["player_id"] == "5"
    assert target["dwp"] == pytest.approx(-0.18)
    assert target["team"] == "Bravo"
    p0 = next(r for r in out["player_rounds"] if r["player_id"] == "0")
    p5 = next(r for r in out["player_rounds"] if r["player_id"] == "5")
    assert p0["wpa_kill"] == pytest.approx(0.18)
    assert p0["n_kills"] == 1
    assert p5["wpa_death"] == pytest.approx(-0.18)
    assert p5["n_deaths"] == 1


def test_plant_only_credits_planter():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    times = [freeze, freeze + 4_000, freeze + 8_000]
    probs = [0.50, 0.55, 0.70]
    out = audit_round(rnd, replay, times, probs)
    plants = [e for e in out["events"] if e["type"] == "plant"]
    assert len(plants) == 1
    assert plants[0]["player_id"] == "0"
    assert plants[0]["dwp"] == pytest.approx(0.15)
    assert plants[0]["role"] == "actor"
    others = [r for r in out["player_rounds"] if r["player_id"] != "0"]
    assert all(r["wpa_plant"] == 0.0 for r in others)


def test_clutch_1v2_uses_p_after_creating_kill():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    # After fixture kill of 5: 5v4. Wipe three more B then four A teammates of 0.
    extra = [
        {"type": "kill", "t": freeze + 5_000, "actorId": "0", "targetId": "6", "pos": {"x": 0, "y": 0}},
        {"type": "kill", "t": freeze + 6_000, "actorId": "0", "targetId": "7", "pos": {"x": 0, "y": 0}},
        {"type": "kill", "t": freeze + 9_000, "actorId": "9", "targetId": "1", "pos": {"x": 0, "y": 0}},
        {"type": "kill", "t": freeze + 10_000, "actorId": "9", "targetId": "2", "pos": {"x": 0, "y": 0}},
        {"type": "kill", "t": freeze + 11_000, "actorId": "9", "targetId": "3", "pos": {"x": 0, "y": 0}},
        {"type": "kill", "t": freeze + 12_000, "actorId": "9", "targetId": "4", "pos": {"x": 0, "y": 0}},
    ]
    rnd["events"].extend(extra)
    times = [freeze + i * 1000 for i in range(0, 16)]
    probs = [0.55 - 0.02 * i for i in range(0, 16)]
    out = audit_round(rnd, replay, times, probs)
    clutch0 = [c for c in out["clutches"] if c["player_id"] == "0"]
    assert clutch0, out["clutches"]
    first = clutch0[0]
    assert first["vs"] == 2
    assert first["t_ms"] == freeze + 12_000
    before, after = p_before_after(times, probs, freeze + 12_000)
    assert after is not None
    assert first["p_team"] == pytest.approx(after)
    assert first["won"] is True
    assert first["overperform"] == pytest.approx(1.0 - after)


def test_high_leverage_flag():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    times = [freeze, freeze + 4_000]
    probs = [0.40, 0.40 + HIGH_LEVERAGE]
    out = audit_round(rnd, replay, times, probs)
    actor = next(e for e in out["events"] if e["type"] == "kill" and e["role"] == "actor")
    assert actor["high_leverage"] is True
    assert actor["dwp"] == pytest.approx(HIGH_LEVERAGE)


def test_filter_frame_tier_and_region():
    frame = pd.DataFrame(
        {
            "player_id": ["1", "1", "2"],
            "tier": ["VCT", "VCL", "VCT"],
            "region": ["americas", "brazil", "emea"],
            "stage_class": ["group", "group", "playoffs"],
            "start_date": ["2026-05-01", "2026-06-01", "2026-07-01"],
            "team": ["Alpha", "Alpha", "Bravo"],
            "map_id": ["a-m1", "b-m1", "c-m1"],
            "round_num": [1, 1, 1],
            "wpa": [0.1, 0.4, -0.2],
            "player_name": ["ann", "ann", "ben"],
            "n_kills": [1, 2, 0],
            "n_deaths": [0, 1, 1],
            "won": [True, False, True],
            "peak_p_team": [0.8, 0.9, 0.4],
            "min_p_team": [0.4, 0.2, 0.3],
            "p_start": [0.5, 0.5, 0.5],
            "is_atk": [1, 0, 1],
            "map_name": ["sunset", "bind", "haven"],
            "match_name": ["x", "y", "z"],
            "event_name": ["e", "e", "e"],
            "opponent": ["o", "o", "o"],
            "agent": ["jett", "jett", "omen"],
        }
    )
    vct = filter_frame(frame, tier="VCT")
    assert len(vct) == 2
    assert set(vct["region"]) == {"americas", "emea"}
    am = filter_frame(frame, region="americas")
    assert len(am) == 1
    dated = filter_frame(frame, date_from="2026-06-01", date_to="2026-07-01")
    assert len(dated) == 2
    board = leaderboard(vct, min_rounds=1)
    assert board[0]["player_id"] == "1"
    assert board[0]["wpa_per_round"] == 0.1
    lost = review_queue(frame, n=5)
    assert len(lost) == 1
    assert lost[0]["peak_p_team"] == 0.9
    assert lost[0]["wpa"] == 0.4
    br = wpa_breakdown(vct[vct["player_id"] == "1"])
    assert br["rounds"] == 1
    assert br["total"] == 0.1
