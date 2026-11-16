import pandas as pd

from fixtures import make_round
from team_analysis.extract import extract_kills, extract_positions, extract_round_facts, tempo_bucket
from team_analysis.metrics import (
    INSIGHT_MIN_D,
    baseline_sample,
    compute_attack,
    compute_insights,
    compute_metrics,
    expand_focals,
    filter_sample,
    metric_values,
    round_rows,
)


def test_first_kill_is_not_first_damage():
    rnd, replay = make_round()
    facts = extract_round_facts(rnd, replay)
    assert facts is not None
    freeze = 28_500
    # fixture: damage at +3500, kill at +4000
    assert facts["first_damage_action_ms"] == 3_500
    assert facts["first_kill_action_ms"] == 4_000
    assert facts["first_contact_action_ms"] == 3_500
    assert facts["first_kill_side"] == "A"
    assert facts["tempo"] == "fast"


def test_plant_before_wipe_still_counts():
    rnd, replay = make_round()
    facts = extract_round_facts(rnd, replay)
    assert facts is not None
    assert facts["planted"] == 1
    assert facts["plant_action_ms"] == 8_000


def test_plant_after_wipe_is_ignored():
    import math

    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    # Fixture already kills player 5 at +4000 and plants at +8000.
    # Wipe the rest of team B before that plant.
    rnd["events"].extend(
        [
            {"type": "kill", "t": freeze + 5_000, "actorId": "0", "targetId": "6", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 6_000, "actorId": "0", "targetId": "7", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 7_000, "actorId": "0", "targetId": "8", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 7_500, "actorId": "0", "targetId": "9", "pos": {"x": 0, "y": 0}},
        ]
    )
    facts = extract_round_facts(rnd, replay)
    assert facts is not None
    assert facts["planted"] == 0
    assert math.isnan(facts["plant_action_ms"])


def test_tempo_bucket_boundaries():
    assert tempo_bucket(24_999) == "fast"
    assert tempo_bucket(25_000) == "mid"
    assert tempo_bucket(50_000) == "mid"
    assert tempo_bucket(50_001) == "slow"
    assert tempo_bucket(None) is None


def test_even_and_opening_from_kills():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].extend(
        [
            {"type": "kill", "t": freeze + 10_000, "actorId": "5", "targetId": "0", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 11_000, "actorId": "1", "targetId": "6", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 12_000, "actorId": "6", "targetId": "1", "pos": {"x": 0, "y": 0}},
        ]
    )
    facts = extract_round_facts(rnd, replay)
    assert facts is not None
    # 5v5 -> kill B => 5v4; kill A => 4v4; kill B => 4v3; kill A => 3v3
    assert facts["even_3v3_action_ms"] == 12_000


def test_positions_ignore_snapshots_after_offset():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].append(
        {
            "type": "snapshot",
            "t": freeze + 40_000,
            "actorId": "0",
            "pos": {"x": 9999.0, "y": 9999.0},
            "viewVector": {"x": 1.0, "y": 0.0},
        }
    )
    rows = extract_positions(rnd, replay, offsets_s=(15,))
    p0 = [r for r in rows if r["player_id"] == "0"]
    assert p0
    assert p0[0]["x"] != 9999.0
    assert p0[0]["player_name"] == "p0"


def test_positions_one_hz_skips_future_and_dead():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].extend(
        [
            {
                "type": "snapshot",
                "t": freeze + 14_000,
                "actorId": "0",
                "pos": {"x": 111.0, "y": 222.0},
                "viewVector": {"x": 1.0, "y": 0.0},
            },
            {
                "type": "snapshot",
                "t": freeze + 16_000,
                "actorId": "0",
                "pos": {"x": 9999.0, "y": 9999.0},
                "viewVector": {"x": 1.0, "y": 0.0},
            },
        ]
    )
    rows = extract_positions(rnd, replay, offsets_s=(3, 5, 15))
    by_key = {(r["player_id"], r["action_s"]): r for r in rows}
    assert ( "5", 3) in by_key
    assert ("5", 5) not in by_key
    assert by_key[("0", 15)]["x"] == 111.0
    assert all(r["player_name"] for r in rows)


def test_positions_default_action_seconds():
    from team_analysis.extract import action_offsets_s

    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    duration = float(rnd["durationMs"])
    expected = tuple(range(0, int((duration - freeze) // 1000) + 1))
    assert action_offsets_s(rnd) == expected
    rows = extract_positions(rnd, replay)
    seconds = sorted({int(r["action_s"]) for r in rows})
    assert seconds[0] == 0
    assert seconds[-1] == expected[-1]
    assert all(r["player_name"] for r in rows)


def test_extract_kills_skips_pre_freeze_dead_and_uses_positions():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].extend(
        [
            {
                "type": "kill",
                "t": freeze - 500,
                "actorId": "0",
                "targetId": "6",
                "pos": {"x": 1.0, "y": 2.0},
                "targetPos": {"x": 3.0, "y": 4.0},
            },
            {
                "type": "kill",
                "t": freeze + 6_000,
                "actorId": "6",
                "targetId": "1",
                "pos": {"x": 10.0, "y": 20.0},
                "targetPos": {"x": 30.0, "y": 40.0},
            },
            {
                "type": "kill",
                "t": freeze + 7_000,
                "actorId": "0",
                "targetId": "5",
                "pos": {"x": 99.0, "y": 99.0},
            },
            {
                "type": "kill",
                "t": freeze + 8_000,
                "actorId": "5",
                "targetId": "2",
                "pos": {"x": 8.0, "y": 8.0},
                "targetPos": {"x": 70.0, "y": 80.0},
            },
            {
                "type": "kill",
                "t": freeze + 10_000,
                "actorId": "0",
                "targetId": "8",
                "pos": {"x": 111.0, "y": 222.0},
            },
        ]
    )
    rows = extract_kills(rnd, replay)
    keys = {(r["actor_id"], r["target_id"], r["action_s"]) for r in rows}
    assert ("0", "6", -1) not in keys
    assert ("0", "6", 0) not in keys
    assert ("0", "5", 4) in keys
    assert ("6", "1", 6) in keys
    assert ("0", "5", 7) not in keys
    assert ("5", "2", 8) not in keys
    assert ("0", "8", 10) in keys
    first = next(r for r in rows if r["target_id"] == "5")
    assert first["kill_x"] == 0.0 and first["kill_y"] == 0.0
    assert first["death_x"] == 2000.0 and first["death_y"] == 400.0
    death = next(r for r in rows if r["target_id"] == "1")
    assert death["kill_x"] == 10.0 and death["death_x"] == 30.0
    fallback = next(r for r in rows if r["target_id"] == "8")
    assert fallback["kill_x"] == 111.0
    assert fallback["death_x"] == 111.0
    assert fallback["death_y"] == 222.0


def _frame(rows: list[dict]) -> pd.DataFrame:
    return expand_focals(pd.DataFrame(rows))


def _round(
    *,
    map_id: str,
    team_a: str = "Alpha",
    team_b: str = "Beta",
    map_name: str = "lotus",
    start_date: str = "2026-07-01",
    tier: str = "VCT",
    round_num: int = 1,
    attacker: str = "A",
    winner: str = "A",
    first_kill_side: str = "A",
    planted: int = 0,
    series_id: int = 1,
    **extra,
) -> dict:
    row = {
        "map_id": map_id,
        "series_id": series_id,
        "map_name": map_name,
        "start_date": start_date,
        "tier": tier,
        "event_name": "VCT 2026",
        "match_name": f"{team_a} vs {team_b}",
        "team_a": team_a,
        "team_b": team_b,
        "round_num": round_num,
        "attacker": attacker,
        "winner": winner,
        "win_type": "opponentEliminated",
        "is_pistol": int(round_num in {1, 13}),
        "first_kill_side": first_kill_side,
        "first_kill_action_ms": 4_000,
        "first_contact_action_ms": 3_500,
        "tempo": "fast",
        "planted": planted,
        "plant_action_ms": 40_000.0 if planted else float("nan"),
        "even_3v3_action_ms": float("nan"),
        "even_2v2_action_ms": float("nan"),
        "even_1v1_action_ms": float("nan"),
        "round_end_action_ms": 60_000,
        "score_a": 0,
        "score_b": 0,
    }
    row.update(extra)
    return row


def test_5v4_loss_and_4v5_comeback():
    rows = [
        _round(map_id="1-m1", round_num=1, first_kill_side="A", winner="B"),  # Alpha 5v4 loss
        _round(map_id="1-m1", round_num=2, first_kill_side="B", winner="A"),  # Alpha 4v5 comeback
        _round(map_id="1-m1", round_num=3, first_kill_side="A", winner="A", planted=1, attacker="A"),
    ]
    expanded = _frame(rows)
    sample = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=None)
    vals = metric_values(sample)
    assert vals["man_adv_loss"] == (1, 2)  # 2 opening kills by Alpha, 1 loss
    assert vals["comeback_4v5"] == (1, 1)
    assert vals["fk_convert"] == (1, 2)
    assert vals["plant_wr"] == (1, 1)


def test_last_n_side_opponent_tier_filters():
    rows = [
        _round(map_id="1-m1", start_date="2026-06-01", series_id=1, team_b="Beta"),
        _round(map_id="2-m1", start_date="2026-07-01", series_id=2, team_b="Gamma", attacker="B", winner="B"),
        _round(map_id="3-m1", start_date="2026-08-01", series_id=3, team_b="Beta", tier="VCL"),
        _round(map_id="4-m1", start_date="2026-08-10", series_id=4, team_b="Delta", map_name="bind"),
    ]
    expanded = _frame(rows)
    last2 = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=2)
    assert set(last2["map_id"]) == {"3-m1", "2-m1"}

    vs_beta = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=None, opponent="Beta")
    assert set(vs_beta["map_id"]) == {"1-m1", "3-m1"}

    atk = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=None, side="atk")
    assert set(atk["map_id"]) == {"1-m1", "3-m1"}

    vcl = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=None, tier="VCL")
    assert set(vcl["map_id"]) == {"3-m1"}


def test_baseline_ignores_last_n():
    rows = []
    for i in range(6):
        rows.append(
            _round(
                map_id=f"{i}-m1",
                start_date=f"2026-07-{i+1:02d}",
                series_id=i,
                team_a="Alpha",
                team_b="Other",
                winner="A",
            )
        )
    for i in range(6, 16):
        rows.append(
            _round(
                map_id=f"{i}-m1",
                start_date=f"2026-08-{i-5:02d}",
                series_id=i,
                team_a="Gamma",
                team_b="Delta",
                winner="B",
            )
        )
    expanded = _frame(rows)
    sample = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=3)
    bench = baseline_sample(expanded, map_name="lotus", tier="VCT")
    assert sample["map_id"].nunique() == 3
    assert bench["map_id"].nunique() == 16
    metrics = compute_metrics(sample, bench)
    by_id = {m["id"]: m for m in metrics}
    assert by_id["round_wr"]["d"] == 3
    assert by_id["round_wr"]["bench_d"] == 32  # 16 maps * 2 focals


def test_insights_require_min_sample():
    rows = [
        _round(map_id="1-m1", round_num=i, first_kill_side="A", winner="B")
        for i in range(1, INSIGHT_MIN_D)
    ]
    expanded = _frame(rows)
    sample = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=None)
    # Tiny bench with high conversion so the gap is large but d < 10 on sample.
    metrics = compute_metrics(sample, sample)
    insights = compute_insights(metrics, [])
    assert insights == []

    rows = [
        _round(map_id="1-m1", round_num=i, first_kill_side="A", winner="B")
        for i in range(1, 15)
    ] + [
        _round(
            map_id="b-m1",
            round_num=i,
            team_a="Gamma",
            team_b="Delta",
            first_kill_side="A",
            winner="A",
            series_id=9,
        )
        for i in range(1, 20)
    ]
    expanded = _frame(rows)
    sample = filter_sample(expanded, team="Alpha", map_name="lotus", last_n=None)
    bench = baseline_sample(expanded, map_name="lotus")
    metrics = compute_metrics(sample, bench)
    from team_analysis.metrics import compute_situations

    situations = compute_situations(sample, bench)
    insights = compute_insights(metrics, situations)
    assert insights
    assert all(item["d"] >= INSIGHT_MIN_D for item in insights)


def test_round_rows_drill_to_5v4_losses():
    rows = [
        _round(map_id="1-m1", round_num=1, first_kill_side="A", winner="B"),
        _round(map_id="1-m1", round_num=2, first_kill_side="A", winner="A"),
        _round(map_id="1-m1", round_num=3, first_kill_side="B", winner="A"),
    ]
    sample = filter_sample(_frame(rows), team="Alpha", map_name="lotus", last_n=None)
    lost = round_rows(sample, situation="5v4", won=False)
    assert [r["round_num"] for r in lost] == [1]
    assert lost[0]["result"] == "丢局"
    assert lost[0]["opponent"] == "Beta"


def test_attack_payload_drops_fixed_offsets():
    sample = filter_sample(_frame([_round(map_id="1-m1")]), team="Alpha", map_name="lotus", last_n=None)
    payload = compute_attack(sample, "lotus")
    assert "by_t" not in payload["positions"]
    assert payload["positions"]["geometry"]["map_name"] == "lotus"
