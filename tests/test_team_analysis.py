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


def test_state_only_deaths_cannot_end_round_before_observed_plant():
    rnd, replay = make_round()
    freeze = rnd["freezetimeEndT"]
    for pid in ("6", "7", "8", "9"):
        rnd["playerStates"][pid] = [dict(t=freeze, alive=False)]
    assert extract_round_facts(rnd, replay)["plant_action_ms"] == 8_000


def test_spike_outcome_preserves_plant_despite_apparent_wipe():
    for outcome in ("bombDefused", "bombExploded"):
        rnd, replay = make_round(winType=outcome)
        freeze = rnd["freezetimeEndT"]
        rnd["events"].extend(dict(type="kill", t=freeze + 7000, actorId="0", targetId=pid)
                             for pid in ("6", "7", "8", "9"))
        assert extract_round_facts(rnd, replay)["plant_action_ms"] == 8_000


def test_timeout_excludes_post_clock_plant_within_replay_duration():
    rnd, replay = make_round(winType="timeExpired")
    freeze = rnd["freezetimeEndT"]
    rnd["durationMs"] = freeze + 106_350
    plant = next(e for e in rnd["events"] if e["type"] == "plant")
    plant["t"] = freeze + 105_630
    assert extract_round_facts(rnd, replay)["planted"] == 0


def test_plant_after_wipe_is_ignored():
    import math

    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    # Fixture already kills player 5 at +4000 and plants at +8000.
    # The fixture has a health update at +6000. Keep player 6 dead after the +5000 kill.
    rnd["playerStates"]["6"][-1]["alive"] = False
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


def test_trade_window_and_plant_site():
    from lightgbm.map_geometry import geometry_for

    center = geometry_for("sunset").sites[0]
    for delay, actor, expected in ((4000, "6", 1), (4001, "6", 0), (100, "1", 0)):
        rnd, replay = make_round()
        replay["map"] = "sunset"
        for event in rnd["events"]:
            if event["type"] == "plant":
                event["pos"] = dict(zip(("x", "y"), center))
        rnd["events"].append(
            dict(
                type="kill",
                t=rnd["freezetimeEndT"] + 4000 + delay,
                actorId=actor,
                targetId="0",
                pos={"x": 0, "y": 0},
            )
        )
        facts = extract_round_facts(rnd, replay)
        assert facts["first_kill_traded"] == facts["traded_deaths_b"] == expected
        assert facts["untraded_deaths_b"] == 1 - expected
        assert facts["plant_site"] == "B"


def test_economy_perspective_and_baseline():
    from team_analysis.deep_facts import buy_tier

    assert [buy_tier(v, 2) for v in (4999, 5000, 9999, 10000, 19999, 20000)] == [
        "eco",
        "semi_eco",
        "semi_eco",
        "semi_buy",
        "semi_buy",
        "full_buy",
    ]
    rows = [
        _round(
            map_id="x",
            round_num=n,
            buy_tier_a="full_buy",
            buy_tier_b="eco",
            patch="13.01",
            vlr_buy_tier_b=("full_buy" if n == 2 else ""),
        )
        for n in (1, 2, 3)
    ]
    expanded = _frame(rows)
    for team, buckets in (
        ("Alpha", ["pistol", "full_vs_full", "anti_eco"]),
        ("Beta", ["pistol", "full_vs_full", "force_thrifty"]),
    ):
        sample = filter_sample(expanded, team=team, map_name="lotus")
        assert sample.eco_bucket.tolist() == buckets
        assert sample.is_pistol_convert_round.tolist() == [
            False,
            team == "Alpha",
            False,
        ]
        assert filter_sample(
            expanded, team=team, map_name="lotus", eco="full_vs_full"
        ).round_num.tolist() == [2]
    bench = baseline_sample(
        expanded, map_name="lotus", eco="full_vs_full", patch="13.01"
    )
    assert bench.round_num.tolist() == [2, 2]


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
            {"type": "kill", "t": freeze + 10_000, "actorId": "7", "targetId": "0", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 11_000, "actorId": "1", "targetId": "6", "pos": {"x": 0, "y": 0}},
            {"type": "kill", "t": freeze + 12_000, "actorId": "8", "targetId": "1", "pos": {"x": 0, "y": 0}},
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


def test_spacing_uses_living_allies_and_fresh_snapshots():
    import math
    from fixtures import snapshot
    from team_analysis.minimap import rib_to_plot

    rnd, replay = make_round(roundNum=3)
    freeze = rnd["freezetimeEndT"]
    assert math.isnan(extract_round_facts(rnd, replay)["avg_death_ally_dist_b"])
    rnd["events"].extend([
        snapshot(freeze+4000,"5",1000,2000),
        snapshot(freeze+4000,"6",1000,2000),
        snapshot(freeze+5500,"7",2000,2000),
    ])
    rnd["playerStates"]["6"].append(dict(t=freeze+3999,alive=False))
    rnd["events"].extend(dict(type="ability",actorId="0",t=freeze+offset)
                         for offset in (-1,20000,20001))
    rnd["playerStates"]["0"] = [
        dict(t=freeze+1600,loadoutValue=5000),
        dict(t=freeze+3501,loadoutValue=10000),
    ]
    facts = extract_round_facts(rnd,replay)
    before = rib_to_plot(1000,2000,replay["bounds"],"sunset")
    ally = rib_to_plot(2000,2000,replay["bounds"],"sunset")
    assert math.isclose(facts["avg_death_ally_dist_b"], math.dist(before,ally))
    assert facts["early_casts_a"]==2 and facts["early_casts_b"]==0
    assert facts["loadout_a"]==4*3900+5000 and facts["buy_tier_a"]=="full_buy"


def test_opening_loadout_precedes_damage_and_missing_player_is_unknown():
    rnd,replay=make_round(roundNum=2)
    freeze=rnd["freezetimeEndT"]
    rnd["events"].append(dict(t=freeze+500,type="kill",actorId="0",targetId="5"))
    rnd["playerStates"]["5"].append(dict(t=freeze+501,loadoutValue=0,alive=False))
    facts=extract_round_facts(rnd,replay)
    assert facts["loadout_b"]==19500
    rnd["playerStates"]["5"]=[dict(t=freeze+501,loadoutValue=0,alive=False)]
    facts=extract_round_facts(rnd,replay)
    assert facts["loadout_b"] is None and facts["buy_tier_b"]==""

def test_validated_refrags_revives_and_coordinates():
    import math
    from fixtures import snapshot
    rnd,replay=make_round(roundNum=3)
    f=rnd["freezetimeEndT"]
    rnd["playerStates"]={}
    def kill(offset,actor,victim):
        return dict(type="kill",actorId=str(actor),targetId=str(victim),t=f+offset)
    rnd["events"]=[kill(100,0,5),kill(100,0,5),kill(200,5,1),kill(300,0,6),kill(4100,7,0),
                   snapshot(f+100,"5",float("nan"),5),snapshot(f+100,"8",0,0)]
    facts=extract_round_facts(rnd,replay)
    assert facts["deaths_b"]==facts["traded_deaths_b"]==2 and facts["deaths_a"]==1
    assert math.isnan(facts["avg_death_ally_dist_b"])
    rnd["playerStates"]["5"]=[dict(t=f+150,alive=True)]
    assert extract_round_facts(rnd,replay)["deaths_a"]==2


def test_refrag_must_end_the_killers_original_life():
    rnd, replay = make_round()
    f = rnd["freezetimeEndT"]
    rnd["events"] = [
        dict(type="kill", t=f+100, actorId="0", targetId="5"),
        dict(type="kill", t=f+200, actorId="1", targetId="0"),
        dict(type="kill", t=f+400, actorId="6", targetId="0"),
    ]
    rnd["playerStates"] = {"0": [dict(t=f+300, alive=True)]}
    facts = extract_round_facts(rnd, replay)
    assert facts["deaths_a"] == 2
    assert facts["first_kill_traded"] == facts["traded_deaths_b"] == 0
    # Even when the intervening kill row is missing, an observed resurrection
    # separates the later death from the opening killer's original life.
    del rnd["events"][1]
    rnd["playerStates"]["0"].insert(0, dict(t=f+200, alive=False))
    assert extract_round_facts(rnd, replay)["first_kill_traded"] == 0


def test_enemy_opening_skips_friendly_casualties():
    rnd, replay = make_round()
    f = rnd["freezetimeEndT"]
    rnd["events"] = [dict(type="kill", t=f+100, actorId="0", targetId="1", weapon="ghost")]
    only_friendly = extract_round_facts(rnd, replay)
    assert only_friendly["deaths_a"] == 1
    assert not only_friendly["first_kill_side"] and not only_friendly["first_death_side"]
    rnd["events"].append(dict(type="kill", t=f+400, actorId="5", targetId="0", weapon="vandal"))
    facts = extract_round_facts(rnd, replay)
    assert (facts["first_kill_side"], facts["first_kill_player"], facts["first_kill_weapon"]) == ("B", "5", "vandal")
    assert (facts["first_death_side"], facts["first_death_player"], facts["first_kill_action_ms"]) == ("A", "0", 400)


def test_delayed_duplicate_cannot_extend_wipe_but_new_life_can():
    rnd, replay = make_round()
    f = rnd["freezetimeEndT"]
    rnd["playerStates"] = {}
    deaths = [dict(type="kill", t=f+100+i, actorId="0", targetId=str(i)) for i in range(5, 10)]
    rnd["events"] = deaths + [dict(type="plant", t=f+300, actorId="0"), dict(deaths[-1], t=f+400)]
    assert extract_round_facts(rnd, replay)["planted"] == 0
    rnd["playerStates"]["9"] = [dict(t=f+200, alive=True)]
    assert extract_round_facts(rnd, replay)["plant_action_ms"] == 300

def test_opening_kill_with_early_and_repeated_death_states():
    rnd, replay = make_round()
    kill = next(event for event in rnd["events"] if event["type"] == "kill")
    t = kill["t"]
    victim = str(kill["targetId"])
    rnd["playerStates"][victim] = [
        dict(t=at, alive=False) for at in (t - 1, t, t + 100)
    ]
    rnd["events"].append(dict(kill, t=t + 100))
    facts = extract_round_facts(rnd, replay)
    assert facts["first_kill_action_ms"] == t - rnd["freezetimeEndT"]
    assert facts["deaths_b"] == 1

def test_opening_killer_can_be_traded_after_an_early_dead_state():
    rnd, replay = make_round()
    opening = next(event for event in rnd["events"] if event["type"] == "kill")
    t = opening["t"]
    actor = str(opening["actorId"])
    rnd["playerStates"][actor] = [
        dict(t=t - 163, alive=False), dict(t=t + 1431, alive=False)
    ]
    rnd["events"].append(dict(opening, t=t + 1431, actorId="6", targetId=actor))
    facts = extract_round_facts(rnd, replay)
    assert facts["first_kill_action_ms"] == t - rnd["freezetimeEndT"]
    assert facts["first_kill_traded"] == 1

def test_state_only_dead_actor_requires_corroborated_victim_death():
    rnd, replay = make_round()
    opening = next(event for event in rnd["events"] if event["type"] == "kill")
    t = opening["t"]
    rnd["playerStates"][str(opening["actorId"])] = [dict(t=t - 134, alive=False)]
    victim = str(opening["targetId"])
    rnd["playerStates"][victim] = []
    assert extract_round_facts(rnd, replay)["deaths_b"] == 0
    rnd["playerStates"][victim].append(dict(t=t, alive=False))
    assert extract_round_facts(rnd, replay)["deaths_b"] == 1

def test_complete_map_outcome_pistols_and_unknown_site():
    from team_analysis.metrics import breakdown,metric_values
    rows=[_round(map_id="a",round_num=n,winner="A" if n!=14 else "B",attacker="A" if n==14 else "B",
                 map_name="abyss",planted=1,buy_tier_a="eco",buy_tier_b="eco") for n in (12,13,14)]
    rows.append(_round(map_id="b",round_num=14,winner="B",map_name="abyss"))
    frame=_frame(rows)
    own=frame[frame.focal.eq("Alpha")]
    assert own.is_pistol_convert_round.tolist()==[False,False,True,False]
    assert metric_values(own[own.is_atk & own.map_id.eq("a")])["map_record"]==(1,1)
    info=breakdown(own,own)
    assert info["unclassified_plants"]==1 and info["def_unclassified_plants"]==2
    assert sum(x["d"] for x in info["eco_breakdown"])==len(own)
    own=own.copy()
    own["focal_avg_death_ally_dist"]=[20,float("inf"),float("nan"),10]
    own["focal_death_ally_dist_n"]=[2,5,7,1]
    assert breakdown(own,own)["trade_summary"]["avg_death_ally_dist"]==50/3


def test_even_low_unknown_drill_and_death_trade_evidence():
    from team_analysis.metrics import breakdown, round_rows, trade_evidence_rows
    import pytest

    r1 = _round(
        map_id="m1",
        round_num=2,
        winner="A",
        attacker="A",
        buy_tier_a="eco",
        buy_tier_b="eco",
        planted=1,
        plant_site="A",
        deaths_a=2,
        traded_deaths_a=1,
        untraded_deaths_a=1,
        first_death_side="A",
        first_kill_traded=1,
        trade_events_a='[{"action_ms":10000,"victim_id":"1","victim_name":"P1","killer_id":"6","killer_name":"E1","traded":true,"trader_id":"2","trader_name":"P2","trade_action_ms":11500,"opening":true},{"action_ms":20000,"victim_id":"2","victim_name":"P2","killer_id":"7","killer_name":"E2","traded":false,"trader_id":"","trader_name":"","trade_action_ms":null,"opening":false}]',
    )
    r2 = _round(
        map_id="m1",
        round_num=3,
        winner="B",
        attacker="B",
        buy_tier_a="",
        buy_tier_b="full_buy",
        planted=1,
        plant_site="B",
    )
    frame = _frame([r1, r2])
    own = frame[frame.focal.eq("Alpha")]
    info = breakdown(own, own)
    for row in info["eco_breakdown"]:
        assert len(round_rows(own, situation=row["id"])) == row["d"]
    assert len(round_rows(own, situation="site_a")) == 1
    assert len(round_rows(own, situation="site_b")) == 0
    assert len(round_rows(own, situation="def_site_b")) == 1
    with pytest.raises(KeyError):
        round_rows(own, situation="does_not_exist")

    ev_rows, ev_sum = trade_evidence_rows(own, "trade_rate")
    assert ev_sum == {"hit": 1, "den": 2}
    assert ev_sum["hit"] == info["trade_summary"]["traded"]
    assert ev_sum["den"] == info["trade_summary"]["deaths"]
    assert len(ev_rows) == 2

    op_rows, op_sum = trade_evidence_rows(own, "opening_death")
    assert op_sum == {"hit": 1, "den": 1}
    assert len(op_rows) == 1 and op_rows[0]["traded"] is True

    ut_rows, ut_sum = trade_evidence_rows(own, "untraded_fk")
    assert ut_sum == {"hit": 0, "den": 1}
    assert len(ut_rows) == 1

    # won filter must apply to per-death trade evidence and summary identically
    won_rows, won_sum = trade_evidence_rows(own, "trade_rate", won=True)
    assert won_sum == {"hit": 1, "den": 2}
    assert len(won_rows) == 2 and all(r["won"] is True for r in won_rows)
    lost_rows, lost_sum = trade_evidence_rows(own, "trade_rate", won=False)
    assert lost_sum == {"hit": 0, "den": 0}
    assert lost_rows == []

    # Legacy schema missing trade_events_a/b must report unavailable instead of silent 0/0
    from team_analysis.metrics import expand_focals, trade_events_available

    legacy_df = pd.DataFrame([r1]).drop(columns=["trade_events_a", "trade_events_b"], errors="ignore")
    legacy_own = expand_focals(legacy_df)
    legacy_own = legacy_own[legacy_own.focal.eq("Alpha")]
    assert trade_events_available(legacy_own) is False

    corrupt_df = pd.DataFrame([{**r1, "trade_events_a": "{not-json"}])
    corrupt_own = expand_focals(corrupt_df)
    corrupt_own = corrupt_own[corrupt_own.focal.eq("Alpha")]
    assert trade_events_available(corrupt_own) is False

    assert trade_events_available(own) is True


def test_analysis_rounds_won_filter_and_legacy_schema_warning(monkeypatch):
    from api import team_analysis as ta_api

    r1 = _round(
        map_id="m1",
        round_num=2,
        winner="A",
        attacker="A",
        round_end_action_ms=72231,
        deaths_a=2,
        traded_deaths_a=1,
        untraded_deaths_a=1,
        trade_events_a='[{"action_ms":65920,"victim_id":"1","victim_name":"P1","killer_id":"6","killer_name":"E1","traded":true,"trader_id":"2","trader_name":"P2","trade_action_ms":67000,"opening":false},{"action_ms":20000,"victim_id":"2","victim_name":"P2","killer_id":"7","killer_name":"E2","traded":false,"trader_id":"","trader_name":"","trade_action_ms":null,"opening":true}]',
    )
    r2 = _round(
        map_id="m1",
        round_num=3,
        winner="B",
        attacker="A",
        round_end_action_ms=55000,
        deaths_a=1,
        traded_deaths_a=0,
        untraded_deaths_a=1,
        trade_events_a='[{"action_ms":15000,"victim_id":"3","victim_name":"P3","killer_id":"8","killer_name":"E3","traded":false,"trader_id":"","trader_name":"","trade_action_ms":null,"opening":true}]',
    )
    sample = _frame([r1, r2])
    sample = sample[sample.focal.eq("Alpha")]
    monkeypatch.setattr(ta_api, "_query_sample", lambda **kw: (sample, sample))

    res_lost = ta_api.analysis_rounds(team="Alpha", map_name="sunset", situation="trade_rate", won=False)
    assert res_lost["evidence_available"] is True
    assert res_lost["evidence_summary"] == {"hit": 0, "den": 1}
    assert len(res_lost["death_events"]) == 1
    assert res_lost["death_events"][0]["won"] is False
    assert res_lost["death_events"][0]["duration_s"] == 55.0

    res_won = ta_api.analysis_rounds(team="Alpha", map_name="sunset", situation="trade_rate", won=True)
    assert res_won["evidence_summary"] == {"hit": 1, "den": 2}
    assert all(ev["won"] is True for ev in res_won["death_events"])
    assert res_won["death_events"][1]["duration_s"] == 72.231

    legacy_sample = _frame([pd.DataFrame([r1]).drop(columns=["trade_events_a", "trade_events_b"], errors="ignore").iloc[0].to_dict()])
    legacy_sample = legacy_sample[legacy_sample.focal.eq("Alpha")]
    monkeypatch.setattr(ta_api, "_query_sample", lambda **kw: (legacy_sample, legacy_sample))
    res_legacy = ta_api.analysis_rounds(team="Alpha", map_name="sunset", situation="trade_rate")
    assert res_legacy["evidence_available"] is False
    assert res_legacy["death_events"] == []
    assert res_legacy["evidence_summary"] is None
    assert "rounds.parquet" in res_legacy["evidence_warning"]

    # Valid JSON empty array or malformed dict when focal_deaths > 0 must ALSO degrade to unavailable
    for bad_json in ("[]", "[null]", "[{}]"):
        bad_df = _frame([{**r1, "trade_events_a": bad_json}])
        bad_df = bad_df[bad_df.focal.eq("Alpha")]
        monkeypatch.setattr(ta_api, "_query_sample", lambda **kw: (bad_df, bad_df))
        res_bad = ta_api.analysis_rounds(team="Alpha", map_name="sunset", situation="trade_rate")
        assert res_bad["evidence_available"] is False, bad_json
        assert res_bad["death_events"] == []
        assert res_bad["evidence_summary"] is None
