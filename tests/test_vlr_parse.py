from __future__ import annotations

from fixtures_vlr import (
    ECONOMY_FRAGMENT,
    OVERVIEW_FRAGMENT,
    OVERVIEW_TABLE_FRAGMENT,
    PERFORMANCE_FRAGMENT,
)
from vlr.parse import merge_match_pages, parse_economy, parse_overview, parse_performance


def test_overview_three_sides_and_drops_rating():
    data = parse_overview(OVERVIEW_FRAGMENT)
    assert data["team_a"] == "Alpha"
    assert data["veto"].startswith("Beta ban Split")
    assert len(data["maps"]) == 2
    haven = data["maps"][0]
    assert haven["game_id"] == 1001
    assert haven["map_name"] == "Haven"
    assert haven["stats_available"] is True
    assert data["maps"][1]["stats_available"] is False

    assert len(data["player_map_stats"]) == 1
    p = data["player_map_stats"][0]
    assert p["player_id"] == 42
    assert p["player_name"] == "alice"
    assert p["acs_both"] == 200
    assert p["acs_atk"] == 180
    assert p["acs_def"] == 220
    assert p["kills_both"] == 15
    assert p["kills_atk"] == 7
    assert p["kills_def"] == 8
    assert p["fk_both"] == 2
    assert p["hs_both"] == 25
    # rating must not appear
    assert not any(k.startswith("rating") for k in p)
    assert "rating2" not in p


def test_overview_classic_table_hs_fk():
    data = parse_overview(OVERVIEW_TABLE_FRAGMENT)
    p = data["player_map_stats"][0]
    assert p["acs_both"] == 111
    assert p["acs_atk"] == 100
    assert p["acs_def"] == 122
    assert p["hs_both"] == 40
    assert p["fk_both"] == 3
    assert p["kills_atk"] == 4
    assert not any("rating" in k for k in p)


def test_economy_round_and_summary():
    data = parse_economy(ECONOMY_FRAGMENT)
    assert len(data["economy_team"]) == 2
    alp = next(t for t in data["economy_team"] if t["team"] == "ALP")
    assert alp["pistol_won"] == 1
    assert alp["eco_played"] == 2
    assert alp["eco_won"] == 1
    assert alp["full_buy_played"] == 10
    assert alp["full_buy_won"] == 8

    rounds = [r for r in data["economy_rounds"] if r["round_num"] == 1]
    assert len(rounds) == 2
    alp_r = next(r for r in rounds if r["team"] == "ALP")
    assert alp_r["won"] == 1
    assert alp_r["side"] == "atk"
    assert alp_r["buy_type"] == "eco"
    assert alp_r["loadout_value"] == 3750
    assert alp_r["bank"] == 300

    r2 = next(r for r in data["economy_rounds"] if r["round_num"] == 2 and r["team"] == "ALP")
    assert r2["buy_type"] == "$$"
    assert r2["loadout_value"] == 12800


def test_kill_matrix_cell():
    name_to_id = {"alice": 42, "carol": 99}
    data = parse_performance(PERFORMANCE_FRAGMENT, name_to_id)
    assert data["adv_stats"][1001][0]["stat_2k"] == 2
    assert data["adv_stats"][1001][0]["econ"] == 55
    assert data["adv_stats"][1001][0]["plants"] == 2

    cells = data["kill_matrix"]
    assert {"game_id": 1001, "kind": "all", "killer_id": 42, "victim_id": 99, "kills": 4} in cells
    assert {"game_id": 1001, "kind": "all", "killer_id": 99, "victim_id": 42, "kills": 1} in cells


def test_merge_has_no_rating_keys():
    payload = merge_match_pages(
        OVERVIEW_FRAGMENT,
        PERFORMANCE_FRAGMENT,
        ECONOMY_FRAGMENT,
        vlr_match_id=660377,
        source_url="https://www.vlr.gg/660377/example",
    )
    assert payload["vlr_match_id"] == 660377
    blob = str(payload)
    assert "rating" not in blob.lower() or "rating" not in str(payload["player_map_stats"]).lower()
    for p in payload["player_map_stats"]:
        assert "rating" not in p
        assert p.get("acs_both") == 200
        assert p.get("stat_2k") == 2
