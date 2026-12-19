"""Lineup fingerprints and geometric occupancy signatures."""

from __future__ import annotations

import pandas as pd

from fixtures import make_round
from team_analysis.minimap import rib_to_plot
from team_analysis.occupancy import (
    MID,
    greedy_cluster,
    occupancy_for,
    occupancy_signature,
    rank_signatures,
)
from team_analysis.stances import build_stances, lineup_fingerprint


def test_lineup_fingerprint_is_order_independent():
    a = lineup_fingerprint(
        [("2", "Omen"), ("1", "jett"), ("3", "sova"), ("4", "raze"), ("5", "killjoy")]
    )
    b = lineup_fingerprint(
        [("5", "killjoy"), ("1", "jett"), ("2", "omen"), ("3", "sova"), ("4", "raze")]
    )
    assert a == b
    assert a == "1:jett|2:omen|3:sova|4:raze|5:killjoy"


def test_site_letters_match_each_maps_overview():
    lotus = occupancy_for("lotus")
    by = {letter: xy for letter, xy in lotus.sites}
    assert set(by) == {"A", "B", "C"}
    ax, _ = rib_to_plot(*by["A"], lotus.bounds, "lotus")
    bx, _ = rib_to_plot(*by["B"], lotus.bounds, "lotus")
    cx, _ = rib_to_plot(*by["C"], lotus.bounds, "lotus")
    assert ax > bx > cx

    haven = occupancy_for("haven")
    h = {letter: rib_to_plot(*xy, haven.bounds, "haven")[0] for letter, xy in haven.sites}
    assert h["A"] > h["B"] > h["C"]


def test_occupancy_signature_on_fake_coords():
    sig = occupancy_signature(["A侧", "A侧", "A侧", MID, "B侧"])
    assert sig == "3A侧 1B侧 1中区"
    ranked = rank_signatures(
        [
            ["A侧", "A侧", "A侧", MID, "B侧"],
            ["A侧", "A侧", "A侧", MID, "B侧"],
            ["A侧", "A侧", "B侧", "B侧", MID],
        ]
    )
    assert ranked[0]["id"] == "3A侧 1B侧 1中区"
    assert ranked[0]["n"] == 2
    assert ranked[0]["d"] == 3


def test_direction_labels_follow_sites_and_do_not_claim_spawn_or_site_entry():
    sunset = occupancy_for("sunset")
    assert sunset.three_site is False
    for depth in (16, 50, 84):
        assert sunset.assign_plot(16, depth) == "B侧"
        assert sunset.assign_plot(50, depth) == MID
        assert sunset.assign_plot(84, depth) == "A侧"

    haven = occupancy_for("haven")
    assert haven.three_site is True
    for depth in (16, 50, 84):
        assert haven.assign_plot(16, depth) == "C侧"
        assert haven.assign_plot(50, depth) == "B侧"
        assert haven.assign_plot(84, depth) == "A侧"
    assert occupancy_for("lotus").three_site is True
    assert occupancy_for("bind").three_site is False


def test_greedy_cluster_splits_opposite_sites():
    occ = occupancy_for("sunset")
    by = {letter: xy for letter, xy in occ.sites}
    a, b = by["A"], by["B"]
    setups = [[a, a], [a, a], [b, b], [b, b]]
    clusters = greedy_cluster(setups, occ.cluster_threshold)
    assert len(clusters) == 2
    assert sorted(c["n"] for c in clusters) == [2, 2]
    left = {tuple(clusters[0]["indices"]), tuple(clusters[1]["indices"])}
    assert left == {(0, 1), (2, 3)} or left == {(2, 3), (0, 1)}


def test_stances_payload_focal_attackers_and_names():
    rnd, replay = make_round()
    sample = pd.DataFrame(
        [
            {
                "map_id": "1-m1",
                "round_num": 1,
                "is_atk": True,
                "focal_side": "A",
                "map_name": "sunset",
            }
        ]
    )
    payload = build_stances(sample, "sunset", replay_loader=lambda _mid: replay)
    assert payload["default_lineup_id"]
    assert payload["lineups"][0]["id"] == payload["default_lineup_id"]
    assert payload["lineups"][0]["n_maps"] == 1
    assert payload["lineups"][0]["n_rounds"] == 1
    members = [payload["players"][i] for i in payload["lineups"][0]["player_ids"]]
    assert {m["player_id"] for m in members} == {"0", "1", "2", "3", "4"}
    assert all(m["name"].startswith("p") for m in members)
    assert payload["rounds"][0]["end_s"] == 40
    assert {"plant_site","eco_bucket","focal_comp","is_pistol"} <= payload["rounds"][0].keys()
    assert "opponent" in payload["rounds"][0]
    assert "result" in payload["rounds"][0]
    atk_idx = {i for i, p in enumerate(payload["players"]) if p["player_id"] in {"0", "1", "2", "3", "4"}}
    assert payload["rows"]
    assert all(row["player_idx"] in atk_idx for row in payload["rows"])
    assert all("player_name" not in row for row in payload["rows"])
    assert all(isinstance(row.get("area"), str) and row["area"] for row in payload["rows"])
    fp = lineup_fingerprint([(m["player_id"], m["agent"]) for m in members])
    assert fp == payload["lineups"][0]["id"]
    assert payload["kills"]
    kill = payload["kills"][0]
    assert kill["t"] == 4
    assert payload["players"][kill["player_idx"]]["player_id"] == "0"
    assert kill["x"] == 0.0 and kill["y"] == 0.0
    assert payload["deaths"] == []


def test_stances_kills_are_focal_side_with_victim_pos():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].extend(
        [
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
                "actorId": "6",
                "targetId": "7",
                "pos": {"x": 9.0, "y": 9.0},
                "targetPos": {"x": 11.0, "y": 12.0},
            },
            {
                "type": "kill",
                "t": freeze + 9_000,
                "actorId": "8",
                "targetId": "2",
                "pos": {"x": 50.0, "y": 60.0},
            },
        ]
    )
    sample = pd.DataFrame(
        [
            {
                "map_id": "1-m1",
                "round_num": 1,
                "is_atk": True,
                "focal_side": "A",
                "map_name": "sunset",
            }
        ]
    )
    payload = build_stances(sample, "sunset", replay_loader=lambda _mid: replay)
    members = [payload["players"][i] for i in payload["lineups"][0]["player_ids"]]
    fp = lineup_fingerprint([(m["player_id"], m["agent"]) for m in members])
    assert fp == payload["lineups"][0]["id"]
    assert payload["rounds"][0]["lineup_id"] == fp
    by_pid = {payload["players"][row["player_idx"]]["player_id"]: row for row in payload["kills"]}
    assert set(by_pid) == {"0"}
    assert by_pid["0"]["x"] == 0.0
    deaths = {payload["players"][row["player_idx"]]["player_id"]: row for row in payload["deaths"]}
    assert set(deaths) == {"1", "2"}
    assert deaths["1"]["t"] == 6
    assert deaths["1"]["x"] == 30.0 and deaths["1"]["y"] == 40.0
    assert deaths["2"]["x"] == 50.0 and deaths["2"]["y"] == 60.0


def test_default_lineup_prefers_most_maps():
    _rnd, replay = make_round()
    alt = dict(replay)
    alt["agents"] = dict(replay["agents"])
    alt["agents"]["0"] = "neon"
    sample = pd.DataFrame(
        [
            {"map_id": "1-m1", "round_num": 1, "is_atk": True, "focal_side": "A", "map_name": "sunset"},
            {"map_id": "2-m1", "round_num": 1, "is_atk": True, "focal_side": "A", "map_name": "sunset"},
            {"map_id": "3-m1", "round_num": 1, "is_atk": True, "focal_side": "A", "map_name": "sunset"},
        ]
    )

    def loader(map_id: str):
        return alt if map_id == "3-m1" else replay

    payload = build_stances(sample, "sunset", replay_loader=loader)
    assert len(payload["lineups"]) == 2
    top = payload["lineups"][0]
    assert top["n_maps"] == 2
    assert top["id"] == payload["default_lineup_id"]
    assert "0:jett" in top["id"]
    assert "0:neon" not in top["id"]
