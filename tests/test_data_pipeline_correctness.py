from __future__ import annotations

import json

from fixtures import make_round
from lightgbm.build_dataset import merge_snapshot_parts, rounds_with_prior_scores
from lightgbm.catalog import load_catalog_rows
from lightgbm.features import features_at
from lightgbm.normalize import normalize_round_clock
from lightgbm.sample import sample_times, terminal_event_t
from lightgbm.state import collapse_player_states


def test_post_plant_grid_runs_past_attack_clock_until_terminal() -> None:
    rnd, replay = make_round(winType="bombExploded", winner="A")
    freeze = float(rnd["freezetimeEndT"])
    explode_t = freeze + 130_000
    rnd["events"].append({"type": "explode", "t": explode_t, "actorId": "0", "pos": {"x": 0, "y": 0}})

    rows = sample_times(rnd, replay)
    main = [row for row in rows if row["is_main_eval"] and row["sample_kind"] != "event"]
    assert any(row["t"] > freeze + 100_000 for row in main)
    assert terminal_event_t(rnd, replay) == explode_t
    assert max(row["t"] for row in main) < explode_t
    assert not any(row["t"] > explode_t and row["is_main_eval"] for row in rows)


def test_late_plant_does_not_lift_attack_clock_cap() -> None:
    rnd, replay = make_round(winType="bombExploded", winner="A")
    freeze = float(rnd["freezetimeEndT"])
    late_plant = freeze + 110_000
    rnd["events"] = [event for event in rnd["events"] if event.get("type") != "plant"]
    rnd["events"].extend(
        [
            {"type": "plant", "t": late_plant, "actorId": "0", "pos": {"x": 0, "y": 0}},
            {"type": "explode", "t": freeze + 130_000, "actorId": "0", "pos": {"x": 0, "y": 0}},
        ]
    )

    rows = sample_times(rnd, replay)
    assert max(row["t"] for row in rows) <= freeze + 100_000


def test_pause_compression_keeps_and_field_merges_player_states() -> None:
    rnd, replay = make_round(freeze=60_000)
    rnd["playerStates"]["0"] = [
        {"t": 50_000, "armor": 25},
        {"t": 55_000, "health": 73, "abilities": [{"id": "recon-bolt", "charges": 1}]},
    ]

    normalized = normalize_round_clock(rnd, replay)
    assert normalized["freezetimeEndT"] == 45_000
    rows = collapse_player_states(normalized["playerStates"]["0"])
    assert len(rows) == 1
    assert rows[0]["t"] == 45_000
    assert rows[0]["armor"] == 25
    assert rows[0]["health"] == 73
    assert rows[0]["abilities"][0]["charges"] == 1


def test_same_timestamp_player_states_are_field_merged() -> None:
    rows = collapse_player_states(
        [
            {"t": 100, "alive": True, "armor": 50},
            {"t": 100, "health": 71, "abilities": [{"id": "recon-bolt", "charges": 1}]},
        ]
    )
    assert len(rows) == 1
    assert rows[0]["alive"] is True
    assert rows[0]["armor"] == 50
    assert rows[0]["health"] == 71
    assert rows[0]["abilities"][0]["charges"] == 1


def test_only_later_explicit_alive_state_revives_killed_player() -> None:
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    rnd["playerStates"]["5"].append({"t": freeze + 5_000, "alive": True, "health": 100})

    revived = features_at(rnd, replay, freeze + 5_500)
    assert revived["def_alive"] == 5

    same_t, same_replay = make_round()
    same_t["playerStates"]["5"].append({"t": freeze + 4_000, "alive": True, "health": 100})
    not_revived = features_at(same_t, same_replay, freeze + 4_500)
    assert not_revived["def_alive"] == 4


def test_terminal_uses_final_wipe_after_explicit_revival() -> None:
    rnd, replay = make_round(winType="opponentEliminated", winner="B")
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].extend(
        [
            {"type": "kill", "t": freeze + 5_000, "actorId": "6", "targetId": str(pid), "pos": {"x": 0, "y": 0}}
            for pid in range(5)
        ]
        + [{"type": "kill", "t": freeze + 7_000, "actorId": "6", "targetId": "0", "pos": {"x": 0, "y": 0}}]
    )
    # Remove fixture state snapshots that would themselves be explicit revives
    # for players 1-4 after the synthetic wipe.
    for pid in map(str, range(5)):
        rnd["playerStates"][pid] = [state for state in rnd["playerStates"][pid] if state["t"] < freeze + 5_000]
    rnd["playerStates"]["0"].append({"t": freeze + 6_000, "alive": True, "health": 100})
    assert terminal_event_t(rnd, replay) == freeze + 7_000


def test_catalog_last_jsonl_row_wins(monkeypatch, tmp_path) -> None:
    path = tmp_path / "catalog.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"map_id": "1-m1", "rel_path": "old.json"},
                {"map_id": "2-m1", "rel_path": "only.json"},
                {"map_id": "1-m1", "rel_path": "new.json"},
            ]
        ),
        encoding="utf-8",
    )
    import lightgbm.catalog as catalog

    monkeypatch.setattr(catalog, "VCT_DIR", tmp_path)
    rows = load_catalog_rows()
    assert [row["map_id"] for row in rows] == ["1-m1", "2-m1"]
    assert rows[0]["rel_path"] == "new.json"


def test_map_meta_and_api_catalog_share_last_row_wins(monkeypatch, tmp_path) -> None:
    path = tmp_path / "catalog.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"map_id": "1-m1", "start_date": "2026-01-01", "rel_path": "old.json"},
                {"map_id": "2-m1", "start_date": "2026-01-02", "rel_path": "only.json"},
                {"map_id": "1-m1", "start_date": "2026-02-01", "rel_path": "new.json"},
            ]
        ),
        encoding="utf-8",
    )

    import api.catalog_index as api_catalog
    import lightgbm.map_meta as map_meta

    monkeypatch.setattr(map_meta, "VCT_DIR", tmp_path)
    assert map_meta._load_catalog_rows()[0]["start_date"] == "2026-02-01"

    monkeypatch.setattr(api_catalog, "CATALOG_PATH", path)
    api_catalog.invalidate_caches()
    api_catalog._CATALOG_STAMP = None
    try:
        rows = api_catalog.load_catalog()
        assert [row["map_id"] for row in rows] == ["1-m1", "2-m1"]
        assert rows[0]["rel_path"] == "new.json"
    finally:
        api_catalog.invalidate_caches()
        api_catalog._CATALOG_STAMP = None


def test_round_scores_are_stable_and_include_training_invalid_winners() -> None:
    raw = [
        {"roundNum": 3, "winner": "A"},
        {"roundNum": 1, "winner": "B"},
        # The builder may drop this round for missing fields, but its valid
        # winner must still be reflected in the next round's score.
        {"roundNum": 2, "winner": "A", "freezetimeEndT": None},
        {"roundNum": 4, "winner": "B"},
    ]
    contexts = rounds_with_prior_scores(raw)
    assert [round_["roundNum"] for round_, _score in contexts] == [1, 2, 3, 4]
    assert contexts[0][1] == {"A": 0, "B": 0}
    assert contexts[2][1] == {"A": 1, "B": 1}
    assert contexts[3][1] == {"A": 2, "B": 1}


def test_snapshot_batches_merge_without_full_frame(tmp_path) -> None:
    import pandas as pd

    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    target = tmp_path / "snapshots.parquet"
    pd.DataFrame({"map_id": ["m1"], "is_main_eval": [True], "value": [1.0]}).to_parquet(first, index=False)
    pd.DataFrame({"map_id": ["m2"], "is_main_eval": [False], "value": [2.0]}).to_parquet(second, index=False)

    merge_snapshot_parts([first, second], target)
    merged = pd.read_parquet(target)
    assert list(merged["map_id"]) == ["m1", "m2"]
