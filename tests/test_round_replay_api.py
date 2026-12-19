from __future__ import annotations

import pandas as pd

import src.api.round_replay as rr
from src.team_analysis.metrics import round_rows
from src.wpa.aggregate import clutch_summary


def test_build_round_replay_extracts_tracks_events_and_score_before(monkeypatch):
    replay_data = {
        "map": "sunset",
        "bounds": {"min": {"x": -6000, "y": -5800}, "max": {"x": 6450, "y": 6000}},
        "roster": {
            "1": {"name": "Alpha", "team": "A"},
            "2": {"name": "Beta", "team": "B"},
        },
        "agents": {"1": "omen", "2": "sova"},
        "rounds": [
            {
                "roundNum": 1,
                "attackerTeam": "A",
                "winner": "A",
                "winType": "opponentEliminated",
                "durationMs": 45000,
                "freezetimeEndT": 25000,
                "playerStates": {},
                "events": [],
            },
            {
                "roundNum": 2,
                "attackerTeam": "A",
                "winner": "B",
                "winType": "bombDefused",
                "durationMs": 70000,
                "freezetimeEndT": 20000,
                "playerStates": {
                    "1": [
                        {
                            "t": 0,
                            "alive": True,
                            "health": 100,
                            "armor": 50,
                            "money": 1200,
                            "loadoutValue": 4300,
                            "weapon": "vandal",
                        },
                        {
                            "t": 25000,
                            "alive": True,
                            "health": 100,
                            "armor": 50,
                            "money": 1200,
                            "loadoutValue": 4300,
                            "weapon": "vandal",
                            "abilities": [{"id": "dark-cover", "charges": 1}],
                        },
                        {
                            "t": 42000,
                            "alive": False,
                            "health": 0,
                            "armor": 0,
                            "money": 1200,
                            "loadoutValue": 4300,
                            "weapon": None,
                        },
                    ],
                    "2": [
                        {
                            "t": 0,
                            "alive": True,
                            "health": 100,
                            "armor": 50,
                            "money": 800,
                            "loadoutValue": 3900,
                            "weapon": "phantom",
                        }
                    ],
                },
                "events": [
                    {
                        "type": "snapshot",
                        "t": 25000,
                        "actorId": "1",
                        "pos": {"x": 0, "y": 0},
                        "viewVector": {"x": 1, "y": 0},
                    },
                    {
                        "type": "kill",
                        "t": 42000,
                        "actorId": "2",
                        "targetId": "1",
                        "pos": {"x": 100, "y": 200},
                        "targetPos": {"x": 0, "y": 0},
                        "weapon": "phantom",
                    },
                    {
                        "type": "defuse",
                        "t": 55000,
                        "actorId": "2",
                        "pos": {"x": 50, "y": 50},
                    },
                ],
            },
        ],
    }
    row = {
        "map_id": "999-m1",
        "map_name": "sunset",
        "map_number": 1,
        "series_id": 999,
        "event_name": "Test Event",
        "match_name": "Team A vs Team B",
        "start_date": "2026-07-01",
        "teams": ["Team A", "Team B"],
    }
    monkeypatch.setattr(rr, "_load_replay", lambda map_id: (row, replay_data) if map_id == "999-m1" else None)

    out = rr.build_round_replay("999-m1", 2)
    assert out is not None
    # Fewer than 5 known players on each side -> buy_tier must be None / unknown (no partial guess).
    assert out["opening_economy"]["A"]["source"] == "unknown"
    assert out["opening_economy"]["A"]["buy_tier"] is None
    assert out["opening_economy"]["A"]["loadout"] == 4300
    assert out["opening_economy"]["A"]["known_players"] == 1
    assert out["map_id"] == "999-m1"
    assert out["score_before"] == [1, 0]
    assert out["freeze_ms"] == 20000
    assert out["duration_ms"] == 50000
    assert out["players"]["1"]["name"] == "Alpha"
    assert out["players"]["1"]["agent"] == "omen"
    assert out["tracks"]["1"]["p"] == [[5000, 0.0, 0.0, 1.0, 0.0]]
    assert out["tracks"]["1"]["s"][0][0] == 0
    assert out["tracks"]["1"]["s"][0][3] == 50
    assert out["tracks"]["1"]["s"][0][5] == 1200
    assert out["tracks"]["1"]["s"][0][6] == 4300
    assert out["tracks"]["1"]["s"][1][:2] == [22000, 0]
    assert out["tracks"]["1"]["ab"] == [[5000, [["dark-cover", 1]]]]
    assert out["tracks"]["1"]["eco"] == {"money": 1200, "loadout": 4300}
    assert [e["type"] for e in out["events"]] == ["kill", "defuse"]
    assert out["events"][0]["action_ms"] == 22000
    assert out["events"][0]["weapon"] == "phantom"


def test_round_rows_includes_additive_evidence_fields():
    df = pd.DataFrame(
        [
            {
                "map_id": "360-m1",
                "round_num": 11,
                "map_name": "sunset",
                "start_date": "2026-07-09",
                "match_name": "Wolves Esports vs Titan Esports Club",
                "event_name": "VCT 2026: China Stage 2",
                "opponent": "Titan Esports Club",
                "focal_side": "A",
                "score_a": 8,
                "score_b": 2,
                "is_atk": False,
                "first_kill_action_ms": 42149,
                "plant_action_ms": 20509,
                "won": False,
                "got_fk": True,
                "lost_fk": False,
                "win_type": "bombExploded",
                "is_pistol": 0,
                "round_end_action_ms": 72169,
            }
        ]
    )
    rows = round_rows(df)
    assert len(rows) == 1
    assert rows[0]["got_fk"] is True
    assert rows[0]["lost_fk"] is False
    assert rows[0]["win_type"] == "bombExploded"
    assert rows[0]["is_pistol"] is False
    assert rows[0]["duration_s"] == 72.169


def test_clutch_summary_includes_individual_cases():
    df = pd.DataFrame(
        [
            {
                "map_id": "360-m1",
                "round_num": 9,
                "map_name": "sunset",
                "start_date": "2026-07-09",
                "match_name": "WOL vs TEC",
                "opponent": "TEC",
                "side": "def",
                "vs": 2,
                "planted": True,
                "p_team": 0.25,
                "won": True,
                "overperform": 0.75,
                "t_ms": 60000,
                "action_s": 31.5,
            }
        ]
    )
    out = clutch_summary(df)
    assert out["n"] == 1
    assert out["wins"] == 1
    assert len(out["cases"]) == 1
    assert out["cases"][0]["map_id"] == "360-m1"
    assert out["cases"][0]["round_num"] == 9
    assert out["cases"][0]["vs"] == 2
    assert out["cases"][0]["action_s"] == 31.5


def test_opening_economy_uses_20k_threshold_for_full_five(monkeypatch):
    roster = {str(i): {"name": f"P{i}", "team": "A" if i < 5 else "B"} for i in range(10)}
    agents = {str(i): "omen" for i in range(10)}
    pstates = {
        str(i): [{"t": 0, "alive": True, "loadoutValue": 3670 if i < 5 else 4200}]
        for i in range(10)
    }
    replay_data = {
        "map": "sunset",
        "bounds": {"min": {"x": -6000, "y": -5800}, "max": {"x": 6450, "y": 6000}},
        "roster": roster,
        "agents": agents,
        "rounds": [
            {
                "roundNum": 2,
                "attackerTeam": "A",
                "winner": "A",
                "winType": "opponentEliminated",
                "durationMs": 45000,
                "freezetimeEndT": 20000,
                "playerStates": pstates,
                "events": [],
            }
        ],
    }
    row = {
        "map_id": "998-m1",
        "map_name": "sunset",
        "map_number": 1,
        "series_id": 998,
        "teams": ["Team A", "Team B"],
    }
    monkeypatch.setattr(rr, "_load_replay", lambda map_id: (row, replay_data) if map_id == "998-m1" else None)
    out = rr.build_round_replay("998-m1", 2)
    assert out is not None
    # Team A: 5 * 3670 = 18350 -> semi_buy (matches deep_facts 20k threshold)
    assert out["opening_economy"]["A"]["loadout"] == 18350
    assert out["opening_economy"]["A"]["buy_tier"] == "semi_buy"
    assert out["opening_economy"]["A"]["source"] == "rib"
    # Team B: 5 * 4200 = 21000 -> full_buy
    assert out["opening_economy"]["B"]["loadout"] == 21000
    assert out["opening_economy"]["B"]["buy_tier"] == "full_buy"
