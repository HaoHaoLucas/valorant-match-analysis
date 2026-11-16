from __future__ import annotations

from typing import Any

AGENTS = [
    "jett",
    "omen",
    "sova",
    "raze",
    "killjoy",
    "sage",
    "viper",
    "cypher",
    "phoenix",
    "reyna",
]


def snapshot(t: float, pid: str, x: float, y: float) -> dict[str, Any]:
    return {
        "type": "snapshot",
        "t": t,
        "actorId": pid,
        "pos": {"x": x, "y": y},
        "viewVector": {"x": 1.0, "y": 0.0},
    }


def make_round(*, freeze: float = 28_500, extra_events: list | None = None, **over) -> tuple[dict, dict]:
    events: list[dict[str, Any]] = []
    for i in range(10):
        x = -2000.0 if i < 5 else 2000.0
        events.append(snapshot(freeze, str(i), x, float(i * 80)))
        events.append(snapshot(freeze + 1000, str(i), x + 40.0, float(i * 80)))
        events.append(snapshot(freeze + 2000, str(i), x + 80.0, float(i * 80)))
    events.append(
        {
            "type": "kill",
            "t": freeze + 4_000,
            "actorId": "0",
            "targetId": "5",
            "pos": {"x": 0.0, "y": 0.0},
            "targetPos": {"x": 2000.0, "y": 400.0},
        }
    )
    events.append(
        {
            "type": "damage",
            "t": freeze + 3_500,
            "actorId": "0",
            "targetId": "5",
            "pos": {"x": 0.0, "y": 0.0},
        }
    )
    events.append(
        {
            "type": "ability",
            "t": freeze + 1_500,
            "actorId": "1",
            "ability": "dark-cover",
            "pos": {"x": -1800.0, "y": 80.0},
        }
    )
    events.append(
        {
            "type": "plant",
            "t": freeze + 8_000,
            "actorId": "0",
            "pos": {"x": 866.0, "y": -4657.0},
        }
    )
    if extra_events:
        events.extend(extra_events)

    player_states: dict[str, list] = {}
    for i in range(10):
        ability = "dark-cover" if i == 1 else "recon-bolt"
        player_states[str(i)] = [
            {
                "t": freeze,
                "alive": True,
                "health": 100,
                "armor": 50,
                "loadoutValue": 3900,
                "weapon": "vandal",
                "abilities": [{"id": ability, "charges": 2}],
            },
            {
                "t": freeze + 6_000,
                "alive": i != 5,
                "health": 0 if i == 5 else 85,
                "abilities": [{"id": ability, "charges": 1}],
            },
        ]

    rnd: dict[str, Any] = {
        "roundNum": 1,
        "winner": "A",
        "winType": "opponentEliminated",
        "attackerTeam": "A",
        "freezetimeEndT": freeze,
        "durationMs": freeze + 40_000,
        "events": events,
        "playerStates": player_states,
    }
    rnd.update(over)
    replay = {
        "map": "sunset",
        "agents": {str(i): AGENTS[i] for i in range(10)},
        "roster": {str(i): {"name": f"p{i}", "team": "A" if i < 5 else "B"} for i in range(10)},
        "bounds": {"min": {"x": -6000.0, "y": -5800.0}, "max": {"x": 6450.0, "y": 6000.0}},
        "rounds": [rnd],
    }
    return rnd, replay
