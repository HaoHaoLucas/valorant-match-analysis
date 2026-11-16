"""Causal map-so-far K/D. Kill events only; no assists from damage."""

from __future__ import annotations

from typing import Any


def add_kills_from_events(
    kills: dict[str, float],
    deaths: dict[str, float],
    events: list[dict[str, Any]] | None,
    *,
    before_t: float | None = None,
) -> None:
    """Count kill actor/target. If before_t is set, only events with t' < before_t."""
    for event in events or []:
        if str(event.get("type") or "") != "kill":
            continue
        if "t" not in event:
            continue
        et = float(event["t"])
        if before_t is not None and not (et < before_t):
            continue
        actor = str(event.get("actorId") or "")
        target = str(event.get("targetId") or "")
        if actor:
            kills[actor] = kills.get(actor, 0.0) + 1.0
        if target:
            deaths[target] = deaths.get(target, 0.0) + 1.0


def prior_map_kd(
    replay: dict[str, Any],
    round_num: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Kills/deaths from completed previous rounds on this map (roundNum < current)."""
    kills: dict[str, float] = {}
    deaths: dict[str, float] = {}
    for rnd in replay.get("rounds") or []:
        if not isinstance(rnd, dict):
            continue
        rn = int(rnd.get("roundNum") or 0)
        if rn <= 0 or rn >= round_num:
            continue
        add_kills_from_events(kills, deaths, rnd.get("events") or [])
    return kills, deaths


def round_kd_before(
    events: list[dict[str, Any]] | None,
    t: float,
) -> tuple[dict[str, float], dict[str, float]]:
    kills: dict[str, float] = {}
    deaths: dict[str, float] = {}
    add_kills_from_events(kills, deaths, events, before_t=t)
    return kills, deaths


def _merged(prior: dict[str, float], extra: dict[str, float]) -> dict[str, float]:
    out = dict(prior)
    for pid, n in extra.items():
        out[pid] = out.get(pid, 0.0) + n
    return out


def _side_sum(pids: list[str], counts: dict[str, float]) -> float:
    return float(sum(counts.get(pid, 0.0) for pid in pids))


def emit_form_kd(
    feats: dict[str, Any],
    *,
    atk_ids: list[str],
    def_ids: list[str],
    atk_slots: list[dict[str, Any]],
    def_slots: list[dict[str, Any]],
    prior_kills: dict[str, float],
    prior_deaths: dict[str, float],
    round_kills: dict[str, float],
    round_deaths: dict[str, float],
) -> None:
    map_kills = _merged(prior_kills, round_kills)
    map_deaths = _merged(prior_deaths, round_deaths)
    feats["atk_map_kills"] = _side_sum(atk_ids, map_kills)
    feats["def_map_kills"] = _side_sum(def_ids, map_kills)
    feats["atk_map_deaths"] = _side_sum(atk_ids, map_deaths)
    feats["def_map_deaths"] = _side_sum(def_ids, map_deaths)
    for side, slots in (("atk", atk_slots), ("def", def_slots)):
        for i, row in enumerate(slots, start=1):
            pid = str(row.get("pid") or "")
            feats[f"{side}_pid_{i}"] = pid
            if pid:
                feats[f"{side}_round_kills_{i}"] = float(round_kills.get(pid, 0.0))
                feats[f"{side}_map_kills_{i}"] = float(map_kills.get(pid, 0.0))
            else:
                feats[f"{side}_round_kills_{i}"] = 0.0
                feats[f"{side}_map_kills_{i}"] = 0.0
