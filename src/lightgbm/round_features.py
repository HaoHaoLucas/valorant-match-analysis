"""Shared snapshot timing and input extraction for dataset builds and future replays."""

from __future__ import annotations

from typing import Any

from .ability_cd import AbilityClock
from .features import build_player_timelines, extract_features, snapshots_by_player
from .index import RoundIndex
from .sample import sample_times


def infer_tier(catalog: dict[str, Any]) -> str:
    raw = str(catalog.get("tier") or "").strip().upper()
    if raw in {"VCT", "VCL"}:
        return raw
    blob = f"{catalog.get('event_name') or ''} {catalog.get('circuit') or ''}".lower()
    if "challengers" in blob or "vcl" in blob:
        return "VCL"
    return "VCT"


def ordered_rounds(raw_rounds: object) -> list[dict[str, Any]]:
    """Sort numeric roundNum while preserving source order for malformed ties."""
    if not isinstance(raw_rounds, list):
        return []
    items = [(pos, rnd) for pos, rnd in enumerate(raw_rounds) if isinstance(rnd, dict)]

    def key(item: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
        pos, rnd = item
        number = rnd.get("roundNum")
        if isinstance(number, (int, float)):
            return 0, float(number), pos
        return 1, float(pos), pos

    return [rnd for _pos, rnd in sorted(items, key=key)]


def rounds_with_prior_scores(raw_rounds: object) -> list[tuple[dict[str, Any], dict[str, int]]]:
    """Return ordered rounds with scores before them, counting every A/B winner."""
    score = {"A": 0, "B": 0}
    out: list[tuple[dict[str, Any], dict[str, int]]] = []
    for rnd in ordered_rounds(raw_rounds):
        out.append((rnd, dict(score)))
        winner = str(rnd.get("winner") or "")
        if winner in score:
            score[winner] += 1
    return out


def snapshot_features(
    rnd, replay, geometry, *, prev_atk_rounds, prev_def_rounds, map_kills, map_deaths, grid_only=False
):
    """The input round must already use the normalized replay clock."""
    timelines = build_player_timelines(rnd, replay)
    events = rnd.get("events") or []
    snaps = snapshots_by_player(events)
    freeze = float(rnd["freezetimeEndT"])
    index = RoundIndex(events, replay, freeze, str(rnd["attackerTeam"]))
    clock = AbilityClock(events, replay, freeze)
    for sample in sample_times(rnd, replay):
        if grid_only and not sample["train_weight"]:
            continue
        feats = extract_features(
            rnd=rnd,
            replay=replay,
            timelines=timelines,
            snaps=snaps,
            index=index,
            t=sample["t"],
            prev_atk_rounds=prev_atk_rounds,
            prev_def_rounds=prev_def_rounds,
            ability_clock=clock,
            geometry=geometry,
            map_kills=map_kills,
            map_deaths=map_deaths,
        )
        yield sample, feats
