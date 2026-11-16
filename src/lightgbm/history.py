"""Causal pre-match team history derived from RIB first and explicit VLR supplements."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import exp
from typing import Iterable


ELO_INITIAL = 1500.0
ELO_SCALE = 400.0
ELO_K = 24.0
VCL_WEIGHT = 0.25
SIDE_HALF_LIFE_DAYS = 60.0
BETA_ALPHA = 10.0
BETA_BETA = 10.0


@dataclass(frozen=True)
class TeamAlias:
    source_name: str
    canonical_name: str


@dataclass(frozen=True)
class SideRound:
    team: str
    side: str
    won: bool


@dataclass(frozen=True)
class MapResult:
    map_id: str
    series_id: str
    start_date: str
    map_name: str
    team_a: str
    team_b: str
    winner: str
    tier: str = "VCT"
    roster_a: tuple[str, ...] = ()
    roster_b: tuple[str, ...] = ()
    side_rounds: tuple[SideRound, ...] = ()
    source: str = "RIB"


@dataclass(frozen=True)
class TeamHistoryFeatures:
    elo: float
    map_attack_rate: float
    map_defense_rate: float
    effective_rounds: float
    roster_continuity: float
    roster_missing: int


@dataclass(frozen=True)
class MapHistoryFeatures:
    team_a: TeamHistoryFeatures
    team_b: TeamHistoryFeatures


@dataclass(frozen=True)
class VlrMergeAudit:
    accepted_map_ids: tuple[str, ...]
    unmatched_map_ids: tuple[str, ...]


def resolve_team(name: str, aliases: Iterable[TeamAlias] = ()) -> str | None:
    """Resolve only exact aliases. Unknown names are intentionally not fuzzed."""
    text = str(name or "").strip()
    if not text:
        return None
    mapping = {a.source_name.strip(): a.canonical_name.strip() for a in aliases}
    return mapping.get(text, text)


def supplemental_vlr_result(
    record: MapResult,
    aliases: Iterable[TeamAlias],
    *,
    known_teams: set[str] | None = None,
) -> MapResult | None:
    """Normalize a VLR record through explicit aliases, rejecting unknown identity.

    ``known_teams`` is normally derived from RIB.  It makes unknown VLR spellings
    auditable instead of silently creating a third team identity.
    """
    a = resolve_team(record.team_a, aliases)
    b = resolve_team(record.team_b, aliases)
    winner = resolve_team(record.winner, aliases)
    if not a or not b or not winner or winner not in {a, b}:
        return None
    if known_teams is None or a not in known_teams or b not in known_teams:
        return None
    return MapResult(**{**record.__dict__, "team_a": a, "team_b": b, "winner": winner, "source": "VLR"})


def rib_map_result(catalog: dict, replay: dict) -> MapResult | None:
    """Build one result from a RIB map, respecting catalog team A/B semantics."""
    teams = catalog.get("teams") or []
    if len(teams) < 2:
        return None
    team_a, team_b = str(teams[0]).strip(), str(teams[1]).strip()
    rounds = replay.get("rounds") or []
    wins = {"A": 0, "B": 0}
    side_rounds: list[SideRound] = []
    for rnd in rounds:
        if not isinstance(rnd, dict):
            continue
        winner = str(rnd.get("winner") or "")
        attacker = str(rnd.get("attackerTeam") or "")
        if winner not in wins or attacker not in wins:
            continue
        wins[winner] += 1
        side_rounds.append(SideRound(team_a if attacker == "A" else team_b, "attack", winner == attacker))
        defender = "B" if attacker == "A" else "A"
        side_rounds.append(SideRound(team_a if defender == "A" else team_b, "defense", winner == defender))
    if wins["A"] == wins["B"]:
        return None
    roster = replay.get("roster") or {}
    agents = replay.get("agents") or {}
    pa: list[str] = []
    pb: list[str] = []
    for pid in agents:
        info = roster.get(pid) or {}
        name = str(info.get("name") or pid).strip()
        if info.get("team") == "A": pa.append(name)
        elif info.get("team") == "B": pb.append(name)
    return MapResult(
        map_id=str(catalog.get("map_id") or ""), series_id=str(catalog.get("series_id") or ""),
        start_date=str(catalog.get("start_date") or "")[:10], map_name=str(replay.get("map") or catalog.get("map_name") or ""),
        team_a=team_a, team_b=team_b, winner=team_a if wins["A"] > wins["B"] else team_b,
        tier=str(catalog.get("tier") or "VCT").upper(), roster_a=tuple(sorted(pa)), roster_b=tuple(sorted(pb)),
        side_rounds=tuple(side_rounds), source="RIB",
    )


def merge_results_with_audit(
    rib: Iterable[MapResult], vlr: Iterable[MapResult], aliases: Iterable[TeamAlias] = ()
) -> tuple[list[MapResult], VlrMergeAudit]:
    """Use RIB first and make every rejected VLR identity visible to callers."""
    rib_rows = [r for r in rib if r.map_id]
    chosen: dict[str, MapResult] = {r.map_id: r for r in rib_rows}
    known_teams = {team for row in rib_rows for team in (row.team_a, row.team_b) if team}
    accepted: list[str] = []
    unmatched: list[str] = []
    for raw in vlr:
        normalized = supplemental_vlr_result(raw, aliases, known_teams=known_teams)
        if normalized is None:
            unmatched.append(raw.map_id)
        elif normalized.map_id and normalized.map_id not in chosen:
            chosen[normalized.map_id] = normalized
            accepted.append(normalized.map_id)
    return (
        sorted(chosen.values(), key=lambda r: (r.start_date, r.series_id, r.map_id)),
        VlrMergeAudit(tuple(accepted), tuple(unmatched)),
    )


def merge_results(rib: Iterable[MapResult], vlr: Iterable[MapResult], aliases: Iterable[TeamAlias] = ()) -> list[MapResult]:
    """Compatibility helper returning the RIB-first merged records only."""
    return merge_results_with_audit(rib, vlr, aliases)[0]


def _expected(a: float, b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((b - a) / ELO_SCALE))


def _side_rate(rows: list[tuple[str, float, float]], day: str, team: str, map_name: str, side: str) -> tuple[float, float]:
    wins = total = 0.0
    for prior_day, won, weight in rows:
        # Dates are processed atomically; all stored rows are strictly earlier.
        age = max(0, (date.fromisoformat(day) - date.fromisoformat(prior_day)).days)
        decay = exp(-0.6931471805599453 * age / SIDE_HALF_LIFE_DAYS)
        wins += won * weight * decay
        total += weight * decay
    _ = team, map_name, side
    return (BETA_ALPHA + wins) / (BETA_ALPHA + BETA_BETA + total), total


def causal_history_features(records: Iterable[MapResult]) -> dict[str, MapHistoryFeatures]:
    """Emit pre-day features then apply every map from that day, preventing leakage."""
    ordered = sorted(records, key=lambda r: (r.start_date, r.series_id, r.map_id))
    by_day: dict[str, list[MapResult]] = defaultdict(list)
    for rec in ordered:
        if not rec.start_date or rec.winner not in {rec.team_a, rec.team_b}:
            continue
        by_day[rec.start_date].append(rec)
    elo: dict[str, float] = defaultdict(lambda: ELO_INITIAL)
    side_stats: dict[tuple[str, str, str], list[tuple[str, float, float]]] = defaultdict(list)
    prior_roster: dict[str, set[str]] = {}
    output: dict[str, MapHistoryFeatures] = {}
    for day in sorted(by_day):
        batch = by_day[day]
        for rec in batch:
            def team_features(team: str, roster: tuple[str, ...]) -> TeamHistoryFeatures:
                attack, n_attack = _side_rate(side_stats[(team, rec.map_name, "attack")], day, team, rec.map_name, "attack")
                defense, n_defense = _side_rate(side_stats[(team, rec.map_name, "defense")], day, team, rec.map_name, "defense")
                current = set(roster)
                old = prior_roster.get(team)
                missing = int(not current or old is None)
                continuity = 0.0 if missing else len(current & old) / max(len(current), len(old))
                return TeamHistoryFeatures(elo[team], attack, defense, n_attack + n_defense, continuity, missing)
            output[rec.map_id] = MapHistoryFeatures(team_features(rec.team_a, rec.roster_a), team_features(rec.team_b, rec.roster_b))
        for rec in batch:
            weight = VCL_WEIGHT if rec.tier.upper() == "VCL" else 1.0
            score_a = 1.0 if rec.winner == rec.team_a else 0.0
            delta = ELO_K * weight * (score_a - _expected(elo[rec.team_a], elo[rec.team_b]))
            elo[rec.team_a] += delta
            elo[rec.team_b] -= delta
            for result in rec.side_rounds:
                if result.side in {"attack", "defense"}:
                    side_stats[(result.team, rec.map_name, result.side)].append((day, float(result.won), weight))
            if rec.roster_a: prior_roster[rec.team_a] = set(rec.roster_a)
            if rec.roster_b: prior_roster[rec.team_b] = set(rec.roster_b)
    return output
