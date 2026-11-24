"""Filter and roll player WPA facts for the API."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .region import STAGE_CLASS_LABELS, region_label

MIN_ROUNDS_LEADERBOARD = 20
REVIEW_QUEUE_N = 5


def filter_frame(
    frame: pd.DataFrame,
    *,
    region: str | None = None,
    tier: str | None = None,
    stage_class: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    team: str | None = None,
    player_id: str | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame
    if tier:
        key = str(tier).strip().upper()
        if key not in {"", "ALL"}:
            out = out[out["tier"].astype(str).str.upper() == key]
    if region:
        key = str(region).strip().lower()
        if key not in {"", "all"}:
            out = out[out["region"].astype(str) == key]
    if stage_class:
        key = str(stage_class).strip().lower()
        if key not in {"", "all"}:
            out = out[out["stage_class"].astype(str) == key]
    if date_from:
        out = out[out["start_date"].astype(str) >= str(date_from)]
    if date_to:
        out = out[out["start_date"].astype(str) <= str(date_to)]
    if team:
        out = out[out["team"].astype(str) == str(team)]
    if player_id:
        out = out[out["player_id"].astype(str) == str(player_id)]
    return out.reset_index(drop=True)


def sample_meta(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "maps": 0,
            "rounds": 0,
            "players": 0,
            "date_from": None,
            "date_to": None,
        }
    dates = [str(v) for v in frame["start_date"].dropna().astype(str) if str(v) and str(v) != "NaT"]
    round_keys = frame.drop_duplicates(["map_id", "round_num"]) if "round_num" in frame.columns else frame
    return {
        "maps": int(frame["map_id"].nunique()) if "map_id" in frame.columns else 0,
        "rounds": int(len(round_keys)),
        "players": int(frame["player_id"].nunique()) if "player_id" in frame.columns else 0,
        "date_from": min(dates) if dates else None,
        "date_to": max(dates) if dates else None,
    }


def _latest_name(sub: pd.DataFrame) -> str:
    if sub.empty:
        return ""
    work = sub.copy()
    work["_date"] = work["start_date"].astype(str)
    work = work.sort_values(["_date", "map_id"], ascending=[False, False])
    name = work["player_name"].astype(str).iloc[0]
    return name if name and name != "nan" else ""


def _latest_team(sub: pd.DataFrame) -> str:
    if sub.empty:
        return ""
    work = sub.copy()
    work["_date"] = work["start_date"].astype(str)
    work = work.sort_values(["_date", "map_id"], ascending=[False, False])
    team = work["team"].astype(str).iloc[0]
    return team if team and team != "nan" else ""


def _mode_region(sub: pd.DataFrame) -> str:
    if sub.empty or "region" not in sub.columns:
        return "unknown"
    counts = sub["region"].astype(str).value_counts()
    if counts.empty:
        return "unknown"
    return str(counts.index[0])


def leaderboard(
    player_rounds: pd.DataFrame,
    clutches: pd.DataFrame | None = None,
    *,
    q: str | None = None,
    min_rounds: int | None = None,
    limit: int = 80,
) -> list[dict[str, Any]]:
    if player_rounds.empty:
        return []
    frame = player_rounds
    needle = str(q or "").strip().lower()
    if needle:
        names = frame["player_name"].astype(str).str.lower()
        ids = frame["player_id"].astype(str)
        frame = frame[names.str.contains(needle, regex=False) | ids.str.contains(needle, regex=False)]
    floor = MIN_ROUNDS_LEADERBOARD if min_rounds is None else int(min_rounds)
    if needle and min_rounds is None:
        floor = 1

    clutch_g: dict[str, pd.DataFrame] = {}
    if clutches is not None and not clutches.empty:
        clutch_g = {str(pid): g for pid, g in clutches.groupby(clutches["player_id"].astype(str))}

    rows: list[dict[str, Any]] = []
    for pid, sub in frame.groupby(frame["player_id"].astype(str), sort=False):
        n_rounds = int(len(sub))
        if n_rounds < floor:
            continue
        wpa = float(sub["wpa"].sum())
        clutch = clutch_g.get(str(pid))
        clutch_n = int(len(clutch)) if clutch is not None else 0
        clutch_oe = float(clutch["overperform"].sum()) if clutch is not None and clutch_n else 0.0
        region_id = _mode_region(sub)
        rows.append(
            {
                "player_id": str(pid),
                "name": _latest_name(sub),
                "team": _latest_team(sub),
                "region": region_id,
                "region_label": region_label(region_id),
                "maps": int(sub["map_id"].nunique()),
                "rounds": n_rounds,
                "wpa": wpa,
                "wpa_per_round": wpa / n_rounds if n_rounds else 0.0,
                "kills": int(sub["n_kills"].sum()) if "n_kills" in sub.columns else 0,
                "deaths": int(sub["n_deaths"].sum()) if "n_deaths" in sub.columns else 0,
                "clutch_n": clutch_n,
                "clutch_oe": clutch_oe,
            }
        )
    rows.sort(key=lambda r: (-float(r["wpa_per_round"]), -int(r["rounds"]), str(r["name"])))
    return rows[: max(1, int(limit))] if limit else rows


def review_queue(player_rounds: pd.DataFrame, n: int = REVIEW_QUEUE_N) -> list[dict[str, Any]]:
    """Rounds the player's team lost despite a high peak win probability."""
    if player_rounds.empty:
        return []
    lost = player_rounds[~player_rounds["won"].astype(bool)].copy()
    if lost.empty:
        return []
    lost = lost.sort_values(["peak_p_team", "wpa"], ascending=[False, True])
    rows: list[dict[str, Any]] = []
    for rec in lost.head(int(n)).itertuples(index=False):
        rows.append(_round_row(rec))
    return rows


def _round_row(rec: Any) -> dict[str, Any]:
    return {
        "map_id": str(getattr(rec, "map_id")),
        "round_num": int(getattr(rec, "round_num")),
        "map_name": str(getattr(rec, "map_name", "") or ""),
        "start_date": str(getattr(rec, "start_date", "") or "") or None,
        "match_name": str(getattr(rec, "match_name", "") or ""),
        "event_name": str(getattr(rec, "event_name", "") or ""),
        "team": str(getattr(rec, "team", "") or ""),
        "opponent": str(getattr(rec, "opponent", "") or ""),
        "side": "atk" if int(getattr(rec, "is_atk", 0) or 0) else "def",
        "won": bool(getattr(rec, "won")),
        "peak_p_team": float(getattr(rec, "peak_p_team")),
        "min_p_team": float(getattr(rec, "min_p_team")),
        "p_start": float(getattr(rec, "p_start")),
        "wpa": float(getattr(rec, "wpa")),
        "agent": str(getattr(rec, "agent", "") or ""),
    }


def wpa_breakdown(player_rounds: pd.DataFrame) -> dict[str, Any]:
    n = int(len(player_rounds))
    if n <= 0:
        return {
            "rounds": 0,
            "per_round": 0.0,
            "total": 0.0,
            "kill": 0.0,
            "death": 0.0,
            "plant": 0.0,
            "defuse": 0.0,
            "ability": 0.0,
            "high_leverage_kills": 0,
            "low_value_kills": 0,
            "kills": 0,
            "deaths": 0,
        }

    def _sum(col: str) -> float:
        if col not in player_rounds.columns:
            return 0.0
        return float(player_rounds[col].sum())

    total = _sum("wpa")
    return {
        "rounds": n,
        "per_round": total / n,
        "total": total,
        "kill": _sum("wpa_kill"),
        "death": _sum("wpa_death"),
        "plant": _sum("wpa_plant"),
        "defuse": _sum("wpa_defuse"),
        "ability": _sum("wpa_ability"),
        "high_leverage_kills": int(_sum("n_high_leverage_kills")),
        "low_value_kills": int(_sum("n_low_value_kills")),
        "kills": int(_sum("n_kills")),
        "deaths": int(_sum("n_deaths")),
    }


def clutch_summary(clutches: pd.DataFrame) -> dict[str, Any]:
    empty = {
        "n": 0,
        "wins": 0,
        "win_pct": None,
        "expected": 0.0,
        "overperform": 0.0,
        "by_vs": [],
        "cases": [],
    }
    if clutches is None or clutches.empty:
        return empty
    n = int(len(clutches))
    wins = int(clutches["won"].astype(bool).sum())
    expected = float(clutches["p_team"].sum())
    over = float(clutches["overperform"].sum())
    by_vs: list[dict[str, Any]] = []
    for vs, g in clutches.groupby(clutches["vs"].astype(int)):
        gn = int(len(g))
        gw = int(g["won"].astype(bool).sum())
        by_vs.append(
            {
                "vs": int(vs),
                "n": gn,
                "wins": gw,
                "win_pct": gw / gn if gn else None,
                "expected": float(g["p_team"].sum()),
                "overperform": float(g["overperform"].sum()),
            }
        )
    by_vs.sort(key=lambda r: int(r["vs"]))
    cases: list[dict[str, Any]] = []
    ordered = clutches.copy()
    ordered["_date"] = ordered["start_date"].astype(str) if "start_date" in ordered.columns else ""
    ordered = ordered.sort_values(["_date", "map_id", "round_num"], ascending=[False, False, True])
    for rec in ordered.itertuples(index=False):
        team = str(getattr(rec, "team", "") or "")
        team_a = str(getattr(rec, "team_a", "") or "")
        team_b = str(getattr(rec, "team_b", "") or "")
        opponent = team_b if team and team == team_a else team_a if team and team == team_b else ""
        action_s_raw = getattr(rec, "action_s", None)
        action_s = float(action_s_raw) if action_s_raw is not None and pd.notna(action_s_raw) else None
        cases.append(
            {
                "map_id": str(getattr(rec, "map_id")),
                "round_num": int(getattr(rec, "round_num")),
                "map_name": str(getattr(rec, "map_name", "") or ""),
                "start_date": str(getattr(rec, "start_date", "") or "") or None,
                "match_name": str(getattr(rec, "match_name", "") or ""),
                "opponent": opponent,
                "side": "atk" if str(getattr(rec, "side", "")).lower() == "atk" else "def",
                "vs": int(getattr(rec, "vs")),
                "planted": bool(int(getattr(rec, "planted", 0) or 0)),
                "p_team": float(getattr(rec, "p_team")),
                "won": bool(getattr(rec, "won")),
                "overperform": float(getattr(rec, "overperform")),
                "action_s": action_s,
            }
        )
    return {
        "n": n,
        "wins": wins,
        "win_pct": wins / n if n else None,
        "expected": expected,
        "overperform": over,
        "by_vs": by_vs,
        "cases": cases,
    }


def filter_choices(player_rounds: pd.DataFrame) -> dict[str, Any]:
    if player_rounds.empty:
        return {
            "regions": [],
            "stage_classes": [{"id": key, "label": label} for key, label in STAGE_CLASS_LABELS.items()],
            "teams": [],
            "date_min": None,
            "date_max": None,
        }
    regions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for rec in player_rounds[["region", "tier"]].drop_duplicates().itertuples(index=False):
        region_id = str(rec.region)
        tier = str(rec.tier)
        key = (region_id, tier)
        if key in seen or region_id in {"", "nan"}:
            continue
        seen.add(key)
        regions.append({"id": region_id, "label": region_label(region_id), "tier": tier})
    regions.sort(key=lambda r: (str(r["tier"]), str(r["label"])))
    dates = [str(v) for v in player_rounds["start_date"].dropna().astype(str) if str(v) and str(v) != "NaT"]
    teams = sorted({str(t) for t in player_rounds["team"].dropna().astype(str) if str(t) and str(t) != "nan"})
    present_stages = set(player_rounds["stage_class"].astype(str))
    stages = [
        {"id": key, "label": label}
        for key, label in STAGE_CLASS_LABELS.items()
        if key in present_stages or key == "other"
    ]
    return {
        "regions": regions,
        "stage_classes": stages,
        "teams": teams,
        "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
    }


def player_detail(
    player_id: str,
    player_rounds: pd.DataFrame,
    clutches: pd.DataFrame,
) -> dict[str, Any] | None:
    if player_rounds.empty:
        return None
    clutch = clutches if clutches is not None else pd.DataFrame()
    region_id = _mode_region(player_rounds)
    maps = (
        player_rounds.drop_duplicates("map_id")
        .sort_values(["start_date", "map_id"], ascending=[False, False])
        .head(12)
    )
    map_rows = []
    for rec in maps.itertuples(index=False):
        map_rows.append(
            {
                "map_id": str(rec.map_id),
                "map_name": str(getattr(rec, "map_name", "") or ""),
                "start_date": str(getattr(rec, "start_date", "") or "") or None,
                "match_name": str(getattr(rec, "match_name", "") or ""),
                "event_name": str(getattr(rec, "event_name", "") or ""),
                "team": str(getattr(rec, "team", "") or ""),
                "opponent": str(getattr(rec, "opponent", "") or ""),
            }
        )
    return {
        "player": {
            "player_id": str(player_id),
            "name": _latest_name(player_rounds),
            "team": _latest_team(player_rounds),
            "region": region_id,
            "region_label": region_label(region_id),
        },
        "sample": sample_meta(player_rounds),
        "wpa": wpa_breakdown(player_rounds),
        "clutch": clutch_summary(clutch),
        "review": review_queue(player_rounds),
        "maps": map_rows,
    }
