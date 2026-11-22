"""Filter, score, and drill-down helpers over expanded (team, round) rows."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from lightgbm.map_geometry import geometry_for

INSIGHT_MIN_D = 10
INSIGHT_MIN_PP = 0.05
HIST_BIN_S = 5
HIST_MAX_S = 90

METRIC_SPECS: tuple[tuple[str, str], ...] = (
    ("map_record", "地图战绩"),
    ("round_wr", "回合胜率"),
    ("atk_wr", "进攻胜率"),
    ("def_wr", "防守胜率"),
    ("pistol", "手枪局"),
    ("fk_rate", "首杀率"),
    ("fk_convert", "首杀转化率"),
    ("comeback_4v5", "4v5 翻盘率"),
    ("plant_wr", "下包后胜率"),
    ("man_adv_loss", "5v4 丢局率"),
)

SITUATION_SPECS: tuple[tuple[str, str], ...] = (
    ("5v4", "5v4"),
    ("4v5", "4v5"),
    ("3v3", "3v3"),
    ("2v2", "2v2"),
    ("1v1", "1v1"),
    ("plant_atk", "进攻下包后"),
    ("retake", "防守回防"),
)

TEMPO_LABELS = {
    "fast": "快攻",
    "mid": "中速",
    "slow": "慢打",
}


def _finite(series: pd.Series) -> pd.Series:
    return series.notna() & series.map(lambda v: isinstance(v, (int, float)) and math.isfinite(float(v)))


def expand_focals(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, round) so metrics and the league baseline share definitions."""
    if rounds.empty:
        out = rounds.copy()
        for col in ("focal", "opponent", "focal_side", "won", "is_atk", "got_fk"):
            out[col] = []
        return out
    parts = []
    for side, focal_col, opp_col in (("A", "team_a", "team_b"), ("B", "team_b", "team_a")):
        part = rounds.copy()
        part["focal"] = part[focal_col].astype(str)
        part["opponent"] = part[opp_col].astype(str)
        part["focal_side"] = side
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["won"] = out["winner"].astype(str) == out["focal_side"]
    out["is_atk"] = out["attacker"].astype(str) == out["focal_side"]
    fk = out["first_kill_side"].astype(str)
    out["got_fk"] = (fk == out["focal_side"]) & (fk != "")
    out["lost_fk"] = (fk != "") & (fk != out["focal_side"])
    return out


def _last_n_map_ids(sample: pd.DataFrame, last_n: int | None) -> set[str] | None:
    if last_n is None or int(last_n) <= 0 or sample.empty:
        return None
    maps = (
        sample.drop_duplicates("map_id")
        .assign(_date=lambda d: d["start_date"].astype(str), _sid=lambda d: d["series_id"].astype(str))
        .sort_values(["_date", "_sid", "map_id"], ascending=[False, False, False])
    )
    return set(maps.head(int(last_n))["map_id"].astype(str).tolist())


def filter_sample(
    expanded: pd.DataFrame,
    *,
    team: str,
    map_name: str,
    last_n: int | None = 10,
    date_from: str | None = None,
    date_to: str | None = None,
    tier: str | None = None,
    opponent: str | None = None,
    side: str = "all",
) -> pd.DataFrame:
    frame = expanded
    if frame.empty:
        return frame
    frame = frame[frame["focal"] == team]
    frame = frame[frame["map_name"].astype(str).str.lower() == str(map_name).strip().lower()]
    if tier:
        frame = frame[frame["tier"].astype(str) == str(tier)]
    if date_from:
        frame = frame[frame["start_date"].astype(str) >= str(date_from)]
    if date_to:
        frame = frame[frame["start_date"].astype(str) <= str(date_to)]
    if opponent:
        frame = frame[frame["opponent"] == opponent]
    keep = _last_n_map_ids(frame, last_n)
    if keep is not None:
        frame = frame[frame["map_id"].astype(str).isin(keep)]
    if side == "atk":
        frame = frame[frame["is_atk"]]
    elif side == "def":
        frame = frame[~frame["is_atk"]]
    return frame.reset_index(drop=True)


def baseline_sample(
    expanded: pd.DataFrame,
    *,
    map_name: str,
    tier: str | None = None,
    side: str = "all",
) -> pd.DataFrame:
    """Same map + tier + side. Not clipped by last_n / dates / opponent / team."""
    frame = expanded
    if frame.empty:
        return frame
    frame = frame[frame["map_name"].astype(str).str.lower() == str(map_name).strip().lower()]
    if tier:
        frame = frame[frame["tier"].astype(str) == str(tier)]
    if side == "atk":
        frame = frame[frame["is_atk"]]
    elif side == "def":
        frame = frame[~frame["is_atk"]]
    return frame.reset_index(drop=True)


def _rate(mask: pd.Series, won: pd.Series | None = None) -> tuple[int, int, float | None]:
    d = int(mask.sum())
    if d <= 0:
        return 0, 0, None
    if won is None:
        return d, d, 1.0
    n = int((mask & won).sum())
    return n, d, n / d


def _metric_payload(metric_id: str, label: str, n: int, d: int, bn: int, bd: int) -> dict[str, Any]:
    pct = (n / d) if d else None
    bpct = (bn / bd) if bd else None
    return {
        "id": metric_id,
        "label": label,
        "n": n,
        "d": d,
        "pct": pct,
        "bench_n": bn,
        "bench_d": bd,
        "bench_pct": bpct,
    }


def _map_record(frame: pd.DataFrame) -> tuple[int, int]:
    if frame.empty:
        return 0, 0
    g = frame.groupby("map_id", sort=False)["won"].agg(["sum", "size"])
    wins = int((g["sum"] > g["size"] / 2).sum())
    return wins, int(len(g))


def situation_mask(frame: pd.DataFrame, situation_id: str) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=bool)
    won = frame["won"]
    if situation_id == "5v4":
        return frame["got_fk"]
    if situation_id == "4v5":
        return frame["lost_fk"]
    if situation_id == "3v3":
        return _finite(frame["even_3v3_action_ms"])
    if situation_id == "2v2":
        return _finite(frame["even_2v2_action_ms"])
    if situation_id == "1v1":
        return _finite(frame["even_1v1_action_ms"])
    if situation_id == "plant_atk":
        return frame["is_atk"] & (frame["planted"].astype(int) == 1)
    if situation_id == "retake":
        return (~frame["is_atk"]) & (frame["planted"].astype(int) == 1)
    if situation_id == "man_adv_loss":
        return frame["got_fk"] & (~won)
    if situation_id == "fk_convert":
        return frame["got_fk"]
    if situation_id == "comeback_4v5":
        return frame["lost_fk"]
    if situation_id == "plant_wr":
        return frame["is_atk"] & (frame["planted"].astype(int) == 1)
    if situation_id == "pistol":
        return frame["is_pistol"].astype(int) == 1
    if situation_id == "fk_rate":
        return frame["first_kill_side"].astype(str) != ""
    if situation_id == "atk_wr":
        return frame["is_atk"]
    if situation_id == "def_wr":
        return ~frame["is_atk"]
    if situation_id == "round_wr":
        return pd.Series(True, index=frame.index)
    raise KeyError(situation_id)


def metric_values(frame: pd.DataFrame) -> dict[str, tuple[int, int]]:
    if frame.empty:
        return {key: (0, 0) for key, _ in METRIC_SPECS}
    won = frame["won"]
    has_fk = frame["first_kill_side"].astype(str) != ""
    out: dict[str, tuple[int, int]] = {}
    out["map_record"] = _map_record(frame)
    n, d, _ = _rate(pd.Series(True, index=frame.index), won)
    out["round_wr"] = (n, d)
    n, d, _ = _rate(frame["is_atk"], won)
    out["atk_wr"] = (n, d)
    n, d, _ = _rate(~frame["is_atk"], won)
    out["def_wr"] = (n, d)
    n, d, _ = _rate(frame["is_pistol"].astype(int) == 1, won)
    out["pistol"] = (n, d)
    n, d, _ = _rate(has_fk, frame["got_fk"])
    out["fk_rate"] = (n, d)
    n, d, _ = _rate(frame["got_fk"], won)
    out["fk_convert"] = (n, d)
    n, d, _ = _rate(frame["lost_fk"], won)
    out["comeback_4v5"] = (n, d)
    n, d, _ = _rate(frame["is_atk"] & (frame["planted"].astype(int) == 1), won)
    out["plant_wr"] = (n, d)
    n, d, _ = _rate(frame["got_fk"], ~won)
    out["man_adv_loss"] = (n, d)
    return out


def compute_metrics(sample: pd.DataFrame, bench: pd.DataFrame) -> list[dict[str, Any]]:
    sv = metric_values(sample)
    bv = metric_values(bench)
    rows = []
    for key, label in METRIC_SPECS:
        n, d = sv[key]
        bn, bd = bv[key]
        rows.append(_metric_payload(key, label, n, d, bn, bd))
    return rows


def compute_situations(sample: pd.DataFrame, bench: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    won_s = sample["won"] if not sample.empty else pd.Series(dtype=bool)
    won_b = bench["won"] if not bench.empty else pd.Series(dtype=bool)
    for key, label in SITUATION_SPECS:
        sm = situation_mask(sample, key) if not sample.empty else pd.Series(dtype=bool)
        bm = situation_mask(bench, key) if not bench.empty else pd.Series(dtype=bool)
        n, d, pct = _rate(sm, won_s) if not sample.empty else (0, 0, None)
        bn, bd, bpct = _rate(bm, won_b) if not bench.empty else (0, 0, None)
        rows.append(
            {
                "id": key,
                "label": label,
                "n": n,
                "d": d,
                "pct": pct,
                "bench_n": bn,
                "bench_d": bd,
                "bench_pct": bpct,
            }
        )
    return rows


def _histogram(values: pd.Series) -> list[dict[str, Any]]:
    bins = list(range(0, HIST_MAX_S + HIST_BIN_S, HIST_BIN_S))
    counts = [0] * (len(bins) - 1)
    for raw in values.dropna():
        try:
            ms = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ms) or ms < 0:
            continue
        s = ms / 1000.0
        if s >= HIST_MAX_S:
            counts[-1] += 1
            continue
        idx = int(s // HIST_BIN_S)
        if 0 <= idx < len(counts):
            counts[idx] += 1
    return [
        {"start_s": bins[i], "end_s": bins[i + 1], "n": counts[i]}
        for i in range(len(counts))
    ]


def compute_attack(sample: pd.DataFrame, map_name: str) -> dict[str, Any]:
    atk = sample[sample["is_atk"]] if not sample.empty else sample
    d = int(len(atk))
    tempo_counts = {"fast": 0, "mid": 0, "slow": 0}
    if d:
        for bucket, n in atk["tempo"].fillna("").astype(str).value_counts().items():
            if bucket in tempo_counts:
                tempo_counts[bucket] = int(n)
    tempo = {
        key: {
            "id": key,
            "label": TEMPO_LABELS[key],
            "n": tempo_counts[key],
            "d": d,
            "pct": (tempo_counts[key] / d) if d else None,
        }
        for key in ("fast", "mid", "slow")
    }
    fk = int(atk["got_fk"].sum()) if d else 0
    plant = int((atk["planted"].astype(int) == 1).sum()) if d else 0
    win = int(atk["won"].sum()) if d else 0
    death = int(atk["lost_fk"].sum()) if d else 0
    comeback = int((atk["lost_fk"] & atk["won"]).sum()) if d else 0
    histograms = {
        "first_contact": _histogram(atk["first_contact_action_ms"]) if d else [],
        "first_kill": _histogram(atk["first_kill_action_ms"]) if d else [],
        "plant": _histogram(atk["plant_action_ms"]) if d else [],
        "round_end": _histogram(atk["round_end_action_ms"]) if d else [],
    }
    geom = geometry_for(map_name)
    geometry = {
        "map_name": geom.name,
        "bounds": {"min": {"x": geom.min_x, "y": geom.min_y}, "max": {"x": geom.max_x, "y": geom.max_y}},
        "sites": [[x, y] for x, y in geom.sites],
        "atk_spawn": list(geom.atk_spawn) if geom.atk_spawn else None,
        "def_spawn": list(geom.def_spawn) if geom.def_spawn else None,
    }
    return {
        "note": "快攻 / 中速 / 慢打是系统分类（首次交战相对行动开始：<25s / 25–50s / >50s），不是识别出的战术。",
        "tempo": tempo,
        "histograms": histograms,
        "funnel": {
            "atk_rounds": d,
            "first_kill": fk,
            "plant": plant,
            "win": win,
            "first_death": death,
            "comeback": comeback,
        },
        "positions": {"geometry": geometry},
    }


_INSIGHT_DRILL: dict[str, dict[str, Any]] = {
    "5v4": {"situation": "5v4", "won": False},
    "4v5": {"situation": "4v5"},
    "3v3": {"situation": "3v3"},
    "2v2": {"situation": "2v2"},
    "1v1": {"situation": "1v1"},
    "plant_atk": {"situation": "plant_atk"},
    "retake": {"situation": "retake"},
    "man_adv_loss": {"situation": "5v4", "won": False},
    "fk_convert": {"situation": "5v4"},
    "comeback_4v5": {"situation": "4v5", "won": True},
    "plant_wr": {"situation": "plant_atk"},
    "pistol": {"situation": "pistol"},
    "atk_wr": {"situation": "atk_wr"},
    "def_wr": {"situation": "def_wr"},
    "fk_rate": {"situation": "fk_rate"},
    "round_wr": {"situation": "round_wr"},
}

# Situations first so 5v4 胜率 and 5v4 丢局率 are not both listed.
_INSIGHT_ORDER = (
    "5v4",
    "4v5",
    "plant_atk",
    "retake",
    "3v3",
    "pistol",
    "atk_wr",
    "def_wr",
    "fk_rate",
    "round_wr",
)


def compute_insights(
    metrics: list[dict[str, Any]],
    situations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Only emit rows with d >= 10 and |pct - bench| >= 5pp. No filler copy."""
    by_id = {row["id"]: row for row in situations}
    by_id.update({row["id"]: row for row in metrics})
    items: list[dict[str, Any]] = []
    for key in _INSIGHT_ORDER:
        row = by_id.get(key)
        if row is None:
            continue
        d = int(row.get("d") or 0)
        pct = row.get("pct")
        bench = row.get("bench_pct")
        if d < INSIGHT_MIN_D or pct is None or bench is None:
            continue
        diff = float(pct) - float(bench)
        if abs(diff) < INSIGHT_MIN_PP:
            continue
        invert = key in {"man_adv_loss"}
        worse = (diff > 0) if invert else (diff < 0)
        direction = "低于" if diff < 0 else "高于"
        pp = abs(diff) * 100
        items.append(
            {
                "id": row["id"],
                "label": row["label"],
                "title": f"{row['label']}为 {pct:.0%}，{direction}赛区同地图基准 {pp:.0f} 个百分点",
                "detail": f"样本：{d} 回合",
                "n": row["n"],
                "d": d,
                "pct": pct,
                "bench_pct": bench,
                "diff_pp": diff * 100,
                "needs_review": worse,
                "drill": dict(_INSIGHT_DRILL.get(key) or {"situation": key}),
            }
        )
    items.sort(key=lambda r: (-int(r["needs_review"]), -abs(float(r["diff_pp"]))))
    return items[:8]


def sample_meta(sample: pd.DataFrame, map_name: str) -> dict[str, Any]:
    if sample.empty:
        return {
            "maps": 0,
            "rounds": 0,
            "date_from": None,
            "date_to": None,
            "map_name": map_name,
            "map_ids": [],
            "opponents": [],
        }
    maps = sample.drop_duplicates("map_id")
    dates = sorted(str(v) for v in maps["start_date"].dropna().astype(str) if str(v))
    return {
        "maps": int(len(maps)),
        "rounds": int(len(sample)),
        "date_from": dates[0] if dates else None,
        "date_to": dates[-1] if dates else None,
        "map_name": map_name,
        "map_ids": [str(v) for v in maps["map_id"].tolist()],
        "opponents": sorted({str(v) for v in sample["opponent"].dropna().astype(str) if str(v)}),
    }


def round_rows(
    sample: pd.DataFrame,
    *,
    situation: str | None = None,
    won: bool | None = None,
) -> list[dict[str, Any]]:
    frame = sample
    if situation:
        if frame.empty:
            return []
        if situation == "map_record":
            # All rounds; callers who want only map-loss maps can filter later.
            pass
        else:
            try:
                frame = frame[situation_mask(frame, situation)]
            except KeyError:
                return []
    if won is not None and not frame.empty:
        frame = frame[frame["won"] == bool(won)]
    rows: list[dict[str, Any]] = []
    for rec in frame.itertuples(index=False):
        fk = rec.first_kill_action_ms
        plant = rec.plant_action_ms
        score_a = getattr(rec, "score_a", None)
        score_b = getattr(rec, "score_b", None)
        if rec.focal_side == "A":
            score = f"{int(score_a) if pd.notna(score_a) else '?'}–{int(score_b) if pd.notna(score_b) else '?'}"
        else:
            score = f"{int(score_b) if pd.notna(score_b) else '?'}–{int(score_a) if pd.notna(score_a) else '?'}"
        won_flag = bool(rec.won)
        dur = getattr(rec, "round_end_action_ms", None)
        fk_player = getattr(rec, "first_kill_player", None)
        rows.append(
            {
                "map_id": str(rec.map_id),
                "round_num": int(rec.round_num),
                "map_name": str(rec.map_name),
                "start_date": str(rec.start_date) if pd.notna(rec.start_date) else None,
                "match_name": str(getattr(rec, "match_name", "") or ""),
                "event_name": str(getattr(rec, "event_name", "") or ""),
                "opponent": str(rec.opponent),
                "score": score,
                "side": "atk" if bool(rec.is_atk) else "def",
                "first_kill_s": float(fk) / 1000.0 if pd.notna(fk) and math.isfinite(float(fk)) else None,
                "plant_s": float(plant) / 1000.0 if pd.notna(plant) and math.isfinite(float(plant)) else None,
                "won": won_flag,
                "result": "获胜" if won_flag else "丢局",
                "got_fk": bool(getattr(rec, "got_fk", False)),
                "lost_fk": bool(getattr(rec, "lost_fk", False)),
                "win_type": str(getattr(rec, "win_type", "") or ""),
                "is_pistol": bool(int(getattr(rec, "is_pistol", 0) or 0)),
                "first_kill_player": str(fk_player) if pd.notna(fk_player) and str(fk_player) else None,
                "duration_s": float(dur) / 1000.0 if pd.notna(dur) and math.isfinite(float(dur)) else None,
            }
        )
    rows.sort(key=lambda r: (r.get("start_date") or "", r["map_id"], r["round_num"]))
    return rows
