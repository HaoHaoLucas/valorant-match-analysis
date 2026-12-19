"""Filter, score, and drill-down helpers over expanded (team, round) rows."""

from __future__ import annotations

import json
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
    ("full_buy_wr", "长枪对决"),
    ("pistol_convert", "手枪转化"),
    ("thrifty_rate", "强起翻盘"),
    ("trade_rate", "补枪率"),
    ("untraded_death_rate", "白给率"),
)

SITUATION_SPECS: tuple[tuple[str, str], ...] = (
    ("5v4", "5v4"),
    ("4v5", "4v5"),
    ("3v3", "3v3"),
    ("2v2", "2v2"),
    ("1v1", "1v1"),
    ("plant_atk", "进攻下包后"),
    ("retake", "防守回防"),
    ("full_vs_full", "长枪对决"),
    ("force_thrifty", "强起翻盘"),
    ("anti_eco", "反经济局"),
    ("pistol_convert", "手枪转化"),
    ("untraded_fk", "首死未补"),
    ("untraded_death", "未补阵亡"),
    ("traded_death", "补枪阵亡"),
    ("site_a", "A点下包"),
    ("site_b", "B点下包"),
    ("site_c", "C点下包"),
)

TEMPO_LABELS = {
    "fast": "快攻",
    "mid": "中速",
    "slow": "慢打",
}


def _finite(series: pd.Series) -> pd.Series:
    return series.notna() & series.map(lambda v: isinstance(v, (int, float)) and math.isfinite(float(v)))


ECO_BUCKETS: tuple[tuple[str, str], ...] = (
    ("pistol", "手枪局"),
    ("full_vs_full", "长枪对决"),
    ("anti_eco", "反经济局"),
    ("even_low", "低装对决"),
    ("unknown", "经济未知"),
    ("force_thrifty", "强起翻盘"),
)
ECO_BUCKET_IDS: frozenset[str] = frozenset(k for k, _ in ECO_BUCKETS)
TRADE_SITUATIONS: frozenset[str] = frozenset(
    {
        "trade_rate",
        "traded_death",
        "untraded_death",
        "untraded_death_rate",
        "opening_death",
        "opening_traded",
        "untraded_fk",
    }
)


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
        own = side.lower()
        opp = "b" if own == "a" else "a"
        for prefix, suffix in (("focal", own), ("opp", opp)):
            for key in (
                "comp",
                "buy_tier",
                "archetype",
                "deaths",
                "traded_deaths",
                "untraded_deaths",
                "trade_events",
                "early_casts",
                "death_ally_dist_n",
                "avg_death_ally_dist",
            ):
                default = (
                    "[]"
                    if key == "trade_events"
                    else ("" if key in ("comp", "buy_tier", "archetype") else float("nan"))
                )
                part[f"{prefix}_{key}"] = part.get(f"{key}_{suffix}", default)
            part[f"{prefix}_trade_events_present"] = f"trade_events_{suffix}" in rounds.columns
            vlr = part.get("vlr_buy_tier_" + suffix)
            if vlr is not None:
                col = prefix + "_buy_tier"
                part[col] = vlr.where(vlr.fillna("").ne(""), part[col])
        for key, default in (
            ("patch", ""),
            ("plant_site", ""),
            ("first_kill_traded", 0),
        ):
            if key not in part:
                part[key] = default
        pick = part.get("map_pick_side", pd.Series("", index=part.index))
        part["map_pick_type"] = pick.map(
            {side: "pick", opp.upper(): "opp_pick", "decider": "decider"}
        ).fillna("")
        focal_full = part.focal_buy_tier.eq("full_buy")
        opp_full = part.opp_buy_tier.eq("full_buy")
        part["eco_bucket"] = "even_low"
        part.loc[focal_full & opp_full, "eco_bucket"] = "full_vs_full"
        part.loc[focal_full & ~opp_full, "eco_bucket"] = "anti_eco"
        part.loc[~focal_full & opp_full, "eco_bucket"] = "force_thrifty"
        part.loc[part.focal_buy_tier.eq("") | part.opp_buy_tier.eq(""), "eco_bucket"] = ""
        part.loc[part.is_pistol.eq(1), "eco_bucket"] = "pistol"
        part["eco_bucket"] = part.eco_bucket.replace("", "unknown")
        pistol_wins = part[part.is_pistol.eq(1) & part.winner.eq(side)]
        keys = pd.MultiIndex.from_arrays(
            [pistol_wins.map_id, pistol_wins.round_num + 1]
        )
        part["is_pistol_convert_round"] = pd.MultiIndex.from_frame(part[["map_id","round_num"]]).isin(keys)
        if "final_score_a" in part:
            part["map_won"] = part["final_score_"+own] > part["final_score_"+opp]
        else:
            wins = part.winner.eq(side).groupby(part.map_id).transform("sum")
            part["map_won"] = 2*wins > part.groupby("map_id").winner.transform("size")
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["won"] = out["winner"].astype(str) == out["focal_side"]
    out["is_atk"] = out["attacker"].astype(str) == out["focal_side"]
    fk = out["first_kill_side"].astype(str)
    out["got_fk"] = (fk == out["focal_side"]) & (fk != "")
    out["lost_fk"] = (fk != "") & (fk != out["focal_side"])
    out["first_death_focal"] = out.first_death_side.eq(out.focal_side) if "first_death_side" in out else out.lost_fk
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


def filter_context(frame, *, eco=None, comp=None, patch=None):
    for column, value in (("eco_bucket",eco),("focal_comp",comp),("patch",patch)):
        if value:
            if column not in frame:
                return frame.iloc[:0]
            frame = frame[frame[column].eq(value)]
    return frame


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
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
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
    frame = filter_context(frame, patch=patch, comp=comp)
    keep = _last_n_map_ids(frame, last_n)
    if keep is not None:
        frame = frame[frame["map_id"].astype(str).isin(keep)]
    if side == "atk":
        frame = frame[frame["is_atk"]]
    elif side == "def":
        frame = frame[~frame["is_atk"]]
    if eco:
        frame = frame[frame.eco_bucket.eq(eco)]
    return frame.reset_index(drop=True)


def baseline_sample(
    expanded: pd.DataFrame,
    *,
    map_name: str,
    tier: str | None = None,
    eco: str | None = None,
    comp: str | None = None,
    patch: str | None = None,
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
    return filter_context(frame, eco=eco, comp=comp, patch=patch).reset_index(drop=True)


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
    maps = frame.drop_duplicates(["map_id","focal"])
    return int(maps.map_won.sum()), len(maps)


def situation_mask(frame: pd.DataFrame, situation_id: str) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=bool)
    won = frame["won"]
    buckets = {"full_buy_wr": "full_vs_full", "thrifty_rate": "force_thrifty"}
    eco_id = buckets.get(situation_id, situation_id)
    if eco_id in ECO_BUCKET_IDS:
        return frame.eco_bucket.eq(eco_id)
    if situation_id == "pistol_convert":
        return frame.is_pistol_convert_round
    if situation_id == "opening_death":
        return frame.first_death_focal
    if situation_id == "opening_traded":
        return frame.first_death_focal & frame.first_kill_traded.eq(1)
    if situation_id == "untraded_fk":
        return frame.first_death_focal & frame.first_kill_traded.eq(0)
    if situation_id in ("traded_death", "trade_rate"):
        return frame.focal_traded_deaths.gt(0)
    if situation_id in ("untraded_death", "untraded_death_rate"):
        return frame.focal_untraded_deaths.gt(0)
    if situation_id in ("site_a", "site_b", "site_c"):
        return frame["is_atk"] & frame.plant_site.eq(situation_id[-1].upper())
    if situation_id in ("def_site_a", "def_site_b", "def_site_c"):
        return (~frame["is_atk"]) & frame.plant_site.eq(situation_id[-1].upper())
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
    for key in ("full_buy_wr", "pistol_convert", "thrifty_rate"):
        out[key] = _rate(situation_mask(frame, key), won)[:2]
    for key, col in (
        ("trade_rate", "focal_traded_deaths"),
        ("untraded_death_rate", "focal_untraded_deaths"),
    ):
        out[key] = int(frame[col].sum()), int(frame.focal_deaths.sum())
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


def _plant_site_breakdown(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], int]:
    if frame.empty:
        return [
            dict(site=site, n=0, d=0, pct=None, win_n=0, win_pct=None)
            for site in "ABC"
        ], 0
    plants = frame[frame.plant_site.isin(["A", "B", "C"])]
    sites = []
    for site in "ABC":
        sub = plants[plants.plant_site.eq(site)]
        sites.append(
            dict(
                site=site,
                n=len(sub),
                d=len(plants),
                pct=len(sub) / len(plants) if len(plants) else None,
                win_n=int(sub.won.sum()),
                win_pct=float(sub.won.mean()) if len(sub) else None,
            )
        )
    unclassified = int((frame.planted.eq(1) & ~frame.plant_site.isin(["A", "B", "C"])).sum())
    return sites, unclassified


def breakdown(sample, bench):
    eco = []
    for key, label in ECO_BUCKETS:
        counts = []
        for frame in (sample, bench):
            subset = frame[frame.eco_bucket.eq(key)]
            counts.extend((int(subset.won.sum()), len(subset)))
        eco.append(_metric_payload(key, label, *counts))
    comps = (
        sample[sample.focal_comp.ne("")]
        .groupby(["focal_comp", "focal_archetype"])
        .agg(maps=("map_id", "nunique"), rounds=("won", "size"), won=("won", "sum"))
        .reset_index()
        .rename(columns={"focal_comp": "comp", "focal_archetype": "archetype"})
    )
    comps["wr"] = comps.won / comps.rounds
    atk_sites, atk_unclassified = _plant_site_breakdown(sample[sample["is_atk"]] if not sample.empty else sample)
    def_sites, def_unclassified = _plant_site_breakdown(sample[~sample["is_atk"]] if not sample.empty else sample)
    deaths = int(sample.focal_deaths.sum())
    traded = int(sample.focal_traded_deaths.sum())
    untraded = int(sample.focal_untraded_deaths.sum())
    bd = int(bench.focal_deaths.sum())
    valid = _finite(sample.focal_avg_death_ally_dist) & _finite(sample.focal_death_ally_dist_n) & sample.focal_death_ally_dist_n.gt(0)
    weights = sample.loc[valid,"focal_death_ally_dist_n"]
    distance = (
        (sample.loc[valid,"focal_avg_death_ally_dist"] * weights).sum() / weights.sum()
        if weights.sum()
        else None
    )
    opening = sample[sample.first_death_focal]
    return dict(
        eco_breakdown=eco,
        comps=comps.sort_values("rounds", ascending=False).to_dict("records"),
        available_patches=sorted(set(sample.patch.dropna()) - {""}),
        plant_sites=atk_sites,
        unclassified_plants=atk_unclassified,
        def_plant_sites=def_sites,
        def_unclassified_plants=def_unclassified,
        trade_summary=dict(
            deaths=deaths,
            traded=traded,
            untraded=untraded,
            trade_rate=traded / deaths if deaths else None,
            untraded_rate=untraded / deaths if deaths else None,
            bench_trade_rate=int(bench.focal_traded_deaths.sum()) / bd if bd else None,
            avg_death_ally_dist=float(distance) if pd.notna(distance) else None,
            opening_traded_n=int(opening.first_kill_traded.sum()),
            opening_traded_d=len(opening),
        ),
    )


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


def trade_events_available(sample: pd.DataFrame) -> bool:
    """Return False when a legacy facts table lacks valid per-death trade event JSON payloads or disagrees with counts."""
    if sample.empty:
        return True
    if "focal_trade_events_present" in sample.columns and not bool(sample["focal_trade_events_present"].all()):
        return False
    if "focal_trade_events" not in sample.columns:
        return False
    deaths_series = sample["focal_deaths"] if "focal_deaths" in sample.columns else None
    traded_series = sample["focal_traded_deaths"] if "focal_traded_deaths" in sample.columns else None
    raw_values = sample["focal_trade_events"].tolist()
    deaths_values = deaths_series.tolist() if deaths_series is not None else [None] * len(raw_values)
    traded_values = traded_series.tolist() if traded_series is not None else [None] * len(raw_values)
    for raw, deaths, traded in zip(raw_values, deaths_values, traded_values):
        deaths_finite = deaths is not None and pd.notna(deaths) and math.isfinite(float(deaths))
        traded_finite = traded is not None and pd.notna(traded) and math.isfinite(float(traded))
        has_deaths = deaths_finite and int(deaths) > 0
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            if has_deaths:
                return False
            continue
        if isinstance(raw, str):
            if not raw:
                if has_deaths:
                    return False
                continue
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                return False
        elif isinstance(raw, list):
            parsed = raw
        else:
            return False
        if not isinstance(parsed, list):
            return False
        traded_count = 0
        for ev in parsed:
            if not isinstance(ev, dict):
                return False
            action_ms = ev.get("action_ms")
            if not isinstance(action_ms, (int, float)) or isinstance(action_ms, bool) or not math.isfinite(float(action_ms)):
                return False
            if not isinstance(ev.get("victim_id"), str):
                return False
            if not isinstance(ev.get("traded"), bool):
                return False
            if ev["traded"]:
                traded_count += 1
        if deaths_finite and len(parsed) != int(deaths):
            return False
        if traded_finite and traded_count != int(traded):
            return False
    return True


def trade_evidence_rows(
    sample: pd.DataFrame,
    situation: str,
    *,
    won: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Expand per-death trade events matching trade_summary denominators exactly."""
    if sample.empty:
        return [], {"hit": 0, "den": 0}
    frame = sample[sample["won"] == bool(won)] if won is not None else sample
    if frame.empty:
        return [], {"hit": 0, "den": 0}
    opening_only = situation in {"opening_death", "opening_traded", "untraded_fk"}
    rows: list[dict[str, Any]] = []
    for rec in frame.itertuples(index=False):
        raw = getattr(rec, "focal_trade_events", "[]")
        if isinstance(raw, str):
            try:
                events = json.loads(raw) if raw else []
            except (TypeError, ValueError):
                events = []
        elif isinstance(raw, list):
            events = raw
        else:
            events = []
        score_a = getattr(rec, "score_a", None)
        score_b = getattr(rec, "score_b", None)
        if rec.focal_side == "A":
            score = f"{int(score_a) if pd.notna(score_a) else '?'}–{int(score_b) if pd.notna(score_b) else '?'}"
        else:
            score = f"{int(score_b) if pd.notna(score_b) else '?'}–{int(score_a) if pd.notna(score_a) else '?'}"
        won_flag = bool(rec.won)
        dur = getattr(rec, "round_end_action_ms", None)
        duration_s = float(dur) / 1000.0 if pd.notna(dur) and math.isfinite(float(dur)) else None
        for ev in events:
            if not isinstance(ev, dict):
                continue
            if opening_only and not ev.get("opening"):
                continue
            rows.append(
                {
                    "map_id": str(rec.map_id),
                    "round_num": int(rec.round_num),
                    "map_name": str(rec.map_name),
                    "start_date": str(rec.start_date) if pd.notna(rec.start_date) else None,
                    "opponent": str(rec.opponent),
                    "score": score,
                    "side": "atk" if bool(rec.is_atk) else "def",
                    "won": won_flag,
                    "action_ms": int(ev.get("action_ms") or 0),
                    "duration_s": duration_s,
                    "victim_id": str(ev.get("victim_id") or ""),
                    "victim_name": str(ev.get("victim_name") or ""),
                    "killer_id": str(ev.get("killer_id") or ""),
                    "killer_name": str(ev.get("killer_name") or ""),
                    "traded": bool(ev.get("traded")),
                    "trader_id": str(ev.get("trader_id") or ""),
                    "trader_name": str(ev.get("trader_name") or ""),
                    "trade_action_ms": ev.get("trade_action_ms"),
                    "opening": bool(ev.get("opening")),
                }
            )
    rows.sort(key=lambda r: (r.get("start_date") or "", r["map_id"], r["round_num"], r["action_ms"]))
    invert_hit = situation in {"untraded_death", "untraded_death_rate", "untraded_fk"}
    hit = sum(1 for r in rows if ((not r["traded"]) if invert_hit else r["traded"]))
    return rows, {"hit": hit, "den": len(rows)}


def round_rows(
    sample: pd.DataFrame,
    *,
    situation: str | None = None,
    won: bool | None = None,
) -> list[dict[str, Any]]:
    frame = sample
    if situation:
        if situation == "map_record":
            # All rounds; callers who want only map-loss maps can filter later.
            pass
        elif frame.empty:
            # Still validate unknown situation IDs even on empty frames.
            if situation not in {
                *ECO_BUCKET_IDS,
                "full_buy_wr",
                "thrifty_rate",
                "pistol_convert",
                "opening_death",
                "opening_traded",
                "untraded_fk",
                "traded_death",
                "trade_rate",
                "untraded_death",
                "untraded_death_rate",
                "site_a",
                "site_b",
                "site_c",
                "def_site_a",
                "def_site_b",
                "def_site_c",
                "5v4",
                "4v5",
                "3v3",
                "2v2",
                "1v1",
                "plant_atk",
                "retake",
                "man_adv_loss",
                "fk_convert",
                "comeback_4v5",
                "plant_wr",
                "pistol",
                "fk_rate",
                "atk_wr",
                "def_wr",
                "round_wr",
            }:
                raise KeyError(situation)
            return []
        else:
            frame = frame[situation_mask(frame, situation)]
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
