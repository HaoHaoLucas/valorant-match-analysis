import json
from functools import lru_cache
from . import team_analysis
from .analytics_inputs import stamp, dates, tier_key
import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from crosswalk.store import data_root
from .team_analysis import load_rounds, ensure_fresh

router = APIRouter()
KEY = ["map_id", "round_num"]


def records(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


@lru_cache(maxsize=6)
def wpa_columns(path,revision,columns):
    return pd.read_parquet(path,columns=list(columns)).replace([np.inf,-np.inf],np.nan)


def wpa_table(name,cols,keys):
    path = data_root() / "exports/wpa" / (name+".parquet")
    table = wpa_columns(path,stamp(path),tuple(dict.fromkeys(KEY+cols)))
    return table[table.map_id.isin(keys.map_id.unique())].merge(keys,on=KEY,validate="many_to_one")


def deviations(frame, entity, success, kind, metric, label, minimum, team):
    if frame.empty:
        return []
    group = ["map_name", entity] + (["team"] if kind == "player" else [])
    bench = frame.groupby("map_name")[success].mean()
    stats = frame.groupby(group)[success].agg(n="sum", d="size").reset_index()
    stats = stats[stats.d.ge(minimum)].copy()
    stats["value"] = stats.n / stats.d
    stats["bench"] = stats.map_name.map(bench)
    stats["delta"] = 100 * (stats.value - stats.bench)
    error = np.sqrt(stats.bench * (1 - stats.bench) / stats.d)
    stats["z_score"] = (stats.value - stats.bench) / error.where(error.gt(0))
    stats = stats[stats.z_score.abs().ge(1.96)]
    evidence = frame if not team else frame[frame.team.eq(team)]
    # Select an actual round exhibiting the deviation's direction.
    evidence = evidence.merge(stats, on=group)
    examples = evidence[evidence[success].eq(evidence.delta.gt(0))].drop_duplicates(
        group
    )
    return [
        dict(
            kind=kind,
            entity=r[entity],
            map_name=r["map_name"],
            metric_id=metric,
            metric_label=label,
            value=r["value"],
            bench=r["bench"],
            delta=r["delta"],
            z_score=r["z_score"],
            n=int(r["n"]),
            d=int(r["d"]),
            sample_round={k: r[k] for k in KEY},
        )
        for r in examples.to_dict("records")
        if r["delta"]
    ]


@router.get("/api/stories")
def stories(
    tier: str = "VCT",
    team: str | None = None,
    map: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = Query(15, ge=1, le=50),
):
    dates(date_from,date_to)
    tier = tier_key(tier)
    paths = [data_root()/"exports/wpa"/(name+".parquet") for name in ("events","clutches","player_rounds")]
    revision = tuple(stamp(path) for path in [team_analysis.ROUNDS_PATH,*paths])
    return _stories(revision,tier,team,map,date_from,date_to,limit)


@lru_cache(maxsize=32)
def _stories(revision,tier,team,map,date_from,date_to,limit):
    ensure_fresh()
    rounds = load_rounds()
    empty = dict(swing_rounds=[], top_clutches=[], outliers=[])
    if rounds.empty:
        return empty
    scope = rounds[rounds.tier.eq(tier)] if tier else rounds
    if map:
        scope = scope[scope.map_name.eq(map.lower())]
    if date_from:
        scope = scope[scope.start_date.ge(date_from)]
    if date_to:
        scope = scope[scope.start_date.le(date_to)]
    selected = (
        scope if not team else scope[scope.team_a.eq(team) | scope.team_b.eq(team)]
    )
    if selected.empty:
        return empty
    meta = [
        "map_name",
        "event_name",
        "start_date",
        "team_a",
        "team_b",
        "winner",
        "attacker",
    ]
    events = wpa_table(
        "events",
        [
            "type",
            "role",
            "p_before",
            "p_after",
            "delta_p_atk",
            "player_name",
            "action_s",
        ],
        selected[KEY + meta],
    )
    events = events[events.role.eq("actor") & events.p_after.notna() & events.p_before.notna() & events.action_s.notna()].copy()
    events["max_delta_wp"] = (events.p_after-events.p_before).abs()
    atk = events.winner.eq(events.attacker)
    events["min_winner_wp"] = np.where(
        atk,
        events[["p_before", "p_after"]].min(axis=1),
        1 - events[["p_before", "p_after"]].max(axis=1),
    )
    events["min_winner_wp"] = events.groupby(KEY).min_winner_wp.transform("min")
    events["priority"] = events.type.map({"defuse":0,"kill":1,"plant":2,"ability":3}).fillna(4)
    swings = (
        events.sort_values(["max_delta_wp",*KEY,"action_s","priority","type","player_name"], ascending=[False,True,True,True,True,True,True],kind="stable")
        .drop_duplicates(KEY)
        .head(limit)
        .copy()
    )
    swings["headline_tag"] = np.where(
        swings.min_winner_wp.lt(0.2), "逆境翻盘", "胜率突变"
    )
    swings = swings.rename(columns={"type": "event_type", "player_name": "actor_name"})
    pr = wpa_table(
        "player_rounds",
        ["player_id", "player_name", "team", "wpa", "n_high_leverage_kills"],
        scope[KEY + ["map_name"]],
    )
    cl = wpa_table(
        "clutches",
        ["player_id", "player_name", "team", "vs", "won", "action_s"],
        selected[KEY + meta],
    )
    cl = cl[cl.won.fillna(False) & cl.action_s.notna() & cl.vs.between(2, 5)].merge(
        pr[KEY + ["player_id", "wpa"]], on=KEY + ["player_id"], how="left"
    )
    cl = cl.dropna(subset=["wpa"])
    if team:
        cl = cl[cl.team.eq(team)]
    cl["opponent"] = np.where(cl.team.eq(cl.team_a), cl.team_b, cl.team_a)
    cl = (
        cl.rename(columns={"vs": "vs_count"})
        .sort_values(["wpa", "vs_count"], ascending=False)
        .head(limit)
    )
    perspective = pd.concat(
        [
            scope.assign(team=scope["team_" + s.lower()], won=scope.winner.eq(s))
            for s in "AB"
        ]
    )
    outliers = deviations(
        perspective, "team", "won", "team", "round_wr", "回合胜率", 10, team
    )
    pr["impact"] = pr.n_high_leverage_kills.gt(0)
    pr["entity_id"] = pr.player_id.astype(str)
    player_rows = deviations(
        pr, "entity_id", "impact", "player", "impact_round", "关键击杀率", 40, team
    )
    pr["positive_wpa"] = pr.wpa.gt(0)
    player_rows.extend(
        deviations(
            pr.dropna(subset=["wpa"]),
            "entity_id",
            "positive_wpa",
            "player",
            "positive_wpa_rate",
            "正贡献率",
            40,
            team,
        )
    )
    names = pr.drop_duplicates("entity_id").set_index("entity_id").player_name
    for row in player_rows:
        row["player_id"] = row["entity"]
        row["entity"] = names[row["player_id"]]
    return dict(
        swing_rounds=records(
            swings[
                KEY
                + meta[:-1]
                + [
                    "action_s",
                    "max_delta_wp",
                    "min_winner_wp",
                    "headline_tag",
                    "event_type",
                    "actor_name",
                ]
            ]
        ),
        top_clutches=records(
            cl[
                KEY
                + [
                    "map_name",
                    "start_date",
                    "player_id",
                    "player_name",
                    "team",
                    "opponent",
                    "vs_count",
                    "wpa",
                    "action_s",
                ]
            ]
        ),
        outliers=sorted(outliers + player_rows, key=lambda r: -abs(r["delta"]))[:limit],
    )
