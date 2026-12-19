from math import isfinite
from .analytics_inputs import eco_key,tier_key,MAX_INT,read_database
from fastapi import APIRouter, Query
from crosswalk.store import load
from team_analysis.metrics import filter_sample, breakdown, metric_values
from .team_analysis import _require_data
from .stories import wpa_table, KEY
from crosswalk.veto import map_key
from .veto import veto_payload,alias_index

router = APIRouter()


DECIDER_MIN_SAMPLE = 3


def side_summary(frame):
    metrics = {
        k: dict(n=n, d=d, pct=n / d if d else None)
        for k, (n, d) in metric_values(frame).items()
    }
    retake = frame[~frame.is_atk & frame.planted.eq(1)]
    metrics["retake_wr"] = dict(
        n=int(retake.won.sum()),
        d=len(retake),
        pct=float(retake.won.mean()) if len(retake) else None,
    )
    sites = breakdown(frame, frame)
    is_def = (not frame.empty) and (~frame.is_atk).all()
    return dict(
        metrics=metrics,
        tempo=frame.tempo.value_counts().to_dict(),
        plant_sites=sites["def_plant_sites"] if is_def else sites["plant_sites"],
        unclassified_plants=sites["def_unclassified_plants"] if is_def else sites["unclassified_plants"],
    )


def merge_history(rib_rows, vlr_rows):
    """Coalesce verified game IDs and keep unlinked results from each source."""
    history = {row["game_id"] or row["map_id"]: row for row in rib_rows}
    history.update({row["game_id"]: row for row in vlr_rows})

    return sorted(history.values(), key=lambda r: (str(r["start_date"] or ""), str(r["game_id"] or r["map_id"])), reverse=True)


def key_players(sample, links, conn):
    if sample.empty:
        return []
    player = wpa_table(
        "player_rounds",
        ["team", "player_id", "player_name", "wpa"],
        sample[KEY + ["focal"]],
    )
    player = player[player.team.eq(player.focal) & player.wpa.notna()]
    rows = (
        player.groupby(["player_id", "player_name"])
        .wpa.agg(["sum", "count"])
        .sort_values("sum", ascending=False)
        .head(5)
    )
    result = []
    ids = {
        links["maps"][k]["game_id"]
        for k in sample.map_id.unique()
        if k in links.get("maps", {})
    }
    for (pid, name), row in rows.iterrows():
        item = dict(
            rib_player_id=str(pid),
            name=name,
            wpa=float(row["sum"]),
            rounds=int(row["count"]),
            vlr=None,
        )
        mapping = links.get("players", {}).get(str(pid))
        if mapping and ids:
            sql = (
                "select count(*) maps, "
                "coalesce(sum(case when m.score_a + m.score_b > 0 then m.score_a + m.score_b end), 0) rounds, "
                "sum(p.acs_both * (case when m.score_a + m.score_b > 0 then m.score_a + m.score_b end)) * 1.0 "
                "/ nullif(sum(case when p.acs_both is not null and m.score_a + m.score_b > 0 then m.score_a + m.score_b end), 0) acs, "
                "sum(p.adr_both * (case when m.score_a + m.score_b > 0 then m.score_a + m.score_b end)) * 1.0 "
                "/ nullif(sum(case when p.adr_both is not null and m.score_a + m.score_b > 0 then m.score_a + m.score_b end), 0) adr "
                "from player_map_stats p join maps m on m.game_id = p.game_id "
                "where p.player_id=? and p.game_id in ("
                + ",".join("?" for _ in ids)
                + ")"
            )
            stats = conn.execute(sql, [mapping["vlr_player_id"], *ids]).fetchone()
            if stats["maps"]:
                item["vlr"] = dict(player_id=mapping["vlr_player_id"], **{k:(None if isinstance(v,float) and not isfinite(v) else v) for k,v in dict(stats).items()})
        result.append(item)
    return result


@router.get("/api/matchup")
def matchup(
    team_a: str,
    team_b: str,
    map: str | None = None,
    last_n: int = Query(10, ge=1,le=MAX_INT),
    eco: str | None = None,
    patch: str | None = None,
    tier: str | None = None,
):
    eco,tier = eco_key(eco),tier_key(tier)
    map = map_key(map) if map else None
    aliases = alias_index()
    pools = [veto_payload(t,None,patch,None,None,last_n,aliases) for t in (team_a,team_b)]
    veto_applicable = not tier or tier.upper() == "VCT"
    tables = [
        {m["map_name"]: m for m in p["per_map"] if veto_applicable}
        for p in pools
    ]
    compare = []
    for name in sorted(tables[0].keys() | tables[1].keys()):
        a, b = [t.get(name, {}) for t in tables]
        edge = [
            r.get("decider_wins", 0) / r["deciders"] if r.get("deciders") else None
            for r in (a, b)
        ]
        compare.append(
            dict(
                map_name=name,
                team_a=a or None,
                team_b=b or None,
                shared_permaban=all(
                    r.get("first_bans", 0) > 0 and r["first_bans"] == p["series_count"]
                    for r, p in zip((a, b), pools)
                ),
                clash_pick=bool(a.get("picks") and b.get("picks")),
                decider_edge=("A" if edge[0] > edge[1] else "B")
                if None not in edge
                and edge[0] != edge[1]
                and a.get("deciders", 0) >= DECIDER_MIN_SAMPLE
                and b.get("deciders", 0) >= DECIDER_MIN_SAMPLE
                else None,
            )
        )
    links = load()
    names = [links.get("vlr_to_rib_teams", {}).get(p["team"], p["team"]) for p in pools]
    result = dict(
        team_a=names[0],
        team_b=names[1],
        map=map,
        veto_compare=compare,
        scope=dict(
            veto_applicable=veto_applicable,
            veto_last_n_series=last_n,
            veto_series_a=pools[0]["series_count"] if veto_applicable else 0,
            veto_series_b=pools[1]["series_count"] if veto_applicable else 0,
            decider_min_sample=DECIDER_MIN_SAMPLE,
        ),
    )
    if not map:
        return result
    frame = _require_data()
    samples = [
        filter_sample(
            frame, team=t, map_name=map, last_n=last_n, eco=eco, patch=patch, tier=tier
        )
        for t in names
    ]
    for suffix, sample in zip("ab", samples):
        info = breakdown(sample, sample)
        result["comps_" + suffix] = info["comps"]
        result["eco_" + suffix] = info["eco_breakdown"]
    for key, attack, defense in (
        ("a_atk_vs_b_def", *samples),
        ("b_atk_vs_a_def", *reversed(samples)),
    ):
        result[key] = dict(
            attack=side_summary(attack[attack.is_atk]),
            defense=side_summary(defense[~defense.is_atk]),
        )
    h2h = filter_sample(
        frame,
        team=names[0],
        map_name=map,
        last_n=None,
        opponent=names[1],
        tier=tier,
        patch=patch,
    )
    rib_rows = []
    for mid, g in h2h.groupby("map_id"):
        gid = links.get("maps", {}).get(mid, {}).get("game_id")
        own = g.iloc[0].focal_side.lower()
        other = "b" if own=="a" else "a"
        rib_rows.append(dict(
            map_id=mid,
            game_id=gid,
            start_date=g.iloc[0].start_date,
            score_a=int(g.iloc[0].get("final_score_"+own,g.won.sum())),
            score_b=int(g.iloc[0].get("final_score_"+other,(~g.won).sum())),
        ))
    a, b = [p.get("vlr_team_names", [p["team"]]) for p in pools]
    a_slots, b_slots = [",".join("?" for _ in values) for values in (a, b)]
    vlr_rows = []
    with read_database() as conn:
        if not tier or tier.upper() == "VCT":
            for m in conn.execute(
                f"""select m.*,s.team_a,s.played_at,s.patch from maps m join series s
                on s.vlr_match_id=m.series_id where
                ((team_a in ({a_slots}) and team_b in ({b_slots})) or
                 (team_a in ({b_slots}) and team_b in ({a_slots})))""",
                [*a, *b, *b, *a],
            ):
                if not all(isinstance(m[k],(float,int)) and isfinite(m[k]) for k in ("score_a","score_b")):
                    continue
                if map_key(m["map_name"]) != map.lower():
                    continue
                if patch and patch != m["patch"]:
                    continue
                swapped = m["team_a"] not in a
                row = dict(
                    map_id=links.get("vlr_to_rib_maps", {}).get(str(m["game_id"])),
                    game_id=m["game_id"],
                    start_date=(m["played_at"] or "")[:10],
                    score_a=m["score_b" if swapped else "score_a"],
                    score_b=m["score_a" if swapped else "score_b"],
                )
                vlr_rows.append(row)
        result["key_players"] = {
            k: key_players(s, links, conn)
            for k, s in zip(("team_a", "team_b"), samples)
        }
    result["head_to_head"] = merge_history(rib_rows, vlr_rows)
    result["scope"] = dict(
        **result["scope"],
        tactics_last_n_maps=last_n,
        tactics_maps_a=int(samples[0]["map_id"].nunique()) if not samples[0].empty else 0,
        tactics_maps_b=int(samples[1]["map_id"].nunique()) if not samples[1].empty else 0,
        h2h_total_maps=len(result["head_to_head"]),
    )
    return result
