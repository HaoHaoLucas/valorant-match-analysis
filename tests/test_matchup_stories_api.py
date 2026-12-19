import json
import sqlite3
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from crosswalk.veto import steps
from src.api import team_analysis
from src.api.main import app
from test_team_analysis import _round


@pytest.mark.parametrize(
    "text,actions",
    [
        (
            "X ban Bind; Y ban Split; X pick Haven; Y pick Lotus; Sunset remains",
            ["ban", "ban", "pick", "pick", "decider"],
        ),
        (
            "X ban Bind; Y ban Split; X pick Haven; Y pick Lotus; X pick Breeze; Y pick Ascent; Sunset remains",
            ["ban", "ban", "pick", "pick", "pick", "pick", "decider"],
        ),
        ("broken; Y pick; abc;; Lotus remains", ["decider"]),
    ],
)
def test_veto_parser(text, actions):
    assert [s["action"] for s in steps(text)] == actions


@pytest.fixture
def client(tmp_path, monkeypatch):
    out = tmp_path / "exports"
    for directory in ("wpa", "vlr", "crosswalk"):
        (out / directory).mkdir(parents=True)
    monkeypatch.setenv("VLR_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("VLR_CROSSWALK_DIR", str(out / "crosswalk"))
    conn = sqlite3.connect(out / "vlr/vct_2026.sqlite")
    conn.executescript("""
        create table events(event_id,name);
        insert into events values(1,'Season');
        create table series(vlr_match_id,event_id,team_a,team_b,played_at,patch,veto,score_a,score_b,stage);
        insert into series values(71,1,'Alpha','Beta','2026-07-01','13.01','X ban Bind; Y ban Pearl; X pick Lotus; Split remains',2,0,'Final');
        create table maps(game_id,series_id,map_name,score_a,score_b);
        insert into maps values(17,71,'Lotus',13,5);
        create table player_map_stats(game_id,team,player_id,acs_both,adr_both);
        insert into player_map_stats values(17,'X',12,250,160);
    """)
    conn.close()
    player = dict(
        vlr_player_id=12, vlr_name="Example", rib_name="Example", matched_maps=1
    )
    link = dict(
        game_id=17,
        vlr_match_id=71,
        rib_series_id=7,
        rib_map_id="7-m1",
        players={"2": player},
        rib_teams=["Alpha", "Beta"],
        vlr_teams=["Alpha", "Beta"],
        vlr_abbrs=["X", "Y"],
    )
    (out / "crosswalk/vlr_rib_crosswalk.json").write_text(
        json.dumps(
            dict(
                summary={"matched_maps": 1},
                maps={"7-m1": link},
                vlr_to_rib_maps={"17": "7-m1"},
                players={"2": player},
                vlr_to_rib_players={"12": "2"},
            )
        )
    )
    rounds = pd.DataFrame(
        [
            _round(
                map_id="7-m1",
                round_num=n,
                patch="13.01",
                buy_tier_a="full_buy",
                buy_tier_b="full_buy",
                comp_a="omen",
                comp_b="sage",
                winner="A",
            )
            for n in range(1, 42)
        ]
    )
    rounds.to_parquet(out / "rounds.parquet")
    monkeypatch.setattr(team_analysis, "ROUNDS_PATH", out / "rounds.parquet")
    team_analysis.invalidate_caches()
    key = rounds[["map_id", "round_num"]].copy()
    player_rounds = key.assign(
        player_id="2",
        player_name="Example",
        team="Alpha",
        wpa=0.5,
        n_high_leverage_kills=1,
    )
    pd.concat(
        [
            player_rounds,
            player_rounds.assign(
                player_id="3", player_name="Other", team="Beta", n_high_leverage_kills=0
            ),
        ]
    ).to_parquet(out / "wpa/player_rounds.parquet")
    key.assign(
        type="kill",
        role="actor",
        p_before=0.1,
        p_after=0.6,
        delta_p_atk=0.5,
        player_name="Example",
        action_s=7,
    ).to_parquet(out / "wpa/events.parquet")
    key.assign(
        player_id="2", player_name="Example", team="Alpha", vs=3, won=True, action_s=7
    ).to_parquet(out / "wpa/clutches.parquet")
    yield TestClient(app)
    team_analysis.invalidate_caches()


def test_workbench_routes(client):
    def get(path, **params):
        r = client.get("/api/" + path, params=params)
        assert r.status_code == 200, r.text
        return r.json()

    assert get("crosswalk/summary")["matched_maps"] == 1
    assert get("crosswalk/map/7-m1") == get("crosswalk/map/17")
    assert get("crosswalk/player/rib/2") == get("crosswalk/player/vlr/12")
    assert client.get("/api/crosswalk/map/999").status_code == 404
    v = get("teams/X/veto", patch="13.01", event_id=1)
    assert v["maps_played"] == 1
    assert next(m for m in v["per_map"] if m["map_name"] == "lotus")["pick_wins"] == 1
    assert get("teams/Alpha/veto", date_from="2027-01-01")["series_count"] == 0
    args = dict(team_a="X", team_b="Y")
    assert get("matchup", **args)["veto_compare"]
    m = get("matchup", map="lotus", **args)
    assert [(r["map_id"], r["game_id"], r["score_a"]) for r in m["head_to_head"]] == [("7-m1", 17, 13)]
    assert m["key_players"]["team_a"][0]["vlr"]["acs"] == 250
    assert m["a_atk_vs_b_def"]["attack"]["metrics"]["round_wr"]["n"] == 41
    stories = get("stories", limit=5)
    assert stories["swing_rounds"][0]["min_winner_wp"] == 0.1
    assert stories["top_clutches"][0]["wpa"] == 0.5
    assert {r["kind"] for r in stories["outliers"]} == {"team", "player"}
    assert not get("stories", team="Absent")["outliers"]
    base = get("analysis", team="Alpha", map="lotus")
    eco = get("analysis", team="Alpha", map="lotus", eco="full_vs_full")
    assert base["sample"]["rounds"] == 41 and eco["sample"]["rounds"] == 39


def test_local_m1_acceptance():
    """Exercise the named 2026 acceptance maps when local research artifacts exist."""
    from crosswalk.store import export_dir, data_root

    if not (
        (export_dir("crosswalk") / "vlr_rib_crosswalk.json").is_file()
        and (data_root() / "exports/wpa/events.parquet").is_file()
        and team_analysis.ROUNDS_PATH.is_file()
    ):
        pytest.skip("Requires local crosswalk, team facts and WPA corpus")
    client = TestClient(app)

    def get(path, **params):
        response = client.get("/api/" + path, params=params)
        assert response.status_code == 200, response.text
        payload = response.json()
        json.dumps(payload, allow_nan=False)
        return payload

    for mid, gid, sid, patch in (
        ("360-m1", 273938, 701025, ""),
        ("270-m1", 275136, 706374, "13.01"),
        ("274-m2", 275152, 706379, "13.01"),
    ):
        m = get("crosswalk/map/" + mid)
        assert (m["game_id"], m["vlr_match_id"], m["patch"]) == (gid, sid, patch)
        assert m["veto"] and len(m["players"]) == 10
        for pid, p in m["players"].items():
            assert (
                get("crosswalk/player/vlr/" + str(p["vlr_player_id"]))["rib_player_id"]
                == pid
            )
    analysis = get("analysis", team="Wolves Esports", map="sunset", eco="full_vs_full")
    metric = next(r for r in analysis["metrics"] if r["id"] == "full_buy_wr")
    assert metric["d"] == analysis["sample"]["rounds"] > 0
    veto = get("teams/Wolves Esports/veto")
    assert veto["series_count"] > 0 and veto["maps_played"] > 0
    matchup = get(
        "matchup", team_a="Wolves Esports", team_b="Titan Esports Club", map="sunset"
    )
    assert matchup["head_to_head"] and matchup["key_players"]["team_b"]
    stories = get("stories", tier="VCT")
    assert all(stories[k] for k in ("swing_rounds", "top_clutches", "outliers"))

    for team, outcomes in (
        ("Gentle Mates", ("opp_pick_wins", "pick_losses", "opp_pick_losses", "pick_wins", "decider_losses")),
        ("BBL Esports", ("pick_losses", "opp_pick_wins", "pick_wins", "opp_pick_losses", "decider_wins")),
    ):
        veto = get(f"teams/{team}/veto", event_id=2684, date_from="2026-02-13", date_to="2026-02-13")
        assert [s["vlr_match_id"] for s in veto["recent_series"]] == [594750]
        maps = {m["map_name"]: m for m in veto["per_map"]}
        assert veto["maps_played"] == 5
        for name, outcome in zip(("haven", "abyss", "pearl", "split", "corrode"), outcomes):
            assert maps[name][outcome] == 1


@pytest.mark.parametrize("path,params",[
    ("stories",{"date_from":"2026-02-30"}),("stories",{"date_to":"20260701"}),
    ("stories",{"tier":"foo"}),("stories",{"limit":51}),
    ("teams/X/veto",{"event_id":2**64}),("teams/X/veto",{"last_n_series":-2}),
    ("teams/X/veto",{"date_from":"no"}),
    ("matchup",{"team_a":"X","team_b":"Y","eco":"bad"}),
    ("matchup",{"team_a":"X","team_b":"Y","last_n":2**64}),
    ("analysis/rounds",{"team":"Alpha","map":"lotus","tier":"bad"}),
    ("analysis/stances",{"team":"Alpha","map":"lotus","side":"no"}),
    ("analysis/events",{"team":"Alpha","map":"lotus","eco":"no"}),
])
def test_reject_invalid_query(client,path,params):
    assert client.get("/api/"+path,params=params).status_code in (400,422)

def test_casefold_and_split_event_determinism(client,tmp_path):
    params=dict(team="Alpha",map="lotus",eco="FULL_VS_FULL",tier="vCt",side="ATK")
    assert client.get("/api/analysis",params=params).json()["sample"]["rounds"]==39
    path=tmp_path/"exports/wpa/events.parquet"
    before=client.get("/api/stories").json()["swing_rounds"][0]
    assert before["max_delta_wp"]==.5
    rows=pd.read_parquet(path).iloc[:4].copy()
    rows["p_after"]=[.95,.95,.7,float("inf")]
    rows["delta_p_atk"]=[.01,.01,.6,1.]
    rows["round_num"]=[2,2,1,3]
    rows["type"]=["ability","kill","kill","kill"]
    rows.to_parquet(path,index=False)
    new=client.get("/api/stories",params={"tier":"vct"}).json()["swing_rounds"]
    assert new[0]["round_num"]==2 and new[0]["max_delta_wp"]==.85 and new[0]["event_type"]=="kill"
    assert len(new)==2

def test_missing_inputs_and_nonfinite_player_stats(client,tmp_path):
    root=tmp_path/"exports"
    db=root/"vlr/vct_2026.sqlite"
    conn=sqlite3.connect(db)
    conn.execute("update player_map_stats set acs_both=?",(float("inf"),))
    conn.commit()
    conn.close()
    args=dict(team_a="Alpha",team_b="Beta",map="lotus")
    m=client.get("/api/matchup",params=args)
    assert m.status_code==200 and m.json()["key_players"]["team_a"][0]["vlr"]["acs"] is None
    (root/"wpa/player_rounds.parquet").unlink()
    assert client.get("/api/stories").status_code==503
    assert client.get("/api/matchup",params=args).status_code==503
    db.unlink()
    assert client.get("/api/teams/X/veto").status_code==503
    assert client.get("/api/matchup",params=args).status_code==503

def test_pick_outcomes_both_perspectives(client,tmp_path):
    conn=sqlite3.connect(tmp_path/"exports/vlr/vct_2026.sqlite")
    conn.execute("update series set veto='X pick Lotus; Y pick Haven; Split remains'")
    conn.executemany("insert into maps values(?,71,?,?,?)",[(18,"Haven",4,13),(19,"Split",13,8)])
    conn.commit()
    conn.close()
    def table(name):
        return {m["map_name"]:m for m in client.get("/api/teams/"+name+"/veto").json()["per_map"]}
    a,b=table("Alpha"),table("Beta")
    assert a["lotus"]["pick_wins"]==b["lotus"]["opp_pick_losses"]==1
    assert a["haven"]["opp_pick_losses"]==b["haven"]["pick_wins"]==1
    assert a["split"]["decider_wins"]==b["split"]["decider_losses"]==1
    conn=sqlite3.connect(tmp_path/"exports/vlr/vct_2026.sqlite")
    conn.execute("update maps set score_a=score_b,score_b=score_a")
    conn.commit()
    conn.close()
    a,b=table("Alpha"),table("Beta")
    assert a["lotus"]["pick_losses"]==b["lotus"]["opp_pick_wins"]==1
    assert a["haven"]["opp_pick_wins"]==b["haven"]["pick_losses"]==1
    assert a["split"]["decider_losses"]==b["split"]["decider_wins"]==1


def test_crosswalk_503_when_missing_and_veto_step_sides(client, tmp_path):
    veto = client.get("/api/teams/Alpha/veto").json()
    steps = veto["recent_series"][0]["veto_steps"]
    assert [s["side"] for s in steps] == ["self", "opp", "self", "decider"]

    # No map selected must still return BP scope fields.
    matchup_nomap = client.get("/api/matchup", params=dict(team_a="Alpha", team_b="Beta", last_n=10)).json()
    assert matchup_nomap["scope"]["veto_last_n_series"] == 10
    assert matchup_nomap["scope"]["veto_series_a"] == 1
    assert matchup_nomap["scope"]["veto_series_b"] == 1
    assert matchup_nomap["scope"]["decider_min_sample"] == 3
    assert "tactics_last_n_maps" not in matchup_nomap["scope"]

    matchup = client.get("/api/matchup", params=dict(team_a="Alpha", team_b="Beta", map="lotus")).json()
    assert "scope" in matchup and matchup["scope"]["decider_min_sample"] == 3
    assert matchup["scope"]["tactics_last_n_maps"] == 10
    for row in matchup["veto_compare"]:
        assert row["decider_edge"] is None

    (tmp_path / "exports/crosswalk/vlr_rib_crosswalk.json").unlink()
    assert client.get("/api/crosswalk/summary").status_code == 503
    assert client.get("/api/crosswalk/map/7-m1").status_code == 503
    assert client.get("/api/crosswalk/player/rib/0").status_code == 503


def test_matchup_decider_edge_min_sample_boundary(client, tmp_path):
    db = tmp_path / "exports/vlr/vct_2026.sqlite"
    conn = sqlite3.connect(db)
    # Series 71 lists Split as decider in veto string, but has no Split map row yet.
    # Add 2 Split decider series (total 2 played each) -> still below threshold 3 => None.
    for sid, gid, dt, sa in ((72, 21, "2026-07-02", 5), (73, 22, "2026-07-03", 6)):
        conn.execute(
            "insert into series values(?,1,'Alpha','Beta',?,'13.01','Alpha ban Pearl; Beta ban Icebox; Alpha pick Lotus; Beta pick Haven; Split remains',1,2,'Group')",
            (sid, dt),
        )
        conn.execute("insert into maps values(?,?,'Split',?,13)", (gid, sid, sa))
    conn.commit()
    conn.close()
    m2 = client.get("/api/matchup", params=dict(team_a="Alpha", team_b="Beta")).json()
    split2 = next(r for r in m2["veto_compare"] if r["map_name"] == "split")
    assert split2["team_a"]["deciders"] == 2 and split2["team_b"]["deciders"] == 2
    assert split2["decider_edge"] is None

    # Add 3rd played Split decider series (total 3 each) -> meets threshold 3 => Beta edge.
    conn = sqlite3.connect(db)
    conn.execute("insert into series values(74,1,'Alpha','Beta','2026-07-04','13.01','Alpha ban Pearl; Beta ban Icebox; Alpha pick Lotus; Beta pick Haven; Split remains',1,2,'Group')")
    conn.execute("insert into maps values(23,74,'Split',4,13)")
    conn.commit()
    conn.close()
    m3 = client.get("/api/matchup", params=dict(team_a="Alpha", team_b="Beta")).json()
    split3 = next(r for r in m3["veto_compare"] if r["map_name"] == "split")
    assert split3["team_a"]["deciders"] == 3 and split3["team_b"]["deciders"] == 3
    assert split3["decider_edge"] == "B"


def test_matchup_vcl_tier_marks_veto_not_applicable(client):
    m = client.get("/api/matchup", params=dict(team_a="Alpha", team_b="Beta", tier="VCL")).json()
    assert m["veto_compare"] == []
    assert m["scope"]["veto_applicable"] is False
    assert m["scope"]["veto_series_a"] == 0
    assert m["scope"]["veto_series_b"] == 0


def test_unknown_situation_returns_422(client):
    res = client.get("/api/analysis/rounds", params=dict(team="Alpha", map="lotus", situation="no_such_situation"))
    assert res.status_code == 422


def test_matchup_key_players_round_weighted_acs(client, tmp_path):
    db = tmp_path / "exports/vlr/vct_2026.sqlite"
    conn = sqlite3.connect(db)
    # Add a second map with different round count so unweighted avg != round-weighted avg.
    conn.execute("update maps set score_a=13, score_b=11 where game_id=17")  # 24 rounds
    conn.execute("update player_map_stats set acs_both=200 where game_id=17 and player_id=12")
    conn.execute("insert into maps values(20,71,'Lotus',13,1)")  # 14 rounds
    conn.execute("insert into player_map_stats values(20,'X',12,100,100)")
    conn.commit()
    conn.close()
    cw_path = tmp_path / "exports/crosswalk/vlr_rib_crosswalk.json"
    cw = json.loads(cw_path.read_text(encoding="utf-8"))
    cw["maps"]["7-m2"] = {**cw["maps"]["7-m1"], "game_id": 20, "rib_map_id": "7-m2"}
    cw_path.write_text(json.dumps(cw), encoding="utf-8")
    rpath = tmp_path / "exports/rounds.parquet"
    df = pd.read_parquet(rpath)
    extra = df.iloc[[0]].copy()
    extra["map_id"] = "7-m2"
    pd.concat([df, extra], ignore_index=True).to_parquet(rpath, index=False)
    team_analysis.ensure_fresh()
    wpa_path = tmp_path / "exports/wpa/player_rounds.parquet"
    wdf = pd.read_parquet(wpa_path)
    wextra = wdf[wdf["map_id"] == "7-m1"].head(1).copy()
    wextra["map_id"] = "7-m2"
    pd.concat([wdf, wextra], ignore_index=True).to_parquet(wpa_path, index=False)
    m = client.get("/api/matchup", params=dict(team_a="Alpha", team_b="Beta", map="lotus")).json()
    p = next(x for x in m["key_players"]["team_a"] if x["rib_player_id"] == "2")
    expected = (200 * 24 + 100 * 14) / (24 + 14)
    assert p["vlr"] is not None and abs(p["vlr"]["acs"] - expected) < 1e-6
    assert p["vlr"]["rounds"] == 38

def test_h2h_keeps_unverified_same_score_rematch_separate(client,tmp_path):
    (tmp_path/"exports/crosswalk/vlr_rib_crosswalk.json").unlink()
    conn=sqlite3.connect(tmp_path/"exports/vlr/vct_2026.sqlite")
    conn.execute("update maps set score_a=41,score_b=0,map_name='1: Lotus'")
    conn.execute("update series set played_at='2026-07-03'")
    conn.commit()
    conn.close()
    h=client.get("/api/matchup",params=dict(team_a="Alpha",team_b="Beta",map="lotus")).json()["head_to_head"]
    assert len(h) == 2
    assert {(r["map_id"], r["game_id"]) for r in h} == {("7-m1", None), (None, 17)}


def test_map_lookup_withholds_legacy_conflict_in_both_directions(client, tmp_path):
    path = tmp_path / "exports/crosswalk/vlr_rib_crosswalk.json"
    data = json.loads(path.read_bytes())
    data["maps"]["7-m1"]["players"]["174188"] = dict(vlr_player_id=29243, global_conflict=True)
    data["player_conflicts"] = {"174188": ["29243", "99999"]}
    path.write_text(json.dumps(data), encoding="utf8")
    for key in ("7-m1", "17"):
        response = client.get("/api/crosswalk/map/" + key)
        assert response.status_code == 200
        assert set(response.json()["players"]) == {"2"}
    assert client.get("/api/crosswalk/player/rib/174188").status_code == 404
    assert client.get("/api/crosswalk/player/vlr/29243").status_code == 404


@pytest.mark.parametrize("suffix", ["", "/rounds", "/stances", "/events", "/export.csv"])
def test_analysis_all_maps_filter(client, suffix):
    path = "/api/analysis" + suffix
    params = dict(team="Alpha", map="lotus", tier="VCT", side="all")
    response = client.get(path, params={**params, "last_n": 0})
    assert response.status_code == 200, response.text
    for invalid in (-1, 2**63):
        assert client.get(path, params={**params, "last_n": invalid}).status_code == 422


def test_all_maps_includes_maps_outside_default_window(client):
    path = team_analysis.ROUNDS_PATH
    row = pd.read_parquet(path).iloc[:1]
    pd.concat([row.assign(map_id=f"{i}-m1", series_id=i) for i in range(1, 13)]).to_parquet(path, index=False)
    params = dict(team="Alpha", map="lotus", side="all")
    for extra, count in [({}, 10), ({"last_n": 0}, 12)]:
        response = client.get("/api/analysis", params={**params, **extra})
        assert response.status_code == 200
        assert response.json()["sample"]["maps"] == count
