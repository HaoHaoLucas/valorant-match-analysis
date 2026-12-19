from copy import deepcopy
import json
import sqlite3
import pytest
from crosswalk.build import candidates, aggregate, build


def case():
    row = dict(
        map_id="7-m1", series_id=7, teams=["Alpha", "Beta"], start_date="2026-01-01"
    )
    game = dict(
        game_id=17,
        series_id=71,
        team_a="Alpha",
        team_b="Beta",
        score_a=2,
        score_b=1,
        played_at="2026-01-04T23:59:00",
        patch=None,
        veto="X pick Haven",
    )
    replay = dict(rounds=[{"winner": v} for v in "ABA"], agents={}, roster={})
    stats = {17: {"X": [], "Y": []}}
    for i in range(10):
        pid, agent = str(i), f"agent{i}"
        replay["agents"][pid] = agent
        replay["roster"][pid] = dict(team="AB"[i // 5], name=f"rib{i}")
        stats[17]["XY"[i // 5]].append(
            dict(agent=agent, player_id=100 + i, player_name=f"vlr{i}")
        )
    return row, replay, game, stats


def test_structural_orientation_and_date():
    row, r, g, stats = case()
    (m,) = candidates(row, r, [g], stats)
    assert (
        m["vlr_teams"] == row["teams"] and len(m["players"]) == 10 and m["patch"] == ""
    )
    swapped = dict(g, team_b="Alpha", team_a="Beta", score_a=1, score_b=2)
    (m,) = candidates(row, r, [swapped], stats)
    assert m["vlr_teams"] == row["teams"] and m["vlr_abbrs"] == ("X", "Y")
    assert not candidates(row, r, [dict(g, played_at="2026-01-05")], stats)
    assert not candidates(row, r, [dict(g, score_a=3)], stats)
    r["agents"]["0"] = "wrong"
    assert not candidates(row, r, [g], stats)


@pytest.mark.parametrize("rib_aliases,vlr_aliases", [(True, True), (True, False), (False, True)])
def test_stat_group_must_not_use_opponents_explicit_alias(rib_aliases, vlr_aliases):
    row, replay, game, stats = case()
    if rib_aliases:
        row["teams"] = ["Alpha (x)", "Beta (y)"]
    if vlr_aliases:
        game.update(team_a="Alpha (X)", team_b="Beta (Y)")

    # Reversing VLR's series order preserves the player groups' true owners.
    swapped = dict(game, team_a=game["team_b"], team_b=game["team_a"], score_a=1, score_b=2)
    (valid,) = candidates(row, replay, [swapped], stats)
    assert valid["vlr_abbrs"] == ("X", "Y")

    groups = stats[17]
    mislabeled = {17: {"Y": groups["X"], "X": groups["Y"]}}
    assert not candidates(row, replay, [game, swapped], mislabeled)


def test_shared_alias_does_not_establish_an_opposing_owner():
    row, replay, game, stats = case()
    row["teams"] = ["Alpha (X)", "Beta (X)"]
    (valid,) = candidates(row, replay, [game], stats)
    assert valid["vlr_abbrs"] == ("X", "Y")


def test_ambiguous_candidates_and_global_collision():
    row, r, g, stats = case()
    stats[18] = stats[17]
    possible = candidates(row, r, [g, dict(g, game_id=18)], stats)
    assert len(possible) == 2
    maps = {"x": possible[0], "y": deepcopy(possible[1])}
    maps["y"]["players"]["0"]["vlr_player_id"] = 101
    agg = aggregate(maps)
    assert set(agg["player_conflicts"]) == {"0", "1"}
    assert "0" not in agg["players"] and "101" not in agg["vlr_to_rib_players"]
    assert all("0" not in m["players"] and "1" not in m["players"] for m in maps.values())
    assert agg["conflicting_map_players"]["x"]["0"]["vlr_player_id"] == 100
    assert agg["conflicting_map_players"]["y"]["0"]["vlr_player_id"] == 101


def test_build_persists_only_unique_maps(tmp_path):
    root = tmp_path / "canonical"
    folder = root / "exports/vct_2026"
    vlr = root / "exports/vlr"
    folder.mkdir(parents=True)
    vlr.mkdir()
    row, replay, game, stats = case()
    row.update(
        map_name="haven", map_number=1, details_file="exports/vct_2026/replay.json"
    )
    rows = [
        dict(row, map_name="incorrect"),
        row,
        dict(row, map_id="8-m1", map_name="lotus"),
        dict(row, map_id="9-m1", tier="VCL"),
        dict(row, map_id="11-m1", teams=["Beta", "Alpha"]),
        dict(row, map_id="10-m1", details_file="missing.json"),
    ]
    (folder / "catalog.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    replay["agents"]["0"] = "kay/o"
    (folder / "replay.json").write_text(json.dumps({"replayData": replay}))
    conn = sqlite3.connect(vlr / "vct_2026.sqlite")
    conn.executescript("""
        create table maps(game_id,series_id,map_number,map_name,score_a,score_b);
        create table series(vlr_match_id,team_a,team_b,played_at,patch,veto);
        create table player_map_stats(game_id,team,player_id,player_name,agent);
        insert into series values(71,'Alpha','Beta','2026-01-01',NULL,'X pick Haven');
    """)
    for gid, name in ((17, "Haven"), (18, "Lotus"), (19, "Lotus")):
        conn.execute("insert into maps values(?,71,1,?,2,1)", (gid, name))
        for ab, group in stats[17].items():
            for p in group:
                agent = "kayo" if p["agent"] == "agent0" else p["agent"]
                conn.execute(
                    "insert into player_map_stats values(?,?,?,?,?)",
                    (gid, ab, p["player_id"], p["player_name"], agent),
                )
    conn.commit()
    conn.close()
    dest = tmp_path / "output"
    summary = build(root, dest)
    data = json.loads((dest / "vlr_rib_crosswalk.json").read_bytes())
    assert summary["catalog_maps"] == 5 and summary["maps_read"] == 4
    assert summary["skipped"] == {"10-m1": "FileNotFoundError"}
    assert set(data["maps"]) == {"7-m1"}
    assert data["ambiguous_maps"] == {"8-m1": [18, 19], "11-m1": [17]}
    assert data["team_order_conflicts"]["11-m1"]["catalog_teams"] == ["Beta", "Alpha"]
    assert data["vlr_to_rib_maps"] == {"17": "7-m1"}


def test_build_facts_excludes_team_order_conflict_maps(tmp_path, monkeypatch):
    import pandas as pd
    import team_analysis.build_facts as bf

    _, replay, _, _ = case()
    replay["rounds"] = [
        {
            "roundNum": 1,
            "attackerTeam": "A",
            "winner": "A",
            "winType": "opponentEliminated",
            "durationMs": 45000,
            "freezetimeEndT": 25000,
            "playerStates": {},
            "events": [],
        }
    ]
    rows = [
        {"map_id": "ok-m1", "map_name": "haven", "map_number": 1, "teams": ["Alpha", "Beta"], "tier": "VCT"},
        {"map_id": "bad-m1", "map_name": "haven", "map_number": 1, "teams": ["Beta", "Alpha"], "tier": "VCT"},
    ]
    monkeypatch.setattr(bf, "read_catalog", lambda _root: rows)
    monkeypatch.setattr(bf, "replays", lambda _root, _rows, _skipped: [(r, tmp_path / "r.json", replay) for r in rows])
    monkeypatch.setattr(
        bf,
        "load",
        lambda: {
            "built_at": "2026-01-01T00:00:00Z",
            "maps": {},
            "team_order_conflicts": {"bad-m1": {"game_id": 99, "catalog_teams": ["Beta", "Alpha"]}},
        },
    )
    out_dir = tmp_path / "out"
    summary = bf.build(out_dir)
    assert summary["skipped"]["team_order_conflict"] == 1
    assert [m["map_id"] for m in summary["excluded_maps"]] == ["bad-m1"]
    df = pd.read_parquet(out_dir / "rounds.parquet")
    assert set(df["map_id"]) == {"ok-m1"}
    assert "trade_events_a" in df.columns and "trade_events_b" in df.columns


def test_frozen_database_reads_without_creating_wal_files(tmp_path):
    from contextlib import closing
    from crosswalk.store import database

    folder = tmp_path / "exports/vlr"
    folder.mkdir(parents=True)
    path = folder / "vct_2026.sqlite"
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("create table example(value)")
        writer.commit()
    before = path.read_bytes()
    with closing(database(tmp_path, immutable=True)) as reader:
        assert reader.execute("select count(*) from example").fetchone()[0] == 0
    assert list(folder.iterdir()) == [path]
    assert path.read_bytes() == before


def test_live_wal_visible_without_checkpoint(tmp_path,monkeypatch):
    from contextlib import closing
    from crosswalk.store import database
    monkeypatch.delenv("VLR_SQLITE_FROZEN",raising=False)
    folder=tmp_path/"exports/vlr"
    folder.mkdir(parents=True)
    with closing(sqlite3.connect(folder/"vct_2026.sqlite")) as writer:
        writer.execute("pragma journal_mode=wal")
        writer.execute("pragma wal_autocheckpoint=0")
        writer.execute("create table live(value)")
        writer.commit()
        with closing(database(tmp_path)) as snapshot:
            assert snapshot.execute("select count(*) from live").fetchone()[0]==0
            writer.execute("insert into live values(42)")
            writer.commit()
            with closing(database(tmp_path)) as fresh:
                assert fresh.execute("select value from live").fetchone()[0]==42
            assert snapshot.execute("select count(*) from live").fetchone()[0]==0

def test_reject_unrelated_names_and_nonbijective_slots():
    row,replay,game,stats=case()
    assert not candidates(dict(row,teams=["Other","Unrelated"]),replay,[game],stats)
    stats[17]["Y"][0]["player_id"]=100
    assert not candidates(row,replay,[game],stats)
    stats[17]["Y"][0]["player_id"]=105
    replay["agents"]["0"]=replay["agents"]["1"]
    stats[17]["X"][0]["agent"]=stats[17]["X"][1]["agent"]
    assert not candidates(row,replay,[game],stats)


def test_swapped_economy_build(tmp_path,monkeypatch):
    import pandas as pd
    from fixtures import make_round
    from team_analysis import build_facts
    from crosswalk.veto import map_key
    assert [map_key(v) for v in (" 1: HAVEN ","Haven 1:","Haven -")] == ["haven"]*3
    root=tmp_path/"canonical"
    vlr=root/"exports/vlr"
    rib=root/"exports/vct_2026"
    vlr.mkdir(parents=True)
    rib.mkdir()
    rnd,replay=make_round(roundNum=3)
    row=dict(map_id="7-m1",series_id=7,teams=["Alpha","Beta"],start_date="2026-07-01",
             map_name="sunset",map_number=1,rel_path="map.json")
    (rib/"catalog.jsonl").write_text(json.dumps(row))
    (rib/"map.json").write_text(json.dumps({"replayData":replay}))
    conn=sqlite3.connect(vlr/"vct_2026.sqlite")
    conn.executescript("""
        create table maps(game_id,series_id,map_number,map_name,score_a,score_b);
        insert into maps values(17,71,1,'Sunset 1:',0,1);
        create table series(vlr_match_id,team_a,team_b,played_at,patch,veto);
        insert into series values(71,'Beta','Alpha','2026-07-01',NULL,'Y pick Sunset');
        create table player_map_stats(game_id,team,player_id,player_name,agent);
        create table economy_rounds(game_id,round_num,team,buy_type);
        insert into economy_rounds values(17,3,'X','eco'),(17,3,'Y','$$$');
    """)
    for pid,agent in replay["agents"].items():
        conn.execute("insert into player_map_stats values(17,?,?,?,?)",("X" if int(pid)<5 else "Y",int(pid)+100,pid,agent))
    conn.commit()
    conn.close()
    monkeypatch.setenv("VLR_DATA_ROOT",str(root))
    dest=tmp_path/"links"
    monkeypatch.setenv("VLR_CROSSWALK_DIR",str(dest))
    build(root,dest)
    monkeypatch.setattr(build_facts,"ROOT",root)
    out=tmp_path/"facts"
    summary=build_facts.build(out)
    rec=pd.read_parquet(out/"rounds.parquet").iloc[0]
    assert (rec.vlr_buy_tier_a,rec.vlr_buy_tier_b,rec.map_pick_side)==("eco","full_buy","B")
    assert summary["rounds_path"]=="rounds.parquet"
