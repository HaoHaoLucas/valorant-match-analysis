from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_camera_portraits as portraits
from src.vod_enrichment.trajectory_route_camera_gap import _portrait_endpoint


def inputs():
    agents = ["cypher", "jett", "sova"]
    roster = [
        dict(player_uid=color + agent, team_uid=team, agent=agent)
        for color, team in (("teal", "B"), ("red", "A"))
        for agent in agents
    ]
    rows = [
        dict(
            center=[x, 20],
            detection=0.9,
            score=0.99,
            margin=0.98,
            readable=0.94,
            color_score=0.99,
            color="teal",
            agent=a,
        )
        for x, a in zip((10, 40, 75), agents)
    ]
    matched = {"teal" + q["agent"]: dict(center_px=q["center"]) for q in rows[:2]}
    return (
        rows,
        matched,
        roster,
        {"A": "red", "B": "teal"},
        12,
        dict(rect=[2, 3, 100, 100], homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    )


def test_mirror_agent_requires_two_independent_named_teammates():
    args = inputs()
    item = portraits.bind(*args)["tealsova"]
    assert item["position"] == [77, 23]
    assert item["named_teammates"] == ["tealcypher", "tealjett"]


@pytest.mark.parametrize(
    "case",
    ["one_peer", "palette_conflict", "duplicate", "overlap", "occupied", "unreadable"],
)
def test_conflicting_centers_or_team_evidence_abstain(case):
    rows, matched, *rest = inputs()
    if case == "one_peer":
        matched.pop("tealjett")
    if case == "palette_conflict":
        rows[0]["color"] = "red"
    if case == "duplicate":
        rows.append({**deepcopy(rows[-1]), "center": [88, 45]})
    if case == "overlap":
        rows.append(dict(center=[77, 20], detection=0.35))
    if case == "occupied":
        matched["redjett"] = dict(center_px=[72, 20])
    if case == "unreadable":
        rows[-1]["readable"] = 0.4
    assert not portraits.bind(rows, matched, *rest)


def test_camera_portrait_witness_requires_same_life_and_verified_clock():
    records = {t: dict(position=[4, 7]) for t in (100, 300, 600)}
    native = [
        dict(
            round_uid="r",
            video_ms=t,
            players=[
                dict(player_uid="u", life_state="alive", verified_displacement=t == 400)
            ],
        )
        for t in (100, 300, 400, 600)
    ]
    assert (
        _portrait_endpoint(records, native, 3, -1, 650, "u", [(0, 1, 1), (750, 1, 1)])
        is None
    )
    native[2]["players"][0]["verified_displacement"] = False
    out = _portrait_endpoint(
        records, native, 3, -1, 650, "u", [(200, 1, 1), (750, 1, 1)]
    )
    assert [r["video_ms"] for r in out["portrait_reads"]] == [600, 300]
    assert (
        _portrait_endpoint(records, native, 3, -1, 650, "u", [(400, 1, 1), (750, 1, 1)])
        is None
    )


def test_touching_distinct_named_resource_yields_shared_region():
    rows, matched, roster, palette, diameter, registration = inputs()
    rows[1]["center"] = [66, 20]
    matched["tealjett"]["center_px"] = [66, 20]
    args = rows, matched, roster, palette, diameter, registration
    item = portraits.bind(*args)["tealsova"]
    assert item["shared_members"] == ["tealjett", "tealsova"]
    assert item["position"] == [72.5, 23] and item["region_radius"] == 4.5
    rows[1]["center"] = [72, 20]
    matched["tealjett"]["center_px"] = [72, 20]
    assert not portraits.bind(*args)


def test_shared_region_requires_repeat_of_the_same_members():
    records = {
        t: dict(position=[3, 4], region_radius=1, shared_members=["p", other])
        for t, other in ((100, "x"), (300, "y"))
    }
    args = records, [], -1, -1, 350, "p", [(0, 1, 2), (500, 1, 2)]
    assert _portrait_endpoint(*args) is None
    records[100]["shared_members"] = ["p", "y"]
    assert _portrait_endpoint(*args)["shared_members"] == ["p", "y"]


def test_camera_portrait_joins_kayo_alias_for_witness_and_target():
    rows, matched, roster, *geometry = inputs()
    for i in (0, 2):
        original = rows[i]["agent"]
        alias_rows, alias_roster = deepcopy(rows), deepcopy(roster)
        alias_rows[i]["agent"] = "kayo"
        for player in alias_roster:
            if player["agent"] == original:
                player["agent"] = "kay/o"
        result = portraits.bind(alias_rows, matched, alias_roster, *geometry)
        assert result["tealsova"]["position"] == [77, 23]
        assert result["tealsova"]["named_teammates"] == ["tealcypher", "tealjett"]
