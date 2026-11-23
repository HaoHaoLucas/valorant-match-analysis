import pytest

from src.vod_enrichment.trajectory_v2 import recover
from src.vod_enrichment.trajectory_v2_evidence import unsupported_times
from src.vod_enrichment.trajectory_video_recovery import constrain_life
from test_trajectory_v2 import clip


def test_flash_bridges_visible_positions_and_preserves_real_cuts():
    raw = clip([[(10, {"a": 1})], [], [], [], [(12, {"a": 1})]])
    raw["frames"][2]["view_valid"] = False
    out = recover(raw, bridge_dropouts=True)["frames"]
    assert [f["players"][0]["position"] for f in out] == [
        [10, 20],
        [10.5, 20],
        None,
        [11.5, 20],
        [12, 20],
    ]
    assert out[1]["players"][0]["identity_status"] == "ambiguous"
    raw["frames"][2]["validity"] = {"cut": True}
    assert recover(raw, bridge_dropouts=True)["frames"][1]["players"][0][
        "position"
    ] == [10, 20]


def test_relocation_is_player_and_round_specific():
    raw = clip([[(10, {"a": 1}), (80, {"b": 1})], [], [(90, {"a": 1}), (80, {"b": 1})]])
    raw["asset_id"] = "vod"
    event = dict(
        verified=True,
        player_uid="a",
        evidence_id="hud+pixels",
        asset_id="vod",
        round_uid="r1",
        video_ms=200,
    )
    raw["visual_relocations"] = [event]
    fs = recover(raw)["frames"]
    assert (
        fs[2]["players"][0]["position"] == [90, 20]
        and fs[2]["players"][0]["break_before"]
    )
    assert not fs[2]["players"][1]["break_before"]
    event["round_uid"] = "r2"
    with pytest.raises(ValueError):
        recover(raw)


def test_revisit_uses_only_visible_long_windows():
    raw = clip([[] for _ in range(30)])
    raw["frames"][14]["view_valid"] = False
    routes = recover(raw)
    times = unsupported_times(routes, raw["observations"])
    assert 1400 not in times and 0 in times and 1500 in times
    raw["frames"] = raw["frames"][:10]
    raw["observations"] = raw["observations"][:10]
    assert not unsupported_times(recover(raw), raw["observations"])


def test_clove_unknown_after_death_banner_and_confirmed_death_for_other_player():
    raw = clip([[] for _ in range(20)])
    raw["asset_id"] = "vod"
    raw["roster"] = [
        dict(player_uid="a", team_uid="one", agent="clove"),
        dict(player_uid="b", team_uid="two", agent="sova"),
    ]
    ev = dict(
        asset_id="vod",
        round_uid="r1",
        events=[dict(player_uid=p, video_ms=100, last_seen_ms=500) for p in ("a", "b")],
    )
    constrain_life(raw, ev)
    assert [p["life_state"] for p in raw["frames"][3]["players"]] == ["dead", "dead"]
    assert [p["life_state"] for p in raw["frames"][12]["players"]] == [
        "unknown",
        "dead",
    ]


def test_clove_return_requires_fresh_living_readings():
    from src.vod_enrichment.trajectory_video_recovery import clove_returns

    raw = clip([[] for _ in range(24)])
    raw["asset_id"] = "vod"
    raw["roster"][0]["agent"] = "clove"
    raw["roster"][1]["agent"] = "sage"
    for f in raw["frames"]:
        p = f["players"][0]
        p.update(life_state="alive", life_observed_at_ms=0)
        if f["video_ms"] in (1200, 1400, 1600, 1800):
            p["life_observed_at_ms"] = f["video_ms"]
    feed = dict(events=[dict(player_uid="a", video_ms=0)])
    assert clove_returns(raw, feed)[0]["video_ms"] == 1200
    raw["frames"][14]["view_valid"] = False
    assert clove_returns(raw, feed) == []


def test_only_last_living_portrait_adds_exact_death_observation():
    from src.vod_enrichment.trajectory_v2_evidence import death_observations

    raw = clip([[], [], []])
    raw["observations"].pop(1)
    raw["frames"][2]["players"][0]["life_state"] = "dead"
    event = dict(
        player_uid="a",
        round_uid="r1",
        location_source="observed_portrait_transition",
        transition=dict(
            before_ms=100,
            after_ms=200,
            center_px=[40, 30],
            position=[10, 12],
            glyph_witness_ms=[200],
        ),
    )
    assert death_observations(raw, [event], 18) == 1
    out = recover(raw)
    assert out["frames"][1]["players"][0]["method"] == "casualty_evidence"
    assert out["frames"][2]["players"][0]["position"] is None
    event["transition"]["before_ms"] = 200
    assert death_observations(raw, [event], 18) == 0
