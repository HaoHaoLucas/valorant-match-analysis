"""Continuous full-health graphics are not evidence of a second life."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_route_killfeed import apply
from src.vod_enrichment.trajectory_video_recovery import clove_returns


def sequence(*, shift=0, agent="clove", count=46):
    frames = []
    for i in range(count):
        t = shift + i * 100
        p = dict(
            player_uid="p",
            life_state="alive",
            life_segment_id="first",
            life_observed_at_ms=shift + (i - i % 2) * 100,
        )
        frames.append(dict(round_uid="r", video_ms=t, view_valid=True, players=[p]))
    bundle = dict(
        asset_id="a",
        roster=[dict(player_uid="p", team_uid="X", agent=agent)],
        frames=frames,
    )
    return bundle, dict(
        asset_id="a", round_uid="r", events=[dict(video_ms=shift, player_uid="p")]
    )


def rows(bundle):
    return [f["players"][0] for f in bundle["frames"]]


@pytest.mark.parametrize("agent", ["phoenix", "clove", "kay/o", "kayo"])
def test_lingering_living_bar_never_overrides_a_named_death_by_itself(agent):
    data, feed = sequence(agent=agent)
    before = deepcopy(data)
    assert not clove_returns(data, feed)
    apply(data, feed, fresh_return=True)
    assert all(p["life_state"] == "dead" for p in rows(data))
    apply(before, feed)
    assert rows(before)[10]["life_state"] == "alive"


@pytest.mark.parametrize("case", ["invalid", "cut", "layout", "brief", "held"])
def test_an_outage_or_a_brief_loss_of_name_is_not_a_new_life(case):
    data, feed = sequence()
    for i in range(11, 15 if case == "brief" else 21):
        f = data["frames"][i]
        f["players"][0]["life_state"] = "unknown"
        if case == "invalid":
            f["view_valid"] = False
        elif case == "cut":
            f["cut"] = True
        elif case == "layout":
            f["validity"] = {"layout_valid": False}
    if case == "held":
        for p in rows(data)[21:]:
            p["life_observed_at_ms"] = 2100
    assert not clove_returns(data, feed)
    apply(data, feed, fresh_return=True)
    assert all(p["life_state"] == "dead" for p in rows(data))


@pytest.mark.parametrize(
    "mode", ["dead", "absent", "segment", "explicit", "early_dead"]
)
def test_late_verified_return_after_a_stale_interval_is_preserved(mode):
    data, feed = sequence()
    states = rows(data)
    first = 24
    if mode == "dead":
        states[23]["life_state"] = "dead"
    elif mode == "absent":
        for p in states[15:24]:
            p["life_state"] = "unknown"
    elif mode == "segment":
        for p in states[24:]:
            p["life_segment_id"] = "second"
    elif mode == "early_dead":
        states[3]["life_state"] = "dead"
        first = 10
    else:
        states[24]["verified_return_from_kill_ms"] = 0
    (event,) = clove_returns(data, feed)
    assert event["video_ms"] == first * 100
    apply(data, feed, fresh_return=True)
    assert all(p["life_state"] == "dead" for p in rows(data)[:first])
    assert (
        rows(data)[first]["life_state"] == "alive" and rows(data)[first]["break_before"]
    )


def test_a_second_kill_cannot_complete_a_weak_return_before_it():
    data, feed = sequence()
    for p in rows(data)[:17]:
        p["life_state"] = "unknown"
    feed["events"].append(dict(player_uid="p", video_ms=2200))
    assert not clove_returns(data, feed)
    apply(data, feed, fresh_return=True)
    assert all(p["life_state"] == "dead" for p in rows(data))
    assert rows(data)[22]["killfeed_video_ms"] == 2200


def test_duration_roundoff_at_the_confirmation_threshold():
    data, feed = sequence(shift=97000 + 1 / 3, count=27)
    for p in rows(data)[:20]:
        p["life_state"] = "unknown"
    data["frames"][-1]["video_ms"] -= 1e-10
    rows(data)[-1]["life_observed_at_ms"] = data["frames"][-1]["video_ms"]
    (event,) = clove_returns(data, feed)
    assert event["video_ms"] == data["frames"][20]["video_ms"]
    assert len(event["hud_witness_ms"]) == 4
