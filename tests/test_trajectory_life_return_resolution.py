"""Only synthetic 20 Hz broadcast ticks and 5 Hz named HUD observations."""

import pytest

from src.vod_enrichment import trajectory_route_killfeed as feed_reader
from src.vod_enrichment import trajectory_video_recovery as video
from src.vod_enrichment.trajectory_v2 import recover


def _round(
    agent="clove",
    *,
    teammate="sage",
    other_team=False,
    ordinary=(3200,),
    restored=(3050,),
    kills=(1000,),
    end=4500,
    cards=True,
):
    roster = [
        dict(player_uid="v", team_uid="A", agent=agent),
        dict(player_uid="s", team_uid="B" if other_team else "A", agent=teammate),
    ]
    ticks = []
    samples = {}
    for t in range(0, end + 1, 50):
        observed = t - t % 200
        index = sum(k <= t for k in kills) - 1
        active = index < 0 or (index < len(ordinary) and observed >= ordinary[index])
        card_live = index < 0 or (index < len(restored) and t >= restored[index])
        samples[t] = "living_bar" if card_live else "gray_portrait"
        ticks.append(
            dict(
                round_uid="r",
                video_ms=t,
                view_valid=True,
                validity={},
                players=[
                    dict(
                        player_uid="v",
                        life_state="alive" if active else "unknown",
                        life_segment_id=None,
                        life_observed_at_ms=observed if active else None,
                    ),
                    dict(
                        player_uid="s",
                        life_state="alive",
                        life_segment_id=None,
                        life_observed_at_ms=observed,
                    ),
                ],
            )
        )
    bundle = dict(
        asset_id="a",
        roster=roster,
        frames=ticks,
        observations=[],
        coordinate_space="plot_percent",
        return_cards={"v": samples} if cards else {},
    )
    feed = dict(
        asset_id="a",
        round_uid="r",
        events=[dict(player_uid="v", video_ms=t, last_seen_ms=t + 250) for t in kills],
    )
    return bundle, feed


def _states(bundle):
    return {f["video_ms"]: f["players"][0] for f in bundle["frames"]}


def _resolve(bundle, feed, *, deaths=True, movements=True):
    events = video.collect_life_returns(
        bundle, feed, deaths=deaths, movements=movements
    )
    assert "return_cards" not in bundle
    if deaths:
        video.constrain_life(bundle, feed)
    bundle["visual_relocations"] = events
    return events, _states(bundle)


@pytest.mark.parametrize("agent", ["clove", "jett"])
@pytest.mark.parametrize(
    "ordinary,card",
    [
        (3200, 3050),  # Card appears between regular HUD samples.
        (3800, 3050),  # Full HUD lags the native card by multiple samples.
        (2200, 3050),  # The ordinary run has completed before the card returns.
        (2800, 3050),  # The ordinary run starts first but is still incomplete.
        (3200, 3200),
    ],
)
def test_one_native_onset_for_both_life_and_relocation(agent, ordinary, card):
    data, feed = _round(agent, ordinary=(ordinary,), restored=(card,))
    events, states = _resolve(data, feed)
    (event,) = events
    assert event["video_ms"] == card
    assert event["source"] == "named_kill_then_restored_card"
    assert event["hud_witness_ms"] == list(range(card, card + 601, 50))
    assert event["killfeed_ms"] == 1000
    assert all(p["life_state"] == "dead" for t, p in states.items() if 1000 <= t < card)
    assert states[card]["life_state"] == "alive" and states[card]["break_before"]
    assert states[card]["life_segment_id"] == event["evidence_id"]
    assert [
        t for t, p in states.items() if p.get("verified_return_from_kill_ms") == 1000
    ] == [card]
    assert [
        t for t, p in _states(recover(data)).items() if p.get("verified_displacement")
    ] == [card]


@pytest.mark.parametrize("agent,other_team", [("sage", False), ("jett", True)])
def test_a_single_sage_cannot_revive_itself_or_an_opponent(agent, other_team):
    data, feed = _round(
        agent, teammate="jett" if agent == "sage" else "sage", other_team=other_team
    )
    # Even a synthetically injected card cannot grant an impossible resurrection.
    events, states = _resolve(data, feed)
    assert not events
    assert all(p["life_state"] == "dead" for t, p in states.items() if t >= 1000)


def test_unpinned_legacy_killfeed_still_uses_its_original_policy():
    data, feed = _round("sage", teammate="jett", cards=False)
    feed_reader.apply(data, feed)
    assert _states(data)[3200]["life_state"] == "alive"


@pytest.mark.parametrize("agent", ["clove", "phoenix", "kayo", "kay/o"])
def test_independent_fresh_return_is_still_available_without_sage(agent):
    data, feed = _round(agent, teammate="jett", cards=False)
    events, states = _resolve(data, feed)
    assert states[3150]["life_state"] == "dead"
    assert states[3200]["life_state"] == "alive" and states[3200]["break_before"]
    if agent == "clove":
        (event,) = events
        assert event["hud_witness_ms"] == [3200, 3400, 3600, 3800]
        assert (
            event["video_ms"] == 3200
            and event["source"] == "named_kill_then_living_hud"
        )
    else:
        assert not events


def test_two_deaths_have_two_disjoint_witness_sets_despite_a_repeated_banner():
    data, feed = _round(
        kills=(1000, 5000), ordinary=(2200, 7600), restored=(3050, 7150), end=8500
    )
    feed["events"].append(dict(player_uid="v", video_ms=2600, last_seen_ms=2750))
    events, states = _resolve(data, feed)
    assert [(e["killfeed_ms"], e["video_ms"]) for e in events] == [
        (1000, 3050),
        (5000, 7150),
    ]
    assert events[0]["hud_witness_ms"][-1] < 5000 < events[1]["hud_witness_ms"][0]
    assert all(states[t]["life_state"] == "dead" for t in range(5000, 7150, 50))
    assert [states[e["video_ms"]]["life_segment_id"] for e in events] == [
        e["evidence_id"] for e in events
    ]


def test_a_second_kill_stops_a_return_even_without_a_second_revival():
    data, feed = _round(
        kills=(1000, 5000), ordinary=(3200,), restored=(3050,), end=8500
    )
    events, states = _resolve(data, feed)
    assert [e["video_ms"] for e in events] == [3050]
    assert all(row["life_state"] == "dead" for t, row in states.items() if t >= 5000)


def test_next_death_may_not_finish_the_preceding_return():
    data, feed = _round(
        kills=(1000, 3500), ordinary=(3200,), restored=(3050,), end=5300
    )
    events, states = _resolve(data, feed)
    assert not events
    assert all(row["life_state"] == "dead" for t, row in states.items() if t >= 1000)


def test_scoped_hud_return_carries_no_opponent_position():
    data, feed = _round()
    data["roster"].append(dict(player_uid="b", team_uid="B", agent="sova"))
    data["minimap_team_uid"] = "B"
    for frame in data["frames"]:
        frame["players"].append(dict(player_uid="b", life_state="alive"))
    events, _ = _resolve(data, feed)
    routed = _states(recover(data))
    assert [
        (t, p["verified_life_return"])
        for t, p in routed.items()
        if "verified_life_return" in p
    ] == [(3050, events[0]["evidence_id"])]
    assert all(
        p["position"] is None and "verified_displacement" not in p
        for p in routed.values()
    )


@pytest.mark.parametrize(
    "deaths,movements,expected",
    [
        (False, False, []),
        (False, True, [3200]),
        (True, False, [3050]),
        (True, True, [3050]),
    ],
)
def test_preserve_independent_switches(deaths, movements, expected):
    data, feed = _round()
    events, _ = _resolve(data, feed, deaths=deaths, movements=movements)
    assert [e["video_ms"] for e in events] == expected


@pytest.mark.parametrize("kind", ["replay", "pause", "missing", "cut"])
def test_nonlive_barrier_blocks_card_confirmation(kind):
    data, feed = _round(ordinary=())
    flags = data["frames"][60]["validity"]
    flags.update({"cut": True} if kind == "cut" else {"clock_span_kind": kind})
    events, states = _resolve(data, feed)
    assert not events and states[3050]["life_state"] == "dead"


def test_the_only_sage_cannot_return_on_generic_positive_hud():
    # Normal RoundHUD does not even collect a return card for the sole Sage.
    data, feed = _round("Sage", teammate="jett", cards=False)
    events, states = _resolve(data, feed)
    assert not events
    assert all(p["life_state"] == "dead" for t, p in states.items() if t >= 1000)


def test_anonymous_legacy_roster_keeps_the_original_fallback():
    data, feed = _round(cards=False)
    data["roster"] = [{"player_uid": "v"}, {"player_uid": "s"}]
    feed_reader.apply(data, feed)
    assert _states(data)[3200]["life_state"] == "alive"


def test_first_card_then_second_independent_clove_return_remain_ordered():
    data, feed = _round(
        kills=(1000, 5000), ordinary=(3200, 6800), restored=(3050,), end=8300
    )
    # The named card is unavailable for the second death.
    data["return_cards"]["v"] = {
        t: cue for t, cue in data["return_cards"]["v"].items() if t < 5000
    }
    events, states = _resolve(data, feed)
    assert [(e["killfeed_ms"], e["video_ms"]) for e in events] == [
        (1000, 3050),
        (5000, 6800),
    ]
    assert events[0]["source"] == "named_kill_then_restored_card"
    assert events[1]["source"] == "named_kill_then_living_hud"
    assert (
        states[6750]["life_state"] == "dead" and states[6800]["life_state"] == "alive"
    )


def test_a_nonlive_verified_marker_cannot_replace_a_valid_ordinary_return():
    data, feed = _round("clove", teammate="jett", ordinary=(2200,), cards=False)
    frame = data["frames"][68]
    frame["validity"] = {"clock_span_kind": "replay"}
    frame["players"][0]["verified_return_from_kill_ms"] = 1000
    events, states = _resolve(data, feed)
    assert [e["video_ms"] for e in events] == [2200]
    assert states[2200]["life_state"] == "alive"


def test_unrelated_verification_at_a_later_death_never_overrides_the_first():
    data, feed = _round(
        "clove",
        teammate="jett",
        ordinary=(2200, 6800),
        cards=False,
        kills=(1000, 5000),
        end=8500,
    )
    _states(data)[7200]["verified_return_from_kill_ms"] = 1000
    events, _ = _resolve(data, feed)
    assert [(e["killfeed_ms"], e["video_ms"]) for e in events] == [
        (1000, 2200),
        (5000, 6800),
    ]
