from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_deaths as deaths


def scene():
    roster = [dict(player_uid=u, team_uid="a") for u in ("victim", "peer")]
    frames = []
    for t in range(0, 2500, 100):
        players = []
        for p in roster:
            dead = p["player_uid"] == "victim" and t >= 1000
            observed = t <= 600 or p["player_uid"] == "peer"
            players.append(
                dict(
                    player_uid=p["player_uid"],
                    life_state="dead" if dead else "alive",
                    position=None if dead else [48.0, 50.0],
                    position_source=None
                    if dead
                    else "observed"
                    if observed
                    else "interpolated",
                    identity_status="assigned",
                    observation_ids=["obs"] if observed and not dead else [],
                )
            )
        frames.append(dict(round_uid="r", video_ms=t, view_valid=True, players=players))
    return dict(frames=frames, roster=roster)


REG = dict(rect=[0, 0, 100, 100], homography=np.eye(3).tolist())
SOURCE = dict(media_path="test", registration=REG, avatar_diameter_px=18)


def mark(roi, x=50, y=50):
    cv2.line(roi, (x - 5, y - 5), (x + 5, y + 5), (20, 20, 190), 2)
    cv2.line(roi, (x + 5, y - 5), (x - 5, y + 5), (20, 20, 190), 2)


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("new", "observed_death_marker"),
        ("old", "last_seen_estimate"),
        ("flash", "last_seen_estimate"),
        ("cut", "unknown"),
        ("far", "last_seen_estimate"),
    ],
)
def test_visual_death_requires_new_local_persistent_marker(monkeypatch, kind, expected):
    route = scene()
    if kind == "new":
        route["frames"][8]["players"][0].update(position=None, position_source=None)
    if kind == "cut":
        route["frames"][9]["validity"] = {"cut": True}

    def crops(path, rect, times):
        for t in sorted(times):
            roi = np.full((100, 100, 3), 70, np.uint8)
            if kind == "old" or t == 1000 or (kind != "flash" and t >= 1000):
                mark(roi, 70 if kind == "far" else 50)
            yield t, roi

    monkeypatch.setattr(deaths.visual, "_crops_at", crops)
    if kind == "cut":
        assert deaths.apply(route, SOURCE, {}) == []
        return
    (event,) = deaths.apply(route, SOURCE, {})
    assert event["location_source"] == expected
    assert (
        event["player_uid"] == "victim"
        and event["time_source"] == "hud_life_transition"
    )
    if kind == "new":
        assert event["marker"]["position"] == pytest.approx([50.0, 50.0], abs=0.5)
        assert event["position"] == [48.0, 50.0]
        assert event["position_basis"] == "last_portrait_confirmed_by_cross"
        assert (
            event["marker"]["last_absent_ms"]
            < event["marker"]["first_seen_ms"]
            <= event["marker"]["confirmed_ms"]
        )
        assert event["anchored_frames"] == 3
        assert route["frames"][9]["players"][0]["method"] == "death_marker_bridge"
    assert all(f["players"][0]["position"] is None for f in route["frames"][10:])


def test_two_named_casualties_may_share_only_a_corroborated_region(monkeypatch):
    route = scene()
    for f in route["frames"]:
        f["players"][1] = dict(f["players"][0], player_uid="peer")

    def crops(path, rect, times):
        for t in times:
            roi = np.full((100, 100, 3), 70, np.uint8)
            if t >= 1000:
                mark(roi)
            yield t, roi

    monkeypatch.setattr(deaths.visual, "_crops_at", crops)
    events = deaths.apply(route, SOURCE, {})
    assert len(events) == 2
    for event in events:
        assert (
            event["location_source"] == "shared_death_area"
            and event["anchored_frames"] == 0
        )
        assert event["shared_with"] == [
            next(u for u in ("victim", "peer") if u != event["player_uid"])
        ]


def test_revival_gap_and_banner_deduplication():
    route = scene()
    event = dict(
        player_uid="victim",
        video_ms=1100,
        readings=[
            {"color": "red", "video_ms": 1100},
            {"color": "red", "video_ms": 1350},
        ],
    )
    for k in range(11, 16):
        route["frames"][k]["players"][0]["killfeed_video_ms"] = 1100
    for k in range(16, 20):
        route["frames"][k]["players"][0].update(life_state="alive", position=None)
    a, b = deaths.apply(route, {}, dict(events=[event]))
    assert (
        a["time_source"] == "hud_life_transition"
        and a["confirmed_ms"] == 1200
        and a["dead_through_ms"] == 1500
    )
    assert (
        b["time_source"] == "hud_life_transition"
        and b["last_seen"] is None
        and b["location_source"] == "unknown"
    )


def test_only_supported_surviving_portrait_is_resolved():
    route = scene()
    for k in range(10, 15):
        p = route["frames"][k]["players"][1]
        p.update(
            position=[50 + (k - 10), 50],
            identity_status="ambiguous",
            identity_candidates=["victim", "peer"],
            position_source="tracked",
            observation_ids=[],
        )
    route["frames"][15]["players"][1].update(
        position=[55, 50], observation_ids=["later-peer"]
    )
    event = dict(
        player_uid="victim",
        location_source="observed_death_marker",
        position=[50, 50],
        marker_radius_percent=2,
        video_ms=1000,
        dead_from_ms=1000,
        dead_through_ms=2400,
    )
    times = [f["video_ms"] for f in route["frames"]]
    broken = deepcopy(route)
    broken["frames"][15]["players"][1]["break_before"] = True
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    assert deaths._survivor(broken, event, times, teams) == 0
    assert deaths._survivor(route, event, times, teams) == 2
    assert route["frames"][14]["players"][1]["death_identity_support"][
        "observation_ids"
    ] == ["later-peer"]
    assert route["frames"][12]["players"][1]["identity_status"] == "ambiguous"


def test_missing_portrait_single_named_cross_or_multiple_competitors(monkeypatch):
    banner = dict(
        player_uid="victim",
        video_ms=1000,
        readings=[dict(color="red", video_ms=1000), dict(color="red", video_ms=1300)],
    )
    for count, expected in [(1, "cross_center"), (2, "unknown")]:
        route = scene()
        for f in route["frames"]:
            p = f["players"][0]
            p.update(position=None, position_source=None)
            if f["video_ms"] >= 1000:
                p["killfeed_video_ms"] = 1000

        def crops(path, rect, times):
            for t in times:
                roi = np.full((100, 100, 3), 70, np.uint8)
                if t >= 1000:
                    mark(roi)
                    if count == 2:
                        mark(roi, x=75)
                yield t, roi

        monkeypatch.setattr(deaths.visual, "_crops_at", crops)
        (event,) = deaths.apply(route, SOURCE, dict(events=[banner]))
        assert event["position_basis"] == expected and event["anchored_frames"] == 0
        assert event["last_seen"] is None


@pytest.mark.parametrize("cut", [False, True])
def test_short_unknown_hud_transition_retains_both_clocks(cut):
    route = scene()
    for k in (8, 9):
        route["frames"][k]["players"][0]["life_state"] = "unknown"
    if cut:
        route["frames"][9]["view_valid"] = False
    hud_only = deepcopy(route)
    events = deaths.apply(hud_only, {}, {})
    if cut:
        assert events == []
    else:
        assert events[0]["hud_boundary"] == dict(
            last_alive_ms=700, first_dead_ms=1000, confirmed_ms=1200
        )
    for f in route["frames"][13:]:
        f["players"][0]["killfeed_video_ms"] = 1300
    feed = dict(
        events=[
            dict(
                player_uid="victim",
                video_ms=1300,
                readings=[
                    dict(color="red", video_ms=1300),
                    dict(color="red", video_ms=1550),
                ],
            )
        ]
    )
    (event,) = deaths.apply(route, {}, feed)
    assert event["video_ms"] == (1300 if cut else 1000)
    assert (
        event["killfeed_first_ms"] == 1300
        and event["identity_source"] == "named_opponent_killfeed"
    )


def test_killfeed_mask_cannot_supply_its_own_hud_witness():
    route = scene()
    banner = dict(
        player_uid="victim",
        video_ms=1000,
        readings=[dict(color="red", video_ms=1000), dict(color="red", video_ms=1300)],
    )
    for f in route["frames"][10:]:
        f["players"][0].update(
            killfeed_video_ms=1000,
            life_before_feed="alive",
            life_source="named_opponent_killfeed",
        )
    (event,) = deaths.apply(route, {}, dict(events=[banner]))
    assert event["hud_boundary"] is None and event["confirmed_ms"] == 1300
    for f in route["frames"][14:]:
        f["players"][0]["life_before_feed"] = "dead"
    (event,) = deaths.apply(route, {}, dict(events=[banner]))
    assert event["video_ms"] == 1000 and event["hud_boundary"]["first_dead_ms"] == 1400
