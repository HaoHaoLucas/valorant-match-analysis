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


@pytest.mark.parametrize(
    "boundary", ["unknown", "revived", "dead", "cut", "break", "displacement"]
)
def test_recent_minimap_observation_survives_only_missing_life_ids(boundary):
    frames = scene()["frames"]
    states = [f["players"][0] for f in frames]
    for state in states[:7]:
        state["life_segment_id"] = "first"
    for state in states[7:10]:
        state.update(life_state="unknown", life_segment_id=None)
    if boundary == "revived":
        states[9].update(life_state="alive", life_segment_id="second")
    elif boundary == "dead":
        states[8]["life_state"] = "dead"
    elif boundary == "cut":
        frames[8]["validity"] = dict(cut=True)
    elif boundary == "break":
        states[8]["break_before"] = True
    elif boundary == "displacement":
        states[8]["verified_displacement"] = {"evidence_id": "native-teleport"}
    reading = deaths._last_seen(frames, states, 10)
    if boundary == "unknown":
        assert reading == dict(video_ms=600, position=[48.0, 50.0], source="observed")
    else:
        assert reading is None


@pytest.mark.parametrize(
    "terminal_x,boundary,expected_x",
    [(90, "gap", 48), (52, "gap", 52), (90, "teleport", 90),
     (90, "registered_cut", 48), (90, "unregistered_cut", 90)],
)
def test_terminal_track_cannot_jump_from_named_living_portrait(
    terminal_x, boundary, expected_x
):
    frames = scene()["frames"]
    states = [f["players"][0] for f in frames]
    states[7].update(position=None, break_before=True)
    if boundary == "teleport":
        states[8]["verified_displacement"] = {"evidence_id": "native-teleport"}
    if boundary.endswith("_cut"):
        frames[7].update(
            view_valid=False,
            validity=dict(cut=True, layout_valid=True, registration_valid=boundary == "registered_cut"),
        )
    for state in states[8:10]:
        state.update(
            life_state="unknown",
            position=[terminal_x, 50],
            position_source="tracked",
            method="v2_track_assignment",
        )
    assert deaths._last_seen(frames, states, 10)["position"] == [expected_x, 50]


@pytest.mark.parametrize("valid_end", [True, False])
def test_final_frame_banner_requires_in_window_identity(monkeypatch, valid_end):
    from src.vod_enrichment import trajectory_route_killfeed as feed

    native = [
        dict(video_ms=t, view_valid=t < 1000 or valid_end) for t in (0, 975, 1000)
    ]

    def frames(path, start, end, fps):
        points = [0, 975] if fps == 4 else [1000, 1125, 1250]
        return ((t, t) for t in points)

    def read(t, image, roster, recognizer, samples):
        names = [] if t == 0 else ["victim"] if t < 1125 else ["victim", "outside"]
        return [dict(video_ms=t, player_uid=uid, color="red") for uid in names]

    monkeypatch.setattr(feed, "frames", frames)
    monkeypatch.setattr(feed, "_read_frame", read)
    events = feed._events(feed._scan_readings(native, "test", [], None))
    if valid_end:
        (event,) = events
        assert event["player_uid"] == "victim"
        assert [r["video_ms"] for r in event["readings"]] == [975, 1125]
    else:
        assert events == []


def test_highlight_label_can_appear_after_the_killfeed_name():
    from src.vod_enrichment import trajectory_route_killfeed as feed

    reads = [dict(video_ms=t, player_uid="victim", row=0, color="red") for t in
             (1000, 1250, 1500, 1750, 6000, 6250)]
    for row in reads[2:4]:
        row["replay_label_score"] = .95
    events = feed._events(reads)
    live, replays = feed._split_replay_banners(events, reads)
    assert [e["video_ms"] for e in live] == [6000]
    assert [r["video_ms"] for r in replays[0]["replay_label_readings"]] == [1500, 1750]
    del reads[2]["replay_label_score"]
    assert feed._split_replay_banners(events, reads) == (events, [])


@pytest.mark.parametrize("text,score,height,accepted", [
    ("REPLAY", .93, 60, True), ("REPLAY", .93, 17, False),
    ("REPLAY", .72, 60, False), ("Player", .99, 60, False)])
def test_only_large_replay_label_counts(text, score, height, accepted):
    from src.vod_enrichment import trajectory_route_killfeed as feed

    def recognize(crop, use_cls):
        assert crop.shape[:2] == (162, 499)
        box = [[0, 0], [120, 0], [120, height], [0, height]]
        return [(box, text, score)], None

    image = np.zeros((1080, 1920, 3), np.uint8)
    assert (feed._replay_label(image, recognize) is not None) == accepted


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
        b["search_from_ms"] == 1600
        and b["time_source"] == "hud_life_transition"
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


@pytest.mark.parametrize("count", [1, 2])
def test_killfeed_and_cross_color_cannot_locate_unnamed_portrait(monkeypatch, count):
    banner = dict(
        player_uid="victim",
        video_ms=1000,
        readings=[dict(color="red", video_ms=1000), dict(color="red", video_ms=1300)],
    )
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
    assert event["position_basis"] == "unknown" and event["anchored_frames"] == 0
    assert event["position"] is None and event["last_seen"] is None
    assert event["time_source"] == "named_opponent_killfeed"
    assert event["marker"] is None
    assert len(event["unattributed_marker_candidates"]) == count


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


@pytest.mark.parametrize(
    "kind",
    [
        "death",
        "walk",
        "return",
        "cut",
        "registered_cut",
        "delayed_cross",
        "delayed_cross_cut",
        "delayed_centered_cross",
        "early_transient_unbound_cross",
        "reappearing_old_cross",
        "missing_identity",
        "corroborated",
    ],
)
def test_native_portrait_transition_keeps_identity_and_cut_boundaries(
    monkeypatch, kind
):
    from src.vod_enrichment import trajectory_route_death_transitions as transitions

    route = scene()
    frames = []
    for t in range(0, 2401, 33):
        f = deepcopy(route["frames"][min(t // 100, 24)])
        f["video_ms"] = t
        if t < 1056:
            f["players"][0].update(
                life_state="alive", position=[48, 50], position_source="tracked"
            )
        for state in f["players"]:
            if kind == "missing_identity":
                state.update(position=None, position_source=None)
        if kind in ("cut", "registered_cut", "delayed_cross_cut") and t == 891:
            f["validity"] = {
                "cut": True,
                "layout_valid": True,
                "registration_valid": True,
            }
        frames.append(f)
    route["frames"] = frames
    event = dict(
        player_uid="victim",
        video_ms=1056,
        search_from_ms=0,
        dead_from_ms=1056,
        dead_through_ms=frames[-1]["video_ms"],
        location_source="unknown",
        last_seen=None,
        victim_color="red",
    )
    marker = dict(color="red", center_px=[76, 50], position=[76, 50])
    if kind == "corroborated":
        event.update(
            location_source="observed_death_marker", marker=marker, position=[76, 50]
        )
    if kind == "corroborated":
        event["last_seen"] = dict(video_ms=858, position=[74, 50])

    def crops(path, rect, times):
        for t in sorted(times):
            im = np.full((100, 100, 3), 70, np.uint8)
            if kind in ("registered_cut", "delayed_cross_cut"):
                cv2.rectangle(im, (15, 15), (85, 85), (180, 180, 180), 1)
            cross_ms = 1320 if kind.startswith("delayed") else 891
            if t >= cross_ms and (kind != "early_transient_unbound_cross" or t < 1056):
                mark(im, x=62 if kind.startswith("delayed_cross") else 50)
            if (
                (t < 891 and not (kind == "reappearing_old_cross" and 250 <= t <= 575))
                or kind == "walk"
                or (kind == "return" and t >= 1056)
            ):
                x = 50 if t < 891 else 58
                cv2.circle(im, (x, 50), 9, (70, 70, 230), -1)
                cv2.circle(im, (x, 50), 8, (210, 198, 190), 1)
                cv2.circle(im, (x - 2, 48), 3, (65, 85, 120), -1)
                cv2.line(im, (x - 3, 52), (x + 4, 54), (220, 220, 220), 2)
            if kind == "reappearing_old_cross" and 250 <= t <= 575:
                mark(im)
            yield t, im

    monkeypatch.setattr(deaths.visual, "_crops_at", crops)
    transitions.recover(route, SOURCE, [event], None)
    if kind in ("death", "registered_cut", "delayed_centered_cross"):
        if kind == "registered_cut":
            assert (
                event["transition"]["shot_boundary_ms"][0]
                < 891
                < event["transition"]["shot_boundary_ms"][1]
            )
        assert event["location_source"] == "observed_portrait_transition"
        assert event["position"] == pytest.approx([50, 50], abs=4)
        assert max(event["transition"]["portrait_witness_ms"]) < min(
            event["transition"]["absent_witness_ms"]
        )
    elif kind == "corroborated":
        assert event["location_source"] == "observed_death_marker"
        assert event["marker"] == marker and event["position"] == [76, 50]
    else:
        assert event["location_source"] == "unknown"


@pytest.mark.parametrize(
    "boundary,expected",
    [("none", "unknown"), ("stale", "last_seen_estimate"), ("gap", "last_seen_estimate"),
     ("return", "last_seen_estimate"), ("displacement", "last_seen_estimate")],
)
def test_departed_victim_still_alive_cannot_use_old_position(monkeypatch, boundary, expected):
    route = scene()
    event = dict(
        player_uid="victim", dead_from_ms=1000,
        position=[48, 50], location_source="last_seen_estimate",
    )
    departure = dict(unlinked_glyph=True, score=5, after_ms=650)
    monkeypatch.setattr(
        deaths.transitions, "_read_options", lambda *_: {id(event): [departure]}
    )
    if boundary != "stale":
        for i in (7, 9):
            route["frames"][i]["players"][0]["life_observed_at_ms"] = route["frames"][i]["video_ms"]
    if boundary == "return":
        route["frames"][8]["players"][0]["verified_life_return"] = "new-life"
    if boundary == "displacement":
        route["frames"][8]["players"][0]["verified_displacement"] = {"evidence_id": "teleport"}
    if boundary == "gap":
        route["frames"] = route["frames"][:8] + route["frames"][11:]
        route["frames"][8]["players"][0].update(life_state="alive", life_observed_at_ms=1100)
        event["dead_from_ms"] = 1200

    deaths.transitions.recover(route, SOURCE, [event], None)
    assert event["location_source"] == expected
    if expected == "unknown":
        assert event["position"] is None
        assert event["predeath_departure"]["living_hud_ms"] == [700, 900]
    else:
        assert event["position"] == [48, 50]


@pytest.mark.parametrize(
    "other_team,other_ms,marker_x,expected",
    [("b", 750, 53, "unknown"), ("a", 750, 53, "last_seen_estimate"),
     ("b", 1050, 53, "last_seen_estimate"), ("b", 750, 70, "last_seen_estimate")],
)
def test_last_seen_cannot_inherit_an_opposing_death_marker(other_team, other_ms, marker_x, expected):
    victim = dict(
        player_uid="victim", video_ms=1100, position=[50, 50],
        location_source="last_seen_estimate", last_seen=dict(video_ms=900, position=[50, 50]),
    )
    other = dict(
        player_uid="other", video_ms=other_ms, location_source="observed_death_marker",
        marker=dict(center_px=[marker_x, 50], first_seen_ms=980),
    )
    deaths._withhold_opposing_marker_overlap([victim, other], {"victim": "a", "other": other_team}, REG, 18)
    assert victim["location_source"] == expected
    if expected == "unknown":
        assert victim["position"] is None
        assert victim["opposing_marker_overlap"]["player_uid"] == "other"


@pytest.mark.parametrize(
    "kind", ["verified", "wrong_team", "ambiguous", "persistent", "cut", "claimed_by_transition", "new_life"]
)
def test_unattributed_marker_requires_a_named_native_portrait_that_disappears(kind):
    route = scene()
    frames = route["frames"]
    event = dict(
        player_uid="victim", round_uid="r", dead_from_ms=1000,
        search_from_ms=800 if kind == "new_life" else 0,
        location_source="unknown", predeath_departure={"after_ms": 500},
    )
    marker = dict(
        center_px=[72, 50], position=[72, 50], first_seen_ms=1000, confirmed_ms=1200,
    )
    observations = []
    for t in range(500, 1300, 100):
        hits = []
        if 600 <= t < 1000 or (kind == "persistent" and t == 1100):
            hits.append(dict(
                center_px=[72, 51], detection_id=f"native:{t}", detector_score=0.92,
                visual_team_uid="b" if kind == "wrong_team" else "a",
                visual_identity_scores={
                    "victim": 0.89 if t in (600, 700) else 0.40,
                    "peer": 0.83 if kind == "ambiguous" else 0.02,
                },
            ))
        observations.append(dict(
            round_uid="r", video_ms=t, view_valid=True, cut=kind == "cut" and t == 800,
            detections=hits,
        ))
    events, candidates = [event], [[marker]]
    if kind == "claimed_by_transition":
        events.append(dict(
            player_uid="peer", location_source="observed_portrait_transition",
            transition=dict(glyph_witness_ms=[1010, 1100], glyph_center_px=[73, 50]),
        ))
        candidates.append([])
    deaths._bind_native_reappearance(events, candidates, frames, observations, {"victim": "a"}, 18)
    if kind == "verified":
        assert event["location_source"] == "observed_death_marker"
        assert event["position"] == [72, 50]
        assert event["native_marker_identity"]["absent_witness_ms"] == [1000, 1100, 1200]
    else:
        assert event["location_source"] == "unknown"


def test_marker_transition_collision_demotes_both_events_in_any_order():
    from src.vod_enrichment import trajectory_route_death_transitions as transitions

    marker = dict(
        player_uid="first",
        video_ms=400,
        marker=dict(color="red", center_px=[30, 22]),
        location_source="observed_death_marker",
    )
    change = dict(
        player_uid="second",
        video_ms=500,
        transition=dict(color="red", center_px=[32, 22], before_ms=430),
        location_source="observed_portrait_transition",
    )
    for original in [[marker, change], [change, marker]]:
        events = deepcopy(original)
        transitions.resolve_shared_claims(events, 18, {"first": "a", "second": "a"})
        assert all(e["location_source"] == "shared_death_area" for e in events)
        assert events[0]["shared_with"] == [events[1]["player_uid"]]
        assert events[1]["shared_with"] == [events[0]["player_uid"]]


@pytest.mark.parametrize("observed_peer", [True, False])
def test_uncertain_area_uses_local_marks_and_a_visually_located_teammate(
    observed_peer,
):
    route = scene()
    f = route["frames"][9]
    f["players"][0].update(
        identity_status="ambiguous", identity_candidates=["victim", "peer"]
    )
    if not observed_peer:
        f["players"][1]["position_source"] = "prior_only"
    event = dict(
        player_uid="victim",
        dead_from_ms=1000,
        location_source="unknown",
        victim_color="red",
        position=None,
    )
    markers = [
        dict(color="red", center_px=[x, 50], position=[x, 50]) for x in (47, 56, 95)
    ]
    teams = {"victim": "a", "peer": "a"}
    deaths._occluded_area(event, markers, dict(frames=[f]), [900], teams, REG, 18)
    if observed_peer:
        assert event["location_source"] == "occluded_marker_area"
        assert event["area_markers"] == markers[:2] and event["nearby_players"] == [
            "peer"
        ]
        assert (
            event["position"] == [51.5, 50] and event["estimate_radius_percent"] >= 13.5
        )
        event.update(location_source="unknown", position=None)
        deaths._occluded_area(
            event, [markers[0], markers[2]], dict(frames=[f]), [900], teams, REG, 18
        )
        assert event["location_source"] == "occluded_marker_area" and event[
            "area_markers"
        ] == [markers[0]]
    else:
        assert event["location_source"] == "unknown" and event["position"] is None


def test_distant_unique_cross_cannot_override_a_recent_uncertain_minimap_track(
    monkeypatch,
):
    route = scene()
    for f in route["frames"]:
        state = f["players"][0]
        if state["life_state"] != "dead":
            state.update(identity_status="ambiguous", position_source="prior_only")
        else:
            state["killfeed_video_ms"] = 1000
    marker = dict(color="red", center_px=[90, 90], position=[90, 90])
    monkeypatch.setattr(deaths.visual, "_crops_at", lambda *args: [])
    monkeypatch.setattr(deaths, "_new_markers", lambda *args: [marker])
    monkeypatch.setattr(deaths.transitions, "recover", lambda *args: None)
    (event,) = deaths.apply(
        route,
        SOURCE,
        dict(
            events=[
                dict(
                    player_uid="victim",
                    video_ms=1000,
                    readings=[dict(color="red", video_ms=1000)],
                )
            ]
        ),
    )
    assert event["victim_color"] == "red"
    assert event["position"] is None and event["location_source"] == "unknown"


@pytest.mark.parametrize(
    "condition", ["revealed", "old", "cut", "second_death", "no_early_signal"]
)
def test_late_exposure_requires_the_same_early_glyph(monkeypatch, condition):
    times = list(range(0, 8100, 50))
    frames = [dict(view_valid=True) for _ in times]
    if condition == "cut":
        frames[50]["validity"] = {"cut": True}
    event = dict(
        search_from_ms=0,
        player_uid="u",
        video_ms=1500,
        dead_through_ms=7600,
        last_seen=dict(position=[50, 50]),
        victim_color="red",
        location_source="last_seen_estimate",
        position=[50, 50],
    )
    events = [event]
    if condition == "second_death":
        events.append(dict(player_uid="v", video_ms=2400))

    def crops(path, rect, requested):
        for t in sorted(requested):
            im = np.zeros((100, 100, 3), np.uint8)
            offset = t - 1500
            if (
                (condition == "old" and offset < -400)
                or (condition != "no_early_signal" and 400 <= offset < 600)
                or offset >= 2200
            ):
                mark(im)
            yield t, im

    monkeypatch.setattr(deaths.visual, "_crops_at", crops)
    deaths._revealed_cross(event, events, {"u": "a", "v": "a"}, frames, times, SOURCE)
    if condition == "revealed":
        assert event["marker"]["first_seen_ms"] < 2500 < event["marker"]["confirmed_ms"]
        assert len(event["marker"]["late_witness_ms"]) >= 3
    else:
        assert event["location_source"] == "last_seen_estimate"


def test_visual_evidence_after_revival_cannot_locate_an_earlier_death(monkeypatch):
    route = scene()
    for f in route["frames"][13:]:
        f["players"][0].update(life_state="alive", position=[48, 50])
    requested = set()

    def crops(path, rect, times):
        for t in sorted(times):
            requested.add(t)
            roi = np.full((100, 100, 3), 70, np.uint8)
            if t >= 1300:
                mark(roi)
            yield t, roi

    monkeypatch.setattr(deaths.visual, "_crops_at", crops)
    (event,) = deaths.apply(route, SOURCE, {})
    assert event["location_source"] == "last_seen_estimate"
    assert max(requested) <= event["dead_through_ms"] == 1200


def test_confirmation_records_first_witness_meeting_persistence_threshold():
    times = [0, 300, 1000, 1100, 1200]
    readings = {t: [("red", 50, 50, 0.9)] for t in times if t >= 1000}
    event = dict(video_ms=1000, victim_color="red")
    (marker,) = deaths._new_markers(event, times, readings, REG, 18)
    assert marker["confirmed_ms"] == 1200


def test_late_cross_and_earlier_portrait_are_reconciled_before_anchoring(monkeypatch):
    route = scene()
    for frame in route["frames"][12:]:
        frame["players"][1].update(life_state="dead", position=None)
    monkeypatch.setattr(deaths.visual, "_crops_at", lambda *args: ())

    def read_transition(routes, source, events, surface):
        events[0].update(
            location_source="observed_portrait_transition",
            transition=dict(color="red", center_px=[50, 50], before_ms=900),
            position=[50, 50],
        )

    def reveal(event, *args):
        if event["player_uid"] == "peer":
            event.update(
                location_source="observed_death_marker",
                marker=dict(color="red", center_px=[50, 50], late_witness_ms=[2400]),
                position=[50, 50],
            )

    monkeypatch.setattr(deaths.transitions, "recover", read_transition)
    monkeypatch.setattr(deaths, "_revealed_cross", reveal)
    first, second = deaths.apply(route, SOURCE, {})
    assert [first["shared_with"], second["shared_with"]] == [["peer"], ["victim"]]
    for event in (first, second):
        assert event["location_source"] == "shared_death_area"
        assert event["anchored_frames"] == event["resolved_survivor_frames"] == 0


def terminal_event():
    return dict(
        player_uid="victim",
        round_uid="r",
        dead_from_ms=1000,
        search_from_ms=0,
        location_source="observed_portrait_transition",
        position=[52.0, 50.0],
        marker_radius_percent=1.2,
        transition={"before_ms": 900},
    )


def select_terminal(routes, event, surface=None):
    times = [f["video_ms"] for f in routes["frames"]]
    return deaths._anchor(routes, times, event, surface)


def test_death_selects_reachable_waypoint_before_portrait_disappears():
    routes = scene()
    original = deepcopy(routes)
    players = [f["players"][0] for f in routes["frames"]]
    players[7]["position"] = [49.2, 50.6]
    players[8].update(
        position=[75, 50],
        identity_status="ambiguous",
        identity_candidates=["victim", "peer"],
    )
    event = terminal_event()
    assert select_terminal(routes, event) == 3
    assert players[7]["position"] == [49.2, 50.6]
    assert players[8]["position"] == pytest.approx([50.6, 50.3])
    assert players[8]["identity_candidates"] == ["victim", "peer"]
    assert players[8]["identity_status"] == "ambiguous"
    assert players[8]["position_source"] == "interpolated"
    assert [s["video_ms"] for s in players[8]["support"]] == [600, 900]
    assert players[9]["position"] == event["position"]
    assert routes["frames"][:7] == original["frames"][:7]
    assert routes["frames"][10:] == original["frames"][10:]
    assert [f["players"][1] for f in routes["frames"]] == [
        f["players"][1] for f in original["frames"]
    ]
    selected = deepcopy(routes)
    assert select_terminal(routes, event) == 0
    assert routes == selected


@pytest.mark.parametrize("wrong", [True, False])
def test_uncertain_one_sided_flow_requires_two_corroborating_ends(wrong):
    routes = scene()
    players = [f["players"][0] for f in routes["frames"]]
    players[7].update(
        position=[72, 50] if wrong else [49, 50],
        position_source="tracked",
        method="one_sided_native_flow",
        identity_status="ambiguous",
    )
    flow = deepcopy(players[7])
    players[8]["position"] = None
    assert select_terminal(routes, terminal_event()) > 0
    if wrong:
        assert players[7]["position_source"] == "interpolated"
        assert players[7]["identity_status"] == "ambiguous"
    else:
        assert players[7] == flow
        assert players[8]["support"][1]["identity_status"] == "ambiguous"
    assert players[9]["position"] == [52, 50]


@pytest.mark.parametrize(
    "boundary",
    [
        "shared_death_area",
        "occluded_marker_area",
        "last_seen_estimate",
        "unknown",
        "unregistered_cut",
        "unattested_cut",
        "group",
        "ambiguous_portrait",
        "two_sided",
        "excluded_identity",
        "new_life",
        "displacement",
        "gap",
        "wall",
        "unreachable",
        "plausible",
    ],
)
def test_terminal_selection_abstains_without_compatible_individual_evidence(boundary):
    routes = scene()
    frames = routes["frames"]
    players = [f["players"][0] for f in frames]
    event = terminal_event()
    players[8]["position"] = None
    surface = None
    if boundary in (
        "shared_death_area",
        "occluded_marker_area",
        "last_seen_estimate",
        "unknown",
    ):
        event["location_source"] = boundary
    elif boundary in ("unregistered_cut", "unattested_cut"):
        frames[7]["validity"] = dict(
            cut=True, registration_valid=boundary == "unattested_cut", layout_valid=True
        )
        if boundary == "unregistered_cut":
            event["transition"]["shot_boundary_ms"] = [600, 800]
    elif boundary in ("group", "ambiguous_portrait", "two_sided", "excluded_identity"):
        players[7].update(
            identity_status="ambiguous",
            position_source={
                "group": "group_shared",
                "ambiguous_portrait": "observed",
                "two_sided": "tracked",
                "excluded_identity": "tracked",
            }[boundary],
            method="one_sided_native_flow"
            if boundary == "excluded_identity"
            else "bidirectional_native_flow",
            identity_candidates=["peer"],
        )
    elif boundary == "new_life":
        players[7]["life_segment_id"] = "before"
        players[8]["life_segment_id"] = "after"
    elif boundary == "displacement":
        players[8]["verified_displacement"] = True
    elif boundary == "gap":
        for f in frames[8:]:
            f["video_ms"] += 500
        event["dead_from_ms"] += 500
    elif boundary == "wall":

        class Wall:
            def distance_at(self, xy):
                return 2 if 50 < xy[0] < 51 else 0

        surface = Wall()
    elif boundary == "unreachable":
        event["position"] = [80, 50]
    elif boundary == "plausible":
        for j in (7, 8, 9):
            players[j]["position"] = [48 + (j - 6) * 1.3, 50]
    old = deepcopy(routes)
    assert select_terminal(routes, event, surface) == 0
    assert routes == old


def test_registered_shot_preserves_cut_and_hud_uncertainty():
    routes = scene()
    frames = routes["frames"]
    frames[7]["validity"] = dict(cut=True, registration_valid=True, layout_valid=True)
    original_cut = deepcopy(frames[7])
    event = terminal_event()
    event["transition"]["shot_boundary_ms"] = [600, 800]
    player = frames[8]["players"][0]
    player.update(
        position=None,
        life_state="unknown",
        identity_status="ambiguous",
        break_before=True,
        life_segment_id=None,
        identity_candidates=["victim", "peer"],
    )
    assert select_terminal(routes, event) == 2
    assert frames[7] == original_cut
    assert player["position"] is not None
    assert player["conditional_alive"] and player["break_before"]
    assert player["life_state"] == "unknown"
    assert player["identity_status"] == "ambiguous"


def test_localized_unknown_keeps_unassigned_identity():
    routes = scene()
    player = routes["frames"][8]["players"][0]
    player.update(position=None, position_source=None, identity_status="unassigned")
    assert select_terminal(routes, terminal_event()) > 0
    assert player["position"] is not None
    assert player["position_source"] == "interpolated"
    assert player["identity_status"] == "unassigned"


def test_corroborated_flow_preserves_already_consistent_suffix():
    routes = scene()
    players = [f["players"][0] for f in routes["frames"]]
    players[7]["position"] = None
    players[8].update(
        position=[51, 50],
        position_source="tracked",
        method="one_sided_native_flow",
        identity_status="ambiguous",
    )
    players[9]["position"] = [52, 50]
    original = deepcopy(routes)
    assert select_terminal(routes, terminal_event()) == 0
    assert routes == original


@pytest.mark.parametrize("hud_first", [False, True])
def test_episode_records_visual_banner_onset_and_later_ocr_separately(hud_first):
    route = scene()
    onset = 1200 if hud_first else 900
    for f in route["frames"]:
        state = f["players"][0]
        if f["video_ms"] >= onset:
            state.update(
                killfeed_video_ms=onset,
                life_before_feed=state["life_state"],
                life_state="dead",
                life_source="named_opponent_killfeed",
            )
    banner = dict(
        player_uid="victim",
        video_ms=onset,
        banner_onset=dict(first_named_ms=1500),
        readings=[dict(color="red", video_ms=1500), dict(color="red", video_ms=1750)],
    )
    (e,) = deaths._episodes(route, dict(events=[banner]))
    assert e["time_source"] == (
        "hud_life_transition" if hud_first else "named_opponent_killfeed"
    )
    assert e["video_ms"] == (1000 if hud_first else onset)
    assert e["killfeed_first_ms"] == onset
    assert e["killfeed_first_named_ms"] == 1500
    if not hud_first:
        assert e["confirmed_ms"] == 1750


@pytest.mark.parametrize(
    "case",
    [
        "distinct",
        "same_face",
        "no_second_name",
        "reused_id",
        "missing_frame",
        "cut",
        "simultaneous",
    ],
)
def test_shared_portraits_need_ordered_distinct_named_observations(monkeypatch, case):
    from src.vod_enrichment import trajectory_route_death_transitions as tr

    times = list(range(0, 1500, 50))
    centers = [[49, 50], [53, 50]]
    rng = np.random.default_rng(397)
    portraits = [rng.integers(20, 220, (13, 13, 3), dtype=np.uint8) for _ in centers]
    if case == "same_face":
        portraits[1] = portraits[0]
    events = []
    options = {}
    images = {}
    frames = []
    for i, (uid, other, before, banner) in enumerate(
        [("a", "b", 500, 650), ("b", "a", 1050, 1200)]
    ):
        tm = before - 100
        event = dict(
            player_uid=uid,
            shared_with=[other],
            video_ms=banner,
            killfeed_first_ms=banner,
            search_from_ms=0,
            last_seen=dict(position=centers[i], video_ms=tm),
            marker=dict(color="red", center_px=[50, 50]),
            position=[50, 50],
            location_source="shared_death_area",
        )
        if case == "simultaneous" and i:
            event["killfeed_first_ms"] = 650
        events.append(event)
        options[id(event)] = [
            dict(
                before_ms=before,
                after_ms=before + 50,
                center_px=centers[i],
                position=centers[i],
                score=10,
                color="red",
            )
        ]
        x, y = centers[i]
        for t in (tm, before):
            im = np.zeros((100, 100, 3), np.uint8)
            im[y - 6 : y + 7, x - 6 : x + 7] = portraits[i]
            if case != "missing_frame" or t != 1050:
                images[t] = im
    for t in times:
        ps = [
            dict(
                player_uid=u,
                life_state="alive",
                position=c,
                position_source="interpolated",
                identity_status="assigned",
                observation_ids=[],
            )
            for u, c in zip("ab", centers)
        ]
        if t in (400, 950):
            index = int(t == 950)
            if not (index and case == "no_second_name"):
                ps[index].update(
                    position_source="observed", observation_ids=[f"obs-{t}"]
                )
            if case == "reused_id":
                ps[1 - index]["observation_ids"] = ps[index]["observation_ids"].copy()
        frames.append(
            dict(
                video_ms=t,
                view_valid=True,
                validity=dict(cut=case == "cut" and t == 1000),
                players=ps,
            )
        )
    monkeypatch.setattr(tr, "_read_options", lambda *args: options)
    monkeypatch.setattr(
        tr.visual,
        "_crops_at",
        lambda path, rect, ts: ((t, images[t]) for t in ts if t in images),
    )
    tr.recover_shared_portraits(
        dict(frames=frames), SOURCE, events, None, dict.fromkeys("ab", "team")
    )
    if case == "distinct":
        for i, e in enumerate(events):
            assert (
                e["location_source"] == "observed_portrait_transition"
                and e["position"] == centers[i]
            )
            assert e["prior_shared_claim"]["position"] == [50, 50]
            assert e["transition"]["named_witness"]["observation_ids"] == [
                f"obs-{[400, 950][i]}"
            ]
    else:
        assert all(
            e["location_source"] == "shared_death_area" and e["position"] == [50, 50]
            for e in events
        )
