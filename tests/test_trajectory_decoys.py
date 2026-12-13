"""Competing portraits must never be suppressed on a charge drop alone."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_decoys as decoys


def _hud(t, charge):
    slot = dict(
        player_uid="x",
        identity_status="assigned",
        raw=dict(abilities={"ability_1": dict(charges=charge)}),
    )
    return dict(video_ms=t, hud_life=dict(slots=[slot]))


def _det(i, side):
    return dict(
        detection_id=f"{side}{i}",
        visual_team_uid="A",
        center_plot=[25 + 20 * side, 40],
        center_px=[50 + 60 * side, 80],
        visual_identity_scores={"x": 0.94, "y": 0.02},
        identity_scores={"x": 0.9, "y": 0.04},
        detector_score=0.96,
    )


def dual():
    roster = [
        dict(player_uid="x", team_uid="A", agent="yoru"),
        dict(player_uid="y", team_uid="A", agent="sage"),
    ]
    frames = []
    observations = []
    for i in range(68):
        t = i * 50
        rows = (
            [_det(i, 0)]
            if i < 20
            else [_det(i, 0), _det(i, 1)]
            if i <= 45
            else [_det(i, 1)]
            if i <= 50
            else []
        )
        obs = dict(
            video_ms=t,
            view_valid=True,
            round_uid="r",
            detections=rows,
            roi_px=[0, 0, 200, 200],
        )
        observations.append(obs)
        actor = dict(
            player_uid="x",
            method="v2_track_assignment",
            position=[25, 40],
            identity_status="assigned",
            observation_ids=[f"0{i}"] if i <= 45 else [],
            position_source="observed",
            life_state="alive",
            life_segment_id=1,
        )
        peer = dict(actor, player_uid="y", position=[20, 30], observation_ids=[])
        frames.append(
            dict(round_uid="r", video_ms=t, view_valid=True, players=[actor, peer])
        )
    raw = dict(
        roster=roster,
        asset_id="video",
        map_uid="map",
        coordinate_space="plot_percent",
        frames=deepcopy(frames),
        observations=observations,
        provenance={"media_sha256": "media"},
        route_hud=[_hud(50, 1), _hud(350, 1), _hud(700, 0), _hud(900, 0)],
        avatar_diameter_px=18,
    )
    route = dict(
        frames=frames,
        roster=roster,
        asset_id="video",
        map_uid="map",
        coordinate_space="plot_percent",
        provenance=dict(upstream=raw["provenance"]),
        death_events=[
            dict(
                player_uid="x",
                video_ms=2550,
                dead_from_ms=2560,
                position=[25, 40],
                position_basis="portrait",
                location_source="observed_portrait_transition",
                transition=dict(
                    color="red",
                    before_ms=2250,
                    after_ms=2300,
                    glyph_growth=4,
                    glyph_center_px=[59, 80],
                    center_px=[50, 80],
                ),
            )
        ],
    )
    source = dict(
        media_path="video",
        media_sha256="media",
        avatar_diameter_px=18,
        registration={
            "rect": [0, 0, 200, 200],
            "homography": [[1 / 3, 0, 25 / 3], [0, 0.5, 0], [0, 0, 1]],
        },
    )
    return raw, route, source


def _pictures(ticks, own=False):
    for t in ticks:
        image = np.zeros((200, 200, 3), np.uint8)
        if 1000 <= t <= 2250:
            cv2.circle(image, (50 if own else 110, 80), 9, (5, 200, 235), 2)
        yield t, image


def _glyph(image, diameter, color):
    out = np.zeros(image.shape[:2])
    out[80, 110] = 42
    return (out,)


def test_confirmed_competing_portrait_suppresses_one_identity_without_changing_life(
    monkeypatch,
):
    raw, route, source = dual()
    monkeypatch.setattr(decoys, "_crops_at", lambda p, rect, times: _pictures(times))
    monkeypatch.setattr(decoys, "_features", _glyph)
    before = deepcopy(raw)
    reports = decoys.review_decoys(raw, route, source)
    assert len(reports) == 1
    assert raw == before
    assert reports[0]["kind"] == "selection_and_death_conflict"
    assert reports[0]["dual_ticks"] == 26
    decoys.suppress_decoys(raw["observations"], reports)
    for i, (o, prev) in enumerate(zip(raw["observations"], before["observations"])):
        if 20 <= i <= 45:
            x, y = o["detections"]
            assert y == prev["detections"][1]
            assert x["identity_scores"] == {"y": 0.04}
            assert x["visual_identity_scores"] == {"y": 0.02}
            assert x["suppressed_uids"] == ["x"]
        else:
            assert o == prev
    assert raw["frames"] == before["frames"]
    events = route["death_events"]
    assert decoys.withhold_conflicting_locations(events, reports) == 1
    assert events[0]["position"] is None and events[0]["transition"] is None
    assert events[0]["decoy_conflict"]["position"] == [25, 40]
    assert events[0]["dead_from_ms"] == 2560
    assert events[0]["video_ms"] == 2550
    assert decoys.withhold_conflicting_locations(events, reports) == 0


@pytest.mark.parametrize(
    "case",
    [
        "wrong_agent",
        "no_hud",
        "one_reading",
        "other_scope",
        "unknown_scale",
        "cut",
        "movement",
        "life",
        "respawn",
        "conflict",
        "shared",
        "first_claimed",
        "last_claimed",
        "strong_rival",
        "named",
        "third",
        "unstable_order",
        "original_persists",
        "bad_source",
        "selected_original",
        "no_witness",
        "strong_cross",
        "central_cross",
        "poor_cross",
        "no_death",
        "no_survivor",
        "suppressed",
    ],
)
def test_no_decoy_decision_when_evidence_conflicts(case, monkeypatch):
    raw, route, src = dual()
    p = route["frames"][33]["players"][0]
    tick = raw["observations"][33]
    event = route["death_events"][0]
    if case == "wrong_agent":
        raw["roster"][0]["agent"] = "other"
    elif case == "no_hud":
        raw["route_hud"] = []
    elif case == "one_reading":
        raw["route_hud"].pop()
    elif case == "other_scope":
        raw["minimap_team_uid"] = "A"
    elif case == "unknown_scale":
        raw["avatar_diameter_px"] = 22
    elif case == "cut":
        tick["cut"] = True
    elif case == "movement":
        p["verified_displacement"] = True
    elif case == "life":
        p["life_state"] = "dead"
    elif case == "respawn":
        p["life_segment_id"] = 3
    elif case == "conflict":
        p["identity_conflict"] = True
    elif case == "shared":
        route["frames"][33]["players"][1]["observation_ids"] = ["033"]
    elif case in ("first_claimed", "last_claimed"):
        i = 20 if case == "first_claimed" else 45
        route["frames"][i]["players"][1]["observation_ids"] = [f"1{i}"]
    elif case == "strong_rival":
        for o in raw["observations"]:
            for d in o["detections"]:
                d["visual_identity_scores"]["y"] = 0.87
    elif case == "named":
        tick["detections"][0]["named_pov_evidence"] = {"player_uid": "x"}
    elif case == "third":
        tick["detections"].append(_det(33, 2))
    elif case == "unstable_order":
        p["observation_ids"] = ["133"]
    elif case == "original_persists":
        raw["observations"][58]["detections"].append(_det(58, 0))
    elif case == "bad_source":
        src["media_sha256"] = "other"
        with pytest.raises(ValueError, match="capture"):
            decoys.review_decoys(raw, route, src)
        return
    elif case == "strong_cross":
        event["transition"]["glyph_growth"] = 70
    elif case == "central_cross":
        event["transition"]["glyph_center_px"] = [50, 80]
    elif case == "no_death":
        route["death_events"] = []
    elif case == "no_survivor":
        for o in raw["observations"][46:]:
            o["detections"] = []
    elif case == "suppressed":
        for o in raw["observations"]:
            for d in o["detections"]:
                d["suppressed_uids"] = ["x"]
    monkeypatch.setattr(
        decoys,
        "_crops_at",
        lambda p, rect, ts: (
            ((t, np.zeros((200, 200, 3), np.uint8)) for t in ts)
            if case == "no_witness"
            else _pictures(ts, case == "selected_original")
        ),
    )
    monkeypatch.setattr(
        decoys,
        "_features",
        lambda im, diam, c: (
            _glyph(im, diam, c) if case != "poor_cross" else (np.zeros((200, 200)),)
        ),
    )
    old = deepcopy(raw), deepcopy(route)
    assert not decoys.review_decoys(raw, route, src)
    assert old == (raw, route)


def test_partial_portrait_requires_agreeing_bands_and_a_center():
    rng = np.random.default_rng(7)
    icon = rng.integers(0, 256, (17, 17, 3), dtype=np.uint8)
    tile = np.zeros((37, 37, 3), np.uint8)
    tile[10:27, 10:27] = icon
    result = decoys._partial_match(tile, icon, 10, 20, [28, 38], [[29, 39]])
    assert result is not None and result[1] == [28, 38]
    assert decoys._partial_match(tile, icon, 10, 20, [28, 38], []) is None
    assert decoys._partial_match(tile, icon, 10, 20, [10, 8], [[29, 39]]) is None
    assert (
        decoys._partial_match(tile, np.zeros_like(icon), 10, 20, [28, 38], [[29, 39]])
        is None
    )
    assert decoys._partial_match(tile[:11], icon, 10, 20, [28, 38], [[29, 39]]) is None


def test_confirmed_survivor_is_never_suppressed_after_the_fork(monkeypatch):
    raw, route, src = dual()
    monkeypatch.setattr(decoys, "_crops_at", lambda p, rect, times: _pictures(times))
    monkeypatch.setattr(decoys, "_features", _glyph)
    # Leave three independent survivor readings before tracking it again.
    for i in (49, 50):
        route["frames"][i]["players"][0].update(
            observation_ids=[f"1{i}"], position=[45, 40]
        )
    reports = decoys.review_decoys(raw, route, src)
    assert len(reports) == 1
    assert set(reports[0]["suppressed_ids"]) == {f"0{i}" for i in range(20, 46)}


def _single_track():
    raw = dict(
        roster=[dict(player_uid="x", team_uid="A", agent="yoru")],
        frames=[],
        observations=[],
        coordinate_space="plot_percent",
        avatar_diameter_px=18,
    )
    for i in range(16):
        t = 100 * i
        row = dict(player_uid="x", life_state="alive", life_segment_id=1)
        raw["frames"].append(
            dict(video_ms=t, round_uid="r", view_valid=True, players=[row])
        )
        d = dict(
            _det(i, 0), visual_identity_scores={"x": 0.99}, identity_scores={"x": 0.99}
        )
        raw["observations"].append(dict(video_ms=t, view_valid=True, detections=[d]))
    return raw


def test_no_reconfirmation_of_rejected_portraits(monkeypatch):
    from src.vod_enrichment import trajectory_v2_evidence as evidence
    from src.vod_enrichment.trajectory_v2 import recover

    raw = _single_track()
    blocked = [f"0{i}" for i in range(16)]
    reports = [dict(uid="x", suppressed_ids=blocked)]
    decoys.suppress_decoys(raw["observations"], reports)
    route = recover(raw, scoring="weighted_sum")
    match = dict(
        similarity=0.99,
        identity_margin=0.5,
        location_margin=0.5,
        position=[25, 40],
        center_px=[50, 80],
        exemplar=0,
    )
    bank = dict(
        exemplars=[dict(support=["clean1", "clean2"])],
        frames=[dict(video_ms=t, matches={"x": match}) for t in range(0, 1600, 200)],
    )
    monkeypatch.setattr(evidence.appearance, "search", lambda *args, **kwargs: bank)
    stats = evidence.supplement(
        raw,
        route,
        {"avatar_diameter_px": 18},
        None,
        lookback=True,
        excluded_seeds=set(blocked),
    )
    assert stats["target_ticks"] > 0
    assert stats["lookback_confirmed"] == stats["lookback_added"] == 0
    assert all(
        "native_portrait_evidence" not in o["detections"][0]
        for o in raw["observations"]
    )
    event = dict(
        round_uid="r",
        player_uid="x",
        location_source="observed_portrait_transition",
        transition=dict(
            before_ms=200,
            after_ms=300,
            glyph_witness_ms=400,
            center_px=[50, 80],
            position=[25, 40],
        ),
    )
    assert evidence.death_observations(raw, [event], 18) == 0


@pytest.mark.parametrize("pure", [False, True])
def test_v2_cannot_recover_rejected_identity_from_neighbors_or_stale_votes(pure):
    from src.vod_enrichment.trajectory_v2 import recover, prepare

    raw = _single_track()
    blocked = [f"0{i}" for i in range(3, 9)]
    decoys.suppress_decoys(raw["observations"], [dict(uid="x", suppressed_ids=blocked)])
    for key in ("identity_scores", "visual_identity_scores"):
        raw["observations"][5]["detections"][0][key]["x"] = 0.99
    batches = prepare(raw, pure_scores=pure)[5]
    assert all(
        "x" not in s.eligible_uids and "x" not in s.scores
        for i, rows in batches
        if 3 <= i < 9
        for s in rows
    )
    route = recover(raw, scoring="weighted_sum")
    for i, f in enumerate(route["frames"]):
        actor = f["players"][0]
        if 3 <= i < 9:
            assert not set(actor["observation_ids"]) & set(blocked)
            assert actor["position_source"] not in ("observed", "tracked")
        else:
            assert actor["observation_ids"] == [f"0{i}"]


def test_only_ambiguous_bracket_interior_can_join_the_rejected_branch():
    seen = [(t, _det(i, 0), _det(i, 1), True) for i, t in enumerate((100, 300))]
    ticks = [100, 300]
    assert decoys._on_incumbent(seen, ticks, 200, _det(10, 0))
    assert not decoys._on_incumbent(seen, ticks, 100, _det(10, 0))
    assert not decoys._on_incumbent(seen, ticks, 350, _det(10, 0))
    assert not decoys._on_incumbent(seen, ticks, 200, _det(10, 1))
    assert not decoys._on_incumbent(
        seen, ticks, 200, dict(_det(10, 0), center_plot=[35, 40])
    )


def test_one_native_cut_between_detector_ticks_stops_survivor_evidence(monkeypatch):
    raw, route, src = dual()
    for timeline in (raw, route):
        frame = deepcopy(timeline["frames"][46])
        frame.update(video_ms=2325, view_valid=False, validity=dict(cut=True))
        timeline["frames"].insert(47, frame)
    monkeypatch.setattr(decoys, "_crops_at", lambda p, rect, times: _pictures(times))
    monkeypatch.setattr(decoys, "_features", _glyph)
    assert not decoys.review_decoys(raw, route, src)


def test_reappearance_needs_a_second_stable_run_near_a_friendly_center():
    icon = np.repeat(
        np.random.default_rng(513).integers(20, 190, (17, 17, 1), dtype=np.uint8),
        3,
        axis=2,
    )
    images = {}
    obs = {}
    for t in (1000, 1070, 1140):
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        img[36:53, 32:49] = icon
        images[t] = img
        obs[t] = dict(
            detections=[
                dict(center_px=[41, 45], visual_team_uid="A", detector_score=0.95)
            ]
        )
    last = (400, 0.95, [40, 30], 0)
    assert len(decoys._reappearance(obs, images, "A", icon, last)) == 3
    assert not decoys._reappearance(obs, images, "B", icon, last)
    assert not decoys._reappearance(obs, images, "A", icon, (400, 0.95, [40, 44], 0))
    obs[1070]["detections"][0]["detector_score"] = 0.2
    assert not decoys._reappearance(obs, images, "A", icon, last)


def test_suppression_splits_team_fill_and_respects_existing_pov():
    from src.vod_enrichment.trajectory_v2_team_groups import _evidence
    from src.vod_enrichment.trajectory_v2 import detection_eligibility

    o = dict(detections=[dict(_det(10, 0), suppressed_uids=["x"]), _det(10, 1)])
    teams = {"x": "A", "y": "A"}
    frame = dict(
        players=[
            dict(player_uid=uid, life_state="alive", position_source=None)
            for uid in teams
        ]
    )
    assert _evidence(frame, o, teams)[1]["A"][0][0]["pov_uids"] == {"y"}
    o.update(pov_nameplate={"player_uid": "x"})
    o["detections"][0].update(named_pov_evidence={"player_uid": "x"})
    assert detection_eligibility(o, teams) == {"010": set(), "110": {"y"}}
    o["detections"][0]["suppressed_uids"] = ["unknown"]
    with pytest.raises(ValueError):
        detection_eligibility(o, teams)


@pytest.mark.parametrize(
    "variant",
    [
        "early_cut",
        "early_return",
        "later_return",
        "later_displacement",
        "missing_transition",
        "wrong_center",
        "wrong_position",
        "unregistered",
        "second_charge",
        "one_box_selected",
        "one_box_protected",
        "interrupted_pair",
    ],
)
def test_no_evidence_transfer_across_a_conflict(monkeypatch, variant):
    raw, route, source = dual()
    death = route["death_events"][0]
    if variant == "early_cut":
        raw["frames"][19]["cut"] = True
    elif variant == "early_return":
        route["frames"][19]["players"][0]["verified_life_return"] = True
    elif variant == "later_return":
        route["frames"][46]["players"][0]["verified_life_return"] = True
    elif variant == "later_displacement":
        route["frames"][46]["players"][0]["verified_displacement"] = True
    elif variant == "missing_transition":
        del death["transition"]["before_ms"]
    elif variant == "wrong_center":
        death["transition"].update(center_px=[110, 80], glyph_center_px=[119, 80])
    elif variant == "wrong_position":
        death["position"] = [45, 40]
    elif variant == "unregistered":
        raw["observations"][30]["detections"][1]["center_px"] = [100, 80]
    elif variant == "second_charge":
        raw["route_hud"].extend(
            _hud(t, v) for t, v in [(1000, 1), (1150, 1), (1650, 0), (1800, 0)]
        )
    else:
        for i in range(27, 36):
            raw["observations"][i]["detections"].pop()
        if variant == "one_box_protected":
            raw["observations"][30]["detections"][0]["pov_uids"] = ["x"]
        if variant != "interrupted_pair":
            # An obscuring teammate supports continuity of the second branch.
            for i in range(27, 36):
                other = _det(i, 1)
                other["visual_identity_scores"] = {"y": 0.99}
                raw["observations"][i]["detections"].append(other)

    def images(path, rect, times):
        for t, image in _pictures(times):
            if variant == "one_box_selected" and 1350 <= t <= 1750:
                image[:] = 0
                cv2.circle(image, (50, 80), 9, (5, 200, 235), 2)
            yield t, image

    monkeypatch.setattr(decoys, "_crops_at", images)
    monkeypatch.setattr(decoys, "_features", _glyph)
    assert not decoys.review_decoys(raw, route, source)


def test_recomputed_death_location_is_not_withheld_from_stale_proof(monkeypatch):
    raw, route, source = dual()
    monkeypatch.setattr(decoys, "_crops_at", lambda p, r, ts: _pictures(ts))
    monkeypatch.setattr(decoys, "_features", _glyph)
    reports = decoys.review_decoys(raw, route, source)
    assert len(reports) == 1
    events = route["death_events"]
    events[0]["transition"].update(center_px=[110, 80], glyph_center_px=[119, 80])
    events[0]["position"] = [45, 40]
    saved = deepcopy(events)
    assert decoys.withhold_conflicting_locations(events, reports) == 0
    assert saved == events


def test_a_long_interruption_is_not_a_connected_fork():
    for dt in (4000, 8000):
        obs = {t: dict(detections=[_det(t, 1)]) for t in range(50, dt, 50)}
        assert not decoys._connected(
            (0, None, _det(0, 1)), (dt, None, _det(dt, 1)), obs, "A"
        )


@pytest.mark.parametrize(
    "case",
    ["observed", "no_points", "two_holes", "split", "ambiguous", "gap", "outside"],
)
def test_native_last_sightings_require_another_positive_run(case, monkeypatch):
    anchors = [[10, 10], [11, 10]]
    last = (0, 0.83, [10, 10], 1)

    def match(tile, template, x, y, point, neighbors):
        i = int(tile[0, 0, 0])
        if case == "no_points" or i == 4 or (case == "two_holes" and i == 2):
            return None
        if case == "split" and i == 2:
            return (0.8, [15, 10], 1)
        if case == "ambiguous" and point == anchors[1]:
            return (0.8, [12, 10], 1)
        return (0.8, [10, 10], 1)

    monkeypatch.setattr(decoys, "_partial_match", match)
    ts = [16, 33, 50, 66, 83]
    if case == "gap":
        ts[1] = 60
    if case == "outside":
        ts[-1] = 101
    result = decoys._last_sightings(
        None,
        last,
        anchors,
        [(t, np.full((40, 40, 3), i + 1)) for i, t in enumerate(ts)],
    )
    assert [r[0] for r in result] == ([16, 33, 50, 83] if case == "observed" else [])


def test_rescoring_the_same_pixels_does_not_rescue_a_disputed_location(monkeypatch):
    raw, route, source = dual()
    transition = route["death_events"][0]["transition"]
    transition["before_match"] = 0.987772
    monkeypatch.setattr(decoys, "_crops_at", lambda p, r, ts: _pictures(ts))
    monkeypatch.setattr(decoys, "_features", _glyph)
    reports = decoys.review_decoys(raw, route, source)
    transition["before_match"] -= 1e-6
    assert decoys.withhold_conflicting_locations(route["death_events"], reports) == 1
    assert route["death_events"][0]["video_ms"] == 2550
