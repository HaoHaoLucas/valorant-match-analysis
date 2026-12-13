"""Adversarial observer gaps for the opt-in evidence passes."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_opening_paths import propose_openings
from src.vod_enrichment.trajectory_prior_paths import propose_prior_paths
from src.vod_enrichment.trajectory_short_excursions import propose_short_excursions
from src.vod_enrichment.trajectory_symbol_excursions import propose_excursions
from src.vod_enrichment.trajectory_team_paths import propose_team_paths
from src.vod_enrichment.trajectory_v2 import Sample, Track, dense_state
from src.vod_enrichment.trajectory_weak_tracks import reject_weak_tracks


class Surface:
    def distance_at(self, xy):
        return 2.0 if xy[1] > 60 else 0.0

    def bridge(self, *args):
        return None


def team_gap():
    """The two visible players move together and return to the same corner."""
    roster = [dict(player_uid=u, team_uid="blue") for u in ("a", "b")]
    frames, ticks = [], []
    for i in range(61):
        t = 100 * i
        xy = [20 + min(i, 60 - i) / 2, 40]
        peer = [xy[0], 41]
        target = dict(
            player_uid="a",
            position=[20, 40],
            position_source="interpolated",
            method="v2_bracket",
            identity_status="ambiguous",
            observation_ids=[],
            life_state="alive",
            break_before=i == 1,
            life_segment_id=2,
            support_ids=["old", "end"],
            navigation="estimated_registered_map_path",
        )
        if i == 0:
            target.update(
                position_source="group_shared",
                method="v2_visible_team_group",
                observation_ids=["a0", "b0"],
            )
        elif i == 60:
            target.update(
                position_source="tracked",
                identity_status="assigned",
                method="v2_track_assignment",
                observation_ids=["a60"],
            )
        teammate = dict(
            player_uid="b",
            position=peer,
            position_source="observed",
            identity_status="assigned",
            method="v2_track_assignment",
            life_state="alive",
            observation_ids=[f"b{i}"],
        )
        frames.append(
            dict(round_uid="r", video_ms=t, view_valid=True, players=[target, teammate])
        )
        detections = [
            dict(
                detection_id=f"{uid}{i}",
                center_plot=pos,
                detector_score=0.9,
                visual_team_uid="blue",
                visual_identity_scores={uid: 0.7},
            )
            for uid, pos in (("a", xy), ("b", peer))
        ]
        ticks.append(
            dict(
                video_ms=t,
                detections=detections,
                view_valid=True,
                roi_px=[0, 0, 400, 400],
            )
        )
    route = dict(frames=frames, roster=roster)
    raw = dict(
        frames=deepcopy(frames),
        observations=ticks,
        roster=roster,
        coordinate_space="plot_percent",
        avatar_diameter_px=18,
    )
    return raw, route


@pytest.mark.parametrize("source", ["raw", "route", "tick"])
@pytest.mark.parametrize("index", [0, 30, 60])
def test_team_path_never_crosses_top_level_cuts(source, index):
    raw, route = team_gap()
    frames = {"raw": raw["frames"], "route": route["frames"], "tick": raw["observations"]}
    frames[source][index].update(cut=True, validity={"cut": False})
    assert not propose_team_paths(raw, route, surface=Surface())["proposals"]


@pytest.mark.parametrize("index", [0, 60])
def test_team_path_does_not_use_suppressed_endpoint(index):
    raw, route = team_gap()
    raw["observations"][index]["detections"][0]["suppressed_uids"] = ["a"]
    assert not propose_team_paths(raw, route, surface=Surface())["proposals"]


def test_team_path_preserves_ownership_boundaries_and_shared_evidence():
    raw, route = team_gap()
    old = deepcopy(route)
    proposal = propose_team_paths(raw, route, surface=Surface())
    assert route == old
    outcome = Decisions(route, None).alternatives({"team-paths": proposal})
    assert outcome["applied_cells"] == 59
    players = [f["players"][0] for f in route["frames"]]
    assert players[30]["position"] == [35, 40]
    assert players[1]["support_ids"] == ["a0", "b0", "a1"]
    assert players[1]["break_before"]
    assert "navigation" not in players[1]
    for i, p in enumerate(players):
        assert route["frames"][i]["players"][1] == old["frames"][i]["players"][1]
        if i in (0, 60):
            assert p == old["frames"][i]["players"][0]
        else:
            assert p["identity_status"] == "ambiguous"
            assert p["position_source"] == "interpolated"
            assert not p["observation_ids"]


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "missing_map",
        "lost_peer",
        "unwitnessed",
        "tied_vote",
        "shared_elsewhere",
        "opposing_arc",
        "peer_conflict",
        "skipped_named",
        "wrong_media",
        "wrong_map",
        "no_scale",
        "cut",
        "replay",
        "jump",
        "death",
        "unknown",
        "life",
        "assignment",
        "conflict",
        "teleport",
        "unregistered",
        "alternative_pov",
        "camera_gap",
        "no_root",
    ],
)
def test_team_path_fail_closed(case):
    raw, route = team_gap()
    frame = route["frames"][27]
    player = frame["players"][0]
    if case == "scope":
        raw["minimap_team_uid"] = "blue"
    elif case == "lost_peer":
        for f in route["frames"]:
            f["players"][1]["observation_ids"] = []
    elif case == "unwitnessed":
        for o in raw["observations"]:
            o["detections"][0]["visual_identity_scores"] = {"b": 0.8}
    elif case == "peer_conflict":
        for f in route["frames"]:
            f["players"][1]["identity_conflict"] = True
    elif case in ("tied_vote", "shared_elsewhere", "opposing_arc"):
        for o in raw["observations"]:
            det = o["detections"][0]
            if case == "tied_vote":
                det["visual_identity_scores"] = {"a": 0.5, "b": 0.5}
            elif case == "shared_elsewhere":
                det["shared_uids"] = ["b"]
            else:
                det["native_arc_evidence"] = {"team_uid": "red"}
    elif case == "skipped_named":
        o = raw["observations"][30]
        o["pov_nameplate"] = {"player_uid": "a"}
        o["detections"].append(
            dict(
                o["detections"][0],
                detection_id="named",
                center_plot=[20, 40],
                named_pov_evidence={"player_uid": "a"},
            )
        )
    elif case in ("wrong_media", "wrong_map"):
        raw["asset_id" if case == "wrong_media" else "map_uid"] = "other"
        with pytest.raises(ValueError, match="timeline"):
            propose_team_paths(raw, route, surface=Surface())
        return
    elif case == "no_scale":
        raw.pop("avatar_diameter_px")
    elif case == "cut":
        raw["observations"][27]["cut"] = True
    elif case == "replay":
        frame["validity"] = {"broadcast_replay": True}
    elif case == "jump":
        player["break_before"] = True
    elif case in ("death", "unknown"):
        player["life_state"] = "dead" if case == "death" else "unknown"
    elif case == "life":
        player["life_segment_id"] = 3
    elif case == "assignment":
        player["observation_ids"] = ["named"]
    elif case == "conflict":
        player["identity_conflict"] = True
    elif case == "teleport":
        player["verified_displacement"] = True
    elif case == "unregistered":
        raw["frames"][27]["validity"] = {"registration_valid": False}
    elif case == "alternative_pov":
        for o in raw["observations"]:
            o["detections"][0]["pov_uids"] = ["b"]
    elif case == "camera_gap":
        player["camera_gap_estimate"] = True
    elif case == "no_root":
        route["frames"][-1]["players"][0]["identity_status"] = "ambiguous"
    old = deepcopy(route)
    surface = None if case == "missing_map" else Surface()
    assert not propose_team_paths(raw, route, surface=surface)["proposals"]
    assert route == old


def weak_island():
    times = list(range(0, 4400, 100))
    rows = [dict(a=dict(life_state="alive")) for t in times]
    raw = dict(
        frames=[dict(video_ms=t, view_valid=True) for t in times],
        observations=[dict(video_ms=t, view_valid=True) for t in times],
        roster=[dict(player_uid="a", team_uid="blue")],
    )
    positions = {
        0: [20, 40],
        1: [20, 40],
        25: [19, 62],
        26: [19, 62],
        42: [24, 40],
        43: [24, 40],
    }
    points = {
        "a": {
            i: dict(
                position=xy,
                observation_ids=[str(i)],
                identity_candidates=["a"],
                identity_status="ambiguous" if i in (25, 26) else "assigned",
                position_source="tracked" if i in (1, 25, 26, 42) else "observed",
            )
            for i, xy in positions.items()
        }
    }
    tracks = [
        Track(
            samples=[
                Sample(i, times[i], tuple(positions[i]), str(i), {"a": 0.45}, ())
                for i in (25, 26)
            ]
        )
    ]
    return dict(
        raw=raw,
        tracks=tracks,
        chosen={0: ("a", 0.08)},
        points=points,
        times=times,
        rows=rows,
        epochs={"a": [0] * len(times)},
        blocked={},
        surface=Surface(),
    )


def test_weak_off_map_island_reuses_native_dense_writer():
    args = weak_island()
    points = args["points"]["a"]
    before = deepcopy(points)
    reports = reject_weak_tracks(**args)
    assert len(reports) == 1
    assert reports[0]["observation_ids"] == ["25", "26"]
    assert set(before) - set(points) == {25, 26}
    assert all(p == before[i] for i, p in points.items())
    state = dense_state(
        25, args["times"], {}, sorted(points), points, 0, args["surface"]
    )
    assert state["position_source"] == "interpolated"
    assert state["support_ids"] == ["1", "42"]
    assert state["identity_status"] == "ambiguous"


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "no_map",
        "near",
        "named",
        "weak_anchor",
        "no_flank",
        "same_flank",
        "missing_anchor",
        "other_epoch",
        "conflict",
        "life_unknown",
        "cut",
        "group",
        "protected",
        "in_bounds",
        "pov_restricted",
        "impossible",
        "expired",
        "native_neighbor",
        "prior",
    ],
)
def test_weak_island_preserves_protected_observations(case):
    args = weak_island()
    points = args["points"]["a"]
    item = args["tracks"][0].samples[0]
    if case == "scope":
        args["raw"]["minimap_team_uid"] = "blue"
    elif case == "no_map":
        args["surface"] = None
    elif case == "near":
        points[1]["position"] = [19, 58]
    elif case == "named":
        item.scores["a"] = 0.95
    elif case == "weak_anchor":
        points[1]["identity_status"] = "ambiguous"
    elif case == "no_flank":
        del points[0]
    elif case == "same_flank":
        del points[0], points[43]
        for i in (1, 42):
            points[i]["position_source"] = "observed"
    elif case == "missing_anchor":
        del points[42], points[43]
    elif case == "other_epoch":
        args["epochs"]["a"][38] = 2
    elif case == "conflict":
        args["blocked"]["a"] = {10}
    elif case == "life_unknown":
        args["rows"][30]["a"]["life_state"] = "unknown"
    elif case == "cut":
        args["raw"]["observations"][2]["cut"] = True
    elif case == "group":
        item.members = ("a", "b")
    elif case == "protected":
        item.visual_method = "named_pov_evidence"
    elif case == "in_bounds":
        item.xy = (18, 53)
    elif case == "pov_restricted":
        item.eligible_uids = frozenset({"a"})
    elif case == "impossible":
        points[42]["position"] = [85, 25]
    elif case == "expired":
        args["times"][42:] = [6200, 6300]
    elif case == "native_neighbor":
        points[42]["native_neighbor_ids"] = ["other"]
    elif case == "prior":
        points[25]["position_source"] = "prior_only"
    original = deepcopy(points)
    assert not reject_weak_tracks(**args)
    assert original == points


def test_team_path_on_unaligned_inputs_is_rejected():
    raw, route = team_gap()
    raw["observations"][2]["video_ms"] += 1
    with pytest.raises(ValueError, match="Unaligned"):
        propose_team_paths(raw, route, surface=Surface())
    raw, route = team_gap()
    raw["observations"][1]["round_uid"] = "other"
    with pytest.raises(ValueError, match="Unaligned"):
        propose_team_paths(raw, route, surface=Surface())
    raw, route = team_gap()
    raw["frames"][1]["round_uid"] = "other"
    with pytest.raises(ValueError, match="timeline"):
        propose_team_paths(raw, route, surface=Surface())


def test_competing_regions_do_not_partially_apply_team_path():
    raw, route = team_gap()
    before = deepcopy(route)
    path = propose_team_paths(raw, route, surface=Surface())
    conflict = dict(path["proposals"][5])
    out = Decisions(route, None).alternatives(
        {"team-paths": path, "regions": dict(proposals=[conflict])}
    )
    assert out["window_decisions"] == {"missing_or_conflicting_slot": 2}
    assert route == before


@pytest.mark.parametrize("reverse", [False, True])
def test_two_equally_supported_diverging_paths_are_left_alone(reverse):
    raw, route = team_gap()
    route["roster"].append(dict(player_uid="c", team_uid="blue"))
    for i, (tick, frame, native) in enumerate(
        zip(raw["observations"], route["frames"], raw["frames"])
    ):
        other = deepcopy(frame["players"][1])
        other.update(player_uid="c", observation_ids=[f"c{i}"])
        other["position"][0] = 40 - other["position"][0]
        frame["players"].append(other)
        native["players"].append(deepcopy(other))
        mirrored = deepcopy(tick["detections"])
        for det, prefix in zip(mirrored, ("m", "c")):
            det["detection_id"] = f"{prefix}{i}"
            det["center_plot"][0] = 40 - det["center_plot"][0]
        mirrored[1]["visual_identity_scores"] = {"c": 0.7}
        tick["detections"].extend(mirrored)
        if reverse:
            tick["detections"].reverse()
    out = propose_team_paths(raw, route, surface=Surface())
    assert not out["proposals"]
    assert out["windows"][0]["status"] == "competing_path"
    assert out["windows"][0]["rival_cost_margin"] == pytest.approx(0)


def badge(t, xy, uid="a"):
    return dict(
        video_ms=t,
        method="named_hud_and_minimap_spike",
        player_uid=uid,
        hud_badge_score=0.82,
        evidence_ids=[f"badge:{t}"],
        radius_percent=4.5,
        center=xy,
    )


def carrier_gap():
    raw, route = team_gap()
    for i in (0, 60):
        route["frames"][i]["players"][0].update(
            position_source="tracked",
            method="v2_track_assignment",
            identity_status="ambiguous",
            observation_ids=[f"a{i}"],
        )
    route["frames"][1]["players"][0]["break_before"] = False
    raw["spike_carrier_samples"] = {
        str(i * 100): badge(i * 100, [20 + min(i, 60 - i) / 2, 42])
        for i in range(1, 60, 2)
    }
    return raw, route


def test_carrier_corroborates_unowned_track_without_copying_badge():
    raw, route = carrier_gap()
    evidence = deepcopy(raw)
    proposal = propose_team_paths(raw, route, surface=Surface())
    assert raw == evidence
    record = proposal["windows"][0]
    assert record["support"] == "named_carrier"
    assert record["carrier_readings"] == record["carrier_matches"] == 30
    assert "badge:2900" in record["carrier_support_ids"]
    out = Decisions(route, None).alternatives({"team-paths": proposal})
    assert out["applied_cells"] == 59
    result = route["frames"][29]["players"][0]
    assert result["position"] == [34.5, 40]
    assert result["identity_status"] == "ambiguous"
    assert result["position_source"] == "interpolated"
    assert not result["observation_ids"]


@pytest.mark.parametrize(
    "case",
    [
        "claimed",
        "shared",
        "poor_detector",
        "sparse",
        "clustered",
        "different_carrier",
        "no_evidence",
        "outside",
        "huge_radius",
        "low_badge",
        "wrong_clock",
        "misregistered",
        "one_shared_edge",
        "no_samples",
        "no_tick",
    ],
)
def test_carrier_cannot_override_conflicting_or_insufficient_evidence(case):
    raw, route = carrier_gap()
    samples = raw["spike_carrier_samples"]
    first = samples["100"]
    if case == "claimed":
        route["frames"][30]["players"][1]["observation_ids"].append("a30")
    elif case == "shared":
        raw["observations"][30]["detections"][0]["shared_uids"] = ["a", "b"]
    elif case == "poor_detector":
        for tick in raw["observations"]:
            tick["detections"][0]["detector_score"] = 0.53
    elif case == "sparse":
        raw["spike_carrier_samples"] = dict(list(samples.items())[::5])
    elif case == "clustered":
        raw["spike_carrier_samples"] = dict(list(samples.items())[:15])
    elif case == "different_carrier":
        first["player_uid"] = "b"
    elif case == "no_evidence":
        first["evidence_ids"] = []
    elif case == "outside":
        first["center"] = [50, 105]
    elif case == "huge_radius":
        first["radius_percent"] = 12
    elif case == "low_badge":
        first["hud_badge_score"] = 0.60
    elif case == "wrong_clock":
        first["video_ms"] += 1
    elif case == "misregistered":
        for sample in samples.values():
            sample["center"][1] += 5
    elif case == "one_shared_edge":
        route["frames"][0]["players"][0]["method"] = "v2_visible_team_group"
    elif case == "no_samples":
        samples.clear()
    elif case == "no_tick":
        samples["150"] = badge(150, [20, 40])
    old = deepcopy(route)
    assert not propose_team_paths(raw, route, surface=Surface())["proposals"]
    assert route == old


def closed_excursion():
    raw, route = team_gap()
    for i, (frame, tick) in enumerate(zip(route["frames"], raw["observations"])):
        p = frame["players"][0]
        real = tick["detections"][0]
        p.update(
            position_source="tracked",
            identity_status="assigned",
            method="v2_track_assignment",
            break_before=False,
            position=list(real["center_plot"]),
            observation_ids=[real["detection_id"]],
        )
        if 1 < i < 59:
            oid = f"symbol:{i}"
            p.update(
                position=[60, 45], observation_ids=[oid], identity_support_ids=["v"]
            )
            tick["detections"].append(
                dict(
                    detection_id=oid,
                    center_plot=[60, 45],
                    detector_score=0.42,
                    visual_team_uid="blue",
                    visual_identity_scores={"a": 0.61},
                )
            )
    return raw, route


def test_closed_excursion_retires_weak_symbols_while_preserving_boundaries():
    raw, route = closed_excursion()
    route["frames"][15]["players"][0].update(
        break_before=True, boundary_reason="unsupported_prior_reacquisition"
    )
    old = deepcopy(route)
    proposal = propose_excursions(raw, route, surface=Surface())
    assert route == old
    assert proposal["windows"][0]["clusters"][0]["native"] == 57
    out = Decisions(route, None).alternatives({"symbol-excursions": proposal})
    assert out["applied_cells"] == 57
    for i, f in enumerate(route["frames"]):
        assert f["players"][1] == old["frames"][i]["players"][1]
        p = f["players"][0]
        if 1 < i < 59:
            assert p["rejected_observation_ids"] == [f"symbol:{i}"]
            assert p["identity_status"] == "ambiguous"
            assert p["position_source"] == "interpolated"
            assert not p.get("identity_support_ids") and not p["observation_ids"]
            assert p["break_before"] == (i == 15)
            assert p["position"] == [20 + min(i, 60 - i) / 2, 40]
        else:
            assert f == old["frames"][i]


@pytest.mark.parametrize(
    "case",
    [
        "no_jump",
        "no_flank",
        "not_stationary",
        "pov",
        "native_arc",
        "shared",
        "bad_layer",
        "weak_path",
        "sparse",
        "break",
        "death",
        "life_return",
        "displacement",
        "prior",
        "cut",
        "valid_detector",
        "no_map",
    ],
)
def test_protected_excursion_is_left_untouched(case):
    raw, route = closed_excursion()
    p = route["frames"][30]["players"][0]
    symbol = raw["observations"][30]["detections"][-1]
    if case == "no_jump":
        for f in route["frames"][2:59]:
            f["players"][0]["position"] = [21, 41]
    elif case == "no_flank":
        for i in (0, 60):
            route["frames"][i]["players"][0]["identity_status"] = "ambiguous"
    elif case == "not_stationary":
        p["position"] = [61, 45]
    elif case == "pov":
        symbol["named_pov_evidence"] = {"player_uid": "a"}
    elif case == "native_arc":
        symbol["native_arc_evidence"] = {"team_uid": "blue"}
    elif case == "shared":
        symbol["shared_uids"] = ["a", "b"]
    elif case == "bad_layer":
        p["observation_ids"] = ["symbol:31"]
    elif case == "weak_path":
        for o in raw["observations"]:
            for d in o["detections"]:
                d["detector_score"] = 0.4
    elif case == "sparse":
        for o in raw["observations"][20:41]:
            o["detections"] = o["detections"][-1:]
    elif case == "break":
        p["break_before"] = True
    elif case == "death":
        p["life_state"] = "dead"
    elif case == "life_return":
        p["verified_life_return"] = True
    elif case == "displacement":
        p["verified_displacement"] = True
    elif case == "prior":
        p["method"] = "unsupported_identity_prior"
    elif case == "cut":
        raw["observations"][20]["cut"] = True
    elif case == "valid_detector":
        for o in raw["observations"][2:59]:
            o["detections"][-1]["detector_score"] = 0.8
    old = deepcopy(route)
    assert not propose_excursions(
        raw, route, surface=None if case == "no_map" else Surface()
    )["proposals"]
    assert old == route


class OpeningSurface(Surface):
    def distance_at(self, xy):
        return 15 if xy[1] > 70 else super().distance_at(xy)


def opening_gap(far=False):
    raw, route = team_gap()
    raw["roster"].append(dict(player_uid="c", team_uid="blue"))
    samples = {}
    for i, (o, f) in enumerate(zip(raw["observations"], route["frames"])):
        t = o["video_ms"]
        p, peer = f["players"]
        peer["position"] = [25, 41]
        o["detections"][0].update(
            center_plot=[25, 40], visual_identity_scores={"c": 0.88}
        )
        o["detections"][1].update(center_plot=[25, 41])
        carrier = dict(
            peer, player_uid="c", position=[25, 40], observation_ids=[f"a{i}"]
        )
        if far:
            carrier.update(
                method="v2_visible_team_group", position_source="group_shared"
            )
        f["players"].append(carrier)
        p["break_before"] = False
        origin = [50, 80 if far else 40]
        if i < (1 if far else 2):
            p.update(
                position=origin,
                method="v2_track_assignment",
                position_source="tracked",
                observation_ids=[f"weak{i}"],
            )
            o["detections"].append(
                dict(
                    detection_id=f"weak{i}",
                    center_plot=origin,
                    visual_team_uid="red",
                    visual_identity_scores={"a": 0.3},
                    detector_score=0.4,
                )
            )
        elif i < 30:
            p.update(
                position=origin,
                method="v2_last_or_next_location",
                support_ids=["weak0"],
                position_source="extrapolated",
            )
        else:
            p.update(
                position=[25, 40],
                method="v2_track_assignment",
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"anchor{i}"],
            )
            o["detections"].append(
                dict(
                    detection_id=f"anchor{i}",
                    center_plot=[25, 40],
                    visual_team_uid="blue",
                    visual_identity_scores={"a": 0.93},
                    detector_score=0.92,
                )
            )
        if not far and i < 29:
            samples[str(t)] = badge(t, [25, 40], "c")
    raw.update(frames=deepcopy(route["frames"]), spike_carrier_samples=samples)
    return raw, route


@pytest.mark.parametrize("far", [False, True])
def test_opening_estimate_preserves_missing_ticks_and_observed_anchor(far):
    raw, route = opening_gap(far)
    missing = route["frames"][11]["players"][0]
    missing.update(position=None, position_source=None, support_ids=[])
    if far:
        missing["method"] = "unsupported_identity_prior"
    before = deepcopy(route)
    proposal = propose_openings(raw, route, surface=OpeningSurface())
    assert before == route
    out = Decisions(route, None).alternatives({"opening-paths": proposal})
    assert out["applied_cells"] == 29
    for i, frame in enumerate(route["frames"]):
        old = before["frames"][i]
        assert frame["players"][1:] == old["players"][1:]
        if i >= 30 or i == 11:
            assert frame == old
            continue
        result = frame["players"][0]
        assert result["position_source"] == "extrapolated"
        assert result["identity_status"] == "ambiguous"
        assert not result["observation_ids"]
        assert result["position"][0] == 25
        assert result["break_before"] == (i in (0, 12))
        assert (
            result.get("rejected_observation_ids", [])
            == old["players"][0]["observation_ids"]
        )


@pytest.mark.parametrize(
    "case",
    [
        "no_carrier",
        "dead_carrier",
        "carrier_conflict",
        "carrier_respawn",
        "carrier_moves_away",
        "same_player",
        "same_color",
        "no_badge_center",
        "stale_badge",
        "disputed_center",
        "restricted",
        "rival_arc",
        "unknown",
        "strong_track",
        "named",
        "cut",
        "scope",
        "dead",
        "unsupported",
        "only_two_far_anchors",
        "no_group",
        "no_peer",
        "boundary",
        "teleport",
        "pov",
        "foreign",
        "missing_surface",
    ],
)
def test_doubtful_opening_estimates_are_rejected(case):
    raw, route = opening_gap(case in ("only_two_far_anchors", "no_group"))
    first = raw["observations"][0]["detections"][-1]
    p, peer, carrier = route["frames"][10]["players"]
    samples = raw["spike_carrier_samples"]
    if case == "no_carrier":
        samples.clear()
    elif case == "dead_carrier":
        carrier.update(
            life_state="dead", observation_ids=[], position=None, position_source=None
        )
    elif case == "carrier_conflict":
        carrier["identity_conflict"] = True
    elif case == "carrier_respawn":
        carrier["life_segment_id"] = 99
    elif case == "carrier_moves_away":
        carrier["position"] = [70, 55]
    elif case == "same_player":
        samples["1000"]["player_uid"] = "a"
    elif case == "no_badge_center":
        del samples["1000"]["center"]
    elif case == "stale_badge":
        samples["1000"]["video_ms"] += 1
    elif case == "same_color":
        first["visual_team_uid"] = "blue"
    elif case == "disputed_center":
        for f in route["frames"]:
            f["players"][2]["identity_conflict"] = True
    elif case in ("restricted", "rival_arc", "foreign"):
        for o in raw["observations"]:
            for d in o["detections"][:2]:
                if case == "restricted":
                    d["pov_uids"] = ["b", "c"]
                elif case == "rival_arc":
                    d["native_arc_evidence"] = {"team_uid": "red"}
                else:
                    d["shared_uids"] = ["b", "c"]
    elif case == "unknown":
        p["life_state"] = "unknown"
    elif case == "strong_track":
        first["visual_identity_scores"]["a"] = 0.93
    elif case == "named":
        first["named_pov_evidence"] = {"player_uid": "a"}
    elif case == "cut":
        raw["observations"][21]["cut"] = True
    elif case == "scope":
        raw["minimap_team_uid"] = "blue"
    elif case == "dead":
        p["life_state"] = "dead"
    elif case == "unsupported":
        p["method"] = "unsupported_identity_prior"
    elif case == "only_two_far_anchors":
        for f in route["frames"][32:]:
            f["players"][0]["identity_status"] = "ambiguous"
    elif case == "no_group":
        for f in route["frames"]:
            f["players"][2]["method"] = "v2_track_assignment"
    elif case == "no_peer":
        for f in route["frames"]:
            for teammate in f["players"][1:]:
                teammate["position_source"] = "tracked"
    elif case == "boundary":
        p["break_before"] = True
    elif case == "teleport":
        p["verified_displacement"] = True
    elif case == "pov":
        o = raw["observations"][10]
        o["pov_nameplate"] = {"player_uid": "a"}
        o["detections"][0]["named_pov_evidence"] = {"player_uid": "a"}
    before = deepcopy(route)
    assert not propose_openings(
        raw, route, surface=None if case == "missing_surface" else OpeningSurface()
    )["proposals"]
    assert route == before


@pytest.mark.parametrize(
    "tamper",
    [
        "missing_id",
        "wrong_id",
        "reused_id",
        "new_claim",
        "life",
        "unassigned",
        "missing_position",
    ],
)
def test_rejected_observations_have_to_balance_exactly(tamper):
    raw, route = closed_excursion()
    before = deepcopy(route)
    prop = propose_excursions(raw, route, surface=Surface())
    p = prop["proposals"][2]["replacement"]
    if tamper == "missing_id":
        p.pop("rejected_observation_ids")
    elif tamper == "wrong_id":
        p["rejected_observation_ids"] = ["not-the-original"]
    elif tamper == "reused_id":
        p["support_ids"] += p["rejected_observation_ids"]
    elif tamper == "new_claim":
        p["observation_ids"] = ["a4"]
    elif tamper == "life":
        p["life_state"] = "unknown"
    elif tamper == "unassigned":
        p["identity_status"] = "assigned"
    elif tamper == "missing_position":
        route["frames"][4]["players"][0]["position"] = None
        before = deepcopy(route)
    result = Decisions(route, None).alternatives({"symbol-excursions": prop})
    assert result["window_decisions"] == {"protected": 1}
    assert route == before


def test_two_excursions_using_the_same_unowned_centers_are_rejected():
    raw, route = closed_excursion()
    raw["roster"].append(dict(player_uid="c", team_uid="blue"))
    for i, (frame, tick) in enumerate(zip(route["frames"], raw["observations"])):
        new = deepcopy(frame["players"][0])
        new.update(player_uid="c", observation_ids=[f"c{i}"])
        inside = 1 < i < 59
        new["position"] = [78, 40] if inside else [new["position"][0], 39]
        tick["detections"].append(
            dict(
                detection_id=f"c{i}",
                center_plot=new["position"],
                visual_team_uid="blue",
                detector_score=0.44 if inside else 0.9,
                visual_identity_scores={"c": 0.6 if inside else 0.95},
            )
        )
        frame["players"].append(new)
        if inside and i % 2:
            tick["detections"][0]["visual_identity_scores"] = {"c": 0.92}
    raw["frames"] = deepcopy(route["frames"])
    before = deepcopy(route)
    proposal = propose_excursions(raw, route, surface=Surface())
    assert proposal["proposed"] == 2
    result = Decisions(route, None).alternatives({"symbol-excursions": proposal})
    assert result["window_decisions"] == {"conflicting_evidence": 2}
    assert route == before


def test_retiring_a_weak_opening_also_withholds_its_unknown_life_prior():
    raw, route = opening_gap()
    for i in (2, 1):
        state = route["frames"][i]["players"][0]
        state.update(deepcopy(route["frames"][i - 1]["players"][0]))
        o = raw["observations"][i]
        det = raw["observations"][i - 1]["detections"].pop()
        o["detections"].append(det)
    p = route["frames"][0]["players"][0]
    p.update(
        position_source="prior_only",
        method="v2_last_or_next_location",
        observation_ids=[],
        support_ids=["weak0"],
        life_state="unknown",
        life_segment_id=None,
        conditional_alive=True,
    )
    raw["frames"] = deepcopy(route["frames"])
    proposal = propose_openings(raw, route, surface=OpeningSurface())
    out = Decisions(route, None).alternatives({"opening-paths": proposal})
    assert out["applied_cells"] == 30
    state = route["frames"][0]["players"][0]
    assert state["position"] is None and state["life_state"] == "unknown"
    assert state["method"] == "unsupported_identity_prior"
    assert not state.get("conditional_alive") and not state.get("support_ids")
    assert route["frames"][1]["players"][0]["break_before"]


def test_a_window_cannot_orphan_a_still_used_prior():
    raw, route = closed_excursion()
    route["frames"][0]["players"][0]["support_ids"] = ["symbol:16"]
    old = deepcopy(route)
    proposal = propose_excursions(raw, route, surface=Surface())
    out = Decisions(route, None).alternatives({"symbol-excursions": proposal})
    assert out["window_decisions"] == {"conflicting_evidence": 1}
    assert old == route


@pytest.mark.parametrize(
    "case",
    [
        "no_target",
        "strong_original",
        "cut_on_flank",
        "unreachable_flank",
        "suppressed",
        "carrier_conflict",
    ],
)
def test_excursion_requires_independent_flank_and_target_support(case):
    raw, route = closed_excursion()
    if case == "no_target":
        for o in raw["observations"]:
            o["detections"][0]["visual_identity_scores"] = {"b": 0.99}
    if case == "strong_original":
        for o in raw["observations"][2:59]:
            o["detections"][-1]["visual_identity_scores"] = {"a": 0.99}
    if case == "cut_on_flank":
        raw["observations"][0]["cut"] = True
        raw["frames"][-1]["cut"] = True
    if case == "unreachable_flank":
        for i in (0, 60):
            route["frames"][i]["players"][0]["position"] = [25, 45]
    if case == "suppressed":
        for o in raw["observations"]:
            o["detections"][0]["suppressed_uids"] = ["a"]
    if case == "carrier_conflict":
        raw["spike_carrier_samples"] = {
            str(t): badge(t, [60, 45]) for t in range(1000, 3000, 100)
        }
    assert not propose_excursions(raw, route, surface=Surface())["proposals"]


def test_repeated_carrier_conflict_vetoes_crowd_support():
    raw, route = team_gap()
    raw["spike_carrier_samples"] = {
        str(t): badge(t, [20, 40]) for t in range(100, 6000, 100)
    }
    out = propose_team_paths(raw, route, surface=Surface())
    assert not out["proposals"]
    assert out["windows"][0]["status"] == "carrier_conflict"


@pytest.mark.parametrize(
    "case", ["duplicate_evidence", "duplicate_timestamp", "masked"]
)
def test_untrusted_carrier_or_votes_do_not_manufacture_support(case):
    raw, route = carrier_gap()
    if case == "duplicate_evidence":
        for v in raw["spike_carrier_samples"].values():
            v["evidence_ids"] = ["same"]
    elif case == "duplicate_timestamp":
        raw["spike_carrier_samples"]["100.0"] = badge(100, [20, 40])
    else:
        for o in raw["observations"]:
            o["detections"][0]["suppressed_uids"] = ["a"]
    assert not propose_team_paths(raw, route, surface=Surface())["proposals"]


def short_detour(kind="stationary"):
    raw, route = team_gap()
    raw["spike_carrier_samples"] = {}
    for i, (o, f) in enumerate(zip(raw["observations"], route["frames"])):
        p, peer = f["players"]
        a, other = o["detections"]
        a.update(center_plot=[20, 40], visual_identity_scores={"a": 0.94})
        other["center_plot"] = [22, 41]
        peer["position"] = [22, 41]
        p.update(
            position=[20, 40],
            position_source="observed",
            identity_status="assigned",
            method="v2_track_assignment",
            observation_ids=[a["detection_id"]],
            break_before=False,
        )
        if not 10 < i < 50:
            continue
        original = dict(
            detection_id=f"s{i}",
            visual_team_uid="blue",
            center_plot=[40, 40],
            detector_score=0.58,
            visual_identity_scores={"a": 0.65},
        )
        p.update(
            position=[40, 40], observation_ids=[f"s{i}"], position_source="tracked"
        )
        o["detections"].append(original)
        if kind == "shared_carrier":
            original.update(
                detector_score=0.97, visual_identity_scores={"a": 0.3, "b": 0.65}
            )
            peer.update(observation_ids=[f"s{i}"], position=[40, 40])
            raw["spike_carrier_samples"][str(i * 100)] = badge(i * 100, [40, 40], "b")
        elif kind == "shared_middle" and 20 <= i <= 40:
            peer.update(
                observation_ids=[f"a{i}"],
                position=[20, 40],
                position_source="group_shared",
                method="v2_visible_team_group",
            )
    raw["frames"] = deepcopy(route["frames"])
    return raw, route


@pytest.mark.parametrize("kind", ["stationary", "shared_middle", "shared_carrier"])
def test_short_excursions_have_auditable_exclusive_and_shared_support(kind):
    raw, route = short_detour(kind)
    old = deepcopy(route)
    proposal = propose_short_excursions(raw, route, surface=Surface())
    assert proposal["proposed"] == 1
    win = proposal["windows"][0]
    if kind == "shared_carrier":
        assert win["carrier_uid"] == "b"
        assert len(win["original_shared_ids"]) == 39
        assert win["alternative_shared_ids"] == []
    elif kind == "shared_middle":
        assert len(win["alternative_shared_ids"]) == 21
        assert win["unclaimed"] == 18
    assert len(win["opening_ids"]) >= 2 and len(win["closing_ids"]) >= 2
    assert route == old
    result = Decisions(route, None).alternatives(
        {"short-excursions": proposal}, native=raw
    )
    assert result["applied_cells"] == 39
    assert result["providers"]["short-excursions"]["retired_observations"] == 39
    for i, frame in enumerate(route["frames"]):
        assert frame["players"][1] == old["frames"][i]["players"][1]
        if not 10 < i < 50:
            assert frame == old["frames"][i]
        else:
            p = frame["players"][0]
            assert p["position"] == [20, 40]
            assert not p["observation_ids"] and p["rejected_observation_ids"] == [
                f"s{i}"
            ]
            assert p["identity_status"] == "ambiguous"
            assert p["position_source"] == "interpolated"
            if kind == "shared_middle" and i == 30:
                assert set(p["identity_candidates"]) == {"a", "b"}


@pytest.mark.parametrize(
    "case",
    [
        "strong_original",
        "moving_original",
        "weak_alternate",
        "weak_start",
        "weak_end",
        "claimed",
        "carrier_missing",
        "duplicate_badge",
        "peer_switch",
        "peer_conflict",
        "mixed_ownership",
        "peer_teleport",
        "wrong_anchor",
        "no_assigned_anchor",
        "anchor_disagrees",
        "pov",
        "life",
        "cut",
        "cut_frame",
        "native_arc",
        "registered",
        "short_flank",
        "weak_at_both_ends",
        "duplicate_id",
        "wrong_map",
        "carrier_contradiction",
    ],
)
def test_short_detour_guards(case):
    kind = (
        "shared_carrier"
        if case
        in {
            "carrier_missing",
            "duplicate_badge",
            "peer_switch",
            "peer_conflict",
            "mixed_ownership",
            "peer_teleport",
        }
        else "stationary"
    )
    raw, route = short_detour(kind)
    p, peer = route["frames"][30]["players"]
    tick = raw["observations"][30]
    old = tick["detections"][-1]
    if case == "strong_original":
        old.update(detector_score=0.9, visual_identity_scores={"a": 0.9})
    elif case == "moving_original":
        p["position"] = old["center_plot"] = [41, 40]
    elif case == "weak_alternate":
        for o in raw["observations"][11:50]:
            o["detections"][0]["visual_identity_scores"] = {"b": 0.99}
    elif case in ("weak_start", "weak_end"):
        for o in (
            raw["observations"][11:20]
            if case == "weak_start"
            else raw["observations"][41:50]
        ):
            o["detections"][0]["visual_identity_scores"] = {"b": 0.99}
    elif case == "claimed":
        for f in route["frames"][18:42]:
            f["players"][1]["observation_ids"] = [f"a{f['video_ms'] // 100}"]
    elif case == "carrier_missing":
        raw["spike_carrier_samples"] = {}
    elif case == "duplicate_badge":
        for v in raw["spike_carrier_samples"].values():
            v["evidence_ids"] = ["an_old_badge"]
    elif case == "peer_switch":
        peer["life_segment_id"] = 4
    elif case == "peer_conflict":
        peer["identity_conflict"] = True
    elif case == "mixed_ownership":
        peer["observation_ids"] = []
    elif case == "peer_teleport":
        peer["verified_displacement"] = True
    elif case == "wrong_anchor":
        raw["observations"][10]["detections"][0]["visual_team_uid"] = "red"
    elif case == "no_assigned_anchor":
        for i in (10, 50):
            route["frames"][i]["players"][0]["identity_status"] = "ambiguous"
    elif case == "anchor_disagrees":
        raw["observations"][10]["detections"][0]["center_plot"] = [10, 39]
    elif case == "pov":
        old["named_pov_evidence"] = {"player_uid": "a"}
    elif case == "life":
        p["life_state"] = "dead"
    elif case == "cut":
        tick["cut"] = True
    elif case == "cut_frame":
        raw["frames"][19]["view_valid"] = False
    elif case == "native_arc":
        old["native_arc_evidence"] = {"team_uid": "blue"}
    elif case == "registered":
        raw["frames"][26]["validity"] = {"registration_valid": False}
    elif case == "short_flank":
        for frame in route["frames"][:6]:
            frame["players"][0]["method"] = "v2_bracket"
    elif case == "weak_at_both_ends":
        for i in (10, 50):
            raw["observations"][i]["detections"][0]["visual_identity_scores"] = {
                "a": 0.31
            }
    elif case == "duplicate_id":
        tick["detections"].append(deepcopy(old))
        with pytest.raises(ValueError, match="Duplicate"):
            propose_short_excursions(raw, route, surface=Surface())
        return
    elif case == "wrong_map":
        raw["minimap_team_uid"] = "blue"
    elif case == "carrier_contradiction":
        raw["spike_carrier_samples"] = {
            str(i * 100): badge(i * 100, [40, 40]) for i in range(20, 41)
        }
    before = deepcopy(route)
    assert not propose_short_excursions(raw, route, surface=Surface())["proposals"]
    assert before == route


def starting_prior():
    raw, route = opening_gap()
    raw["spike_carrier_samples"] = {}
    for i, (o, f) in enumerate(zip(raw["observations"], route["frames"])):
        player, peer, carrier = f["players"]
        if i >= 40:
            continue
        x = 25 - (40 - i) * 0.4
        player.update(
            position=[25, 40],
            method="v2_last_or_next_location",
            position_source="prior_only",
            identity_status="ambiguous",
            support_ids=["anchor40"],
            observation_ids=[],
        )
        peer["position"] = [x, 41]
        carrier["position"] = [x, 40]
        o["detections"] = o["detections"][:2]
        for det, who in zip(o["detections"], (carrier, peer)):
            det.update(center_plot=who["position"])
        t = o["video_ms"]
        raw["spike_carrier_samples"][str(t)] = badge(t, [x, 40], "c")
    raw["frames"] = deepcopy(route["frames"])
    return raw, route


def away_prior():
    raw, route = team_gap()
    raw["spike_carrier_samples"] = {}
    for i, (o, f) in enumerate(zip(raw["observations"], route["frames"])):
        p, q = f["players"]
        p.update(
            position=[20, 40],
            method="v2_track_assignment",
            position_source="observed",
            observation_ids=[f"a{i}"],
            support_ids=[],
            identity_status="assigned",
            break_before=False,
        )
        q["position"] = [21, 41]
        o["detections"][0].update(
            center_plot=[20, 40], visual_identity_scores={"a": 0.93}
        )
        o["detections"][1].update(center_plot=[21, 41])
        if not 10 < i < 50:
            continue
        t = o["video_ms"]
        raw["spike_carrier_samples"][str(t)] = badge(t, [20, 40])
        p.update(position=[60, 80], identity_status="ambiguous")
        if i == 30:
            p.update(observation_ids=["wrong"], position_source="tracked")
            o["detections"].append(
                dict(
                    detection_id="wrong",
                    center_plot=[60, 80],
                    detector_score=0.5,
                    visual_team_uid="blue",
                    visual_identity_scores={"a": 0.3},
                )
            )
        else:
            p.update(
                observation_ids=[],
                support_ids=["wrong"],
                method="v2_last_or_next_location",
                position_source="prior_only",
            )
    raw["frames"] = deepcopy(route["frames"])
    return raw, route


@pytest.mark.parametrize("opening", [True, False])
def test_prior_only_estimates_stay_in_the_supported_window(opening):
    raw, route = (starting_prior if opening else away_prior)()
    i = 22
    p = route["frames"][i]["players"][0]
    p.update(
        position=None,
        position_source=None,
        method="unsupported_identity_prior",
        support_ids=[],
        identity_status="unassigned",
    )
    original = deepcopy(route)
    proposals = propose_prior_paths(raw, route, surface=OpeningSurface())
    assert original == route
    report = proposals["opening-priors" if opening else "offmap-paths"]
    assert report["proposed"] == 1, report["windows"]
    assert report["windows"][0]["support"] == ("crowd" if opening else "named_carrier")
    out = Decisions(route, None).alternatives(proposals)
    assert out["applied_cells"] == (39 if opening else 38)
    for j, (f, prev) in enumerate(zip(route["frames"], original["frames"])):
        if j == i or not (j < 40 if opening else 10 < j < 50):
            assert f == prev
            continue
        assert f["players"][1:] == prev["players"][1:]
        new = f["players"][0]
        assert new["identity_status"] == "ambiguous" and not new["observation_ids"]
        assert new["position_source"] == ("extrapolated" if opening else "interpolated")
        assert new["support_ids"] and "wrong" not in new["support_ids"]
        if not opening and j == 30:
            assert new["rejected_observation_ids"] == ["wrong"]


@pytest.mark.parametrize("opening", [True, False])
@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "surface",
        "badge",
        "life",
        "camera",
        "replay",
        "cut",
        "named",
        "displacement",
        "conflict",
        "region",
    ],
)
def test_untrusted_prior_reacquisition_abstains(opening, case):
    raw, route = (starting_prior if opening else away_prior)()
    p = route["frames"][23]["players"][0]
    o = raw["observations"][23]
    if case == "scope":
        raw["minimap_team_uid"] = "blue"
    elif case == "badge":
        raw["spike_carrier_samples"] = {}
    elif case == "life":
        p["life_state"] = "dead"
    elif case == "camera":
        p["camera_gap_estimate"] = True
    elif case == "replay":
        route["frames"][23]["validity"] = {"broadcast_replay": True}
    elif case == "cut":
        o["cut"] = True
    elif case == "named":
        o["detections"][0]["named_pov_evidence"] = {"player_uid": "a"}
    elif case == "displacement":
        p["verified_displacement"] = True
    elif case == "conflict":
        p["identity_conflict"] = True
    elif case == "region":
        p.update(position=None, position_region=badge(2300, [80, 10]), support_ids=[])
    out = propose_prior_paths(
        raw, route, surface=None if case == "surface" else OpeningSurface()
    )
    assert all(not x["proposals"] for x in out.values())


@pytest.mark.parametrize("case", ["break", "missing", "speed"])
def test_offmap_prior_support_must_reach_the_window_without_a_break(case):
    raw, route = away_prior()
    # Neither endpoint can serve as a strong right flank by itself.
    for i in range(50, 61):
        p = route["frames"][i]["players"][0]
        d = raw["observations"][i]["detections"][0]
        if i <= 52:
            d.update(detector_score=0.6, visual_identity_scores={"a": 0.35})
        if case == "break" and i == 52:
            p["break_before"] = True
        elif case == "missing" and i == 51:
            p.update(
                position=None,
                position_source=None,
                method="unsupported_identity_prior",
                observation_ids=[],
            )
        elif case == "speed" and i >= 53:
            d["center_plot"] = p["position"] = [75, 10]
    result = propose_prior_paths(raw, route, surface=OpeningSurface())
    assert not result["offmap-paths"]["proposals"]


def supported_group():
    raw, route = short_detour("shared_carrier")
    for i in range(11, 50):
        route["frames"][i]["players"][1].update(
            method="v2_visible_team_group",
            position_source="group_shared",
            identity_status="ambiguous",
            identity_candidates=["a", "b"],
            support_ids=["b10", "b50"],
        )
    raw["frames"] = deepcopy(route["frames"])
    return raw, route


@pytest.mark.parametrize(
    "case",
    [
        "no_start",
        "one_end",
        "long_gap",
        "contradiction",
        "multiple",
        "misplaced",
        "suppressed",
        "third_identity",
    ],
)
def test_a_shared_mark_needs_sustained_named_carrier_evidence(case):
    raw, route = supported_group()
    badges = raw["spike_carrier_samples"]
    for i in range(11, 50):
        key = str(100 * i)
        if (
            (case == "no_start" and i <= 17)
            or (case == "one_end" and i > 16)
            or (case == "long_gap" and 14 <= i <= 46)
        ):
            del badges[key]
        if case == "contradiction" and 28 <= i <= 32:
            badges[key]["center"] = [90, 90]
    peer = route["frames"][30]["players"][1]
    if case == "multiple":
        peer["observation_ids"].append("b30")
    if case == "misplaced":
        peer["position"] = [15, 15]
    if case == "suppressed":
        raw["observations"][30]["detections"][-1]["suppressed_uids"] = ["b"]
    if case == "third_identity":
        peer["identity_candidates"].append("c")
    assert not propose_short_excursions(raw, route, surface=Surface())["proposals"]


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "wrong_claim_time",
        "unknown_peer",
        "no_native",
        "new_conflict",
        "no_report",
        "wrong_measurement",
        "changed_owner",
        "changed_coverage",
    ],
)
def test_recheck_shared_carrier_before_retiring_any_coowned_box(case):
    raw, route = supported_group()
    proposal = propose_short_excursions(raw, route, surface=Surface())
    assert proposal["proposed"] == 1
    win = proposal["windows"][0]
    provider = {"short-excursions": proposal}
    if case == "no_native":
        raw = None
    elif case == "no_report":
        proposal.pop("windows")
    elif case == "wrong_measurement":
        win["measurements"][19]["video_ms"] += 1
    elif case == "changed_owner":
        win["carrier_uid"] = "other"
    elif case == "changed_coverage":
        raw["spike_carrier_samples"].clear()
    elif case == "wrong_claim_time":
        route["frames"][51]["players"][1]["observation_ids"] = ["s30"]
    elif case == "unknown_peer":
        route["frames"][30]["players"][1]["position_source"] = None
    elif case == "new_conflict":
        provider["unverified"] = {
            "proposals": [
                dict(
                    video_ms=3000,
                    player_uid="b",
                    window_id=0,
                    replacement=deepcopy(route["frames"][30]["players"][1]),
                )
            ]
        }
    else:
        route["frames"][51]["players"][1]["support_ids"] = ["s30"]
    original = deepcopy(route)
    result = Decisions(route, None).alternatives(provider, native=raw)
    if case == "ok":
        assert result["applied_cells"] == 39
        assert all(
            f["players"][1] == g["players"][1]
            for f, g in zip(route["frames"], original["frames"])
        )
    else:
        assert not result["applied_cells"]
        assert route == original


@pytest.mark.parametrize(
    "mode", ["missing", "distant", "unsupported", "bracket", "group", "other_group"]
)
def test_badge_on_intervening_frames_must_agree_with_both_players(mode):
    raw, route = supported_group()
    for i in range(12, 49, 2):
        a, b = route["frames"][i]["players"]
        a.update(
            observation_ids=[],
            method="v2_bracket",
            position_source="interpolated",
            support_ids=[f"s{i - 1}", f"s{i + 1}"],
        )
        raw["observations"][i]["detections"].pop()
        if mode == "missing":
            b.update(
                position=None,
                observation_ids=[],
                method="unsupported_identity_prior",
                position_source=None,
            )
        elif mode == "distant":
            b.update(
                position=[22, 41],
                observation_ids=[f"b{i}"],
                method="v2_track_assignment",
                position_source="observed",
            )
        else:
            b.update(
                position=[40, 40],
                observation_ids=[],
                method="v2_visible_team_group"
                if mode in ("group", "other_group")
                else "v2_bracket",
                identity_candidates=["a", "not-b"]
                if mode == "other_group"
                else ["a", "b"],
                position_source="interpolated",
                support_ids=[f"s{i - 1}", f"s{i + 1}"]
                if mode != "unsupported"
                else ["s11", "s49"],
            )
    for i in range(11, 50, 2):
        raw["spike_carrier_samples"].pop(str(i * 100))
    raw["frames"] = deepcopy(route["frames"])
    p = propose_short_excursions(raw, route, surface=Surface())
    result = Decisions(route, None).alternatives({"short-excursions": p}, native=raw)
    assert result["applied_cells"] == (39 if mode in ("bracket", "group") else 0)


@pytest.mark.parametrize("mode", ["cut", "frame", "break", "life", "no_peer", "no_log"])
def test_decision_rechecks_both_timelines_even_without_remaining_claims(mode):
    raw, route = supported_group()
    p = propose_short_excursions(raw, route, surface=Surface())
    assert p["proposed"] == 1
    if mode == "cut":
        raw["observations"][30]["cut"] = True
    elif mode == "frame":
        raw["frames"][30]["view_valid"] = False
    elif mode == "break":
        route["frames"][30]["players"][1]["break_before"] = True
    elif mode == "life":
        route["frames"][30]["players"][1]["life_segment_id"] = 2
    else:
        for i in range(11, 50):
            route["frames"][i]["players"][1].update(
                position=None, observation_ids=[], position_source=None
            )
        raw = None
        if mode == "no_log":
            p.pop("windows")
    original = deepcopy(route)
    result = Decisions(route, None).alternatives({"short-excursions": p}, native=raw)
    assert not result["applied_cells"] and route == original
