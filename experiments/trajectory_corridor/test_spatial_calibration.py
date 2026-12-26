"""Native frame registration, visual support and separated calibration checks."""

from copy import deepcopy

import pytest
import numpy as np

from src.team_analysis.minimap import broadcast_projection_version
from src.vod_enrichment.trajectory_route_surface import Surface

from . import spatial_calibration
from .spatial_calibration import SCHEMA, calibrate
from .spatial_calibration_fit import fit_profile, training_pairs


@pytest.fixture(autouse=True)
def artwork(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(spatial_calibration, "registered_artwork", lambda _: surface)
    return surface


def scene(scale=1):
    h = int(720 * scale)
    origin = int(28 * scale)
    w = int(276 * scale)
    rect = [origin, origin, w, w]
    reg = dict(
        native_size=[int(1280 * scale), h],
        rect=rect,
        homography=[
            [100 / w, 0, -100 * origin / w],
            [0, 100 / w, -100 * origin / w],
            [0, 0, 1],
        ],
        overview_sha256="a" * 64,
        method="outline_template",
        status="candidate",
        template_score=0.5,
    )
    roster = [
        dict(player_uid="u", team_uid="A", agent="sage"),
        dict(player_uid="v", team_uid="A", agent="viper"),
    ]
    provenance = dict(
        media_sha256="media",
        matched_replay_positions_used=False,
        center_sha256="b" * 64,
    )
    frames, ticks = [], []
    for i in range(7):
        pos = [30 + i / 5, 50]
        player = dict(
            player_uid="u", position=pos, identity_status="assigned", life_state="alive"
        )
        frame = dict(round_uid="1-m1-r001", video_ms=50 * i, view_valid=True)
        if i % 2:
            player.update(
                position_source="interpolated",
                method="v2_bracket",
                observation_ids=[],
                support_ids=[str(i - 1), str(i + 1)],
            )
        else:
            player.update(
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[str(i)],
            )
            d = dict(
                detection_id=str(i),
                center_plot=pos.copy(),
                center_px=[x * w / 100 for x in pos],
                detector_score=0.9,
                visual_team_uid="A",
            )
            ticks.append(
                dict(**frame, segment_id=1, roi_px=rect.copy(), detections=[d])
            )
        peer = dict(
            player_uid="v", life_state="alive", position=None, observation_ids=[]
        )
        frames.append(dict(**frame, players=[player, peer]))
    base = dict(
        map_uid="1-m1",
        roster=roster,
        coordinate_space="plot_percent",
        mode="video_only",
    )
    raw = dict(
        **base,
        provenance=provenance,
        frames=deepcopy(frames),
        observations=ticks,
        avatar_diameter_px=12 * scale,
    )
    route = dict(**base, provenance=dict(upstream=provenance.copy()), frames=frames)
    source = dict(
        map_id="1-m1",
        map_name="ascent",
        media_sha256="media",
        roster=roster,
        registration=reg,
        avatar_diameter_px=12 * scale,
    )
    model = dict(
        overview_sha256=reg["overview_sha256"],
        projection=broadcast_projection_version("ascent"),
        center=[165 / 720, 166 / 720],
        span=[276 / 720, 276 / 720],
    )
    profile = dict(
        schema=SCHEMA, center_sha256=provenance["center_sha256"], maps={"ascent": model}
    )
    return raw, route, source, profile


@pytest.mark.parametrize("scale", [1, 1.5])
def test_native_conversion_and_short_brackets_do_not_mutate_capture(scale):
    args = scene(scale)
    before = deepcopy(args)
    edits = calibrate(*args)
    assert len(edits) == 7
    for i in range(7):
        assert edits["u", i * 50] == pytest.approx([30 + i / 5 + 100 / 276, 50])
    assert args == before


@pytest.mark.parametrize("motion", [True, False])
def test_no_calibration_inside_a_declared_replay(motion):
    raw, route, source, profile = scene()
    raw["broadcast_replay_intervals_ms"] = [[45, 205]]
    changes = calibrate(raw, route, source, profile, stabilize=motion)
    assert not any(45 <= t <= 205 for _, t in changes)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("slot", [2, 3])
@pytest.mark.parametrize(
    "flags",
    [
        {"verified_life_return": True},
        {"verified_displacement": True},
        {"provenance": {"human_confirmed": True}},
        {"identity_conflict": True},
        {"rejected_observation_ids": ["rejected"]},
    ],
)
def test_protected_positions_and_their_interpolations_stay_fixed(index, slot, flags):
    inputs = scene()
    inputs[index]["frames"][slot]["players"][0].update(flags)
    result = calibrate(*inputs)
    assert ("u", slot * 50) not in result
    if slot == 2:
        assert {t for _, t in result} == {0, 200, 250, 300}
        assert training_pairs(*inputs[:3], [("u", 100, 1000, [30, 50])]) == []
    else:
        assert ("u", 200) in result


def test_suppressed_detection_cannot_anchor_calibration():
    inputs = scene()
    inputs[0]["observations"][1]["detections"][0]["suppressed_uids"] = ["u"]
    assert {t for _, t in calibrate(*inputs)} == {0, 200, 250, 300}


def test_preserve_reviewed_slots_and_fade_without_reusing_their_evidence():
    args = scene()
    previous = dict(
        accepted=[dict(player_uid="u", points=[dict(video_ms=100, position=[52, 47])])]
    )
    edits = calibrate(*args, previous=previous)
    assert {t for _, t in edits} == {0, 200, 250, 300}
    assert edits["u", 200][0] == pytest.approx(30.8 + 0.25 * 100 / 276)
    assert edits["u", 250][0] == pytest.approx(31 + 0.5 * 100 / 276)
    assert edits["u", 300][0] == pytest.approx(31.2 + 0.75 * 100 / 276)


@pytest.mark.parametrize(
    "case",
    [
        "overlap",
        "ambiguous",
        "team",
        "score",
        "bad_px",
        "stale_id",
        "prior",
        "dead",
        "cut",
        "invalid_roi",
    ],
)
def test_withhold_both_brackets_around_unreliable_center(case):
    raw, route, source, profile = scene()
    tick = raw["observations"][1]
    d = tick["detections"][0]
    p = route["frames"][2]["players"][0]
    if case == "overlap":
        tick["detections"].append(dict(d, detection_id="other", center_plot=[33, 50]))
    elif case == "ambiguous":
        p["identity_status"] = "ambiguous"
    elif case == "team":
        d["visual_team_uid"] = "B"
    elif case == "score":
        d["detector_score"] = 0.1
    elif case == "bad_px":
        d["center_px"][0] += 1
    elif case == "stale_id":
        p["observation_ids"] = ["0"]
    elif case == "prior":
        p["position_source"] = "prior_only"
    elif case == "dead":
        p["life_state"] = "dead"
    elif case == "cut":
        tick["cut"] = True
    elif case == "invalid_roi":
        tick["roi_px"][1] += 2
    assert {t for _, t in calibrate(raw, route, source, profile)} == {0, 200, 250, 300}


@pytest.mark.parametrize(
    "case", ["break", "segment", "nonlinear", "long", "reused", "cut"]
)
def test_interpolation_requires_exact_continuous_support(case):
    raw, route, source, profile = scene()
    p = route["frames"][1]["players"][0]
    if case == "break":
        p["break_before"] = True
    elif case == "segment":
        raw["observations"][0]["segment_id"] = 0
    elif case == "nonlinear":
        p["position"][1] += 1
    elif case == "long":
        for seq in (raw["frames"], raw["observations"], route["frames"]):
            for f in seq:
                f["video_ms"] *= 3
    elif case == "reused":
        p["support_ids"] = ["0", "0"]
    elif case == "cut":
        for seq in (route["frames"], raw["frames"]):
            seq[1]["cut"] = True
    edits = calibrate(raw, route, source, profile)
    assert ("u", route["frames"][1]["video_ms"]) not in edits
    assert ("u", 0) in edits


@pytest.mark.parametrize(
    "case",
    [
        "artwork",
        "detector",
        "projector",
        "rotated",
        "layout",
        "map",
        "landmark",
        "native",
        "size",
    ],
)
def test_different_projection_or_unsupported_layout_abstains(case):
    raw, route, source, profile = scene()
    model = profile["maps"]["ascent"]
    reg = source["registration"]
    if case == "artwork":
        model["overview_sha256"] = "f" * 64
    elif case == "detector":
        profile["center_sha256"] = "f" * 64
    elif case == "projector":
        model["projection"] = "future"
    elif case == "rotated":
        reg["homography"][0][1] = 0.01
    elif case == "layout":
        model["center"][0] += 0.03
    elif case == "map":
        source["map_name"] = "split"
    elif case == "landmark":
        reg["method"] = "landmark"
    elif case == "native":
        reg["native_size"] = [1366, 768]
    elif case == "size":
        model["span"][0] *= 1.2
    assert calibrate(raw, route, source, profile) == {}


def test_reject_mismatched_route_and_nonvisual_inputs():
    raw, route, source, profile = scene()
    raw["frames"][0]["video_ms"] = 4
    with pytest.raises(ValueError):
        calibrate(raw, route, source, profile)
    raw, route, source, profile = scene()
    raw["minimap_team_uid"] = "A"
    with pytest.raises(ValueError):
        calibrate(raw, route, source, profile)


def test_missing_native_size_abstains_instead_of_guessing_from_rect():
    args = scene()
    del args[2]["registration"]["native_size"]
    assert calibrate(*args) == {}


def test_recovered_peer_blocks_overlapping_interpolated_center():
    raw, route, source, profile = scene()
    previous = dict(
        accepted=[dict(player_uid="v", points=[dict(video_ms=50, position=[31, 50])])]
    )
    edits = calibrate(raw, route, source, profile, previous=previous)
    assert ("u", 50) not in edits
    assert ("u", 0) in edits and ("u", 100) in edits


@pytest.mark.parametrize(
    "case", ["reviewed_peer", "raw_dead", "raw_claim", "raw_conflict"]
)
def test_unreliable_native_anchor_is_excluded_from_training_and_both_brackets(case):
    raw, route, source, profile = scene()
    previous = None
    target, peer = raw["frames"][2]["players"]
    if case == "reviewed_peer":
        previous = dict(
            accepted=[
                dict(player_uid="v", points=[dict(video_ms=100, position=[30.4, 50])])
            ]
        )
    elif case == "raw_dead":
        target["life_state"] = "dead"
    elif case == "raw_claim":
        peer["observation_ids"] = ["2"]
    elif case == "raw_conflict":
        target["observation_ids"] = ["other"]
    edits = calibrate(raw, route, source, profile, previous=previous)
    assert {t for _, t in edits} == {0, 200, 250, 300}
    samples = [("u", t, t, [30, 50]) for t in (0, 100, 200)]
    pairs = training_pairs(raw, route, source, samples, previous=previous)
    assert len(pairs) == 2


def test_training_uses_larger_clearance_than_inference_for_a_reviewed_peer():
    raw, route, source, profile = scene()
    previous = dict(
        accepted=[dict(player_uid="v", points=[dict(video_ms=100, position=[35, 50])])]
    )
    assert ("u", 100) in calibrate(raw, route, source, profile, previous=previous)
    samples = [("u", 100, 100, [30, 50])]
    assert not training_pairs(raw, route, source, samples, previous=previous)


@pytest.mark.parametrize("tracked", [True, False])
def test_raw_owner_is_optional_and_checked_by_uid_instead_of_row_order(tracked):
    args = scene()
    players = args[0]["frames"][2]["players"]
    if not tracked:
        players[0].update(
            position=None, observation_ids=[], identity_status="unassigned"
        )
    players.reverse()
    assert len(calibrate(*args)) == 7
    assert len(training_pairs(*args[:3], [("u", 100, 100, [30, 50])])) == 1


@pytest.mark.parametrize("duplicate", [False, True])
def test_malformed_raw_roster_cannot_hide_a_competing_owner(duplicate):
    args = scene()
    players = args[0]["frames"][2]["players"]
    if duplicate:
        players[1]["player_uid"] = "u"
    else:
        players.pop()
    with pytest.raises(ValueError, match="native roster"):
        calibrate(*args)
    with pytest.raises(ValueError, match="native roster"):
        training_pairs(*args[:3], [("u", 100, 100, [30, 50])])


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "flag",
    [
        {"life_state": "dead"},
        {"life_segment_id": 2},
        {"boundary_reason": "relocation"},
        {"break_before": True},
    ],
)
def test_interpolation_checks_both_life_timelines_and_boundaries(side, flag):
    args = scene()
    args[side]["frames"][1]["players"][0].update(flag)
    edits = calibrate(*args)
    assert ("u", 50) not in edits
    assert ("u", 0) in edits and ("u", 100) in edits


@pytest.mark.parametrize("side", [0, 1])
def test_break_at_right_anchor_only_blocks_incoming_interpolation(side):
    args = scene()
    args[side]["frames"][2]["players"][0]["boundary_reason"] = "cut"
    edits = calibrate(*args)
    assert ("u", 50) not in edits
    assert ("u", 100) in edits and ("u", 150) in edits


def test_training_uses_exact_native_centers_and_original_snapshots():
    raw, route, source, _ = scene()
    rows = [
        ("u", 0, 0, [30, 50]),
        ("u", 50, 1000, [31, 50]),
        ("u", 100, 2000, [32, 50]),
    ]
    result = training_pairs(raw, route, source, rows)
    assert [r["target"] for r in result] == [[30, 50], [32, 50]]
    assert result[0]["native"] == pytest.approx([(28 + 0.3 * 276) / 720, 166 / 720])
    with pytest.raises(ValueError):
        training_pairs(raw, route, source, rows + rows)
    with pytest.raises(ValueError):
        training_pairs(raw, route, source, [("u", 1, 0, [30, 50])])


def test_fit_holds_out_complete_series_with_all_encodes():
    rows = []
    for series in ("1", "2", "3"):
        for i in range(120):
            x, y = i % 10 * 8 + 14, i // 10 * 6 + 14
            rows.append(
                dict(
                    series=series,
                    map_name="ascent",
                    center_sha256="b" * 64,
                    overview_sha256="a" * 64,
                    geometry=([166 / 720, 166 / 720], 276 / 720, 12 * 100 / 276),
                    native=[
                        (165 + (x - 50) * 2.76) / 720,
                        (166 + (y - 50) * 2.76) / 720,
                    ],
                    target=[100 - x, 100 - y] if series == "3" else [x, y],
                )
            )
    profile = fit_profile(rows + rows[-120:], exclude_series=[3])
    expected = scene()[3]["maps"]["ascent"]
    model = profile["maps"]["ascent"]
    assert model["center"] == pytest.approx(expected["center"])
    assert model["span"] == pytest.approx(expected["span"])
    assert model["samples"] == 240 and model["series"] == 2
    assert fit_profile(rows, exclude_series="3") == profile
    assert fit_profile(rows[:6])["maps"] == {}
    with pytest.raises(ValueError):
        fit_profile([rows[0]] * 120)
    with pytest.raises(ValueError):
        fit_profile(rows[:120] + [dict(rows[0], overview_sha256="f" * 64)])
    with pytest.raises(ValueError, match="incompatible minimap layouts"):
        fit_profile(rows[:120] + [dict(rows[0], geometry=([0.2, 0.2], 0.33, 4))])


def test_recorded_and_configured_artwork_must_agree():
    args = scene()
    args[1]["provenance"]["video_recovery"] = dict(
        registration=dict(overview_sha256="e" * 64)
    )
    assert calibrate(*args) == {}


def test_unlinked_faded_point_must_be_walkable(artwork):
    from .spatial_calibration_paths import constrain

    artwork.walk[100, 101] = False
    assert not constrain(artwork, [0], [{}], [[50, 50]], {0: [51, 50]}, [0.5], 200)


def test_missing_artwork_abstains(monkeypatch):
    monkeypatch.setattr(spatial_calibration, "registered_artwork", lambda _: None)
    assert calibrate(*scene()) == {}


def test_marker_only_tick_is_a_fixed_path_boundary():
    raw, route, source, profile = scene()
    profile["maps"]["ascent"]["center"][0] = 162.5 / 720
    raw["observations"].insert(
        2, dict(video_ms=150, round_uid="1-m1-r001", detections=[], view_valid=True)
    )
    edits = calibrate(raw, route, source, profile)
    assert ("u", 150) not in edits
    assert ("u", 200) in edits
    assert 30.8 < edits["u", 200][0] <= 30.6 + 0.4 + 1e-8
    assert edits["u", 300][0] > edits["u", 200][0]


def test_constrained_path_never_accelerates_an_overlimit_edge(artwork):
    from math import dist
    from .spatial_calibration_paths import constrain

    rng = np.random.default_rng(35)
    times = np.cumsum(rng.choice([16.7, 33.4, 66.8], size=300))
    points = (rng.normal(0, 0.2, size=(len(times), 2)).cumsum(axis=0) + 50).tolist()
    targets = {
        i: (np.asarray(point) + rng.normal(0, 0.45, 2)).tolist()
        for i, point in enumerate(points)
        if i % 13 != 0
    }
    weights = [float(i in targets) for i in range(len(times))]
    changes = constrain(
        artwork, times, [{} for _ in times], points, targets, weights, 200
    )
    assert changes and changes.keys() <= targets.keys()
    for i in range(1, len(times)):
        old = dist(points[i - 1], points[i])
        new = dist(changes.get(i - 1, points[i - 1]), changes.get(i, points[i]))
        assert new <= max(old, 0.008 * (times[i] - times[i - 1])) + 1e-8


def test_intermediate_wall_clips_both_offsets(artwork):
    from .physical_paths import _clear
    from .spatial_calibration_paths import constrain

    points = [[50, 50], [50.7, 50.7]]
    targets = {0: [50.5, 50], 1: [51.2, 50.7]}
    artwork.walk[101, 102] = False
    assert _clear(artwork, *points)
    assert not _clear(artwork, *targets.values())
    changes = constrain(artwork, [0, 100], [{}, {}], points, targets, [1, 1], 200)
    assert changes != targets
    assert _clear(artwork, changes.get(0, points[0]), changes.get(1, points[1]))
