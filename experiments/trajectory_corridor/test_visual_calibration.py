"""Synthetic visual calibration and offline training checks."""

from copy import deepcopy
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import spatial_calibration as spatial
from . import visual_calibration_model as model
from .spatial_calibration_fit import fit_profile as geometry_profile
from .spatial_calibration_fit import training_pairs as geometry_pairs
from .test_spatial_calibration import scene
from .visual_calibration import _estimate, calibrate
from .visual_calibration_fit import fit_profile, training_pairs


@pytest.fixture
def floor(monkeypatch):
    art = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(spatial, "registered_artwork", lambda _: art)
    return art


def inputs(scale=1):
    args = scene(scale)
    profile = args[-1]
    profile["visual"] = dict(
        schema=model.SCHEMA,
        spatial_digest=model.spatial_digest(profile),
        agents=["sage"],
        image_size=640,
        weights=[[0.0, 0.1]] + [[0.0, 0.0] for _ in range(9)],
    )
    return args


@pytest.mark.parametrize("scale", [1, 1.5])
def test_visual_adjustment_preserves_slots_and_inputs(floor, scale):
    args = inputs(scale)
    before = deepcopy(args)
    old = spatial.calibrate(*args, stabilize=True)
    new = calibrate(*args)
    assert args == before
    assert new.keys() == old.keys()
    assert new["u", 100][1] > old["u", 100][1]
    assert new["u", 50][1] > old["u", 50][1]
    assert all(dist(old[key], xy) <= 0.1500001 for key, xy in new.items())
    assert all(
        dist(new["u", t], new["u", t + 50]) <= 0.400001 for t in range(0, 300, 50)
    )


def test_visual_replay_flag_vetoes_clean_upstream(floor):
    args = inputs()
    args[1]["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="do not match"):
        calibrate(*args)
    with pytest.raises(ValueError, match="do not match"):
        training_pairs(*args[:3], [("u", 100, 200, [30.4, 50])])


@pytest.mark.parametrize("score", [0.99, float("nan")])
def test_replayed_id_cannot_change_live_score_or_training_pairs(floor, score):
    raw, route, source, profile = args = inputs()
    profile["visual"]["weights"][:2] = [[0, 0], [0, 0.1]]
    tick = raw["observations"][-1]
    tick["broadcast_replay"] = True
    snapshots = [("u", 300, 1300, [31.2, 50]), ("u", 0, 1000, [30, 50])]
    before = calibrate(*args)
    pairs = training_pairs(raw, route, source, snapshots)
    assert len(pairs) == 1 and pairs[0]["detector_score"] == 0.9
    assert ("u", 0) in before
    tick["detections"][0].update(detection_id="0", detector_score=score)
    assert calibrate(*args) == before
    assert training_pairs(raw, route, source, iter(snapshots)) == pairs


def test_training_uses_the_matched_id_and_pts_in_snapshot_order():
    raw, route, source, _ = inputs()
    raw["observations"][2]["detections"][0]["detector_score"] = 0.7
    samples = [
        ("u", 200, 1200, [30.8, 50]),
        ("u", 50, 1050, [30.2, 50]),
        ("u", 0, 1000, [30, 50]),
    ]
    args = raw, route, source
    rows = training_pairs(*args, iter(samples))
    assert [(r["agent"], r["detector_score"]) for r in rows] == [
        ("sage", 0.7),
        ("sage", 0.9),
    ]
    assert [
        {k: v for k, v in r.items() if k not in ("agent", "detector_score")}
        for r in rows
    ] == geometry_pairs(*args, samples)
    with pytest.raises(ValueError, match="Repeated snapshot"):
        training_pairs(*args, [samples[0], samples[0]])
    with pytest.raises(ValueError, match="Unmatched"):
        training_pairs(*args, [("u", 201, 1200, [30.8, 50])])


def test_previous_review_is_a_fixed_boundary_in_training_and_application(floor):
    args = inputs()
    previous = dict(
        accepted=[
            dict(player_uid="u", points=[dict(video_ms=100, position=[30.4, 50])])
        ]
    )
    assert not training_pairs(
        *args[:3], [("u", 100, 200, [30.4, 50])], previous=previous
    )
    result = calibrate(*args, previous=previous)
    assert ("u", 100) not in result
    for key in (("u", 50), ("u", 150)):
        if key in result:
            assert dist(result[key], [30.4, 50]) <= 0.400001


@pytest.mark.parametrize("stream", [0, 1])
@pytest.mark.parametrize(
    "flags",
    [
        dict(provenance=dict(human_confirmed=True)),
        dict(verified_displacement=True),
        dict(verified_life_return=True),
        dict(life_state="dead"),
        dict(rejected_observation_ids=["other"]),
        dict(identity_conflict=True),
    ],
)
def test_protected_detection_cannot_vote_or_receive(floor, stream, flags):
    args = inputs()
    args[stream]["frames"][2]["players"][0].update(flags)
    assert ("u", 100) not in calibrate(*args)
    assert not training_pairs(*args[:3], [("u", 100, 200, [30.4, 50])])


def test_contested_owner_and_crowded_visibility(floor):
    raw, route, source, profile = args = inputs()
    raw["frames"][2]["players"][1]["observation_ids"] = ["2"]
    assert ("u", 100) not in calibrate(*args)
    assert not training_pairs(raw, route, source, [("u", 100, 200, [30.4, 50])])
    for f in route["frames"]:
        f["players"][1]["position"] = [30.5, 50]
    assert calibrate(*args) == spatial.calibrate(*args, stabilize=True)


@pytest.mark.parametrize(
    "change",
    [
        dict(identity_status="ambiguous"),
        dict(position_source="prior_only"),
        dict(method="unconfirmed"),
        dict(position=None),
    ],
)
def test_ambiguous_prior_and_missing_slots_stay_at_the_motion_baseline(floor, change):
    args = inputs()
    args[1]["frames"][1]["players"][0].update(change)
    old = spatial.calibrate(*args, stabilize=True)
    new = calibrate(*args)
    assert old.keys() == new.keys()
    assert old.get(("u", 50)) == new.get(("u", 50))


@pytest.mark.parametrize(
    "boundary",
    ["detector", "route", "native", "raw-life", "unknown", "raw-replay", "interval"],
)
def test_a_discontinuity_blocks_visual_support(floor, boundary):
    raw, route, source, profile = args = inputs()
    weights = profile["visual"]["weights"]
    weights[0] = [0, 0]
    weights[1] = [0, 0.1]
    raw["observations"][0]["detections"][0]["detector_score"] = 0.99
    if boundary == "detector":
        for tick in raw["observations"][1:]:
            tick["segment_id"] = 2
    if boundary == "route":
        route["frames"][2]["players"][0]["boundary_reason"] = "transition"
    if boundary == "native":
        raw["frames"][2]["players"][0]["break_before"] = True
    if boundary == "raw-life":
        for f in raw["frames"][2:]:
            f["players"][0]["life_segment_id"] = 2
    if boundary == "unknown":
        route["frames"][1]["players"][0]["identity_status"] = "ambiguous"
    if boundary == "raw-replay":
        raw["frames"][1].update(
            broadcast_replay=True, validity={"broadcast_replay": False}
        )
        route["frames"][1].update(validity={"broadcast_replay": True})
    if boundary == "interval":
        raw["broadcast_replay_intervals_ms"] = [[20, 30]]
    old = spatial.calibrate(*args, stabilize=True)
    new = calibrate(*args)
    assert old["u", 0] != new["u", 0]
    assert old["u", 100] == new["u", 100]


def test_registered_artwork_rejects_visual_offset(floor):
    args = inputs()
    profile = args[-1]
    profile["maps"]["ascent"]["center"][1] = 165.4 / 720
    profile["visual"]["spatial_digest"] = model.spatial_digest(profile)
    floor.walk[101:] = False
    floor.distance[101:] = 1.0
    result = calibrate(*args)
    assert result
    assert all(floor.distance_at(p) <= 0.55 for p in result.values())


def test_temporal_weights_use_real_pts_and_stop_at_the_support_horizon():
    times = np.array([0.0, 50.0, 200.0, 300.0, 550.0]) + 12_000_000
    xy = np.full((5, 2), 50.0)
    visual = np.zeros_like(xy)
    visual[0] = [0.1, 0]
    step = _estimate(times, xy, np.arange(5) == 0, np.zeros(5), visual)
    assert step[2, 0] == pytest.approx(0.05 * (1 - (200 / 300) ** 2) ** 2)
    assert not step[3:].any()
    assert not _estimate(times, xy, np.arange(5) == 0, np.arange(5), visual)[1:].any()


def test_quiet_fit_requires_both_sides_and_small_motion():
    xy = np.full((7, 2), 50.0)
    xy[3, 0] += 0.10

    def estimate():
        return _estimate(
            np.arange(7) * 100.0, xy, np.ones(7, bool), np.zeros(7), np.zeros_like(xy)
        )

    step = estimate()
    assert not step[[0, -1]].any()
    assert -0.10 < step[3, 0] < 0
    xy[3, 0] += 0.5
    assert not estimate()[3].any()


def examples():
    for series in ("1", "2", "3"):
        for name in ("ascent", "haven"):
            for i in range(25):
                x, y = 15 + i % 5 * 16, 15 + i // 5 * 16
                for agent, delta in (("sage", 0.08), ("omen", -0.08)):
                    yield dict(
                        series=series,
                        map_name=name,
                        agent=agent,
                        detector_score=0.9,
                        center_sha256="b" * 64,
                        overview_sha256="a" * 64,
                        geometry=([166 / 720, 166 / 720], 276 / 720, 12 * 100 / 276),
                        native=[(28 + x * 2.76) / 720, (28 + y * 2.76) / 720],
                        target=[x + delta, y],
                    )


def test_series_keys_match_across_exclusion_weights_and_support():
    rows = list(examples())
    mixed = [
        dict(r, series=int(r["series"])) if i % 3 else r for i, r in enumerate(rows)
    ]
    assert fit_profile(mixed) == fit_profile(rows)
    assert geometry_profile(mixed, exclude_series="3") == geometry_profile(
        rows, exclude_series=3
    )
    two = [dict(r, series=1) if r["series"] == "3" else r for r in rows]
    assert geometry_profile(two)["maps"]["ascent"]["series"] == 2
    with pytest.raises(ValueError, match="cross-series"):
        fit_profile(two)


def test_all_encodes_of_the_excluded_series_stay_out_of_both_fits():
    rows = list(examples())
    held = [dict(r, series="4", agent="unknown", target=[1, 2]) for r in rows]
    profile = fit_profile(rows + held + held, exclude_series=4)
    assert profile == fit_profile(rows)
    assert {k: v for k, v in profile.items() if k != "visual"} == geometry_profile(rows)
    params = model.parameters(profile)
    assert model.predict(params, "sage", [[50, 50]], [0.9])[0, 0] > 0
    assert model.predict(params, "omen", [[50, 50]], [0.9])[0, 0] < 0
    assert not model.predict(params, "unknown", [[50, 50]], [0.9]).any()
    with pytest.raises(ValueError, match="cross-series"):
        fit_profile(rows, exclude_series="3")
    with pytest.raises(ValueError, match="cross-series"):
        fit_profile([r for r in rows if r["map_name"] == "ascent"])


@pytest.mark.parametrize(
    "defect", ["schema", "shape", "nonfinite", "size", "geometry", "duplicate"]
)
def test_malformed_and_mismatched_models_fail_closed(floor, defect):
    args = inputs()
    profile = args[-1]
    visual = profile["visual"]
    if defect == "schema":
        del profile["visual"]
    if defect == "shape":
        visual["weights"].pop()
    if defect == "nonfinite":
        visual["weights"][0][0] = float("nan")
    if defect == "size":
        visual["image_size"] = 320
    if defect == "geometry":
        profile["maps"]["ascent"]["center"][0] += 0.001
    if defect == "duplicate":
        visual["agents"] *= 2
    with pytest.raises(ValueError):
        calibrate(*args)
