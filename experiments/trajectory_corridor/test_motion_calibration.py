"""Motion estimates use native seconds, unique evidence and immutable boundaries."""

from copy import deepcopy
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import spatial_calibration as spatial
from .motion_calibration import stabilize_track
from .test_spatial_calibration import scene


@pytest.fixture
def surface(monkeypatch):
    floor = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(spatial, "registered_artwork", lambda _: floor)
    return floor


def samples(
    times,
    *,
    xy=None,
    accepted=None,
    measured=None,
    isolated=None,
    assigned=None,
    breaks=(),
    offset=(0.0, 0.0),
):
    n = len(times)
    allowed = set(range(n)) if accepted is None else set(accepted)
    fit = allowed if assigned is None else set(assigned)
    det = fit if measured is None else set(measured)
    solo = det if isolated is None else set(isolated)

    def mask(slots):
        return [i in slots for i in range(n)]

    return stabilize_track(
        times,
        xy if xy is not None else [[50.0, 60.0]] * n,
        mask(allowed),
        mask(fit),
        mask(det),
        mask(solo),
        mask(breaks),
        [1, 1],
        offset,
    )


@pytest.mark.parametrize("shift", [0, 12_000_000])
def test_irregular_pts_and_constant_motion_have_no_smoothing_error(shift):
    times = [0, 33.3, 70.0, 104.0, 172.5, 204.0, 238.0, 282.2, 324.1]
    xy = [[20 + 0.004 * t, 30 - 0.002 * t] for t in times]
    assert not samples([t + shift for t in times], xy=xy, measured=[0, 2, 4, 6, 8])


def test_jitter_fit_has_measurements_on_each_side_and_bounded_change():
    times = [100 * i for i in range(7)]
    xy = [[25.0, 30.0] for _ in times]
    xy[3] = [26.0, 30.0]
    fit = samples(times, xy=xy)
    assert fit[3] == pytest.approx([25.7, 30.0])
    assert 0 not in fit and 6 not in fit
    assert all(dist(xy[i], p) <= 0.30000001 for i, p in fit.items())
    for side in ([0, 1, 2, 3], [3, 4, 5, 6], [0, 6]):
        assert 3 not in samples(times, xy=xy, measured=side)
    assert 3 not in samples(times, xy=xy, breaks=[3])
    assert 3 not in samples(times, xy=xy, breaks=[4])


def test_abrupt_jump_not_used_as_a_velocity_sample():
    times = [100 * i for i in range(6)]
    xy = [[25.0, 30.0]] * 3 + [[40.0, 30.0]] * 3
    assert not samples(times, xy=xy)
    assert not samples(
        [0, 100, 200, 321, 421, 521], xy=[[25.0, 30.0]] * 3 + [[25.2, 30.0]] * 3
    )


def test_geometry_decays_on_elapsed_time_without_reassigning_a_prior():
    times = [100 * i for i in range(15)]
    edit = samples(times, measured=[0], assigned=[0], offset=[1.0, 0.0])
    assert edit[0] == pytest.approx([50.8, 60])
    assert edit[6] == pytest.approx([50.4, 60])
    assert set(edit) == set(range(12))
    assert samples(times, measured=[0], isolated=[], offset=[1.0, 0.0])[
        0
    ] == pytest.approx([50.4, 60])
    assert not samples(times, measured=[], offset=[1.0, 0.0])
    before = samples(
        times,
        measured=[0],
        accepted=[i for i in range(15) if i != 3],
        offset=[1.0, 0.0],
    )
    assert set(before) == {0, 1, 2}
    assert set(samples(times, measured=[0], breaks=[3], offset=[1.0, 0.0])) == {0, 1, 2}
    assert set(samples(times, measured=[14], breaks=[12], offset=[1.0, 0.0])) == {
        12,
        13,
        14,
    }


def test_ambiguous_center_cannot_pull_an_observed_path():
    times = [50 * i for i in range(7)]
    xy = [[40.0, 50.0]] * 3 + [[40.6, 49.6]] + [[40.0, 50.0]] * 3
    assert not samples(times, xy=xy, assigned=[0, 1, 2, 4, 5, 6])


def test_stabilization_is_explicit_and_preserves_the_original_grid(surface):
    args = scene()
    raw, route, source, profile = args
    before = deepcopy(args)
    old = spatial.calibrate(*args)
    new = spatial.calibrate(*args, stabilize=True)
    assert args == before
    assert old == spatial.calibrate(*args, stabilize=False)
    assert old.keys() == new.keys()
    assert new["u", 0] == pytest.approx([30 + 0.8 * 100 / 276, 50])
    assert new["u", 150] == pytest.approx(
        [30.6 + 0.8 * (1 - 50 / 1200) * 100 / 276, 50]
    )
    assert all(0 <= x <= 100 for p in new.values() for x in p)


@pytest.mark.parametrize("stream", [0, 1])
@pytest.mark.parametrize(
    "flag",
    [
        "verified_displacement",
        "verified_life_return",
        "human",
        "life",
        "rejected",
        "conflict",
    ],
)
def test_protected_slot_remains_fixed_in_either_stream(surface, stream, flag):
    args = scene()
    row = args[stream]["frames"][2]["players"][0]
    if flag == "human":
        row["provenance"] = {"human_confirmed": True}
    elif flag == "life":
        row["life_state"] = "dead"
    elif flag == "rejected":
        row["rejected_observation_ids"] = ["old"]
    elif flag == "conflict":
        row["identity_conflict"] = True
    else:
        row[flag] = True
    assert ("u", 100) not in spatial.calibrate(*args, stabilize=True)


def test_recorded_review_and_artwork_are_hard_constraints(surface):
    args = scene()
    previous = {
        "accepted": [
            dict(player_uid="u", points=[dict(video_ms=100, position=[30.4, 50])])
        ]
    }
    edits = spatial.calibrate(*args, previous=previous, stabilize=True)
    assert ("u", 100) not in edits
    for t, p in edits.items():
        if t[1] in (50, 150):
            assert dist(p, [30.4, 50]) <= 0.4 + 1e-8
    surface.walk[:] = False
    assert spatial.calibrate(*args, stabilize=True) == {}


@pytest.mark.parametrize(
    "reason",
    ["owner", "pixels", "team", "invalid", "absent", "excluded", "segment", "conflict"],
)
def test_a_disputed_measurement_never_inherits_a_correction(surface, reason):
    args = scene()
    raw, route = args[:2]
    f = raw["frames"][2]
    t = raw["observations"][1]
    det = t["detections"][0]
    if reason == "owner":
        f["players"][1]["observation_ids"] = ["2"]
    if reason == "pixels":
        det["center_px"][0] += 3
    if reason == "team":
        det["visual_team_uid"] = "B"
    if reason == "invalid":
        t["cut"] = True
    if reason == "absent":
        t["detections"] = []
    if reason == "excluded":
        det["pov_uids"] = ["v"]
    if reason == "segment":
        del t["segment_id"]
    if reason == "conflict":
        f["players"][0]["observation_ids"] = ["other"]
    edits = spatial.calibrate(*args, stabilize=True)
    assert ("u", 100) not in edits


def test_no_measurement_leaks_across_a_detector_segment(surface):
    args = scene()
    raw, route = args[:2]
    for tick in raw["observations"][1:]:
        tick["segment_id"] = 2
    for frame in route["frames"][2:]:
        p = frame["players"][0]
        p.update(
            observation_ids=[],
            identity_status="ambiguous",
            position_source="prior_only",
            method="v2_last_or_next_location",
        )
    edits = spatial.calibrate(*args, stabilize=True)
    assert edits and all(t < 100 for _, t in edits)


@pytest.mark.parametrize("stabilize", [False, True])
def test_cross_round_cells_cannot_be_restored_by_a_calibration(surface, stabilize):
    from .phase_alignment import protected_times

    raw, route, source, profile = scene()
    cell = {"player_uid": "u", "video_ms": 150}
    review = {"accepted": [], "invalidated_positions": [cell]}
    result = spatial.calibrate(
        raw, route, source, profile, previous=review, stabilize=stabilize
    )
    assert ("u", 150) not in result
    assert protected_times(raw, route, previous=review) == {150}
    review["accepted"].append(
        {"player_uid": "u", "points": [dict(video_ms=150, position=[30, 50])]}
    )
    with pytest.raises(ValueError, match="Cannot invalidate"):
        spatial.calibrate(
            raw, route, source, profile, previous=review, stabilize=stabilize
        )


def test_an_original_claim_lost_in_the_solution_cannot_be_reinterpreted(surface):
    raw, route, source, profile = scene()
    raw["frames"][3]["players"][0].update(
        observation_ids=["omitted"], position_source="observed"
    )
    assert ("u", 150) not in spatial.calibrate(
        raw, route, source, profile, stabilize=True
    )


def test_ambiguous_prior_receives_only_the_coordinate_offset(surface):
    args = scene()
    p = args[1]["frames"][3]["players"][0]
    p.update(
        identity_status="ambiguous",
        position_source="prior_only",
        method="v2_last_or_next_location",
    )
    p["position"] = [30.6, 50.15]
    before = deepcopy(args)
    result = spatial.calibrate(*args, stabilize=True)
    assert args == before
    assert result["u", 150][1] == pytest.approx(50.15)


def test_intermediate_points_do_not_duplicate_the_credit_for_one_detector(surface):
    args = scene()
    route = args[1]
    for f in route["frames"]:
        if f["video_ms"] % 100 == 50:
            f["players"][0]["position"][1] += 0.2
    edits = spatial.calibrate(*args, stabilize=True)
    for t in range(0, 301, 100):
        assert edits["u", t][1] == pytest.approx(50)
