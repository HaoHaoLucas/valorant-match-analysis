"""Synthetic checks for optional covered portrait recovery. No video assets."""

from copy import deepcopy
import cv2
import numpy as np
import pytest
from src.vod_enrichment import trajectory_covered_paths as paths
from src.vod_enrichment import trajectory_covered_visual as visual


REG = {
    "rect": [0, 0, 360, 360],
    "homography": [[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]],
}


def witness(t, **kwargs):
    return dict(
        {
            "peer": "friend",
            "uid": "hidden",
            "t": t,
            "n": 55,
            "q": 0.95,
            "v": 0.98,
            "margin": 8,
            "loss": 20,
            "fac": 0.85,
            "xy": [100 + t / 200, 100],
            "did": f"sample-{t}",
        },
        **kwargs,
    )


def test_skill_glyph_is_only_counterevidence():
    mark = np.zeros((35, 35, 3), np.uint8)
    cv2.circle(mark, (17, 17), 8, (230, 210, 5), 1)
    cv2.circle(mark, (17, 17), 3, (255, 255, 255), -1)
    assert visual.is_glyph(visual.glyph(mark, [17, 17]))
    for image in (np.full_like(mark, 200), np.zeros_like(mark)):
        assert not visual.is_glyph(visual.glyph(image, [17, 17]))
    assert not visual.is_glyph(visual.glyph(mark, [1, 1]))


def test_exposed_pixels_bound_the_search():
    assert visual.soft(witness(100, n=22))
    assert not visual.hard(witness(100, n=22))
    assert not visual.hard(witness(100, margin=5.6))
    assert not visual.hard(witness(100, fac=0.4))
    assert visual.hard(witness(100))
    assert (
        visual.measure(
            np.zeros((50, 50, 3), np.uint8),
            {"friend": np.zeros((21, 21, 3), np.uint8)},
            "friend",
            [2, 2],
        )
        is None
    )


def test_stationary_prefix_and_unseen_tail_are_never_extrapolated():
    samples = [witness(t) for t in range(1100, 2001, 100)]
    fit = visual.tail_track(samples, 0, 2000, REG, 1)
    assert (fit["start"], fit["stop"]) == (1100, 2000)
    assert not visual.tail_track(samples[:-1], 0, 2000, REG, 1)
    assert not visual.tail_track(samples[:3] + samples[5:], 0, 2000, REG, 1)
    assert not visual.tail_track(samples + [samples[-1]], 0, 2000, REG, 1)
    assert not visual.tail_track(
        samples + [witness(1350, peer="other")], 0, 2000, REG, 1
    )


def test_slot_uses_only_exterior_anchors_but_requires_interior_corroboration():
    outside = [witness(t) for t in (100, 200, 300, 2200, 2300, 2400)]
    strong = [witness(t) for t in (1600, 1700, 1800)]
    thin = [witness(t, n=22) for t in (700, 1100)]
    rows = outside + strong + thin
    fit = visual.witness_track(rows, 400, 2100, REG, 1)
    assert fit["hard_counts"] == [3, 3, 3]
    assert (fit["start"], fit["stop"]) == (300, 2200)
    assert not visual.witness_track(outside + strong, 400, 2100, REG, 1)
    assert not visual.witness_track(outside + thin, 400, 2100, REG, 1)
    assert not visual.witness_track(rows[1:], 400, 2100, REG, 1)
    assert not visual.witness_track(rows + [rows[0]], 400, 2100, REG, 1)
    assert not visual.witness_track(
        rows + [witness(1400, peer="other")], 400, 2100, REG, 1
    )
    assert not visual.witness_track(
        rows + [witness(1200, xy=[130, 120])], 400, 2100, REG, 1
    )


def state(t, method):
    return dict(
        player_uid="hidden",
        life_state="alive",
        position=[25.0, 25.0],
        position_source="tracked",
        identity_status="ambiguous",
        method=method,
        observation_ids=[f"id-{t}"],
        identity_candidates=["hidden"],
    )


def fake_burst():
    times = [0, 100, 200, 1200, 1300]
    states = [state(t, "v2_track_assignment") for t in times]
    ids = ["id-0", "id-100"]
    for p in states[:2]:
        p["identity_support_ids"] = ids
    for p in states[2:4]:
        p.update(
            method=paths.PRIOR,
            position_source="prior_only",
            observation_ids=[],
            support_ids=ids[1:],
        )
    states[4].update(
        method="expired_observer_prior",
        position=None,
        observation_ids=[],
        break_before=True,
    )
    obs = {}
    for t in times[:2]:
        d = dict(
            detection_id=f"id-{t}",
            center_px=[100, 100],
            center_plot=[25.0, 25.0],
            visual_team_uid="team",
            visual_identity_scores={"hidden": 0.05 if t == 0 else 0.7},
        )
        extra = [
            dict(detection_id=f"extra-{i}", visual_identity_scores={"other": 0.02})
            for i in range(20)
        ]
        obs[t] = dict(detections=[d] + extra)
    return (
        times,
        obs,
        times[:2],
        dict(zip(times, range(len(times)))),
        states,
        "team",
        2,
        3,
        REG,
        1,
    )


@pytest.mark.parametrize(
    "fault",
    [
        "ordinary",
        "named",
        "observed",
        "stale",
        "trusted",
        "single",
        "identity",
        "death",
    ],
)
def test_background_requires_two_disputed_anchors_and_one_expiring_prior(fault):
    args = fake_burst()
    assert paths._burst(*args)
    states = args[4]
    obs = args[1]
    if fault == "ordinary":
        obs[100]["detections"] = obs[100]["detections"][:10]
    if fault == "named":
        obs[100]["detections"][0]["named_pov_evidence"] = {"player_uid": "hidden"}
    if fault == "observed":
        states[2]["observation_ids"] = ["claim"]
    if fault == "stale":
        states[3]["support_ids"] = ["another"]
    if fault == "trusted":
        states[1]["identity_status"] = "assigned"
    if fault == "single":
        states[1]["identity_support_ids"] = ["id-100"]
    if fault == "identity":
        obs[0]["detections"][0]["visual_identity_scores"]["hidden"] = 0.96
    if fault == "death":
        states[3]["life_state"] = "dead"
    assert not paths._burst(*args)


def test_no_decode_for_single_team_unbound_or_empty_input():
    roster = [{"player_uid": "hidden", "agent": "alpha"}]
    raw = dict(
        roster=roster, avatar_diameter_px=18, provenance={"media_sha256": "asset"}
    )
    routes = {"frames": []}
    source = dict(media_sha256="asset", avatar_diameter_px=18, registration=REG)
    for bad_raw, bad_routes, bad_source in (
        (dict(raw, minimap_team_uid="a"), routes, source),
        (raw, dict(routes, minimap_team_uid="a"), source),
        (raw, routes, dict(source, media_sha256="different")),
        (raw, routes, dict(source, avatar_diameter_px=14)),
        (raw, routes, None),
        (raw, routes, source),
    ):
        result = paths.propose_covered_paths(
            bad_raw,
            bad_routes,
            surface=object(),
            source=bad_source,
            read=lambda *_: pytest.fail("unexpected decoder"),
        )
        assert not result["proposals"]


def test_pts_mismatch_is_rejected_before_template_or_identity_search():
    c = dict(
        uid="hidden",
        kind=paths.SLOT,
        scale=1,
        stamps=[110],
        refs={},
        timeline=(None,) * 7,
    )
    for stamps in ({}, {110: (120, None)}, {110: (float("nan"), None)}):
        rec = {}
        assert paths._evaluate({}, c, stamps, rec) is None
        assert rec["status"] == "missing_or_wrong_pts"


def test_replacement_is_atomic_and_preserves_life_and_old_prefix(monkeypatch):
    times = [0, 100, 200, 300]
    states = [
        dict(
            state(t, paths.PRIOR),
            position_source="prior_only",
            observation_ids=[],
            support_ids=["old"],
            life_segment_id="segment",
            uncertainty={"radius_percent": 30},
        )
        for t in times
    ]
    original = deepcopy(states)
    c = dict(
        kind=paths.PRIOR,
        uid="hidden",
        a=0,
        b=3,
        states=states,
        timeline=(None, times, {t: i for i, t in enumerate(times)}),
    )
    track = dict(
        start=100,
        stop=300,
        from_xy=[10, 20],
        to_xy=[11, 20],
        support=[witness(t) for t in times[1:]],
    )
    rec = dict(ref_ids={"hidden": ["target-portrait"]})

    class Surface:
        def __init__(self, blocked=False):
            self.blocked = blocked

        def distance_at(self, xy):
            return 5 if self.blocked and xy[0] == 10.5 else 0

    monkeypatch.setattr(paths, "carrier_conflict", lambda *_: False)
    changes = paths._replacements({}, c, Surface(), track, rec, 0)
    assert [p["video_ms"] for p in changes] == times[1:]
    assert states == original
    assert changes[0]["replacement"]["break_before"]
    for item in changes:
        p = item["replacement"]
        assert p["life_segment_id"] == "segment" and p["life_state"] == "alive"
        assert p["uncertainty"]["radius_percent"] >= 30
        assert (
            p["position_source"] == "interpolated"
            and p["identity_status"] == "ambiguous"
        )
        assert p["observation_ids"] == [] and "old" not in p["support_ids"]
    assert not paths._replacements({}, c, Surface(True), track, rec, 0)
    monkeypatch.setattr(paths, "carrier_conflict", lambda *_: True)
    assert not paths._replacements({}, c, Surface(), track, rec, 0)
    assert states == original


@pytest.mark.parametrize(
    "change",
    [
        {"xy": [116, 100]},
        {"peer_xy": [104, 100], "xy": [110, 100]},
        {"n": 64},
        {"n": 65.0},
        {"fac": float("nan")},
        {"loss": -1},
        {"margin": 5},
        {"peer_xy": None},
        {"xy": [1, 2, 3]},
    ],
)
def test_covered_replay_binds_refined_center_and_actual_exposed_area(change):
    detection = dict(center_px=[100.5, 100.5])
    row = witness(0, xy=[106, 100], peer_xy=[100, 100], n=65)
    assert visual.consistent_witness(row, detection, REG, 1)
    assert not visual.consistent_witness(dict(row, **change), detection, REG, 1)
