from types import SimpleNamespace

import numpy as np
import pytest
from src.vod_enrichment import trajectory_v2 as v2


@pytest.mark.parametrize(("nearby_anchor", "admitted"), [(False, False), (True, True)])
def test_isolated_low_quality_portrait_needs_independent_support(nearby_anchor, admitted):
    sample = v2.Sample(1, 67, (10, 10), "weak", {"a": 0.56}, (), quality=0.23)
    anchor = v2.Sample(0, 0, (10 if nearby_anchor else 60, 10), "named", {"a": 1.0}, ())
    track = v2.Track([sample])
    candidates = v2.frame_candidates(
        [track], ["a"], {"a": [0, 0]}, {("a", 0): [anchor]}, additive=True, weighted=True
    )
    assert bool(candidates) == admitted
    if admitted:
        assert set(track.support["a"]) == {"named", "weak"}


def test_cutting_tracks_cannot_collect_an_extra_anchor_reward():
    samples = [
        v2.Sample(
            i, i * 67, (20.0, 20.0), str(i), {"a": p} if p else {}, (), quality=0.7
        )
        for i, p in enumerate([0.9, 0, 0.98, 0, 0.99])
    ]
    anchors = {("a", 0): [samples[0], samples[2], samples[4]]}

    def objective(groups):
        tracks = [v2.Track(g) for g in groups]
        candidates = v2.frame_candidates(
            tracks, ["a"], {"a": [0] * 5}, anchors, additive=True, weighted=True
        )
        assert len(candidates) == len(groups)
        return sum(weight for _, _, weight in candidates)

    whole = objective([samples])
    assert objective([samples[:2], samples[2:]]) == pytest.approx(whole - 0.05)
    assert objective([[s] for s in samples]) == pytest.approx(whole - 0.20)


def test_ownership_confidence_does_not_grow_with_identical_frames():
    for n in (1, 18):
        samples = [
            v2.Sample(i, i * 67, (1, 1), str(i), {"a": 0.61, "b": 0.5}, (), quality=0.8)
            for i in range(n)
        ]
        tracks = [v2.Track(samples)]
        epochs = {uid: [0] * n for uid in ("a", "b")}
        c = v2.frame_candidates(
            tracks, epochs, epochs, {}, additive=True, weighted=True
        )
        chosen = v2.assign(tracks, c, epochs)
        assert chosen[0][1] == pytest.approx(0.11)
        assert (
            v2.measured_points(tracks, c, chosen)["a"][0]["identity_status"]
            == "ambiguous"
        )


def test_sparse_speed_exclusion_does_not_change_track_or_epoch_boundaries():
    samples = [
        v2.Sample(i, t, (x, 10), str(i), {"a": 0.95}, ())
        for i, (t, x) in enumerate([(0, 5), (500, 60), (1000, 61)])
    ]
    tracks = [v2.Track([s]) for s in samples]
    c = [(i, "a", 1.0) for i in range(3)]
    stats = {}
    assert len(v2.assign(tracks, c, {"a": [0] * 3}, speed_window=350)) == 3
    assert (
        len(v2.assign(tracks, c, {"a": [0] * 3}, speed_window=1500, diagnostics=stats))
        == 2
    )
    assert stats["constraint_rows"] == 2
    assert len(v2.assign(tracks, c, {"a": [0, 1, 1]}, speed_window=2000)) == 3



@pytest.mark.parametrize(
    ("sample_count", "left_count", "presolve"),
    [(200, 100, True), (450, 225, False), (1000, 60, True)],
)
def test_dense_ownership_preserves_the_model_when_skipping_presolve(
    monkeypatch, sample_count, left_count, presolve
):
    tracks = [
        v2.Track([v2.Sample(i, i, (10 if i < left_count else 90, 10), str(i), {}, ())])
        for i in range(sample_count)
    ]
    candidates = [(i, "a", 1.0) for i in range(sample_count)]
    diagnostics = {}

    def solve(objective, *, integrality, bounds, constraints, options):
        expected_options = {"mip_rel_gap": 0.001}
        if not presolve:
            expected_options["presolve"] = False
        assert options == expected_options
        rows = left_count * (sample_count - left_count)
        assert constraints.A.shape == (rows, sample_count)
        np.testing.assert_array_equal(objective, -np.ones(sample_count))
        np.testing.assert_array_equal(integrality, np.ones(sample_count))
        assert bounds.lb.item() == 0 and bounds.ub.item() == 1
        result = np.arange(sample_count) >= left_count
        assert np.all(constraints.A @ result <= constraints.ub)
        result[left_count - 1] = True
        assert np.any(constraints.A @ result > constraints.ub)
        result[left_count - 1] = False
        return SimpleNamespace(success=True, x=result)

    monkeypatch.setattr(v2, "milp", solve)
    chosen = v2.assign(
        tracks, candidates, {"a": [0] * sample_count}, speed_window=2000, diagnostics=diagnostics
    )
    assert set(chosen) == set(range(left_count, sample_count))
    assert diagnostics["milp_presolve"] is presolve
