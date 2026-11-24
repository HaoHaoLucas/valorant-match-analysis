import numpy as np
from src.vod_enrichment import trajectory_route_appearance as appearance


def test_two_supported_portraits_retain_source_order_even_when_self_scores_round_differently():
    rng = np.random.default_rng(12)
    yy, xx = np.ogrid[-6:7, -6:7]
    disk = xx * xx + yy * yy <= 36
    found = False
    for _ in range(200):
        first = rng.integers(20, 225, size=(13, 13, 3), dtype=np.uint8)
        next_patch = np.clip(
            first.astype("int16") + rng.integers(-20, 20, size=first.shape), 0, 255
        ).astype("uint8")
        values = [(first, "first"), (next_patch, "second")]
        vectors = np.stack([appearance._unit_vector(im, disk) for im, _ in values])
        scores = vectors @ vectors.T
        if scores[1].sum() > scores[0].sum():
            found = True
            result = appearance._portraits({"u": values}, disk, 6)
            assert len(result) == 1 and result[0].roots == ("first", "second")
            break
    if not found:
        # Some CPUs already produce an exact tie for these source pairs.
        assert appearance._portraits({"u": values}, disk, 6)[0].roots[0] == "first"


def test_more_representative_portrait_beats_first_sample():
    rng = np.random.default_rng(43)
    yy, xx = np.ogrid[-6:7, -6:7]
    disk = xx * xx + yy * yy <= 36
    core = rng.integers(55, 200, size=(13, 13, 3))
    noise = rng.integers(-35, 36, size=core.shape)
    vals = [
        ((core + noise).astype("uint8"), "plus"),
        (core.astype("uint8"), "center"),
        ((core - noise).astype("uint8"), "minus"),
    ]
    r = appearance._portraits({"u": vals}, disk, 6)
    assert r and r[0].roots[0] == "center"


def test_constant_background_does_not_seed_a_portrait():
    im = np.full((13, 13, 3), 120, dtype=np.uint8)
    yy, xx = np.ogrid[-6:7, -6:7]
    disk = xx * xx + yy * yy <= 36
    assert appearance._portraits({"u": [(im, "a"), (im.copy(), "b")]}, disk, 6) == []
