import copy

import numpy as np
import pytest

from experiments.trajectory_evidence.source_quality import compare, match_centers, measure
from experiments.trajectory_evidence.source_quality_pixels import PixelError, rim_diameter


def target(pid, x, agent="sage", **fields):
    return dict(player_id=pid, center_plot=[x, 0], agent=agent, **fields)


def detection(did, x, agent="sage"):
    return dict(detection_id=did, center_plot=[x, 0],
                agent_probabilities={agent: .8, "kayo": .15, "background": .05})


def source(*detections, pts=1200):
    return dict(video_ms=pts, target_ms=1201, max_delta_ms=17, diameter_px=12,
                pixels_per_plot_unit=4, detections=list(detections))


def pair():
    return dict(series_id="1", round_id="1-m1-r001", rib_ms=21,
                references=[target("a", 2), target("b", 3, "omen"), target("c", 10, "KAY/O")],
                arms={"hd": source(detection("1", 2), detection("2", 3, "omen"), detection("3", 10)),
                      "sd": source(detection("1", 2), detection("2", 10))})


def test_assignment_is_one_to_one_and_maximizes_cardinality_before_distance():
    refs = [target("a", 2), target("b", 3)]
    first, second = detection("1", 2), detection("2", 1)
    assert match_centers(refs, [first, second], 1) == {0: (second, 1.), 1: (first, 1.)}
    assert match_centers(refs, [first], 1) == {0: (first, 0.)}
    assert match_centers(refs, [], 1) == {}


def test_missing_centers_stay_in_joint_denominator_but_not_classifier_comparison():
    points, reviews = measure([pair()])
    result = compare(points, "hd", "sd")
    assert not reviews
    assert result["centers"]["n"] == 3
    assert result["centers"]["first_only"] == 1
    assert result["centers"]["bootstrap_95_pp"] is None
    assert result["joint_agent_proxy"]["first_only"] == 1
    assert result["matched_agent_proxy"]["n"] == 2
    assert result["matched_agent_proxy"]["first_only"] == 0
    assert result["isolated_agent_proxy"]["n"] == 1
    assert result["sources"]["sd"]["common_top3"] == 2


def test_unscored_neighbors_compete_and_unreadable_crop_does_not_become_a_miss():
    row = pair()
    row["references"][0]["scored"] = False
    points, reviews = measure([row], reviews={("sd", "1"): None, ("hd", "2"): "sage"})
    assert len(points) == 2
    assert not points[0]["isolated"]
    assert not points[0]["arms"]["sd"]["matched"]
    assert points[0]["arms"]["hd"]["top1"]  # Geometric proxy says Omen.
    assert {r["arm"]: r["correct"] for r in reviews} == {"hd": False, "sd": None}


def test_relative_gate_scales_from_measured_diameter():
    row = pair()
    row["arms"]["hd"]["detections"] = [detection("1", 11.1)]
    assert measure([row])[0][-1]["arms"]["hd"]["matched"]
    assert not measure([row], radius="diameter/3")[0][-1]["arms"]["hd"]["matched"]
    row["arms"]["hd"]["diameter_px"] = 18
    assert measure([row], radius="diameter/3")[0][-1]["arms"]["hd"]["matched"]


def test_interval_resamples_whole_rounds_and_then_series():
    points, _ = measure([pair()])
    other = copy.deepcopy(points)
    for p in other:
        p["round_id"] = "1-m1-r002"
    grouped = compare(points + other, "hd", "sd")["centers"]
    assert grouped["cluster"] == "round" and grouped["clusters"] == 2
    assert grouped["bootstrap_95_pp"] == pytest.approx([100 / 3, 100 / 3])
    for p in other:
        p["series_id"] = "2"
    assert compare(points + other, "hd", "sd")["centers"]["cluster"] == "series"


def test_reject_changed_support_or_replayed_frame():
    one, two = pair(), pair()
    with pytest.raises(ValueError, match="reference frame"):
        measure([one, two])
    two["rib_ms"] += 1000
    with pytest.raises(ValueError, match="native PTS"):
        measure([one, two])
    for frame in two["arms"].values():
        frame.update(video_ms=2200, target_ms=2201)
    with pytest.raises(ValueError, match="Detection reused"):
        measure([one, two])
    del two["arms"]["sd"]
    with pytest.raises(ValueError, match="paired sources"):
        measure([one, two])
    with pytest.raises(ValueError, match="outside"):
        measure([one], reviews={("hd", "unseen"): "sage"})


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, -1., 0.])
def test_invalid_tolerances_are_rejected(invalid):
    row = pair()
    row["arms"]["sd"]["max_delta_ms"] = invalid
    with pytest.raises(ValueError):
        measure([row])


def test_reject_late_or_malformed_detections():
    row = pair()
    frame = row["arms"]["hd"]
    frame["video_ms"] += 20
    with pytest.raises(ValueError, match="native PTS tolerance"):
        measure([row])
    frame["video_ms"] -= 20
    frame["detections"][1]["detection_id"] = "1"
    with pytest.raises(ValueError, match="unique"):
        measure([row])
    frame["detections"][1]["detection_id"] = "2"
    frame["detections"][1]["agent_probabilities"] = {"omen": .2}
    with pytest.raises(ValueError, match="all agent classes"):
        measure([row])


@pytest.mark.parametrize("diameter", [11, 16, 21])
def test_native_rim_uses_real_pixels_even_with_a_small_occluder(diameter):
    y, x = np.ogrid[:48, :48]
    mask = np.hypot(x + .5 - 24, y + .5 - 24) < diameter / 2
    image = np.full((48, 48, 3), 45, np.uint8)
    image[mask] = [18, 55, 219]
    image[:23, :23] = 45
    result = rim_diameter(image, (24., 24.), diameter * 1.1)
    assert result.diameter_px == pytest.approx(diameter, abs=1)
    assert result.median_contrast >= 12


def test_reject_weak_or_clipped_rim_instead_of_returning_configured_scale():
    blank = np.zeros((48, 48, 3), np.uint8)
    assert rim_diameter(blank, (24, 24), 16) is None
    assert rim_diameter(blank, (3, 4), 16) is None
    with pytest.raises(ValueError):
        rim_diameter(blank, (24, float("nan")), 16)


def test_pixel_error_uses_signed_arithmetic_and_weights_by_support():
    errors = PixelError()
    with pytest.raises(ValueError, match="No pixels"):
        errors.report()
    black = np.zeros((1, 3), np.uint8)
    errors.add(black, black)
    assert errors.report()["identical"]
    assert errors.report()["psnr_db"] is None
    errors.add(black[:, :1], np.array([[255]], dtype=np.uint8))
    assert errors.report()["mae"] == 255 / 4
    assert errors.report()["psnr_db"] == pytest.approx(6.0206, abs=.0001)
    with pytest.raises(ValueError, match="same-size"):
        errors.add(black, black[:, :1])
