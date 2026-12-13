import math

import cv2
import numpy as np
import pytest

from src.vod_enrichment.trajectory_selected_marker import selected_marker


def minimap(markers, diameter):
    scale = 4
    roi = np.full((128 * scale, 128 * scale, 3), 108, dtype=np.uint8)
    for center, angle, color in markers:
        xy = tuple(scale * value for value in center)
        cv2.circle(roi, xy, round(.47 * diameter * scale), color, -1)
        cv2.circle(roi, xy, round(.31 * diameter * scale), (86, 62, 99), -1)
        if angle is not None:
            points = [
                (round(xy[0] + r * diameter * scale * math.cos(angle + theta)),
                 round(xy[1] + r * diameter * scale * math.sin(angle + theta)))
                for r, theta in (
                    (.38, -.65), (.57, -.40), (.73, 0), (.57, .40), (.38, .65)
                )
            ]
            cv2.fillConvexPoly(roi, np.asarray(points, dtype=np.int32), color)
    return cv2.resize(roi, (128, 128), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize('diameter,angle', [(12, 0.), (12, math.pi / 2), (16, 3.8)])
def test_finds_directional_white_marker_among_other_candidates(diameter, angle):
    roi = minimap([
        ((30, 32), angle, (180, 214, 54)),
        ((60, 72), angle, (245, 245, 245)),
        ((88, 35), None, (245, 245, 245)),
    ], diameter)
    assert selected_marker(roi, [(30, 32), (60, 72), (88, 35)], diameter) == 1


def test_rejects_neutral_outline_colored_wedge_and_wall():
    roi = minimap([
        ((32, 32), None, (245, 245, 245)),
        ((64, 64), 0., (180, 214, 54)),
    ], 12)
    cv2.line(roi, (24, 94), (125, 94), (250, 250, 250), 2)
    for center in ((32, 32), (64, 64), (45, 96)):
        assert selected_marker(roi, [center], 12) is None


def test_rejects_ambiguous_or_cropped_footprint():
    roi = minimap([
        ((30, 32), 0., (245, 245, 245)),
        ((60, 72), math.pi, (245, 245, 245)),
    ], 12)
    assert selected_marker(roi, [(30, 32)], 12) == 0
    assert selected_marker(roi, [(60, 72)], 12) == 0
    assert selected_marker(roi, [(30, 32), (60, 72)], 12) is None
    assert selected_marker(roi, [(35, 32)], 12) is None
    assert selected_marker(roi, [(30, 32), (35, 32)], 12) is None
    assert selected_marker(roi[:, 20:].copy(), [(10, 32)], 12) is None


def test_empty_and_unmeasurable_marker_inputs_abstain():
    roi = minimap([((30, 32), 0., (245, 245, 245))], 12)
    assert selected_marker(roi, [], 12) is None
    assert selected_marker(roi, [(math.nan, 32)], 12) is None
    assert selected_marker(roi, [(30, 32)], 0) is None


@pytest.mark.parametrize("diameter", [12, 16, 18, 22])
def test_clean_wedge_stays_protected_at_subpixel_offsets(diameter):
    from src.vod_enrichment.trajectory_selected_marker import _wedge_shape

    identified = 0
    for angle in np.arange(16) * math.pi / 8:
        pic = minimap([((60, 62), angle, (245, 245, 245))], diameter)
        for cx, cy in [(60, 62), (60.5,62), (60,61.5)]:
            kind = _wedge_shape(pic,(cx,cy),diameter)
            if kind:
                identified += 1
                assert kind == "single"
    assert identified >= 24
