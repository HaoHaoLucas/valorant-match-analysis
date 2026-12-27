"""The center audit treats proposal multiplicity and distinct players separately."""

import itertools
import math

import numpy as np
import pytest

from .center_nms import (
    check_recorded,
    decode_head,
    overlap_groups,
    score_centers,
    separated_group,
    suppress,
)


def decode(rows, roi=(80, 80)):
    return decode_head(np.asarray(rows, dtype=np.float32).reshape(-1, 5).T,
                       input_hw=(80, 80), roi_hw=roi)


def trace(head, *, n=300, iou=0.5):
    return suppress(head, confidence=0.25, iou=iou, max_det=n)


def test_uses_input_boxes_for_suppression_and_clipped_roi_for_locations():
    # A vertical letterbox offset of 20 and a scale of two on both axes.
    raw = np.array([[4, 20, 12, 8, 0.91], [4, 24, 12, 8, 0.75]], dtype=np.float32).T
    old = raw.copy()
    head = decode_head(raw, input_hw=(80, 80), roi_hw=(20, 40))
    np.testing.assert_array_equal(raw, old)
    np.testing.assert_allclose(head.xyxy, [[-2, 16, 10, 24], [-2, 20, 10, 28]])
    np.testing.assert_allclose(head.native_xyxy, [[0, 0, 5, 2], [0, 0, 5, 4]])
    np.testing.assert_allclose(head.centers, [[2.5, 1], [2.5, 2]])
    # Before clipping their IoU is 1/3. After clipping it would be 1/2.
    assert trace(head, iou=0.4).kept.tolist() == [0, 1]


def test_score_and_iou_boundaries_and_trace_of_which_box_was_lost():
    head = decode([[18, 20, 6, 6, 0.8], [16, 20, 6, 6, 0.9],
                   [17, 20, 6, 6, 0.85], [30, 30, 8, 8, 0.25], [60, 30, 8, 8, 0.7]])
    seq = trace(head, n=2)
    assert seq.eligible.tolist() == [0, 1, 2, 4]
    assert seq.kept.tolist() == [1, 0]  # IoU exactly 0.5 survives
    assert seq.suppressed_by[2] == (1, pytest.approx(5 / 7))
    assert seq.capped.tolist() == [4]
    check_recorded(head, seq, [[13, 17, 19, 23, 0.9, 0], [15, 17, 21, 23, 0.8, 0]])
    assert trace(head, iou=0.8).kept.tolist() == [1, 2, 0, 4]


def test_suppressed_candidates_cannot_suppress_neighbors():
    head = decode([[10, 10, 12, 12, 0.94], [13, 10, 12, 12, 0.88],
                   [16, 10, 12, 12, 0.8]])
    seq = trace(head)
    assert seq.kept.tolist() == [0, 2]
    assert seq.suppressed_by == {1: (0, pytest.approx(0.6))}


@pytest.mark.parametrize("post", [
    [], [[3, 3, 7, 7, 0.75, 1]], [[3, 3, 7, 7, 0.75001, 0]],
    [[3, 3, 7.001, 7, 0.75, 0]], [[3, 3, 7, math.nan, 0.75, 0]],
])
def test_recording_mismatch_fails_closed(post):
    head = decode([[5, 5, 4, 4, 0.75]])
    with pytest.raises(ValueError, match="NMS trace"):
        check_recorded(head, trace(head), post)


def test_empty_and_invalid_inputs():
    empty = decode([])
    seq = trace(empty)
    check_recorded(empty, seq, [])
    assert not seq.kept.size
    assert score_centers([], [[1, 1]], radius=4).strict == ()
    assert score_centers([[1, 1]], [], radius=4).nearby == ((),)
    for invalid in [[1, 2, 0, 2, 0.1], [1, 2, 3, 4, 1.1], [math.nan, 2, 3, 4, 0.2]]:
        with pytest.raises(ValueError):
            decode([invalid])
    with pytest.raises(ValueError):
        decode_head(np.ones((6, 4)), input_hw=(80, 80), roi_hw=(80, 80))
    with pytest.raises(ValueError):
        decode([], roi=(0, 8))
    with pytest.raises(ValueError):
        trace(empty, n=0)
    with pytest.raises(ValueError):
        score_centers([[1, math.nan]], [], radius=4)
    with pytest.raises(ValueError):
        score_centers([[1, 2]], [], radius=-1)


def test_cardinality_precedes_cost_and_strict_support_rejects_ties():
    # The nearest greedy pairing 0 -> 0 would leave 1 without a center.
    score = score_centers([[1, 0], [6, 0]], [[2, 0], [0, 4]], radius=4.5)
    assert score.matched == {0: 1, 1: 0}
    assert score.errors == {0: pytest.approx(math.sqrt(17)), 1: 4}
    assert score.strict == ((0, 1), ())
    tie = score_centers([[0, 0], [8, 0]], [[4, 0]], radius=4)
    assert len(tie.matched) == 1
    assert tie.nearby == ((0,), (0,))
    assert tie.strict == ((), ())


def test_grouping_is_transitive_and_does_not_call_touching_icons_overlap():
    pts = [[0, 0], [20, 0], [10, 0], [32, 0], [50, 50]]
    assert overlap_groups(pts, diameter=12) == ((0, 1, 2), (3,), (4,))
    assert overlap_groups([], diameter=12) == ()
    with pytest.raises(ValueError):
        overlap_groups(pts, diameter=-1)


def test_two_raw_anchors_are_not_necessarily_two_distinct_centers():
    boxes = [[4.99, 0], [5.01, 0]]
    s = score_centers([[4, 0], [6, 0]], boxes, radius=4)
    assert len(s.matched) == 2 and s.strict == ((0,), (1,))
    assert separated_group((0, 1), s.strict, boxes, spacing=2.5) is None
    boxes.extend([[3.75, 0], [6.25, 0]])
    s = score_centers([[4, 0], [6, 0]], boxes, radius=4)
    assert separated_group((0, 1), s.strict, boxes, spacing=2.5) == {0: 2, 1: 3}


def test_three_players_need_a_simultaneous_assignment():
    # Center player has two alternatives. Each pair can separate but no
    # assignment separates all three together.
    boxes = [[0, 0], [2, 0], [4, 0], [6, 0]]
    sc = score_centers([[0, 0], [3, 0], [6, 0]], boxes, radius=4)
    assert all(separated_group(pair, sc.strict, boxes, spacing=2.5)
               for pair in itertools.combinations(range(3), 2))
    assert separated_group((0, 1, 2), sc.strict, boxes, spacing=2.5) is None


def test_assignment_matches_exhaustive_search_on_small_frames():
    rng = np.random.default_rng(712)
    for _ in range(50):
        refs = rng.integers(0, 10, size=(4, 2))
        detections = rng.integers(0, 10, size=(3, 2))
        score = score_centers(refs, detections, radius=4)
        opt = (0, 0)
        for slots in itertools.permutations(range(4)):
            ds = [math.dist(refs[i], d) for i, d in zip(slots[:3], detections, strict=True)]
            hits = [v for v in ds if v <= 4]
            opt = min(opt, (-len(hits), sum(hits)))
        assert (-len(score.matched), sum(score.errors.values())) == pytest.approx(opt)
