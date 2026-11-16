"""Sampling-rate-independent persistence and local boundary refinement checks."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import minimap_boundaries as boundaries


def layout_rows(*, fps=20, change_ms=3000, end_ms=6000, edge='end'):
    rows = []
    for index in range(int(end_ms * fps / 1000) + 1):
        pts = round(index * 1000 / fps, 6)
        valid = pts < change_ms if edge == 'end' else pts >= change_ms
        rows.append({'video_ms': pts, 'layout_valid': valid, 'motion': .01})
    return rows


def coarse(reason='minimap_disappeared', bracket=(2500, 3000)):
    return {'video_ms': bracket[1], 'bracket_ms': list(bracket),
            'reason': reason, 'ranking_score': 2.0, 'index': 6}


@pytest.mark.parametrize('fps', [2, 15, 60])
@pytest.mark.parametrize('edge,reason', [('end', 'minimap_disappeared'),
                                        ('start', 'minimap_appeared')])
def test_persistent_change_keeps_meaning_across_sampling_rates(fps, edge, reason):
    rows = layout_rows(fps=fps, edge=edge)
    found = boundaries.change_candidates(rows, edge)
    assert found
    candidate = next(item for item in found if item['reason'] == reason)
    assert candidate['video_ms'] == pytest.approx(3000)
    left, right = candidate['bracket_ms']
    assert left < 3000 <= right
    assert right - left == pytest.approx(1000 / fps, abs=1e-5)
    assert candidate['video_ms'] == rows[candidate['index']]['video_ms']


def test_three_high_frequency_frames_are_not_persistent():
    rows = layout_rows(fps=60, change_ms=10000)
    for row in rows:
        if 3000 <= row['video_ms'] < 3050:
            row['layout_valid'] = False
    assert boundaries.change_candidates(rows, 'end') == []


def test_short_scan_cannot_establish_one_second_on_each_side():
    rows = layout_rows(fps=60, change_ms=150, end_ms=300)
    assert boundaries.change_candidates(rows, 'end') == []


def test_large_internal_decode_gap_invalidates_persistence():
    rows = layout_rows()
    rows = [row for row in rows if not 2700 <= row['video_ms'] < 3700]
    assert boundaries.change_candidates(rows, 'end', max_gap_ms=100) == []


def test_unknown_motion_is_not_zero_or_a_motion_candidate():
    rows = layout_rows(change_ms=10000)
    for row in rows:
        row['motion'] = .01 if row['video_ms'] < 3000 else None
    assert boundaries.change_candidates(rows, 'end') == []


def test_layout_change_can_be_measured_without_motion_history():
    rows = layout_rows()
    for row in rows:
        row['motion'] = None
    found = boundaries.change_candidates(rows, 'end')
    assert found and all(row['reason'] == 'minimap_disappeared' for row in found)


def test_refinement_matches_reason_and_stays_within_coarse_bracket():
    original = coarse()
    rows = layout_rows(change_ms=2900)
    found = boundaries.choose_refinement(original, rows, 'end', 100)
    assert found is not None
    assert found['bracket_ms'] == [2850, 2900]
    assert original == coarse(), 'Refinement must not mutate coarse evidence'
    assert boundaries.choose_refinement(coarse('motion_settled'), rows, 'end', 100) is None
    assert boundaries.choose_refinement(original, layout_rows(change_ms=3050), 'end', 100) is None


def test_refinement_rejects_partial_bracket_overlap():
    rows = layout_rows(change_ms=2550)
    assert boundaries.choose_refinement(coarse(bracket=(2525, 3000)), rows, 'end', 100) is None


def test_native_refinement_ignores_flash_and_locates_persistent_change():
    rows = layout_rows(fps=60, change_ms=4000, end_ms=6500)
    for row in rows:
        if 2000 <= row['video_ms'] < 2034:
            row['layout_valid'] = False
    found = boundaries.choose_refinement(coarse(bracket=(1950, 4500)), rows, 'end', 50)
    assert found is not None
    assert found['video_ms'] == pytest.approx(4000)
    assert found['bracket_ms'][1] - found['bracket_ms'][0] < 17


@pytest.fixture
def valid_layout(monkeypatch):
    monkeypatch.setattr(boundaries, 'check', lambda crop, reference: {
        'coordinate_transform_valid': True, 'score': 1.0})


def pixel_frame(colored):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    if colored:
        frame[:, :] = [0, 0, 255]
    return frame


@pytest.mark.parametrize('step', [100, 500])
def test_motion_uses_fixed_half_second_history(valid_layout, step):
    decoded = [(float(t), pixel_frame(t >= 500)) for t in range(0, 1501, step)]
    rows, crops = boundaries.measure_frames(iter(decoded), (0, 0, 10, 10), None, step_ms=step)
    assert len(rows) == len(crops) == len(decoded)
    assert all(row['motion'] is None for row in rows if row['video_ms'] < 500)
    at_500 = next(row for row in rows if row['video_ms'] == 500)
    assert at_500['motion'] == pytest.approx(1.0)
    assert at_500['motion_reference_ms'] == 0
    assert at_500['motion_delta_ms'] == 500
    at_1000 = next(row for row in rows if row['video_ms'] == 1000)
    assert at_1000['motion'] == pytest.approx(0.0)
    assert at_1000['motion_reference_ms'] == 500
    assert at_1000['motion_delta_ms'] == 500


def test_missing_half_second_history_does_not_invent_motion(valid_layout):
    decoded = [(0.0, pixel_frame(False)), (100.0, pixel_frame(False)),
               (2000.0, pixel_frame(True)), (2100.0, pixel_frame(True))]
    rows, _ = boundaries.measure_frames(iter(decoded), (0, 0, 10, 10), None, step_ms=100)
    assert all(row['motion'] is None for row in rows)


def test_duplicate_pts_are_filtered_and_real_timestamps_preserved(valid_layout):
    decoded = [(12.25, pixel_frame(False)), (12.25, pixel_frame(True)),
               (112.4, pixel_frame(False)), (212.55, pixel_frame(False))]
    rows, crops = boundaries.measure_frames(iter(decoded), (0, 0, 10, 10), None, step_ms=100)
    assert [row['video_ms'] for row in rows] == [12.25, 112.4, 212.55]
    assert len(crops) == len(rows)


def test_backwards_pts_are_rejected(valid_layout):
    decoded = [(100.0, pixel_frame(False)), (99.0, pixel_frame(False))]
    with pytest.raises(ValueError):
        boundaries.measure_frames(iter(decoded), (0, 0, 10, 10), None, step_ms=100)


def scan_fixture(fine_rows, native_rows=()):
    calls = []

    def scan(start, end, fps):
        calls.append((start, end, fps))
        source = native_rows if fps is None else fine_rows
        selected = [row for row in source if start <= row['video_ms'] < end]
        return selected, [None] * len(selected)

    return scan, calls


def test_no_candidates_never_decodes_fine_or_native_frames():
    def forbidden_scan(*args):
        pytest.fail('No candidate should not trigger local decoding')

    assert boundaries.refine_candidates([], 'end', forbidden_scan, 0, 6000) == []


def test_empty_fine_scan_preserves_coarse_boundary_and_marks_fallback():
    original = coarse()
    saved = deepcopy(original)
    scan, calls = scan_fixture([])
    [(found, evidence)] = boundaries.refine_candidates([original], 'end', scan, 0, 6000)
    assert len(calls) == 1 and calls[0][2] == 15
    assert found['video_ms'] == original['video_ms']
    assert found['bracket_ms'] == original['bracket_ms']
    assert found['refinement']['status'] == 'coarse_only'
    assert found['refinement']['sampling_bracket_ms'] == original['bracket_ms']
    assert evidence is None
    assert original == saved


def test_empty_native_scan_keeps_confirmed_fine_boundary():
    scan, calls = scan_fixture(layout_rows(fps=15, change_ms=2900))
    [(found, evidence)] = boundaries.refine_candidates([coarse()], 'end', scan, 0, 6000)
    assert [call[2] for call in calls] == [15, None]
    assert found['refinement']['status'] == 'fine_refined'
    assert found['refinement']['native_status'] == 'unresolved_keep_fine'
    assert found['video_ms'] == pytest.approx(2933.333333)
    assert found['bracket_ms'] == pytest.approx([2866.666667, 2933.333333])
    assert evidence is not None
    assert found['video_ms'] in [row['video_ms'] for row in evidence[0]]


def test_successful_layout_refinement_uses_native_pts_and_preserves_coarse():
    original = coarse()
    saved = deepcopy(original)
    scan, calls = scan_fixture(layout_rows(fps=15, change_ms=2900),
                               layout_rows(fps=60, change_ms=2900))
    [(found, evidence)] = boundaries.refine_candidates([original], 'end', scan, 0, 6000)
    assert [call[2] for call in calls] == [15, None]
    assert found['refinement']['status'] == 'native_refined'
    assert found['video_ms'] == pytest.approx(2900)
    assert found['bracket_ms'] == pytest.approx([2883.333333, 2900])
    assert found['coarse_video_ms'] == original['video_ms']
    assert found['coarse_bracket_ms'] == original['bracket_ms']
    assert found['refinement']['sampling_bracket_ms'] == found['bracket_ms']
    assert evidence is not None
    assert original == saved


def test_motion_refinement_never_requests_native_frames():
    rows = layout_rows(fps=15, change_ms=10000)
    for row in rows:
        row['motion'] = .01 if row['video_ms'] < 3000 else .0001
    scan, calls = scan_fixture(rows)
    [(found, evidence)] = boundaries.refine_candidates([coarse('motion_settled')],
                                                       'end', scan, 0, 6000)
    assert [call[2] for call in calls] == [15]
    assert found['refinement']['status'] == 'fine_refined'
    assert found['reason'] == 'motion_settled'
    assert found['refinement']['motion_horizon_ms'] == 500
    assert evidence is not None


def test_overlapping_local_windows_merge_and_clip_to_source_range():
    candidates = [coarse(bracket=(2000, 2500)), coarse(bracket=(4000, 4500)),
                  coarse(bracket=(10000, 10500))]
    assert boundaries.merged_windows(candidates, 1000, 11500) == [
        [1000, 6500], [8000, 11500]]


def test_overlapping_candidates_share_one_fine_decode():
    candidates = [coarse(bracket=(2000, 2500)), coarse(bracket=(4000, 4500))]
    scan, calls = scan_fixture([])
    found = boundaries.refine_candidates(candidates, 'end', scan, 0, 7000)
    assert calls == [(0, 6500, 15)]
    assert len(found) == 2
    assert all(candidate['refinement']['status'] == 'coarse_only' for candidate, _ in found)
