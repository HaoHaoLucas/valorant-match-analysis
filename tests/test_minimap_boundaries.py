import pytest

from src.vod_enrichment.minimap_boundaries import rank_changes


def samples(valid=True, motion=.01):
    return [{'video_ms': i*500, 'layout_valid': valid, 'motion': motion} for i in range(20)]


def test_static_or_unreadable_video_does_not_invent_round_end():
    assert rank_changes(samples(), 'end') == []
    assert rank_changes(samples(False, 0), 'start') == []


def test_disappearance_requires_persistence_and_brackets_actual_pts():
    rows = samples()
    rows[8]['layout_valid'] = False
    assert rank_changes(rows, 'end') == []
    for row in rows[8:]:
        row['layout_valid'] = False
    found = rank_changes(rows, 'end')
    assert found[0]['reason'] == 'minimap_disappeared'
    assert found[0]['bracket_ms'] == [3500, 4000]
    assert rank_changes(rows, 'start') == []


@pytest.mark.parametrize('edge', ['start', 'end'])
def test_motion_direction_and_no_cross_decode_gap(edge):
    rows = samples()
    for i, row in enumerate(rows):
        row['motion'] = (.01 if i >= 8 else .0001) if edge == 'start' else (.0001 if i >= 8 else .01)
    assert rank_changes(rows, edge)
    for row in rows[8:]:
        row['video_ms'] += 10000
    assert not rank_changes(rows, edge)
