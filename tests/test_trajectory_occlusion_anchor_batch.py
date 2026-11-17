import copy

import pytest

from src.vod_enrichment.trajectory_occlusion_anchor_batch import paired_diagnostics
from test_trajectory_occlusion_anchors import data, run, player


def test_shared_reference_diagnostics_do_not_become_individual_accuracy():
    values = data(); result, _ = run(values)
    ref = dict(round_uid='r1', video_ms=1200, player_uid='p1', visible=True,
               position_evaluable=True, position=[30, 25])
    paired = paired_diagnostics(values[0], result, [ref])
    assert paired['individual_reference_cells'] == 0
    assert paired['shared_reference_cells'] == 1
    assert paired['shared_reference_diagnostics'][0]['anchor_applied']
    assert not paired['hidden_position_accuracy_evaluated']


@pytest.mark.parametrize('mutation', ['position', 'source', 'timeline'])
def test_comparison_rejects_non_target_changes(mutation):
    before = data()[0]; after = copy.deepcopy(before)
    if mutation == 'position':
        player(after, 'p0')['position'][0] += 1
    elif mutation == 'source':
        player(after)['position_source'] = 'tracked'
    else:
        after['frames'][0]['video_ms'] += 1
    with pytest.raises(ValueError):
        paired_diagnostics(before, after, [])
