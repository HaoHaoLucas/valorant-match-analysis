import copy

import pytest

from src.vod_enrichment.trajectory_joint_path import candidates, optimize, project, select_path


def data():
    frames = []
    for i, x in enumerate([0., 4., 4., 0.]):
        state = dict(player_uid='p', life_state='alive', life_segment_id='life1',
                     identity_status='assigned' if i in (0, 3) else 'ambiguous',
                     identity_candidates=[], position=[x, 0.], conditional_alive=False,
                     position_source='observed' if i in (0, 3) else 'prior_only',
                     uncertainty={'regions': [[[-1., -1.], [5., -1.], [5., 1.], [-1., 1.]]]},
                     provenance={})
        frames.append(dict(round_uid='r', video_ms=1000.+100*i, view_valid=True, players=[state]))
    return dict(roster=[{'player_uid': 'p'}], frames=frames)


def test_complete_window_selects_temporally_consistent_regions_without_mutation():
    doc = data(); before = copy.deepcopy(doc)
    patches, ablation, audit = optimize(doc)
    assert doc == before
    assert len(patches) == 2 and not ablation
    assert [p['video_ms'] for p in patches] == [1100., 1200.]
    assert all(p['position'] == [0., 0.] for p in patches)
    assert all(p['provenance']['position_source_preserved'] == 'prior_only' for p in patches)
    assert audit['slots'] == 4


@pytest.mark.parametrize('barrier', ['dead', 'revival', 'cut', 'invalid', 'long_step', 'round', 'unknown_identity'])
def test_barriers_and_ungrounded_tracking_never_join_windows(barrier):
    doc = data()
    middle = doc['frames'][2]; last = doc['frames'][3]['players'][0]
    if barrier == 'dead': middle['players'][0]['life_state'] = 'dead'
    if barrier == 'revival': middle['players'][0]['life_segment_id'] = 'life2'
    if barrier == 'cut': middle['validity'] = {'cut': True}
    if barrier == 'invalid': middle['view_valid'] = False
    if barrier == 'long_step': middle['video_ms'] = 9000.
    if barrier == 'round': middle['round_uid'] = 'r2'
    if barrier == 'unknown_identity':
        last.update(position_source='tracked', identity_status='ambiguous')
    assert not optimize(doc)[0]


def test_disconnected_regions_remain_separate_and_full_map_does_not_authorize():
    state = data()['frames'][1]['players'][0]
    state['uncertainty']['regions'] = [
        [[-2, -1], [-1, -1], [-1, 1], [-2, 1]],
        [[1, -1], [2, -1], [2, 1], [1, 1]]]
    values = candidates(state, [0., 0.])
    assert all(c[0] != [0., 0.] for c in values)
    assert {c[0][0] for c in values[1:]} == {-1, 1}
    state['uncertainty']['regions'] = [[[0, 0], [100, 0], [100, 100], [0, 100]]]
    assert len(candidates(state, [0., 0.])) == 1


def test_observed_and_tracked_positions_have_singleton_layers():
    state = data()['frames'][0]['players'][0]
    for source in ('observed', 'tracked', 'interpolated', 'extrapolated'):
        state['position_source'] = source
        assert len(candidates(state, [4., 0.])) == 1


def test_projection_winding_and_dp_handles_discontinuity_without_speed_ban():
    poly = [[0, 0], [2, 0], [2, 2], [0, 2]]
    assert project([1, 1], poly) == project([1, 1], poly[::-1]) == [1, 1]
    assert project([3, 1], poly) == [2, 1]
    assert select_path([[([0, 0], 0., '')], [([90, 90], 0., '')]], [0, 16]) == [0, 0]
    with pytest.raises(ValueError):
        select_path([[([0, 0], 0., '')]]*2, [0, 0])


def test_dp_exit_evidence_can_overrule_locally_cheapest_branch():
    layers = [[([0, 0], 0., '')], [([0, 0], 0., ''), ([1, 0], .01, '')],
              [([2, 0], 0., '')]]
    # At the middle timestamp a forward-only choice prefers staying at zero;
    # the complete path sees the exit and selects the alternate branch.
    assert select_path(layers, [0, 100, 200]) == [0, 1, 0]


@pytest.mark.parametrize('change', ['unknown_life', 'conditional', 'missing_life_segment'])
def test_conservative_endpoint_policy_leaves_unknown_life_untouched(change):
    doc = data()
    first = doc['frames'][0]['players'][0]
    if change == 'unknown_life': first['life_state'] = 'unknown'
    if change == 'conditional': first['conditional_alive'] = True
    if change == 'missing_life_segment': first['life_segment_id'] = None
    assert not optimize(doc)[0]
