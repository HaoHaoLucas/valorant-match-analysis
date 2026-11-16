import copy

import pytest

from src.vod_enrichment.trajectory_reconstruction_evaluate import compare_reconstruction_baseline


def fixture():
    return {'frames': [{'round_uid': 'r', 'video_ms': 16.683, 'view_valid': False,
                        'players': [{'player_uid': 'p', 'life_state': 'unknown', 'identity_status': 'ambiguous',
                                     'position': [1, 2], 'position_source': 'prior_only'}]}]}


def test_b0_preserves_unknown_distinct_from_invalid_and_accuracy():
    old = fixture()
    new = copy.deepcopy(old)
    new['frames'][0]['view_valid'] = None
    result = compare_reconstruction_baseline(old, new)
    assert result['denominators']['exact_player_cells'] == 1
    assert result['after']['frame_validity'] == {'unknown': 1}
    assert result['after']['layers']['observation_available'] == {'unknown': 1}
    assert result['view_validity_transitions'] == {'false->none': 1}
    assert result['changed_position_cells'] == 0
    assert result['reference_evaluation'] is None
    assert result['independent_accuracy_accepted'] is False


def test_b0_rejects_dropped_or_rounded_pts():
    for delta in [-16.683, .001]:
        old, new = fixture(), fixture()
        new['frames'][0]['video_ms'] += delta
        with pytest.raises(ValueError, match='identical exact-PTS'):
            compare_reconstruction_baseline(old, new)
