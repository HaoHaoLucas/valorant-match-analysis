import copy

import pytest

from src.vod_enrichment.trajectory_reconstruction_evaluate import evaluate_reconstruction, synthetic_mask


def player(uid, **kwargs):
    return {'player_uid': uid, 'life_state': 'unknown', 'position': [10, 20],
            'position_source': 'prior_only', 'identity_status': 'assigned', **kwargs}


def test_exact_pts_scoring_excludes_real_invisible_and_counts_missing():
    sidecar = {'frames': [{'round_uid': 'r', 'video_ms': 100, 'players': [player('p')]}]}
    refs = [{'round_uid': 'r', 'video_ms': 100, 'player_uid': 'p', 'position': [10, 20], 'visible': False},
            {'round_uid': 'r', 'video_ms': 101, 'player_uid': 'p', 'position': [10, 20], 'visible': True},
            {'round_uid': 'r', 'video_ms': 100, 'player_uid': 'q', 'position': [10, 20],
             'visible': False, 'truth_source': 'external'}]
    report = evaluate_reconstruction(sidecar, refs)
    assert report['position']['unscorable'] == 1
    assert report['position']['missing'] == 2
    assert report['position']['scored'] == 0
    assert report['nearest_pts_matching'] is False


def test_shared_relations_are_sets_and_not_promoted_to_precision():
    players = [player(uid, position_source='group_shared', observation_ids=['d', 'd']) for uid in ['p', 'q']]
    sidecar = {'frames': [{'round_uid': 'r', 'video_ms': 100, 'players': players}]}
    refs = [{'round_uid': 'r', 'video_ms': 100, 'player_uid': uid, 'observation_id': 'd',
             'position': [10, 20], 'visible': True} for uid in ['p', 'q']]
    report = evaluate_reconstruction(sidecar, refs)
    assert report['identity']['ambiguous_relations'] == 2
    assert report['identity']['true_positive_relations'] == 0
    assert report['identity']['false_negative_relations'] == 2
    assert report['identity']['precision'] is None


def test_duplicate_player_is_rejected_before_index_overwrite():
    sidecar = {'frames': [{'round_uid': 'r', 'video_ms': 100, 'players': [player('p'), player('p')]}]}
    with pytest.raises(ValueError, match='Duplicate reconstruction player'):
        evaluate_reconstruction(sidecar, [])


def test_support_is_capped_and_final_pts_zero():
    sidecar = {'frames': [{'round_uid': 'r', 'video_ms': t, 'players': [player('p')]} for t in [0, 1000]]}
    report = evaluate_reconstruction(sidecar, [])
    assert report['coverage']['supported_nondead_ms'] == 200
    assert report['coverage']['estimate_fraction'] == 1
    assert report['independent_accuracy_accepted'] is False


def test_synthetic_mask_removes_shared_pixels_and_does_not_mutate_input():
    players = [player(uid, obs_status='observed', detection_ids=['d']) for uid in ['p', 'q']]
    source = {'states': [{'round_uid': 'r', 'video_ms': 100, 'players': players}],
              'observations': [{'round_uid': 'r', 'video_ms': 100, 'detections': [
                  {'detection_id': 'd', 'center_plot': [10, 20]}]}]}
    before = copy.deepcopy(source)
    masked, refs = synthetic_mask(source, [{'round_uid': 'r', 'player_uids': ['p'], 'start_ms': 100, 'end_ms': 200}])
    assert source == before
    assert refs[0]['truth_source'] == 'synthetic_mask'
    assert masked['observations'][0]['detections'] == []
    assert all(p['position'] is None and p['detection_ids'] == [] for p in masked['states'][0]['players'])
