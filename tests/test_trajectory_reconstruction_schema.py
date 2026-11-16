from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_reconstruction_schema import (
    validate_complete_reconstruction, validate_reconstruction,
)


def bundle():
    return {'run_id': 'test', 'asset_id': 'video', 'map_uid': 'map',
            'roster': [{'player_uid': str(i)} for i in range(10)],
            'frames': [{'frame_id': 'frame', 'round_uid': 'r1', 'video_ms': 123,
                        'action_ms': None, 'view_valid': False,
                        'players': [{'player_uid': str(i), 'life_state': 'unknown',
                                     'conditional_alive': True, 'position': [50, 50],
                                     'position_source': 'prior_only',
                                     'uncertainty': {'regions': [[[0, 0], [100, 0], [100, 100], [0, 100]]]},
                                     'provenance': {'reason': 'uninformative prior'}} for i in range(10)]}]}


def test_unknown_life_invalid_view_complete_hypotheses_are_separate():
    data = validate_complete_reconstruction(bundle())
    assert data['schema_version'] == 'trajectory-reconstruction-1'
    assert data['frames'][0]['action_ms'] is None
    assert not data['frames'][0]['view_valid']
    assert all(p['conditional_alive'] for p in data['frames'][0]['players'])


def test_dead_null_and_last_known_are_distinct():
    b = bundle()
    p = b['frames'][0]['players'][0]
    p.update(life_state='dead', conditional_alive=False, position=None,
             position_source=None, last_known={'video_ms': 120, 'position': [12, 34]})
    assert validate_complete_reconstruction(b)['frames'][0]['players'][0]['last_known']['position'] == [12, 34]
    p['position'], p['position_source'] = [12, 34], 'prior_only'
    with pytest.raises(ValueError, match='Dead player'):
        validate_reconstruction(b)


def test_shared_observation_can_serve_multiple_players_and_regions_stay_disconnected():
    b = bundle()
    regions = [[[0, 0], [10, 0], [10, 10]], [[90, 90], [100, 90], [100, 100]]]
    for p in b['frames'][0]['players'][:2]:
        p.update(position_source='group_shared', group_id='merged', shared_observation_id='blob',
                 uncertainty={'regions': regions})
    output = validate_reconstruction(b)
    assert output['frames'][0]['players'][1]['shared_observation_id'] == 'blob'
    assert output['frames'][0]['players'][0]['uncertainty']['regions'] == regions


@pytest.mark.parametrize(('mutate', 'match'), [
    (lambda b: b['frames'][0]['players'][0].update(conditional_alive=False), 'conditional alive'),
    (lambda b: b['frames'][0]['players'][0].update(position=[101, 0]), 'less than or equal'),
    (lambda b: b['frames'][0]['players'][0].update(position=[float('nan'), 0]), 'finite'),
    (lambda b: b['frames'][0]['players'][0].update(uncertainty=None), 'explicit uncertainty'),
    (lambda b: b['frames'][0]['players'][0].update(player_uid='1'), 'unique'),
    (lambda b: b['frames'][0]['players'][0].update(position_source='observed'), 'observation_ids'),
    (lambda b: b['frames'][0]['players'][0]['uncertainty'].update(confidence=.9), 'calibration_id'),
    (lambda b: b['frames'].append(deepcopy(b['frames'][0])), 'Duplicate frame_id'),
])
def test_reject_invalid_contract(mutate, match):
    b = bundle()
    mutate(b)
    with pytest.raises(ValueError, match=match):
        validate_reconstruction(b)


def test_observed_positions_need_valid_view_and_dead_last_known_cannot_be_future():
    b = bundle()
    p = b['frames'][0]['players'][0]
    p.update(position_source='observed', observation_ids=['real'])
    with pytest.raises(ValueError, match='Invalid view'):
        validate_reconstruction(b)
    b['frames'][0]['view_valid'] = True
    validate_reconstruction(b)
    p.update(last_known={'video_ms': 124, 'position': [10, 10]})
    with pytest.raises(ValueError, match='future'):
        validate_reconstruction(b)


def test_complete_gate_does_not_change_draft_contract():
    b = bundle()
    b['frames'][0]['players'][0].update(position=None, position_source=None, conditional_alive=False)
    validate_reconstruction(b)
    with pytest.raises(ValueError, match='Incomplete'):
        validate_complete_reconstruction(b)


def test_source_pts_are_strictly_increasing_and_roster_is_stable():
    b = bundle()
    second = deepcopy(b['frames'][0])
    second['frame_id'] = 'next'
    b['frames'].append(second)
    with pytest.raises(ValueError, match='strictly increasing'):
        validate_reconstruction(b)
    second['video_ms'] += 1
    second['players'][0]['player_uid'] = 'replacement'
    with pytest.raises(ValueError, match='stable roster'):
        validate_reconstruction(b)
