import copy

import pytest

from src.vod_enrichment import omen_arrival as arrival
from src.vod_enrichment.alignment import Segment
from src.vod_enrichment.store import digest


def test_distance_forward_calculation_and_clock_error_are_separate():
    motion = {'arrival': {'point_px': [100, 0], 'video_window_ms': [2090, 2110]},
              'observed_speed_px_s': 100, 'line_residual_px': 0}
    cast = {'cast_action_ms': 1000}
    segment = Segment(0, 10000, 0, 10000, 1500)
    before = copy.deepcopy(cast)
    near = arrival.predict(cast, motion, [50, 0], segment)
    far = arrival.predict(cast, motion, [0, 0], segment)
    assert near['predicted_action_ms'] == 1500
    assert far['predicted_action_ms'] == 2000
    assert far['travel_ms'] == 1000 and far['alignment_error_ms'] == 1500
    assert far['predicted_video_window_ms'] == {'earliest_ms': 220, 'latest_ms': 3780}
    assert far['observed_arrival_video_window_ms'] == {'earliest_ms': 2090, 'latest_ms': 2110}
    assert cast == before and far['activation_inferred'] is False


def test_clock_rate_and_cut_do_not_turn_video_speed_into_game_speed():
    motion = {'arrival': {'point_px': [100, 0], 'video_window_ms': [2090, 2110]},
              'observed_speed_px_s': 100, 'line_residual_px': 0}
    segment = Segment(0, 10000, 0, 5000, 40)
    result = arrival.predict({'cast_action_ms': 1000}, motion, [0, 0], segment)
    assert result['travel_ms'] == 500 and result['predicted_video_ms'] == 3000
    assert result['time_compatible'] is False
    outside = arrival.predict({'cast_action_ms': -500}, motion, [0, 0], segment)
    assert outside['predicted_action_ms'] == 0
    assert outside['predicted_video_ms'] is None
    assert outside['predicted_video_window_ms'] == {'earliest_ms': None, 'latest_ms': None}
    assert outside['time_compatible'] is None


def payload():
    segments = [{'video_start_ms': 0, 'video_end_ms': 10000, 'action_start_ms': 0,
                 'action_end_ms': 10000, 'kind': 'live', 'error_ms': 40}]
    path = {'id': 'omen-flight-test', 'kind': 'path', 'map_asset_version': 'map-v1',
            'alignment_version': digest(segments), 'evidence': [{'asset_id': 'video'}],
            'association': {'candidate_cast_ids': ['c1', 'c2'], 'status': 'ambiguous'},
            'samples': [{'point': [30 + min(i*10, 40), 30], 'video_ms': 1000+i*100,
                         'observation_error_ms': 100} for i in range(12)]}
    cast = {'cast_id': 'c1', 'player_id': '1', 'ability_id': 'dark-cover', 'agent': 'omen',
            'cast_action_ms': 800, 'cast_pos_rib': {'x': 10, 'y': 30}, 'visual_spatial': [path]}
    return {'map_id': '270-m1', 'coordinate_version': 'map-v1', 'source': {'asset_id': 'video'},
            'alignment': segments, 'geometry': {'map_name': 'test', 'bounds': {}},
            'ability_observations': [cast, {**cast, 'cast_id': 'c2', 'cast_action_ms': 900}],
            'utility_instances': [{'active_intervals': []}]}


def test_payload_keeps_candidates_and_applies_changed_cast_without_mutating(monkeypatch):
    monkeypatch.setattr(arrival, 'rib_to_plot', lambda x, y, *_: [x, y])
    config = {'minimap': {'homography': [[1,0,0], [0,1,0], [0,0,1]]}}
    data = payload(); before = copy.deepcopy(data)
    records = arrival.estimates(data, config)['records']
    assert len(records) == 2 and all(r['status'] == 'inferred' for r in records)
    assert records[1]['predicted_action_ms'] - records[0]['predicted_action_ms'] == pytest.approx(100)
    assert data == before
    data['ability_observations'][0]['cast_action_ms'] += 200
    updated = arrival.estimates(data, config)['records']
    assert updated[0]['predicted_action_ms'] - records[0]['predicted_action_ms'] == pytest.approx(200)
    assert data['utility_instances'] == before['utility_instances']
    data['alignment'][0]['error_ms'] = 50
    assert all(r['status'] == 'unknown' for r in arrival.estimates(data, config)['records'])
    data['map_id'] = '272-m1'
    assert arrival.estimates(data, config)['status'] == 'not_processed'


def test_missing_destination_or_gap_stays_unknown(monkeypatch):
    monkeypatch.setattr(arrival, 'rib_to_plot', lambda x, y, *_: [x, y])
    config = {'minimap': {'homography': [[1,0,0], [0,1,0], [0,0,1]]}}
    data = payload()
    data['ability_observations'][0]['visual_spatial'][0]['samples'].pop(3)
    assert all(r['status'] == 'unknown' for r in arrival.estimates(data, config)['records'])
    assert arrival.predict({'cast_action_ms': 0}, {'arrival': None}, [0, 0], None)['status'] == 'unknown'


def test_bad_calibration_is_local_failure_and_buy_phase_stays_negative(tmp_path):
    directory = tmp_path / 'configs'
    directory.mkdir()
    (directory / '270-m1.json').write_text('{invalid', encoding='utf-8')
    assert arrival.for_payload(payload(), tmp_path)['status'] == 'error'
    motion = {'arrival': {'point_px': [100, 0], 'video_window_ms': [990, 1010]},
              'observed_speed_px_s': 100, 'line_residual_px': 0}
    result = arrival.predict({'cast_action_ms': -2000}, motion, [0, 0], Segment(0, 10000, -3000, 7000, 40))
    assert result['predicted_action_ms'] == -1000
    assert result['predicted_video_ms'] == 2000


def test_other_smokes_and_harbor_never_inherit_an_omen_path_speed():
    config = {'minimap': {'homography': [[1,0,0], [0,1,0], [0,0,1]]}}
    for ability, agent in [('cove','harbor'), ('poison-cloud','viper'), ('cyber-cage','cypher'),
                           ('sky-smoke','brimstone'), ('ruse','clove'), ('nebula','astra'),
                           ('cloudburst','jett'), ('dark-cover','harbor')]:
        data = payload()
        for observation in data['ability_observations']:
            observation.update(ability_id=ability, agent=agent)
        # Even if another source supplies an Omen-shaped path, that skill must
        # not acquire Omen's speed, estimated arrival, or active intervals.
        assert arrival.estimates(data, config)['records'] == []


def test_residual_summary_keeps_ambiguous_outliers_without_calling_them_resolved():
    def row(cid, error, state):
        return {'path_id': cid, 'cast_id': cid, 'status': 'inferred', 'association_status': state,
                'predicted_video_ms': 1000+error,
                'observed_arrival_video_window_ms': {'earliest_ms': 990, 'latest_ms': 1010}}
    rows = [row('small', 50, 'inferred'), row('large-resolved', 900, 'inferred'),
            row('ambiguous', 847, 'ambiguous'), row('small-ambiguous', 10, 'ambiguous')]
    result = arrival.residual_summary(rows)
    assert result['all_candidates']['n'] == 4
    assert result['resolved_association']['maximum_ms'] == 900
    assert result['unresolved_association']['n'] == 2
    assert result['unresolved_association']['maximum_ms'] == 847
    assert result['independent_accuracy'] is None
