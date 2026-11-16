import json

import pytest

from src.vod_enrichment import omen_provisional_timing as timing


def test_historical_calculation_does_not_claim_total_error_or_video_offset():
    result = timing.calculate(22074, 100, {'min': 80, 'median': 100, 'max': 125}, 1500)
    assert result['candidate_activation_action_ms'] == 24574
    assert result['estimated_arrival_action_ms'] == 23074
    assert result['speed_only_sensitivity_action_ms'] == [24374, 24824]
    assert result['total_error_ms'] is None


def test_duplicate_position_candidates_do_not_generate_competing_activation_times(tmp_path, monkeypatch):
    (tmp_path/'reports').mkdir(); (tmp_path/'configs').mkdir()
    (tmp_path/'reports/omen-distance.json').write_text(json.dumps({'maps': {'270-m1': {
        'observed_speed_px_s': {'min': 80, 'median': 100, 'max': 125},
        'arrival_to_body_mid_ms': {'median': 1500}}}}))
    (tmp_path/'configs/270-m1.json').write_text(json.dumps({'rounds': [{'round_num': 1}]}))
    monkeypatch.setattr(timing, 'context', lambda *a: {'casts': [
        {'id': 'cast', 'player_id': '1', 'ability_id': 'dark-cover', 'action_ms': 1000}]})
    monkeypatch.setattr(timing, 'load', lambda *a: ({'ability_observations': [], 'utility_instances': [
        {'id': name, 'cast_id': 'cast', 'ability_id': 'dark-cover',
         'geometry_frames': [{'geometry': {'center': [x, 50]}}]}
        for name, x in [('first', 20), ('second', 21)]]}, []))
    result = timing.build(tmp_path)
    assert result['rows'][0]['status'] == 'ambiguous_position'
    assert result['rows'][0]['predictions'] == []
    assert result['rows'][0]['candidate_position_ids'] == ['first', 'second']
    assert result['active_intervals_published'] == 0


def test_invalid_speed_is_not_used():
    with pytest.raises(ValueError):
        timing.calculate(100, 20, {'min': 0, 'median': 100, 'max': 125}, 1500)


def point(identifier, landing='body_supported', method='observed', casts=None):
    return {'id': identifier, 'kind': 'point', 'landing_status': landing,
            'quality': {'status': 'candidate', 'method': method},
            'association': {'status': 'inferred', 'candidate_cast_ids': casts or ['cast']},
            'samples': [{'point': [20, 30]}], 'evidence': []}


def test_settled_center_supersedes_legacy_marker_but_not_manual_position():
    data = {'smoke_position_candidates': [point('body')]}
    obs = {'visual_spatial': [point('marker', 'marker_inferred')]}
    assert timing.position_targets(data, obs, 'cast')[0][0] == 'body'
    obs['visual_spatial'][0]['quality']['method'] = 'manual'
    assert timing.position_targets(data, obs, 'cast')[0][0] == 'marker'


def test_body_fragments_remain_ambiguous_and_owner_only_is_not_exact_cast():
    data = {'smoke_position_candidates': [point('body1'), point('body2'), point('owner-only', casts=['cast', 'other'])]}
    assert [t[0] for t in timing.position_targets(data, {}, 'cast')] == ['body1', 'body2']
    assert timing.position_targets({'smoke_position_candidates': [point('owner-only', casts=['cast', 'other'])]}, {}, 'cast') == []
