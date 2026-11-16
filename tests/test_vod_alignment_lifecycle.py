import json

from src.vod_enrichment.smoke_transition import lifecycle_events
from src.vod_enrichment.utility_clock import propose


def _config():
    return {'map_id': '270-m1', 'video': {'asset_id': 'fixture', 'fps': 60},
            'minimap': {'rect': [0, 0, 100, 100]}}


def test_clock_fit_is_exposed_without_claiming_latency_was_removed(tmp_path):
    root = tmp_path
    (root / 'sources').mkdir()
    (root / 'sources' / '270-m1-native-clock.json').write_text(json.dumps({'1': {
        'status': 'candidate', 'edges': [{}, {}], 'tick_fit_spread_ms': 4,
        'native_frame_ms': 16.67, 'shift_ms': 100,
        'anchor_video_ms': 1100,
    }}))
    record = propose(_config(), {'round_num': 1, 'anchor_video_ms': 1000, 'segments': [{
        'video_start_ms': 0, 'video_end_ms': 5000,
        'action_start_ms': 0, 'action_end_ms': 5000,
        'error_ms': 1500, 'kind': 'live',
    }]}, root)
    segment = record['segments'][0]
    assert record['nominal_shift_ms'] == 100
    assert segment['clock_fit_error_ms'] <= 20
    assert segment['latency_uncertainty_ms'] >= 1000
    assert segment['error_ms'] >= segment['clock_fit_error_ms'] + segment['latency_uncertainty_ms']
    assert record['hud_latency_removed_ms'] == 0


def test_supported_smoke_transition_keeps_deployment_unknown_and_observed_span_only():
    samples = [
        {'video_ms': 1000, 'action_ms': 100, 'marker_colour': 'teal', 'accepted': True},
        {'video_ms': 1100, 'action_ms': 200, 'marker_colour': 'teal', 'accepted': True},
        {'video_ms': 1200, 'action_ms': 300, 'marker_colour': 'teal', 'accepted': True},
        {'video_ms': 1300, 'action_ms': 400, 'accepted': True, 'dark_disc': True, 'core_std': 2, 'radial_support': .9},
        {'video_ms': 1400, 'action_ms': 500, 'accepted': True, 'dark_disc': True, 'core_std': 2, 'radial_support': .9},
    ]
    events, possible = lifecycle_events('u1', samples, {
        'status': 'supported', 'marker_action_ms': 100,
        'marker_video_ms': [1000, 1100, 1200],
        'grey_action_ms': [400, 500], 'grey_video_ms': [1300, 1400],
    }, _config(), 1500, {'status': 'candidate', 'method': 'observed', 'score': .5,
                         'time_error_ms': 1500, 'spatial_error_percent': None,
                         'reason': 'test'})
    assert [event['kind'] for event in events] == ['marker']
    assert possible[0]['start_ms'] == 400
    assert possible[0]['end_ms'] == 500


def test_coarse_clock_cannot_reduce_existing_uncertainty(tmp_path):
    result = propose(_config(), {'round_num': 1, 'anchor_video_ms': 1000, 'segments': [{
        'video_start_ms': 0, 'video_end_ms': 5000, 'action_start_ms': 0,
        'action_end_ms': 5000, 'error_ms': 3200, 'kind': 'live',
    }]}, tmp_path)
    assert result['segments'][0]['error_ms'] >= 3200


def test_reviewed_legacy_clock_metadata_stays_unknown(tmp_path):
    segment = {'video_start_ms': 0, 'video_end_ms': 5000, 'action_start_ms': 0,
               'action_end_ms': 5000, 'error_ms': 1500, 'kind': 'live'}
    directory = tmp_path / 'alignment' / '270-m1'
    directory.mkdir(parents=True)
    (directory / 'r001.json').write_text(json.dumps({'status': 'reviewed', 'source_asset_id': 'fixture',
        'independent_anchors': [{'kind': 'action_start', 'evidence': [1], 'error_ms': 100},
                                {'kind': 'plant', 'evidence': [2], 'error_ms': 100}],
        'segments': [segment]}))
    result = propose(_config(), {'round_num': 1, 'anchor_video_ms': 1000, 'segments': [segment]}, tmp_path)
    assert result['status'] == 'independently_checked'
    assert result['clock_fit_error_ms'] is None
    assert result['latency_uncertainty_ms'] is None
