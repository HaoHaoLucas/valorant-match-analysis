import pytest

from src.vod_enrichment.trajectory_tracking_batch_gate import check_frame


def test_invisible_trace_does_not_create_visible_collision_or_imply_death():
    observation = {'obs_id': 'obs', 'view_valid': True, 'video_ms': 10.,
                   'detections': [{'detection_id': 'det', 'center_px': [1., 1.]}]}
    record = {'xy': [[1., 1.], [1., 1.]], 'visible': [True, False],
              'query_ids': ['q0', 'q1'], 'video_ms': 10., 'native_pts': 1}
    diagnostic, triggers = check_frame(record, observation, 'forward', 'sample', 20.)
    assert triggers == {}
    assert diagnostic['all_track_collision_excess'] == 1
    assert diagnostic['visible_track_collision_excess'] == 0
    assert diagnostic['points'][1]['model_visible'] is False
    record['visible'][1] = True
    diagnostic, triggers = check_frame(record, observation, 'forward', 'sample', 20.)
    assert len(triggers) == 2
    assert diagnostic['visible_track_collision_excess'] == 1


def test_distance_guard_records_native_and_observation_times_separately():
    observation = {'obs_id': 'obs', 'view_valid': True, 'video_ms': 100.,
                   'detections': [{'detection_id': 'det', 'center_px': [0., 0.]}]}
    record = {'xy': [[30., 0.]], 'visible': [True], 'query_ids': ['q'],
              'video_ms': 103., 'native_pts': 103}
    diagnostic, triggers = check_frame(record, observation, 'backward', 'sample', 20.)
    assert diagnostic['candidate_to_observation_delta_ms'] == pytest.approx(3.)
    trigger = triggers['tapnextpp:backward:q']
    assert trigger['candidate_video_ms'] == 103.
    assert trigger['observation_video_ms'] == 100.
    assert trigger['distance_px'] == 30.
