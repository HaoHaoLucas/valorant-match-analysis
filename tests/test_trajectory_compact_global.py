import json
import os
import pytest
from src.vod_enrichment.trajectory_association_graph import build_graph, solve_graph, materialize_tracking
from src.vod_enrichment.trajectory_compact_global import solve

ROSTER = [dict(player_uid=f'p{i}') for i in range(10)]


def sample(t, allowed, track='t', position=None):
    return dict(candidate_id=f'{track}:{t}', round_uid='r', video_ms=t,
        position=position or [10, 10], track_id=track, allowed_player_uids=allowed)


def test_sparse_rate_is_explicit_and_visual_identity_change_splits_locally():
    rows = [sample(0, ['p0']), sample(200, ['p0']), sample(400, ['p1']), sample(600, ['p1'])]
    graph = build_graph(rows, ROSTER, max_sample_gap_ms=250, respect_allowed_uids=True)
    assert len(graph['nodes']) == 2
    assert [n['candidate_uids'] for n in graph['nodes']] == [['p0'], ['p1']]
    assert graph['cuts'][0]['reason'] == 'current_visual_identity_conflict_split'
    assert len(build_graph(rows, ROSTER)['nodes']) == 4  # Existing native policy unchanged.


def test_real_solver_does_not_override_clear_agent_to_win_coverage(tmp_path):
    pytest.importorskip('ortools')
    rows = [sample(0, ['p0']), sample(200, ['p0']), sample(400, ['p1']),
            sample(400, ['p0'], track='other', position=[20, 20])]
    graph = build_graph(rows, ROSTER, max_sample_gap_ms=250, respect_allowed_uids=True)
    solved = solve(graph, tmp_path, time_limit_s=2, top_k=1)
    output, _ = materialize_tracking(graph, solved['solutions'][0])
    assert output
    assert all(r['player_uid'] in r['allowed_player_uids'] for r in output)
    assert json.loads((tmp_path/'solution.json').read_text())['solutions']
    by_time = {}
    for row in output:
        by_time.setdefault(row['video_ms'], []).append(row['player_uid'])
    assert all(len(v) == len(set(v)) for v in by_time.values())


def test_complete_adapter_backfills_only_with_distinct_original_evidence(tmp_path):
    python = os.environ.get('VLR_TEST_SOLVER_PYTHON')
    if not python:
        pytest.skip('Set VLR_TEST_SOLVER_PYTHON for the external real-solver adapter test')
    from src.vod_enrichment.trajectory_compact_global import associate
    from src.vod_enrichment.trajectory_compact_identity import bind_frame_identity, DEFAULT_POLICY
    roster = [dict(player_uid=f'p{i}', agent=f'agent{i}', team_uid='A' if i < 5 else 'B') for i in range(10)]
    observations, classifications, samples = [], {}, []
    for i, t in enumerate([0, 200, 400]):
        did = str(i)
        observations.append(dict(round_uid='r', video_ms=t, view_valid=True,
            detections=[dict(detection_id=did, center_plot=[10, 10], center_px=[40, 40])]))
        samples.append(dict(detection_id=did, video_ms=t, center_px=[40, 40]))
        classifications[did] = dict(video_ms=t, geometry_eligible=True,
            readability_probability=.99, native_pixel_sha256=did, source_frame_sha256=did,
            identity_probabilities={'agent0': .6 if i == 0 else .99, 'agent1': .4 if i == 0 else .01})
    policy = dict(DEFAULT_POLICY, time_bin_ms=200)
    direct = {did: bind_frame_identity(raw, roster, policy) for did, raw in classifications.items()}
    bundle = dict(observations=observations, rounds={})
    tracks = [dict(tracklet_id='t', samples=samples)]
    options = dict(solver_python=python, time_limit_s=2)
    result = associate(bundle, tracks, classifications, direct, roster, policy, tmp_path/'distinct', options)
    assert result['detection_bindings']['0']['player_uid'] == 'p0'
    assert result['detection_bindings']['0']['evidence_ids'] == ['1', '2']
    assert result['bindings'][0]['backward_propagated_count'] == 1
    classifications['2']['native_pixel_sha256'] = '1'
    result = associate(bundle, tracks, classifications, direct, roster, policy, tmp_path/'duplicate', options)
    assert result['detection_bindings']['0']['player_uid'] is None
    assert result['detection_bindings']['1']['player_uid'] == 'p0'
