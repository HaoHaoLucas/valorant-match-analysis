import pytest

from src.vod_enrichment.trajectory_association_graph import build_graph, solve_graph, materialize_tracking


ROSTER = [f'p{i}' for i in range(10)]


def sample(track, t, x, uid='p0', **extra):
    return dict(track_id=track, candidate_id=f'{track}-{t}', video_ms=t, position=[x, 20],
                round_uid='r', player_uid=uid, usable_for_position=True, **extra)


def test_local_rejection_splits_without_discarding_good_tail():
    rows = [sample('a', t, 10+t/100) for t in range(0, 300, 33)]
    rows[4]['usable_for_position'] = False
    graph = build_graph(rows, ROSTER)
    assert len(graph['nodes']) == 2
    assert sum(len(n['samples']) for n in graph['nodes']) == len(rows)-1
    assert graph['edges'] and all(e['selectable'] for e in graph['edges'])


def test_true_edge_choices_backward_anchor_and_distinct_top_k():
    pytest.importorskip('ortools')
    rows = [sample('a', t, 10+t/100) for t in range(0, 700, 33)]
    anchor = dict(source='human_initialization', player_uid='p1', round_uid='r',
                  video_ms=660, position=[16.6, 20], evidence_id='human-later')
    graph = build_graph(rows, ROSTER, anchors=[anchor], max_fragment_ms=300)
    result = solve_graph(graph, top_k=5)
    assert result['temporal_edge_variables'] > 0
    assert result['solutions'][0]['selected_edges']
    signatures = [str(s['assignments']) for s in result['solutions']]
    assert len(set(signatures)) == len(signatures)
    mapped, changes = materialize_tracking(graph, result['solutions'][0])
    first = min(mapped, key=lambda c: c['video_ms'])
    assert first['player_uid'] == 'p1'
    assert first['provenance']['identity_anchor_evidence_ids'] == ['human-later']
    assert not first['provenance']['identity_human_confirmed_at_this_pts']
    assert changes and all(not c['human_confirmed'] for c in changes)


def test_ordinary_capacity_shared_pixel_conflicts_and_evidenced_group():
    graph = build_graph([sample('a', 0, 10), sample('b', 0, 10)], ROSTER)
    assert any(c['kind'] == 'shared_pixel_resource' for c in graph['conflicts'])
    with pytest.raises(ValueError, match='Group capacity'):
        build_graph([sample('a', 0, 10, group_id='g', member_uids=['p0', 'p1'])], ROSTER)
    group = build_graph([sample('g', 0, 10, group_id='g', member_uids=['p0', 'p1'], group_evidence_ids=['visible-stack'])], ROSTER)
    assert group['nodes'][0]['capacity'] == 2
    assert len(group['roster']) == 10


def test_conflicting_human_anchors_split_trace_instead_of_vote():
    rows = [sample('a', t, 10) for t in range(0, 300, 33)]
    aa = [dict(source='human_initialization', player_uid=u, round_uid='r', video_ms=t,
               position=[10, 20], evidence_id=f'h-{u}') for u, t in [('p0', 33), ('p1', 231)]]
    graph = build_graph(rows, ROSTER, anchors=aa)
    assert len(graph['nodes']) == 2
    assert any(c['reason'] == 'conflicting_human_anchor_split' for c in graph['cuts'])


def test_group_provenance_keeps_each_native_samples_own_resources():
    rows = [sample('g', t, 10, group_id='g', member_uids=['p0', 'p1'], group_evidence_ids=[f'obs-{t}'])
            for t in (0, 33, 66)]
    graph = build_graph(rows, ROSTER)
    fid = graph['nodes'][0]['fragment_id']
    output, _ = materialize_tracking(graph, dict(assignments={fid: ['p0', 'p1']}))
    assert len(output) == 6
    assert all(p['group_evidence_ids'] == [f"obs-{p['video_ms']}"] for p in output)
