import copy

import pytest

from src.vod_enrichment.trajectory_occlusion_evaluate import (
    compare_occlusion_reconstruction, controlled_detection_dropout, detection_gap_windows,
)
from src.vod_enrichment.trajectory_gap_recovery import recover_trajectory_gaps
from test_trajectory_reconstruction_schema import bundle


def pair():
    before = bundle()
    before['map_uid'] = 'map'
    before['frames'][0]['view_valid'] = True
    after = copy.deepcopy(before)
    return before, after


def reference(**changes):
    ref = dict(map_uid='map', round_uid='r1', video_ms=123, player_uid='0',
               position=[50, 50], visible=True, observation_id='real')
    ref.update(changes)
    return ref


def test_source_coverage_fixed_denominator_and_missing_gold_pending():
    before, after = pair()
    for i, source in enumerate(('observed', 'tracked', 'group_shared', 'interpolated', 'extrapolated')):
        after['frames'][0]['players'][i]['position_source'] = source
    report = compare_occlusion_reconstruction(before, after)
    coverage = report['coverage']['after']
    assert coverage['source_counts']['prior_only'] == 5
    assert coverage['evidence_slots'] == 3 and coverage['evidence_fraction'] == .3
    assert report['denominators'] == {'native_frames': 1, 'player_slots': 10}
    assert report['group_membership']['after']['status'] == 'not_evaluated'
    assert report['gates']['evidence_coverage_improved'] == 'pass'
    assert report['acceptance_status'] == 'pending'
    assert not report['independent_accuracy_accepted']


@pytest.mark.parametrize('change', ['missing_slot', 'duplicate_uid', 'pts', 'map'])
def test_paired_native_timeline_and_ten_unique_slots_are_required(change):
    before, after = pair()
    if change == 'missing_slot':
        after['frames'][0]['players'].pop()
    elif change == 'duplicate_uid':
        after['frames'][0]['players'][0]['player_uid'] = '1'
    elif change == 'pts':
        after['frames'][0]['video_ms'] += .00001
    else:
        after['map_uid'] = 'different'
    with pytest.raises(ValueError):
        compare_occlusion_reconstruction(before, after)


def test_shared_region_contains_visible_reference_without_individual_precision():
    before, after = pair()
    p = after['frames'][0]['players'][0]
    p.update(position=[70, 70], position_source='group_shared', group_id='g',
             uncertainty={'regions': [[[0, 0], [100, 0], [100, 100], [0, 100]]]})
    report = compare_occlusion_reconstruction(before, after, [reference()])
    raw = report['raw_reference_metrics']['after']['position']
    honest = report['group_aware_reference_metrics']['after']
    assert raw['scored'] == 1 and raw['p95_error'] > 20
    assert honest['individual_position']['scored'] == 0
    assert honest['individual_position']['group_shared_excluded'] == 1
    assert honest['visible_reference_region']['containment_fraction'] == 1


def test_exact_uid_dispute_separates_only_target_and_keeps_raw_metrics():
    before, after = pair()
    for b in (before, after):
        b['map_uid'] = '274-m2'
        b['frames'][0].update(round_uid='video-wxLBIUFxLTg-haven-r013', video_ms=3980743.4333333336)
    refs = [reference(map_uid='274-m2', round_uid=before['frames'][0]['round_uid'],
                      video_ms=before['frames'][0]['video_ms'], player_uid=uid) for uid in ('0', '1')]
    dispute = {k: refs[0][k] for k in ('map_uid', 'round_uid', 'video_ms', 'player_uid')}
    dispute['reason'] = 'explicit pairing audit'
    report = compare_occlusion_reconstruction(before, after, refs, disputed_references=[dispute])
    assert report['raw_reference_metrics']['after']['position']['scored'] == 2
    assert report['group_aware_reference_metrics']['after']['individual_position']['scored'] == 1
    assert report['group_aware_reference_metrics']['after']['individual_position']['disputed_reference_cells'] == 1
    assert compare_occlusion_reconstruction(before, after, refs)['group_aware_reference_metrics']['after']['individual_position']['scored'] == 2
    for field, value in [('map_uid', 'other'), ('round_uid', 'other'), ('video_ms', 3980743.5)]:
        bad = dict(dispute, **{field: value})
        report = compare_occlusion_reconstruction(before, after, refs, disputed_references=[bad])
        assert report['group_aware_reference_metrics']['after']['individual_position']['disputed_reference_cells'] == 0


def test_exclusions_default_empty_and_explicit_audit_reason_required():
    before, after = pair()
    assert compare_occlusion_reconstruction(before, after)['disputed_references'] == []
    case = dict(map_uid='270-m1', round_uid='video-lp-IlWP2raQ-split-r002', video_ms=142926.11666666667)
    with pytest.raises(ValueError, match='audit requires'):
        compare_occlusion_reconstruction(before, after, disputed_references=[case])


def test_membership_precision_uses_explicit_gold_not_candidate_sets():
    before, after = pair()
    after['groups'] = [dict(group_id='g', round_uid='r1', start_video_ms=123, end_video_ms=123,
                           member_uids=['0', '2'], candidate_member_uids=['1'])]
    gold = dict(gold=True, map_uid='map', group_id='g', round_uid='r1', video_ms=123,
                true_member_uids=['0', '1'])
    scored = compare_occlusion_reconstruction(before, after, group_references=[gold])['group_membership']['after']
    assert scored['precision'] == .5 and scored['false_positive_relations'] == 1
    assert scored['false_negative_relations'] == 1
    gold.pop('gold')
    with pytest.raises(ValueError, match='explicit gold'):
        compare_occlusion_reconstruction(before, after, group_references=[gold])


def test_group_gold_uses_partial_split_current_members_not_lifetime_union():
    before, after = pair()
    after['groups'] = [dict(group_id='g', round_uid='r1', start_video_ms=100, end_video_ms=300,
        member_uids=['0', '1', '2'], candidate_member_uids=[], provenance={'membership_timeline': [
            dict(video_ms=100, member_uids=['0', '1', '2'], candidate_member_uids=[]),
            dict(video_ms=123, member_uids=['0', '1'], candidate_member_uids=[]),
            dict(video_ms=200, member_uids=['0', '1', '2'], candidate_member_uids=[])]})]
    gold = dict(gold=True, map_uid='map', group_id='g', round_uid='r1', video_ms=123,
                true_member_uids=['0', '1'])
    report = compare_occlusion_reconstruction(before, after, group_references=[gold])
    assert report['group_membership']['after']['precision'] == 1
    assert report['group_membership']['after']['false_positive_relations'] == 0


def test_precision_and_short_gap_gates_compare_available_paired_truth():
    before, after = pair()
    for b in (before, after):
        b['frames'][0]['players'][0].update(position_source='observed', observation_ids=['real'], identity_status='assigned')
    after['frames'][0]['players'][1].update(position_source='observed', observation_ids=['real'], identity_status='assigned')
    ref = reference(truth_source='synthetic_mask', gap_duration_ms=500)
    report = compare_occlusion_reconstruction(before, after, [ref])
    assert report['gates']['identity_precision_drop_at_most_0_005'] == 'fail'
    assert report['gates']['short_gap_p95_no_worse_than_baseline'] == 'pass'
    after['frames'][0]['players'][0]['position_source'] = 'group_shared'
    report = compare_occlusion_reconstruction(before, after, [ref])
    assert report['gates']['short_gap_p95_no_worse_than_baseline'] == 'pending'


def dropout_input():
    return dict(map_uid='map', observations=[dict(round_uid='r1', video_ms=100,
                detections=[dict(detection_id='a', center_plot=[10, 20]),
                            dict(detection_id='b', center_plot=[20, 20])])],
                states=[dict(round_uid='r1', video_ms=100, players=[
                    dict(player_uid='0', position=[10, 20], obs_status='observed',
                         identity_status='assigned', detection_ids=['a'], life_state='alive'),
                    dict(player_uid='1', position=[20, 20], obs_status='observed',
                         identity_status='assigned', detection_ids=['b'], life_state='alive')])],
                raw_classifications={'a': {'cached_uid': '0'}, 'b': {'cached_uid': '1'}})


def test_dropout_removes_detection_raw_binding_and_cached_state_without_mutation():
    b = dropout_input(); raw = {'a': {'class': 'viper'}, 'b': {'class': 'omen'}}
    bindings = {'a': {'player_uid': '0'}, 'b': {'player_uid': '1'}}
    original = copy.deepcopy((b, raw, bindings))
    windows = detection_gap_windows('r1', 100, ['0'])
    assert [w['gap_duration_ms'] for w in windows] == [200, 500, 1000, 2000]
    out = controlled_detection_dropout(b, raw, bindings, [windows[0]])
    assert (b, raw, bindings) == original
    assert out['removed_detection_ids'] == ['a']
    assert set(out['classifications']) == set(out['bindings']) == {'b'}
    assert list(out['bundle']['raw_classifications']) == ['b']
    assert out['bundle']['states'][0]['players'][0]['identity_status'] == 'unassigned'
    assert out['bundle']['states'][0]['players'][0]['position'] is None
    assert out['references'][0]['position'] == [10, 20]
    assert not out['source_pixels_modified'] and not out['visual_mask_evaluated']


def test_dropout_shared_assignment_does_not_create_unique_truth():
    b = dropout_input()
    b['states'][0]['players'][1]['detection_ids'] = ['a']
    out = controlled_detection_dropout(b, {'a': {}}, {'a': {'player_uid': '0'}},
            [dict(round_uid='r1', start_ms=100, end_ms=300, player_uids=['0'])])
    assert not out['references']
    assert all(p['identity_status'] == 'unassigned' for p in out['bundle']['states'][0]['players'])


@pytest.mark.parametrize('duration', [200, 500, 1000, 2000])
def test_pure_estimator_clear_synthetic_track_detection_gaps_have_low_error(duration):
    rows, truth = [], []
    for t in range(0, duration + 601, 100):
        point = [20 + t / 1000, 40]
        hidden = 300 <= t < 300 + duration
        player = dict(player_uid='0', life_state='alive', life_segment_id='life', identity_status='assigned',
                      position=None if hidden else point, position_source=None if hidden else 'observed',
                      observation_ids=[] if hidden else ['source-' + str(t)], provenance={})
        rows.append(dict(round_uid='r1', video_ms=t, view_valid=True, players=[player]))
        if hidden:
            truth.append((len(rows) - 1, point))
    result = recover_trajectory_gaps(rows)
    errors = [abs(result['frames'][i]['players'][0]['position'][0] - point[0]) for i, point in truth]
    # A two-second detection window spans 2.1 s between visible anchors at 10 Hz,
    # so it correctly falls back to prior rather than broadening interpolation.
    assert max(errors) <= .51
    baseline_errors = [abs(point[0] - 20.2) for _, point in truth]
    assert max(errors) < max(baseline_errors)
    source = 'prior_only' if duration == 2000 else 'interpolated'
    assert all(result['frames'][i]['players'][0]['position_source'] == source for i, _ in truth)
    assert all(not rows[i]['players'][0]['observation_ids'] for i, _ in truth)
