import copy

import pytest

from src.vod_enrichment.trajectory_occlusion_anchors import refine_overlap_anchors, _clip, _disk, _project
from test_trajectory_occlusion_recovery import inputs, recover, POLICY


REG = dict(rect=[0, 0, 400, 400], homography=[[.25, 0, 0], [0, .25, 0], [0, 0, 1]])


def data():
    source = inputs(foreground=True)
    for obs in source[1]['observations']:
        for det in obs['detections']:
            det['detector_score'] = .99
    result, audit = recover(source)
    return result, source[1], source[2], source[3], audit['groups']


def run(values, **kwargs):
    return refine_overlap_anchors(*values, registration=REG, policy=POLICY, **kwargs)


def player(result, uid='p1', pts=1200):
    return next(p for f in result['frames'] if f['video_ms'] == pts for p in f['players'] if p['player_uid'] == uid)


def test_visible_center_plus_two_boundaries_refines_hidden_peer_without_relabeling():
    values = data(); before = copy.deepcopy(values)
    result, audit = run(values)
    assert values == before
    assert player(result, 'p0') == player(values[0], 'p0')
    hidden = player(result)
    assert hidden['position_source'] == 'group_shared' and not hidden['observation_ids']
    assert hidden['identity_status'] == 'ambiguous'
    assert hidden['position'][0] > player(values[0])['position'][0]
    assert hidden['provenance']['occlusion_anchor']['boundary_pts_ms'] == [1000, 1600]
    assert audit['counts']['two_sided'] > 0
    assert result['groups'] == values[0]['groups']
    assert result['observations'] == values[0]['observations']


def test_two_visible_centers_stay_alternatives_never_replaced_by_their_average():
    values = data()
    # Remove identity support, but retain existing group as an input hypothesis.
    values[2].clear()
    obs = next(o for o in values[1]['observations'] if o['video_ms'] == 1200)
    obs['detections'].append(dict(detection_id='other', center_px=[132, 100], center_plot=[33, 25], detector_score=.99))
    sample = next(f for g in values[4]['episodes'] for f in g['frames'] if f['video_ms'] == 1200)
    sample['detection_ids'].append('other')
    result, _ = run(values)
    p = player(result); meta = p['provenance']['occlusion_anchor']
    assert meta['status'] == 'geometry_only' and len(meta['alternatives']) == 2
    assert p['position'] in ([25, 25], [33, 25])
    assert p['position'] != [29, 25]
    assert len(p['uncertainty']['regions']) == 2


def test_incompatible_boundaries_do_not_pull_original_position_or_make_fake_anchor():
    values = data()
    for obs in values[1]['observations']:
        for det in obs['detections']:
            if values[3].get(det['detection_id'], {}).get('player_uid') == 'p1':
                det.update(center_px=[360, 360], center_plot=[90, 90])
    result, audit = run(values)
    p = player(result)
    assert p['position'] == player(values[0])['position']
    assert p['provenance']['occlusion_anchor']['status'] == 'constraint_conflict_original_retained'
    assert audit['counts']['constraint_conflict'] > 0


@pytest.mark.parametrize('barrier', ['death', 'cut', 'invalid'])
def test_temporal_evidence_cannot_cross_scope_barrier(barrier):
    values = data()
    middle = next(f for f in values[0]['frames'] if f['video_ms'] == 1200)
    if barrier == 'death':
        values[1]['states'].extend([
            dict(round_uid='r1', video_ms=1100, players=[dict(player_uid='p1', life_state='dead')]),
            dict(round_uid='r1', video_ms=1150, players=[dict(player_uid='p1', life_state='alive')])])
    else:
        values[1]['observations'].append(dict(round_uid='r1', video_ms=1100, detections=[],
            view_valid=barrier != 'invalid', cut=barrier == 'cut'))
    result, _ = run(values)
    evidence = player(result)['provenance']['occlusion_anchor']['boundary_pts_ms']
    assert all(t > 1100 for t in evidence)
    assert middle['players'][1]['position'] == player(values[0])['position']


def test_low_confidence_detector_and_unverified_tracker_cannot_anchor():
    values = data()
    for obs in values[1]['observations']:
        for det in obs['detections']:
            det['detector_score'] = .3
    result, _ = run(values, native_samples=[dict(candidate_id='bad', round_uid='r1', video_ms=1200,
        center_px=[100, 100], position=[25, 25], visible=True, usable_for_position=True)])
    assert player(result)['provenance']['occlusion_anchor']['status'] == 'no_reliable_center'
    assert player(result)['position'] == player(values[0])['position']


def test_bidirectional_tracker_geometry_does_not_transfer_its_uid():
    values = data(); values[2].clear()
    sample = next(f for g in values[4]['episodes'] for f in g['frames'] if f['video_ms'] == 1200)
    sample['detection_ids'] = ['native']
    raw = dict(candidate_id='native', round_uid='r1', video_ms=1200, center_px=[104, 100],
        position=[26, 25], visible=True, usable_for_position=True, player_uid='p9',
        provenance=dict(independent_direction_agreement=True))
    result, _ = run(values, native_samples=[raw])
    assert player(result)['position'] == [26, 25]
    assert player(result, 'p9') == player(values[0], 'p9')
    assert player(result)['identity_status'] == 'ambiguous'


def test_repeated_pixels_cannot_provide_boundary_identity_support():
    values = data()
    for row in values[2].values():
        row['native_pixel_sha256'] = 'same'
    result, _ = run(values)
    assert not player(result)['provenance']['occlusion_anchor']['boundary_evidence_ids']


def test_only_shared_cells_change_and_timeline_is_identical():
    values = data(); result, _ = run(values)
    for a, b in zip(values[0]['frames'], result['frames']):
        assert (a['frame_id'], a['video_ms']) == (b['frame_id'], b['video_ms'])
        for pa, pb in zip(a['players'], b['players']):
            if pa['position_source'] != 'group_shared':
                assert pa == pb
            assert pa['position_source'] == pb['position_source']


def test_polygon_intersection_and_projection_retain_feasible_alternatives():
    a = [[0, 0], [4, 0], [4, 4], [0, 4]]
    b = [[2, 1], [6, 1], [6, 3], [2, 3]]
    poly = _clip(a, b)
    assert _project([0, 2], poly) == [2, 2]
    assert _project([3, 2], poly) == [3, 2]
    assert not _clip(a, _disk([10, 10], 1))


def test_reject_missing_transform_and_overlong_identity_window():
    with pytest.raises(ValueError, match='transform'):
        refine_overlap_anchors(*data(), registration={})
    with pytest.raises(ValueError, match='2 seconds'):
        run(data(), context_ms=3000)


def test_compacted_browser_payload_keeps_member_anchor_choices_and_regions():
    from src.vod_enrichment.trajectory_occlusion_recovery import display_occlusion_reconstruction
    result, _ = run(data()); frozen = copy.deepcopy(result)
    display = display_occlusion_reconstruction(result)
    original, shown = player(result), player(display)
    meta = shown['provenance']['occlusion_anchor']
    assert meta['applied'] and meta['boundary_evidence_ids']
    assert meta['chosen_alternative'] == original['provenance']['occlusion_anchor']['chosen_alternative']
    assert len(meta['alternatives']) == len(original['provenance']['occlusion_anchor']['alternatives'])
    assert shown['position'] == original['position'] and shown['uncertainty'] == original['uncertainty']
    assert result == frozen


def test_nearby_boundary_does_not_collapse_to_fitted_residual():
    from src.vod_enrichment.trajectory_occlusion_evaluate import _region_contains
    values = data()
    values[0]['provenance']['gap_parameters'].update(max_speed_percent_s=6., observation_std_percent=.2)
    next(o for o in values[1]['observations'] if o['video_ms'] == 1000)['video_ms'] = 1199
    result, _ = run(values)
    p = player(result); meta = p['provenance']['occlusion_anchor']
    assert meta['boundary_pts_ms'][0] == 1199
    assert meta['boundary_error_margins'][0] > 1.1
    assert _region_contains([29, 25], p, None)
