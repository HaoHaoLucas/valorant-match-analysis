from src.vod_enrichment.trajectory_occlusion_batch import (
    current_machine_anchors, constrain_current_identities, flatten_native_validity)


def data():
    return dict(observations=[dict(round_uid='r', video_ms=100, view_valid=True,
        detections=[dict(detection_id='d1', center_plot=[10, 10]),
                    dict(detection_id='d2', center_plot=[30, 30])])],
        states=[dict(round_uid='r', video_ms=100, players=[
            dict(player_uid='p1', detection_ids=['d1']), dict(player_uid='p2', detection_ids=['d2'])])])


def candidate(id, point, t=100, **kw):
    return dict(round_uid='r', video_ms=t, candidate_id=id, position=point, **kw)


def test_independent_directions_share_single_real_identity_evidence():
    anchors = current_machine_anchors(data(), [candidate('forward', [10, 10]), candidate('backward', [10.1, 10])])
    assert {a['candidate_id'] for a in anchors} == {'forward', 'backward'}
    assert {a['evidence_id'] for a in anchors} == {'d1'}
    assert {a['player_uid'] for a in anchors} == {'p1'}


def test_ambiguous_nearby_people_cannot_anchor_merged_pixel():
    bundle = data()
    bundle['observations'][0]['detections'][1]['center_plot'] = [10.1, 10]
    assert current_machine_anchors(bundle, [candidate('merged', [10.05, 10])]) == []


def test_unsupported_pts_or_rejected_geometry_cannot_anchor():
    assert current_machine_anchors(data(), [candidate('wrong_pts', [10, 10], 116.7),
        candidate('rejected', [10, 10], usable_for_position=False)]) == []


def test_ulp_mapping_is_explicit_and_keeps_native_timestamp():
    native = 100.000000000001
    anchors = current_machine_anchors(data(), [candidate('native', [10, 10], native)])
    assert anchors[0]['native_video_ms'] == native
    assert anchors[0]['video_ms'] == 100
    assert anchors[0]['native_mapping_delta_ms'] == native-100


def test_contradictory_current_identities_split_native_fragment():
    from src.vod_enrichment.trajectory_association_graph import build_graph
    samples = [dict(candidate('a', [10, 10], 100), track_id='same'),
               dict(candidate('b', [10.1, 10], 150), track_id='same')]
    anchors = [dict(candidate_id='a', player_uid='p1'), dict(candidate_id='b', player_uid='p2')]
    constrain_current_identities(samples, anchors)
    graph = build_graph(samples, [dict(player_uid=f'p{i}') for i in range(10)], respect_allowed_uids=True)
    assert [n['candidate_uids'] for n in graph['nodes']] == [['p1'], ['p2']]
    assert any(c['reason'] == 'current_visual_identity_conflict_split' for c in graph['cuts'])


def test_layered_native_validity_retains_unsampled_positive_and_cut_flags():
    from src.vod_enrichment.trajectory_reconstruction_validity import build_native_frame_validity
    timeline = [dict(round_uid='r', video_ms=t) for t in (0, 16.7, 33.4)]
    scan = [dict(row, layout_valid=True, registration_valid=True, cut=row['video_ms'] == 33.4) for row in timeline]
    once = build_native_frame_validity(timeline, native_scan=scan)
    twice = build_native_frame_validity(timeline, native_scan=flatten_native_validity(once))
    assert [f['view_valid'] for f in twice] == [True, True, False]
    assert twice[-1]['validity']['cut'] is True


def test_motion_calibration_uses_isolated_raw_detections_not_state_estimates():
    from src.vod_enrichment.trajectory_occlusion_batch import frozen_clear_tracks
    roster = [dict(player_uid=f'p{i}', agent=f'agent{i}', team_uid='A' if i < 5 else 'B') for i in range(10)]
    bundle = dict(observations=[], states=[])
    classifications, direct = {}, {}
    for t in (0, 200, 400):
        did = f'd{t}'
        bundle['observations'].append(dict(round_uid='r', video_ms=t, view_valid=True,
            detections=[dict(detection_id=did, center_px=[100+t/100, 100], center_plot=[25+t/400, 25])]))
        bundle['states'].append(dict(round_uid='r', video_ms=t, players=[
            dict(player_uid=p['player_uid'], life_state='alive', position=[99, 99]) for p in roster]))
        classifications[did] = dict(video_ms=t, geometry_eligible=True, readability_probability=.99,
                                    identity_probabilities={'agent0': .99, 'other': .01})
        direct[did] = dict(player_uid='p0', strong_agent='agent0')
    policy = dict(score_threshold=.9, margin_threshold=.2, readability_threshold=.8)
    tracks = frozen_clear_tracks(bundle, classifications, direct, roster, policy)
    assert len(tracks) == 1 and len(tracks[0]['samples']) == 3
    assert tracks[0]['samples'][0]['position'] == [25, 25]
    assert not tracks[0]['human_gold']
    bundle['observations'][1]['detections'].append(dict(detection_id='overlap', center_px=[102, 102], center_plot=[25.5, 25.5]))
    assert frozen_clear_tracks(bundle, classifications, direct, roster, policy) == []


def test_two_distinct_clear_samples_initialize_entire_query_without_majority_voting():
    samples = [dict(candidate(str(t), [10, 10], t), track_id='query', allowed_player_uids=['stale'])
               for t in (0, 100, 200)]
    anchors = [dict(candidate_id='0', player_uid='p1', evidence_id='a'),
               dict(candidate_id='200', player_uid='p1', evidence_id='b')]
    raw = {'a': dict(video_ms=0, native_pixel_sha256='a'), 'b': dict(video_ms=200, native_pixel_sha256='b')}
    policy = dict(time_bin_ms=200, min_support_bins=2, min_distinct_crop_hashes=2)
    result = constrain_current_identities(samples, anchors, classifications=raw, policy=policy)
    assert result['corroborated_query_tracks'] == 1
    assert all(s['allowed_player_uids'] == ['p1'] for s in samples)
    anchors.append(dict(candidate_id='100', player_uid='p2', evidence_id='c'))
    result = constrain_current_identities(samples, anchors, classifications=raw, policy=policy)
    assert result['corroborated_query_tracks'] == 0 and result['conflicting_query_tracks'] == 1
    assert samples[1]['allowed_player_uids'] == ['p2']


def test_repeated_pixels_cannot_initialize_unobserved_query_samples():
    samples = [dict(candidate(str(t), [10, 10], t), track_id='query', allowed_player_uids=['stale'])
               for t in (0, 100, 200)]
    anchors = [dict(candidate_id='0', player_uid='p1', evidence_id='a'),
               dict(candidate_id='200', player_uid='p1', evidence_id='b')]
    raw = {'a': dict(video_ms=0, native_pixel_sha256='same'), 'b': dict(video_ms=200, native_pixel_sha256='same')}
    result = constrain_current_identities(samples, anchors, classifications=raw,
        policy=dict(time_bin_ms=200, min_support_bins=2, min_distinct_crop_hashes=2))
    assert not result['corroborated_query_tracks']
    assert 'allowed_player_uids' not in samples[1]
