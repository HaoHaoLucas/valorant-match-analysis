import copy

import pytest

from src.vod_enrichment import smoke_timing as timing
from src.vod_enrichment.omen_flight import motion_summary


def test_motion_prefix_excludes_stopped_marker_drift():
    rows = []
    for i in range(60):
        t = i * 1001 / 60 / 1000
        rows.append({'video_ms': t * 1000,
                     'x': 180 * min(t, .1) + (0 if t < .16 else 2 if t < .26 else 4),
                     'y': 0 if t < .26 else -1})
    result = motion_summary(rows)
    assert result['observed_speed_px_s'] == pytest.approx(180, abs=2)
    assert result['moving_sample_count'] <= 7
    assert result['arrival']['video_window_ms'][0] <= 100 <= result['arrival']['video_window_ms'][1]
    assert 'active_intervals' not in result


def test_mechanism_distance_units_and_signed_event_offset():
    parameters = {'speed_units_s': [6400, 6400], 'release_offset_ms': [-100, 50],
                  'expansion_ms': [200, 250], 'duration_ms': [15000, 15000]}
    before = copy.deepcopy(parameters)
    result = timing.calculate('dark-cover', trigger_ms=[-2000, -2000],
                              parameters=parameters, distance_units=[6400, 7040])
    assert result['travel_ms'] == [1000, 1100]
    assert result['start'] == [-900, -600]
    assert result['end'] == [14100, 14400]
    assert parameters == before and result['confirmed'] is False
    with pytest.raises(ValueError):
        timing.calculate('dark-cover', trigger_ms=[0, 0], parameters={**parameters, 'speed_units_s': [0, 0]}, distance_units=[0, 0])


def test_cage_deployment_is_not_activation_and_viper_maximum_is_not_duration():
    parameters = {'expansion_ms': [50, 100], 'duration_ms': [7000, 7000]}
    assert timing.calculate('cyber-cage', trigger_ms=[-20000, -20000], parameters=parameters)['status'] == 'unknown'
    cage = timing.calculate('cyber-cage', trigger_ms=[1000, 1020], parameters=parameters, activation_verified=True)
    assert cage['start'] == [1050, 1120] and cage['end'] == [8050, 8120]
    viper = timing.calculate('poison-cloud', trigger_ms=[1000, 1020], parameters=parameters, activation_verified=True)
    assert viper['end'] is None
    with pytest.raises(KeyError):
        timing.calculate('cove', trigger_ms=[0, 0], parameters={'expansion_ms': [0, 0]}, distance_units=[100, 100])


def payload():
    ev = {'asset_id': 'native', 'video_ms': 1000, 'frame_ms': 1000/60}
    item = {'id': 'u1', 'category': 'smoke', 'player_id': '1', 'ability_id': 'dark-cover', 'cast_id': 'cast1',
            'geometry_frames': [{'geometry': {'kind': 'circle', 'center': [40, 60], 'radius': 3}}],
            'quality': {'status': 'candidate'}, 'evidence': [ev], 'active_intervals': [],
            'attribution': {'group_id': 'group1', 'status': 'inferred', 'candidates': []}}
    return {'map_id': '270-m1', 'round_num': 1, 'generation': 'v1', 'revision': 0,
            'coordinate_version': 'map-v1', 'alignment': [],
            'players': [{'player_id': '1', 'agent': 'omen'}], 'utility_instances': [item],
            'casts': [{'id': 'cast1', 'player_id': '1', 'ability_id': 'dark-cover', 'action_ms': -500},
                      {'id': 'cast2', 'player_id': '1', 'ability_id': 'dark-cover', 'action_ms': 10000}]}


def test_ledger_includes_missing_and_unmapped_casts_but_deduplicates_visuals():
    data = payload()
    duplicate = copy.deepcopy(data['utility_instances'][0]); duplicate['id'] = 'fragment'
    data['utility_instances'].append(duplicate)
    before = copy.deepcopy(data)
    result = timing.derive(data)
    assert len(result['cast_ledger']) == 2 and len(result['instances']) == 1
    assert result['counts'] == {'geometry_linked': 1, 'no_supported_geometry': 1}
    assert result['instances'][0]['predictions'] == []
    assert result['instances'][0]['reason_codes'] == ['mechanism_calibration_missing']
    assert data == before


def test_changed_manual_identity_and_geometry_are_not_overwritten():
    data = payload()
    data['utility_instances'][0].update(player_id=None, ability_id=None, cast_id=None,
        attribution={'group_id': 'group1', 'status': 'unknown', 'candidates': []})
    result = timing.derive(data)
    assert result['counts']['no_supported_geometry'] == 2
    assert result['instances'][0]['quality']['attribution'] == 'unresolved'


def test_terminal_point_needs_no_path_and_does_not_invent_smoke_shape_or_time():
    data = payload()
    data['ability_observations'] = [{'cast_id': 'cast2', 'visual_spatial': [
        {'id': 'terminal', 'kind': 'point', 'samples': [{'point': [8, 47]}],
         'evidence': [{'asset_id': 'native', 'video_ms': 12000}], 'quality': {'status': 'candidate'}}]}]
    result = timing.derive(data)
    cue = next(c for c in result['cast_ledger'] if c['cast_id'] == 'cast2')
    assert cue['status'] == 'point_only'
    assert cue['point_ids'] == ['terminal'] and cue['path_ids'] == []
    assert cue['instance_ids'] == []
    assert len(result['instances']) == 1
    assert all(not i['predictions'] and not i['active_intervals'] for i in result['instances'])
    data['ability_observations'][0]['visual_spatial'][0]['quality']['status'] = 'unknown'
    assert timing.derive(data)['cast_ledger'][1]['status'] == 'no_supported_geometry'
    data['map_id'] = '272-m1'
    assert timing.derive(data)['status'] == 'not_processed'


def test_broken_model_is_local_to_smoke_view(tmp_path):
    path = tmp_path / 'calibration/smoke-mechanisms/270-m1/r001.json'
    path.parent.mkdir(parents=True); path.write_text('{bad')
    data = payload()
    result = timing.for_payload(data, tmp_path)
    assert result['status'] == 'error'
    assert data['utility_instances'][0]['geometry_frames']


def test_calibration_cannot_use_regression_match_or_unverified_clock():
    data = payload()
    model = {'version': 'test', 'status': 'reviewed', 'ability_id': 'dark-cover',
             'match_patch': '4.04', 'patch_evidence': ['official'], 'applicable_maps': ['270-m1'],
             'coordinate_version': 'map-v1', 'input_alignment_version': timing.digest([]),
             'parameter_sources': {'release_offset_ms': {'kind': 'calibrated', 'reference_ids': list(range(10))}},
             'calibration_references': [{'id': i, 'map_id': '274-m1', 'independent_alignment': True,
                 'alignment_error_ms': 20, 'evidence': ['frame']} for i in range(10)]}
    reasons = timing.model_blockers(model, 'dark-cover', data)
    assert 'insufficient_independent_calibration:release_offset_ms' in reasons
    assert 'metric_scale_unverified' in reasons


def test_conflicting_group_or_roster_cannot_count_as_success():
    data = payload()
    data['players'][0]['agent'] = 'harbor'
    result = timing.derive(data)
    assert result['conflicts'][0]['reasons'] == ['agent_ability_conflict']
    assert result['counts']['no_supported_geometry'] == 2


def reviewed_model(data):
    refs = [{'id': str(i), 'map_id': '270-m1', 'independent_alignment': True,
             'alignment_error_ms': 20, 'evidence': ['native-frame']} for i in range(10)]
    source = {'kind': 'calibrated', 'reference_ids': [r['id'] for r in refs]}
    return {'version': 'fixture-calibration', 'status': 'reviewed', 'ability_id': 'dark-cover',
            'match_patch': '4.04', 'patch_evidence': ['fixture-only'], 'applicable_maps': ['270-m1'],
            'coordinate_version': 'map-v1', 'input_alignment_version': timing.digest([]),
            'metric_scale_evidence': ['fixture-scale'], 'distance_unit': 'game_units',
            'event_semantics': 'launch', 'event_semantics_evidence': ['native-launch'],
            'calibration_references': refs,
            'parameters': {'speed_units_s': [6400, 6400], 'release_offset_ms': [0, 50], 'expansion_ms': [100, 200]},
            'parameter_sources': {'release_offset_ms': source, 'expansion_ms': source,
                'speed_units_s': {'kind': 'official', 'ability_id': 'dark-cover', 'parameter': 'speed_units_s',
                                  'url': timing.OFFICIAL + '4-04/'}},
            'distances': {'group1': {'range': [6400, 6400], 'height_handling': 'bounded',
                'evidence': ['native-geometry'], 'geometry_digest': timing.digest(data['utility_instances'][0]['geometry_frames'])}}}


def test_reviewed_mechanism_is_derived_after_corrections_and_conflicts_abstain():
    data = payload(); model = reviewed_model(data)
    row = timing.derive(data, {'dark-cover': model})['instances'][0]
    assert row['status'] == 'inferred' and row['predictions'][0]['start'] == [600, 750]
    assert row['active_intervals'] == [] and row['predictions'][0]['end'] is None
    data['utility_instances'][0]['lifecycle_events'] = [{'kind': 'activation_start',
        'window': {'earliest_ms': 1500, 'latest_ms': 1550},
        'quality': {'method': 'manual', 'status': 'candidate'}, 'evidence': ['frame']}]
    result = timing.derive(data, {'dark-cover': model})
    assert result['instances'][0]['predictions'] == []
    assert result['conflicts'][0]['reasons'] == ['independent_boundary_conflict']
    data['utility_instances'][0]['geometry_frames'][0]['geometry']['center'] = [50, 60]
    assert 'metric_distance_missing_or_stale' in timing.derive(data, {'dark-cover': model})['instances'][0]['reason_codes']


def test_cited_official_speed_cannot_be_overridden_by_per_instance_fitting():
    data = payload(); model = reviewed_model(data)
    model['parameters']['speed_units_s'] = [3000, 3000]
    result = timing.derive(data, {'dark-cover': model})
    assert result['instances'][0]['predictions'] == []
    assert 'official_parameter_value_conflict:speed_units_s' in result['conflicts'][0]['reasons']


def test_metric_distance_uses_landing_geometry_not_caster_position(monkeypatch):
    from src.team_analysis import minimap
    monkeypatch.setattr(minimap, 'rib_to_plot', lambda x, y, *_: [x, y])
    data = payload(); data['geometry'] = {'bounds': {}, 'map_name': 'fixture'}
    model = reviewed_model(data)
    model.update(plot_to_game_units=[[100, 0, 0], [0, 100, 0]], distance_error_units=10,
                 height_bounds={'cast1': {'absolute_difference_units': [0, 0], 'evidence': ['flat-floor']}})
    result = timing.measure_distance(data['utility_instances'][0]['geometry_frames'],
        {'cast_id': 'cast1', 'cast_pos_rib': {'x': 10, 'y': 20}}, data, model)
    assert result['range'] == [4990, 5010]
    assert data['utility_instances'][0]['geometry_frames'][0]['geometry']['center'] == [40, 60]


def test_omen_combined_delay_is_not_artificially_split_or_added_twice():
    p = {'speed_units_s': [6400, 6400], 'combined_delay_ms': [-50, 450], 'duration_ms': [15000, 15000]}
    row = timing.calculate('dark-cover', trigger_ms=[1000, 1000], parameters=p, distance_units=[3200, 3200])
    assert row['start'] == [1450, 1950] and row['end'] == [16450, 16950]
    assert row['delay_components_identified'] is False
    with pytest.raises(ValueError, match='Combined delay'):
        timing.calculate('dark-cover', trigger_ms=[1000, 1000], parameters=p | {'expansion_ms': [0, 0]}, distance_units=[0, 0])


def test_wider_independent_calibration_can_support_candidates_with_explicit_error_budget():
    data = payload(); model = reviewed_model(data)
    for ref in model['calibration_references']:
        ref['alignment_error_ms'] = 250
    model['parameters'] = {'speed_units_s': [6400, 6400], 'combined_delay_ms': [-100, 600]}
    model['parameter_sources'].pop('release_offset_ms'); model['parameter_sources'].pop('expansion_ms')
    model['parameter_sources']['combined_delay_ms'] = {'kind': 'calibrated',
        'reference_ids': [str(i) for i in range(10)], 'alignment_error_budget_ms': 250}
    model['event_semantics'] = 'cast_with_calibrated_delay'
    assert timing.model_blockers(model, 'dark-cover', data) == []
    result = timing.derive(data, {'dark-cover': model})['instances'][0]
    assert result['predictions'] and result['active_intervals'] == []
    assert result['quality']['research_confirmed'] is False
    model['parameters']['combined_delay_ms'] = [100, 200]
    assert 'parameter_uncertainty_understates_alignment:combined_delay_ms' in timing.model_blockers(model, 'dark-cover', data)


def test_shared_parameters_pin_sources_and_keep_official_values_when_mapping_changes(tmp_path):
    import json
    from src.vod_enrichment.smoke_parameters import resolve_models
    data = payload(); original = reviewed_model(data)
    from src.vod_enrichment.smoke_parameters import MECHANICS, SCALE, ROUND
    mechanism = {k: v for k, v in original.items() if k in MECHANICS}
    mechanism['alignment_dependencies'] = [{'map_id': '270-m1', 'round_num': 1, 'alignment_version': timing.digest([])}]
    for ref in mechanism['calibration_references']:
        ref['round_num'] = 1
    scale = {k: v for k, v in original.items() if k in SCALE}
    scale.update(version='scale-v1', map_id='270-m1')
    evidence = {k: v for k, v in original.items() if k in ROUND}
    for folder, artifact in [('mechanics', mechanism), ('map-scales', scale)]:
        path = tmp_path / 'calibration' / folder / 'fixture.json'
        path.parent.mkdir(parents=True); path.write_text(json.dumps(artifact))
    from src.vod_enrichment.store import write_automatic
    write_automatic({'map_id': '270-m1', 'round_num': 1, 'generation': 'fixture', 'alignment': []}, tmp_path)
    binding = tmp_path / 'calibration/smoke-rounds/270-m1/r001.json'
    binding.parent.mkdir(parents=True)
    refs = {'mechanics': {'id': 'fixture', 'digest': timing.digest(mechanism)},
            'map_scale': {'id': 'fixture', 'digest': timing.digest(scale)}, 'round_evidence': evidence}
    binding.write_text(json.dumps({'schema_version': 1, 'models': {'dark-cover': refs}}))
    resolved = resolve_models(data, tmp_path)['dark-cover']
    assert timing.model_blockers(resolved, 'dark-cover', data) == []
    data['alignment'] = [{'version': 'updated'}]
    after = resolve_models(data, tmp_path)['dark-cover']
    assert after['parameters']['speed_units_s'] == [6400, 6400]
    assert after['component_versions']['mechanics'] == mechanism['version']
    assert 'calibration_alignment_changed' in timing.model_blockers(after, 'dark-cover', data)
    path = tmp_path / 'calibration/mechanics/fixture.json'
    path.write_text(json.dumps(mechanism | {'version': 'changed'}))
    with pytest.raises(ValueError, match='Stale'):
        resolve_models(data, tmp_path)


def test_source_spans_remain_available_without_any_mechanism_model():
    data = payload()
    data['utility_instances'][0]['source_active_spans'] = [{'video_start_ms': 1000, 'video_end_ms': 2000}]
    result = timing.derive(data)['instances'][0]
    assert result['status'] == 'existing_obstruction_evidence'
    assert result['source_active_spans'] and result['predictions'] == []
