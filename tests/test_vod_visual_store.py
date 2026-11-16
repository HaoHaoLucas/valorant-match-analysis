import copy
import json

import pytest

from src.vod_enrichment import store, review_queue, references
from src.vod_enrichment.schema import Correction, ReferenceSubmission, Utility

EV = {'asset_id': 'native-video', 'video_ms': 5000, 'frame_ms': 1000 / 60}
Q = {'status': 'candidate', 'method': 'observed', 'score': .8}


def visual(rid='old'):
    return {'id': rid, 'category': 'smoke', 'evidence': [EV], 'quality': Q,
            'geometry_frames': [{'action_ms': 1000, 'valid_until_ms': 1200,
                 'geometry': {'kind': 'circle', 'center': [40, 20], 'radius': 3}, 'evidence': EV, 'quality': Q}]}


def write_base(root):
    store.write_automatic({'map_id': '270-m1', 'round_num': 1, 'generation': 'scan',
                          'alignment': [{'kind': 'live', 'error_ms': 1500}], 'utility_instances': [visual()]}, root)
    directory = store.round_dir('270-m1', 1, root)
    return json.loads((directory / 'automatic.json').read_text()), directory


def overlay(base, rid='new'):
    return {'map_id': '270-m1', 'round_num': 1, 'base_digest': store.digest(base),
            'version': 'visual-v1', 'fingerprint': 'abc', 'utility_instances': [visual(rid)],
            'id_aliases': {'old': rid} if rid != 'old' else {},
            'alignment': [{'kind': 'live', 'error_ms': 50}], 'source': {'alignment_version': 'refined-v1'}}


def ownership(base):
    return {'map_id': '270-m1', 'round_num': 1, 'base_digest': store.digest(base), 'version': 'owners-v1',
            'updates': {base['utility_instances'][0]['id']: {'player_id': '1', 'ability_id': 'dark-cover', 'cast_id': None,
              'attribution': {'status': 'inferred', 'method': 'rule', 'group_id': 'group1', 'reason': 'native', 'evidence': [EV]}}}}


def manual(data, revision=0, **patch):
    record = copy.deepcopy(data['utility_instances'][0])
    record.update(patch)
    record['quality'] = {**Q, 'method': 'manual'}
    return Correction(expected_revision=revision, generation=data['generation'], operation='upsert',
                      collection='utility_instances', record_id=record['id'], record=record, note='source review')


def test_visual_replacement_then_attribution_then_manual_and_undo(tmp_path):
    base, directory = write_base(tmp_path)
    store.write_attribution('270-m1', 1, ownership(base), tmp_path)
    old, _ = store.load('270-m1', 1, tmp_path)
    store.append_correction('270-m1', 1, manual(old, player_id='2', attribution=None), tmp_path)
    original_journal = (directory / 'corrections.jsonl').read_bytes()
    store.write_visual('270-m1', 1, overlay(base), tmp_path)
    current, changes = store.load('270-m1', 1, tmp_path)
    assert current['coverage']['attribution_stage'] == 'stale'
    assert [r['id'] for r in current['utility_instances']] == ['new']
    assert current['utility_instances'][0]['player_id'] == '2'
    assert current['utility_instances'][0]['legacy_ids'] == ['old']
    assert current['coverage']['review_conflicts'][0]['kind'] == 'alignment_changed'
    assert (directory / 'corrections.jsonl').read_bytes() == original_journal
    effective = store.visual_base(base, directory)
    store.write_attribution('270-m1', 1, ownership(effective), tmp_path)
    current, _ = store.load('270-m1', 1, tmp_path)
    assert current['utility_instances'][0]['player_id'] == '2'
    undo = Correction(expected_revision=1, generation=current['generation'], operation='revert', revert_revision=1, note='undo')
    result, _ = store.append_correction('270-m1', 1, undo, tmp_path)
    assert result['utility_instances'][0]['player_id'] == '1'
    assert not result['coverage'].get('review_conflicts')


def test_alignment_review_conflict_clears_after_current_version_review(tmp_path):
    base, _ = write_base(tmp_path)
    old, _ = store.load('270-m1', 1, tmp_path)
    store.append_correction('270-m1', 1, manual(old), tmp_path)
    store.write_visual('270-m1', 1, overlay(base), tmp_path)
    current, _ = store.load('270-m1', 1, tmp_path)
    assert current['coverage']['review_conflicts']
    fresh, _ = store.append_correction('270-m1', 1, manual(current, 1), tmp_path)
    assert not fresh['coverage'].get('review_conflicts')


def test_reviewed_alignment_is_append_only_and_requires_pts_reprocessing(tmp_path):
    base, directory = write_base(tmp_path)
    segments = [{'kind': 'live', 'video_start_ms': 4000, 'video_end_ms': 7000,
                 'action_start_ms': 0, 'action_end_ms': 3000, 'error_ms': 120}]
    change = Correction(expected_revision=0, generation='scan', operation='review_alignment',
                        alignment=segments, evidence=[EV], note='Independent clock anchor review')
    current, _ = store.append_correction('270-m1', 1, change, tmp_path)
    assert current['coverage']['alignment_review']['status'] == 'pending_reprocess'
    assert current['alignment'] == base['alignment']
    assert current['utility_instances'][0]['geometry_frames'][0]['action_ms'] == 1000
    assert store.reviewed_alignment('270-m1', 1, tmp_path)['alignment'] == segments
    updated = overlay(base)
    updated['alignment'] = segments
    store.write_visual('270-m1', 1, updated, tmp_path)
    current, _ = store.load('270-m1', 1, tmp_path)
    assert current['coverage']['alignment_review']['status'] == 'applied'
    assert not current['coverage'].get('review_conflicts')
    undo = Correction(expected_revision=1, generation=current['generation'], operation='revert', revert_revision=1, note='Undo clock review')
    store.append_correction('270-m1', 1, undo, tmp_path)
    assert store.reviewed_alignment('270-m1', 1, tmp_path) is None


def test_stale_visual_never_applies_to_new_automatic_base(tmp_path):
    base, directory = write_base(tmp_path)
    store.write_visual('270-m1', 1, overlay(base), tmp_path)
    changed = {**base, 'generation': 'new-scan'}
    store.write_automatic(changed, tmp_path)
    loaded, _ = store.load('270-m1', 1, tmp_path)
    assert loaded['coverage']['visual_stage'] == 'stale'
    assert loaded['utility_instances'][0]['id'] == 'old'
    with pytest.raises(store.ConflictError):
        store.write_visual('270-m1', 1, overlay(base), tmp_path)
    assert (directory / 'visual.json').exists()


def test_skill_sidecar_is_layered_after_visual_and_manual_corrections(tmp_path):
    base, directory = write_base(tmp_path)
    skill = {
        'id': '270-m1-r1-ability-1', 'cast_id': '270-m1-r1-e1', 'player_id': '1',
        'agent': 'omen', 'ability_id': 'dark-cover', 'family': 'projectile',
        'cast_action_ms': 1000, 'cast_video_ms': 5000,
        'cast_video_window_ms': {'earliest_ms': 4950, 'latest_ms': 5050},
        'alignment_error_ms': 50, 'cast_pos_rib': {'x': 10, 'y': 20},
        'direction_rib': {'dx': 1, 'dy': 0}, 'trajectory_rib': [],
        'evidence': [EV], 'quality': {**Q, 'method': 'inferred'},
        'provenance': 'rib_cast', 'visual_status': 'unobserved',
        'event_role': 'cast_source', 'repeat_group_id': 'g1',
        'canonical_cast_id': '270-m1-r1-e1', 'source_event_ids': ['270-m1-r1-e1'],
        'alignment_version': 'a1', 'reason': 'RIB source point and snapshot direction',
    }
    overlay = {'map_id': '270-m1', 'round_num': 1, 'base_digest': store.digest(base),
               'version': 'ability-alignment-test', 'fingerprint': 'skill-fp',
               'ability_observations': [skill], 'source': {'ability_algorithm': 'test'},
               'coverage': {'ability_events': 1}}
    store.write_skills('270-m1', 1, overlay, tmp_path)
    loaded, _ = store.load('270-m1', 1, tmp_path)
    assert loaded['ability_observations'][0]['cast_pos_rib'] == {'x': 10, 'y': 20}
    assert loaded['coverage']['skills_stage'] == 'processed'
    assert loaded['source']['skills_version'] == 'ability-alignment-test'
    assert json.loads((directory / 'published.json').read_text())['ability_observations'][0]['id'] == skill['id']
    saved, journal = store.append_correction('270-m1', 1, manual(loaded, player_id='2'), tmp_path)
    assert saved['generation'] == loaded['generation']
    assert saved['ability_observations'][0]['id'] == skill['id']
    assert len(journal) == 1
    assert json.loads((directory / 'published.json').read_text())['generation'] == loaded['generation']
    undo = Correction(expected_revision=1, generation=saved['generation'], operation='revert',
                      revert_revision=1, note='Undo layered-generation correction')
    reverted, _ = store.append_correction('270-m1', 1, undo, tmp_path)
    assert reverted['utility_instances'][0]['player_id'] is None
    assert reverted['ability_observations'][0]['id'] == skill['id']
    replacement = {**overlay, 'fingerprint': 'updated-skill-fingerprint'}
    store.write_skills('270-m1', 1, replacement, tmp_path)
    with pytest.raises(store.ConflictError):
        store.append_correction('270-m1', 1, manual(reverted, 2), tmp_path)


def test_invalid_visual_leaves_publication_and_manual_history_unchanged(tmp_path):
    base, directory = write_base(tmp_path)
    before = (directory / 'published.json').read_bytes()
    invalid = overlay(base)
    invalid['id_aliases'] = {'old': 'missing'}
    with pytest.raises(ValueError, match='absent'):
        store.write_visual('270-m1', 1, invalid, tmp_path)
    assert (directory / 'published.json').read_bytes() == before
    invalid['id_aliases'] = {'a': 'b', 'b': 'a'}
    with pytest.raises(ValueError, match='Cyclic'):
        store.write_visual('270-m1', 1, invalid, tmp_path)


def paired_refinement(root):
    """A complete old pair plus a replacement referencing its new geometry."""
    base, directory = write_base(root)
    old_visual = overlay(base, rid='old')
    store.write_visual('270-m1', 1, old_visual, root)
    old_attribution = ownership(store.visual_base(base, directory))
    store.write_attribution('270-m1', 1, old_attribution, root)
    refined = overlay(base, rid='refined')
    refined.update(version='visual-v2', fingerprint='native-refinement-v2')
    attributed = ownership(store._visual_overlay(base, refined))
    attributed['version'] = 'owners-v2'
    attributed['updates']['refined']['player_id'] = '3'
    return directory, refined, attributed, store.digest(old_visual), store.digest(old_attribution)


def artifact_bytes(root):
    """Include publication, archives, review index and journal in write checks."""
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*')
            if p.is_file() and not p.name.endswith('.lock')}


@pytest.mark.parametrize('stale_layer', ['visual', 'attribution'])
def test_joint_refinement_checks_each_expected_layer_before_any_write(tmp_path, stale_layer):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    before = artifact_bytes(tmp_path)
    if stale_layer == 'visual':
        expected_visual = 'old-visual-generation'
    else:
        expected_attribution = 'old-attribution-generation'
    with pytest.raises(store.ConflictError, match='inputs changed'):
        store.write_visual_attribution('270-m1', 1, refined, attributed,
                                       expected_visual, expected_attribution, tmp_path)
    assert artifact_bytes(tmp_path) == before
    loaded, _ = store.load('270-m1', 1, tmp_path)
    assert loaded['utility_instances'][0]['id'] == 'old'
    assert loaded['utility_instances'][0]['player_id'] == '1'


def test_joint_refinement_publishes_the_matching_geometry_and_identity_generation(tmp_path):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    inputs = copy.deepcopy((refined, attributed))
    store.write_visual_attribution('270-m1', 1, refined, attributed,
                                   expected_visual, expected_attribution, tmp_path)
    current, changes = store.load('270-m1', 1, tmp_path)
    assert changes == []
    assert (refined, attributed) == inputs
    item = current['utility_instances'][0]
    assert item['id'] == 'refined' and item['player_id'] == '3'
    expected_geometry = Utility.model_validate(refined['utility_instances'][0]).model_dump(mode='json')['geometry_frames']
    assert item['geometry_frames'] == expected_geometry
    assert current['coverage']['visual_stage'] == current['coverage']['attribution_stage'] == 'processed'
    assert current['source']['visual_version'] == 'visual-v2'
    assert current['source']['attribution_version'] == 'owners-v2'
    published = json.loads((directory / 'published.json').read_text())
    assert published == current
    assert (directory / 'visual-generations' / f'{store.digest(refined)}.json').exists()
    assert (directory / 'attribution-generations' / f'{store.digest(attributed)}.json').exists()
    indexed = json.loads((tmp_path / 'review-index/270-m1-r001.json').read_text())
    assert indexed['generation'] == current['generation']


def test_joint_refinement_preserves_manual_record_and_undo_uses_new_automatic_pair(tmp_path):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    old, _ = store.load('270-m1', 1, tmp_path)
    store.append_correction('270-m1', 1, manual(old, player_id='2', attribution=None), tmp_path)
    previous_journal = (directory / 'corrections.jsonl').read_bytes()
    store.write_visual_attribution('270-m1', 1, refined, attributed,
                                   expected_visual, expected_attribution, tmp_path)
    current, changes = store.load('270-m1', 1, tmp_path)
    assert len(changes) == 1
    assert (directory / 'corrections.jsonl').read_bytes() == previous_journal
    item = current['utility_instances'][0]
    assert item['id'] == 'refined' and item['player_id'] == '2'
    assert 'old' in item['legacy_ids']
    undo = Correction(expected_revision=1, generation=current['generation'], operation='revert',
                      revert_revision=1, note='Undo manual ownership after paired refinement')
    reverted, history = store.append_correction('270-m1', 1, undo, tmp_path)
    assert len(history) == 2
    assert (directory / 'corrections.jsonl').read_bytes().startswith(previous_journal)
    assert reverted['utility_instances'][0]['id'] == 'refined'
    assert reverted['utility_instances'][0]['player_id'] == '3'
    assert reverted['utility_instances'][0]['attribution']['status'] == 'inferred'
    assert reverted['generation'] == current['generation']


def test_joint_refinement_preserves_existing_undo_without_reapplying_the_disabled_edit(tmp_path):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    old, _ = store.load('270-m1', 1, tmp_path)
    corrected, _ = store.append_correction('270-m1', 1, manual(old, player_id='2', attribution=None), tmp_path)
    undo = Correction(expected_revision=1, generation=corrected['generation'], operation='revert',
                      revert_revision=1, note='Existing undo before visual refinement')
    store.append_correction('270-m1', 1, undo, tmp_path)
    previous_journal = (directory / 'corrections.jsonl').read_bytes()
    store.write_visual_attribution('270-m1', 1, refined, attributed,
                                   expected_visual, expected_attribution, tmp_path)
    current, changes = store.load('270-m1', 1, tmp_path)
    assert len(changes) == 2
    assert (directory / 'corrections.jsonl').read_bytes() == previous_journal
    assert current['utility_instances'][0]['player_id'] == '3'
    assert not current['coverage'].get('review_conflicts')


def test_interrupted_joint_refinement_never_applies_old_ownership_to_new_geometry(tmp_path, monkeypatch):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    old_published = (directory / 'published.json').read_bytes()
    real_atomic_json = store.atomic_json

    def fail_second_replace(path, value):
        if path == directory / 'attribution.json':
            raise OSError('Simulated interruption between layer replacements')
        return real_atomic_json(path, value)

    monkeypatch.setattr(store, 'atomic_json', fail_second_replace)
    with pytest.raises(OSError, match='interruption'):
        store.write_visual_attribution('270-m1', 1, refined, attributed,
                                       expected_visual, expected_attribution, tmp_path)
    current, _ = store.load('270-m1', 1, tmp_path)
    assert current['coverage']['attribution_stage'] == 'stale'
    assert current['utility_instances'][0]['id'] == 'refined'
    assert current['utility_instances'][0]['player_id'] is None
    assert (directory / 'published.json').read_bytes() == old_published
    monkeypatch.setattr(store, 'atomic_json', real_atomic_json)
    new_expected_visual = store.digest(json.loads((directory / 'visual.json').read_text()))
    store.write_visual_attribution('270-m1', 1, refined, attributed,
                                   new_expected_visual, expected_attribution, tmp_path)
    resumed, _ = store.load('270-m1', 1, tmp_path)
    assert resumed['utility_instances'][0]['player_id'] == '3'
    assert resumed['coverage']['attribution_stage'] == 'processed'


@pytest.mark.parametrize('broken_layer', ['visual_geometry', 'visual_alias', 'attribution_base',
                                       'attribution_record', 'attribution_geometry', 'attribution_version'])
def test_joint_refinement_rejects_damaged_new_layers_without_replacing_any_artifact(tmp_path, broken_layer):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    if broken_layer == 'visual_geometry':
        refined['utility_instances'][0]['geometry_frames'][0]['geometry']['radius'] = -1
    elif broken_layer == 'visual_alias':
        refined['id_aliases'] = {'old': 'absent'}
    elif broken_layer == 'attribution_base':
        attributed['base_digest'] = 'old-visual-generation'
    elif broken_layer == 'attribution_record':
        attributed['updates']['absent'] = attributed['updates'].pop('refined')
    elif broken_layer == 'attribution_geometry':
        attributed['updates']['refined']['geometry_frames'] = []
    elif broken_layer == 'attribution_version':
        attributed.pop('version')
    before = artifact_bytes(tmp_path)
    with pytest.raises((ValueError, KeyError)):
        store.write_visual_attribution('270-m1', 1, refined, attributed,
                                       expected_visual, expected_attribution, tmp_path)
    assert artifact_bytes(tmp_path) == before


def test_joint_refinement_validates_raw_attribution_even_when_manual_record_would_mask_it(tmp_path):
    directory, refined, attributed, expected_visual, expected_attribution = paired_refinement(tmp_path)
    old, _ = store.load('270-m1', 1, tmp_path)
    store.append_correction('270-m1', 1, manual(old, player_id='2', attribution=None), tmp_path)
    attributed['updates']['refined']['attribution']['status'] = 'unsupported-status'
    before = artifact_bytes(tmp_path)
    with pytest.raises(ValueError):
        store.write_visual_attribution('270-m1', 1, refined, attributed,
                                       expected_visual, expected_attribution, tmp_path)
    assert artifact_bytes(tmp_path) == before


def test_queue_index_pagination_never_reads_round_artifacts(tmp_path, monkeypatch):
    write_base(tmp_path)
    original = store.load
    monkeypatch.setattr(store, 'load', lambda *_: (_ for _ in ()).throw(AssertionError('queue loaded full round')))
    first = review_queue.query(limit=1, root=tmp_path)
    assert first['total'] == 3 and first['items'][0]['kind'] == 'alignment'
    second = review_queue.query(offset=first['next_offset'], limit=1, root=tmp_path)
    assert second['items'][0]['id'] != first['items'][0]['id']
    assert review_queue.query(map_id='274-m1', root=tmp_path)['total'] == 0
    (tmp_path / 'review-index' / '270-m1-r002.json').write_text('{broken')
    assert review_queue.query(root=tmp_path)['index_status'] == 'partial_error'
    with pytest.raises(ValueError):
        review_queue.query(map_id='../private', root=tmp_path)
    monkeypatch.setattr(store, 'load', original)


def test_old_artifacts_without_index_remain_explicit_until_rebuilt(tmp_path):
    base, directory = write_base(tmp_path)
    (tmp_path / 'review-index' / '270-m1-r001.json').unlink()
    assert review_queue.query(root=tmp_path)['index_status'] == 'not_built'
    assert review_queue.rebuild(tmp_path) == 1
    assert review_queue.query(root=tmp_path)['indexed_rounds'] == 1


def test_censored_lifecycle_is_separate_from_activity_and_confirmation():
    item = visual()
    item.update(lifecycle_events=[{'id': 'seen', 'kind': 'first_seen', 'window': {'earliest_ms': None, 'latest_ms': 1000},
        'alignment_error_ms': 1500, 'observation_error_ms': 17, 'evidence': [EV], 'quality': Q}],
        possible_active_intervals=[{'start_ms': 1000, 'end_ms': 1200}])
    parsed = Utility.model_validate(item)
    assert parsed.active_intervals == [] and parsed.lifecycle_events[0].window.earliest_ms is None
    item['lifecycle_events'][0]['window'] = {'earliest_ms': 1001, 'latest_ms': 1000}
    with pytest.raises(ValueError):
        Utility.model_validate(item)


def source():
    return {'reference_id': 'blind-smoke-01', 'map_id': '270-m1', 'round_num': 1, 'category': 'smoke',
            'source_version': 'frozen-v1', 'evidence': [EV], 'video_window_ms': {'earliest_ms': 4000, 'latest_ms': 6000}}


def submission(packet):
    return {'operation': 'submit_reference', 'reference_id': packet['source']['reference_id'],
            'source_digest': packet['source_digest'], 'expected_revision': packet['revision'],
            'record': {'outcome': 'identified', 'player_id': '1', 'ability_id': 'dark-cover',
                       'evidence': [EV], 'note': 'native frames', 'reviewer': 'reviewer',
                       'reviewer_type': 'human', 'elapsed_ms': 2000}}


def test_blind_sources_reject_predictions_and_are_immutable(tmp_path):
    references.create_source(source(), tmp_path)
    with pytest.raises(ValueError, match='predictions'):
        references.create_source({**source(), 'predicted_player_id': '1'}, tmp_path)
    with pytest.raises(store.ConflictError, match='immutable'):
        references.create_source({**source(), 'category': 'wall'}, tmp_path)
    packet = references.packets('270-m1', 1, tmp_path)[0]
    assert not packet['submitted'] and packet['annotation'] is None
    change = ReferenceSubmission.model_validate(submission(packet))
    references.append('270-m1', 1, change, tmp_path)
    assert references.packets('270-m1', 1, tmp_path)[0]['revision'] == 1
    with pytest.raises(store.ConflictError):
        references.append('270-m1', 1, change, tmp_path)
    assert not (store.round_dir('270-m1', 1, tmp_path) / 'corrections.jsonl').exists()


def test_reference_api_hides_predictions_until_submission_and_keeps_journals_separate(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import enrichment
    write_base(tmp_path)
    references.create_source(source(), tmp_path)
    ctx = {'map_id': '270-m1', 'round_num': 1, 'players': [{'player_id': '1', 'agent': 'omen'}],
           'casts': [], 'geometry': {'map_name': 'split'}, 'ability_agents': {'dark-cover': ['omen']},
           'utility_instances': [{'secret': 'prediction must not leak'}], 'positions': []}
    monkeypatch.setattr(enrichment, 'context', lambda *_: ctx)
    monkeypatch.setattr(store, 'ROOT', tmp_path)
    monkeypatch.setattr(store, 'asset_path', lambda *_: tmp_path / 'video.mp4')
    real_load = store.load
    monkeypatch.setattr(store, 'load', lambda mid, rn: real_load(mid, rn, tmp_path))
    app = FastAPI(); app.include_router(enrichment.router); client = TestClient(app)
    base_url = '/api/maps/270-m1/rounds/1/enrichment'
    response = client.get(base_url + '/references').json()
    assert 'utility_instances' not in response['context'] and 'predictions' not in response
    assert client.get(base_url + '/references?include_predictions=true').status_code == 409
    change = submission(response['items'][0])
    assert client.post(base_url + '/corrections', json=change).status_code == 200
    assert client.get(base_url + '/references?include_predictions=true').json()['predictions'][0]['id'] == 'old'
    assert real_load('270-m1', 1, tmp_path)[1] == []
    assert client.post(base_url + '/corrections', json=change).status_code == 409
    assert client.get('/api/enrichment/review-queue?limit=1').json()['limit'] == 1


def test_holdout_source_tasks_are_enumerated_without_predictions(tmp_path, monkeypatch):
    manifest = tmp_path / 'holdout-manifest.json'
    manifest.write_text(json.dumps({'round_tasks': [
        {'id': 'holdout-r01', 'map_id': '272-m1', 'round_num': 1, 'asset_id': 'vod272',
         'video_start_ms': 1000, 'video_end_ms': 3000, 'mode': 'blind', 'status': 'pending'},
        {'id': 'holdout-r02', 'map_id': '272-m1', 'round_num': 2, 'asset_id': 'vod272',
         'video_start_ms': 4000, 'video_end_ms': 6000, 'mode': 'blind', 'status': 'pending'},
    ], 'detail_reference_slots': [
        {'id': 'holdout-r01-smoke-a', 'round_task_id': 'holdout-r01', 'category': 'smoke', 'status': 'unassigned'},
    ]}), encoding='utf-8')
    monkeypatch.setattr(references, 'holdout_manifest_path', lambda root: manifest)
    tasks = references.source_tasks('272-m1', root=tmp_path)
    assert [task['reference_id'] for task in tasks] == ['holdout-r01', 'holdout-r02']
    assert all(set(task) == {'reference_id', 'map_id', 'round_num', 'asset_id', 'video_start_ms',
                             'video_end_ms', 'mode', 'status'} for task in tasks)
    queue = review_queue.query(map_id='272-m1', root=tmp_path)
    assert queue['total'] == 2 and queue['items'][0]['kind'] == 'reference'
    assert queue['items'][0]['candidates'] == [] and queue['items'][0]['action_ms'] is None
    slots = references.detail_reference_slots('272-m1', 1, root=tmp_path)
    assert slots[0]['reference_id'] == 'holdout-r01-smoke-a' and slots[0]['category'] == 'smoke'
    frozen = references._manifest_source('holdout-r01-smoke-a', '272-m1', 1, tmp_path)
    assert frozen['evidence'][0]['asset_id'] == 'vod272'
    packet = {'operation': 'submit_reference', 'reference_id': 'holdout-r01-smoke-a',
              'source_digest': store.digest(frozen), 'expected_revision': 0,
              'record': {'outcome': 'unknown', 'evidence': [EV], 'note': 'not readable',
                         'reviewer': 'reviewer', 'reviewer_type': 'human', 'elapsed_ms': 1000}}
    references.append('272-m1', 1, ReferenceSubmission.model_validate(packet), tmp_path)
    assert references.packets('272-m1', 1, tmp_path)[0]['submitted']
    manifest.write_text('{bad', encoding='utf-8')
    assert review_queue.query(map_id='272-m1', root=tmp_path)['index_status'] == 'partial_error'
