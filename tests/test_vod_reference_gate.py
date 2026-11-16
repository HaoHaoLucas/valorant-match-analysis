import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import enrichment
from src.vod_enrichment import references, store
from src.vod_enrichment.schema import ReferenceSubmission


def task(number):
    return {'id': f'holdout-r{number:02}', 'map_id': '272-m1', 'round_num': number,
            'asset_id': 'native-vod', 'video_start_ms': number * 10000,
            'video_end_ms': number * 10000 + 9000, 'mode': 'blind', 'status': 'pending',
            'prediction': 'must never be returned'}


def slot(number, round_num=None):
    return {'id': f'blind-slot-{number:03}', 'category': 'smoke' if number <= 30 else 'wall',
            'round_task_id': f'holdout-r{round_num:02}' if round_num is not None else None,
            'status': 'unassigned' if round_num is None else 'assigned', 'reference': None}


@pytest.fixture
def blind_api(tmp_path, monkeypatch):
    manifest = tmp_path / 'holdout-manifest.json'
    monkeypatch.setattr(references, 'holdout_manifest_path', lambda root: manifest)
    monkeypatch.setattr(store, 'ROOT', tmp_path)
    monkeypatch.setattr(enrichment, 'context', lambda map_id, rn: {'map_id': map_id, 'round_num': rn,
        'players': [], 'casts': [], 'geometry': {}, 'utility_instances': [{'secret': 'context leak'}]})
    load_calls = []
    def load(map_id, rn):
        load_calls.append((map_id, rn))
        return {'utility_instances': [{'id': 'prediction-after-reference'}]}, []
    monkeypatch.setattr(store, 'load', load)
    app = FastAPI(); app.include_router(enrichment.router)
    def write(slots, tasks=None):
        manifest.write_text(json.dumps({'map_id': '272-m1', 'round_tasks': tasks or [task(1), task(2)],
                                      'detail_reference_slots': slots}), encoding='utf-8')
    return TestClient(app), tmp_path, write, load_calls


def submit_unknown(root, rid, round_num=1):
    packet = next(p for p in references.packets('272-m1', round_num, root) if p['source']['reference_id'] == rid)
    return references.append('272-m1', round_num, ReferenceSubmission.model_validate({
        'operation': 'submit_reference', 'reference_id': rid, 'source_digest': packet['source_digest'],
        'expected_revision': packet['revision'], 'record': {'outcome': 'unknown', 'evidence': packet['source']['evidence'],
            'note': 'Unclear in native video; retain this sample ID', 'reviewer': 'qa', 'reviewer_type': 'human', 'elapsed_ms': 1000}}), root)


URL = '/api/maps/272-m1/rounds/1/enrichment/references'


def test_unassigned_fixed_slots_do_not_disappear_or_unlock_after_one_submission(blind_api):
    client, root, write, loads = blind_api
    fixed = [slot(1, 1), *[slot(i) for i in range(2, 41)]]
    write(fixed, [task(i) for i in range(1, 21)])
    response = client.get(URL)
    assert response.status_code == 200
    body = response.json()
    assert body['blind'] and 'predictions' not in body and 'utility_instances' not in body['context']
    assert len(body['items']) == 1 and body['items'][0]['submitted'] is False
    assert len(body['detail_reference_slots']) == 40
    assert len(body['submission_progress']['unassigned_slot_ids']) == 39
    assert len(references.source_tasks('272-m1', root=root)) == 20
    assert all('prediction' not in row for row in references.source_tasks('272-m1', root=root))
    assert not list(root.rglob('*.source.json')), 'GET must not materialise source files or labels'
    submit_unknown(root, 'blind-slot-001')
    for query in ('?include_predictions=true', '?include_predictions=true&reference_id=blind-slot-001'):
        assert client.get(URL + query).status_code == 409
    assert loads == [], 'A failed blind gate must not even load model results'
    after = client.get(URL).json()
    assert after['items'][0]['annotation']['outcome'] == 'unknown'
    assert after['submission_progress']['submitted_slot_count'] == 1
    assert len(after['detail_reference_slots']) == 40


def test_all_assigned_same_round_references_required_before_predictions(blind_api):
    client, root, write, loads = blind_api
    write([slot(1, 1), slot(2, 1), slot(3, 2)])
    assert len(client.get(URL).json()['items']) == 2
    submit_unknown(root, 'blind-slot-001')
    assert client.get(URL + '?include_predictions=true&reference_id=blind-slot-001').status_code == 409
    progress = client.get(URL).json()['submission_progress']
    assert progress['pending_reference_ids'] == ['blind-slot-002']
    assert progress['unfinished_source_task_ids'] == ['holdout-r01']
    assert not loads
    submit_unknown(root, 'blind-slot-002')
    response = client.get(URL + '?include_predictions=true&reference_id=blind-slot-001')
    assert response.status_code == 200
    assert response.json()['predictions'] == [{'id': 'prediction-after-reference'}]
    assert not response.json()['blind']
    assert client.get('/api/maps/272-m1/rounds/2/enrichment/references?include_predictions=true').status_code == 409


def test_source_task_without_assigned_sample_cannot_unlock_via_ad_hoc_packet(blind_api):
    client, root, write, loads = blind_api
    write([])
    references.create_source({'reference_id': 'ad-hoc', 'map_id': '272-m1', 'round_num': 1, 'category': 'smoke',
        'source_version': 'local-v1', 'evidence': [{'asset_id': 'native-vod', 'video_ms': 10000, 'frame_ms': 1000/60}]}, root)
    submit_unknown(root, 'ad-hoc')
    assert client.get(URL + '?include_predictions=true').status_code == 409
    assert client.get(URL).json()['submission_progress']['unfinished_source_task_ids'] == ['holdout-r01']
    assert loads == []


def test_manifest_completed_status_is_not_a_submitted_annotation(blind_api):
    client, root, write, _ = blind_api
    fixed = slot(1, 1)
    fixed.update(status='completed', reference={'outcome': 'unknown'})
    write([fixed])
    body = client.get(URL).json()
    assert body['items'][0]['submitted'] is False
    assert client.get(URL + '?include_predictions=true').status_code == 409
    with pytest.raises(ValueError, match='assigned'):
        write([slot(1)])
        references._manifest_source('blind-slot-001', '272-m1', 1, root)


def test_manifest_slot_identity_conflicts_fail_closed(blind_api):
    client, _, write, loads = blind_api
    bad = slot(1, 2)
    bad['round_num'] = 1
    write([bad])
    assert client.get(URL + '?include_predictions=true').status_code == 422
    write([slot(1, 1), slot(1, 1)])
    assert client.get(URL).status_code == 422
    assert loads == []


def test_assigning_fixed_slots_is_append_only_concurrent_and_stays_blind(blind_api):
    client, root, write, loads = blind_api
    write([slot(1), slot(2)])
    before_manifest = references.holdout_manifest_path(root).read_bytes()
    initial = client.get(URL).json()
    change = {'operation': 'assign_reference_source', 'reference_id': 'blind-slot-001', 'source_task_id': 'holdout-r01',
              'category': 'smoke', 'expected_revision': initial['assignment_revision'], 'manifest_digest': initial['manifest_digest']}
    correction_url = URL.removesuffix('/references') + '/corrections'
    result = client.post(correction_url, json=change)
    assert result.status_code == 200, result.text
    assert result.json()['packet']['submitted'] is False
    assert references.holdout_manifest_path(root).read_bytes() == before_manifest
    assert client.post(correction_url, json=change).status_code == 409
    assert client.post(correction_url, json={**change, 'expected_revision': 1, 'category': 'wall', 'reference_id': 'blind-slot-002'}).status_code == 422
    assert client.post(correction_url, json={**change, 'expected_revision': 1, 'source_task_id': 'holdout-r02', 'reference_id': 'blind-slot-002'}).status_code == 422
    assert client.post(correction_url.replace('/rounds/1/', '/rounds/2/'), json={**change, 'expected_revision': 1, 'source_task_id': 'holdout-r02'}).status_code == 409
    submit_unknown(root, 'blind-slot-001')
    assert client.get(URL + '?include_predictions=true').status_code == 409
    result = client.post(correction_url, json={**change, 'expected_revision': 1, 'reference_id': 'blind-slot-002'})
    assert result.status_code == 200
    assert client.get(URL + '?include_predictions=true').status_code == 409
    submit_unknown(root, 'blind-slot-002')
    assert client.get(URL + '?include_predictions=true').status_code == 200
    assert len(references.assignment_state(root)['rows']) == 2
    assert references.holdout_manifest_path(root).read_bytes() == before_manifest


def test_manifest_path_matches_the_producer_export_directory(tmp_path):
    target = tmp_path / 'validation' / 'holdout-manifest.json'
    target.parent.mkdir(); target.write_text('{}', encoding='utf-8')
    assert references.holdout_manifest_path(tmp_path) == target
