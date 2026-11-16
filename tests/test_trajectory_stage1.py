import json
from pathlib import Path

import pytest

from src.vod_enrichment import trajectory_stage1 as stage1
from src.vod_enrichment import player_icon_circle_v2


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    stage0 = tmp_path / 'stage0'
    write(stage0 / 'run-manifest.json', {})
    write(stage0 / 'selection.json', {})
    write(stage0 / 'reviews.json', {'rows': {}})
    monkeypatch.setattr(player_icon_circle_v2, 'protected_input_audit', lambda root: [])
    monkeypatch.setattr(stage1, 'inference_inputs', lambda setup: {})
    snapshot = write(tmp_path / 'reference.json', {
        'quality': {'status': 'ready_for_stage1', 'stage0_complete': True},
        'manifest_sha256': stage1.pin(stage0 / 'run-manifest.json')['sha256'],
        'selection_sha256': stage1.pin(stage0 / 'selection.json')['sha256'],
        'reviews': {'rows': {}}, 'setup': {}})
    weights = tmp_path / 'model.pt'
    weights.write_bytes(b'fixture-weights')
    digest = stage1.pin(weights)['sha256']
    monkeypatch.setattr(stage1, 'EXPECTED_MODEL', digest)
    model = tmp_path / 'model'
    write(model / 'manifest.json', {'fixture': True})
    write(model / 'folds/final-all-27/candidate-model.json',
          {'weights': str(weights), 'model_sha256': digest})
    active = write(tmp_path / 'active.json', {'run': str(model), 'status': 'enabled',
                  'protocol': 'circle-center-v2', 'model_sha256': digest})
    return dict(stage0=stage0, snapshot=snapshot, backup=write(tmp_path / 'backup.json', {}),
                active=active, output=tmp_path / 'outputs')


def test_protected_review_failure_is_persisted(inputs, monkeypatch):
    monkeypatch.setattr(player_icon_circle_v2, '_final_candidate',
                        lambda *args: pytest.fail('candidate check must follow provenance'))
    calls = []
    def fail(root, *, purpose):
        assert purpose == 'inference'
        calls.append(root)
        raise ValueError('Protected input changed: source_batch_reviews')
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', fail)
    result = stage1.prepare(**inputs)
    assert len(calls) == 1
    assert result['status'] == 'blocked'
    assert result['errors'] == ['Protected input changed: source_batch_reviews']
    assert not result['model_runs_performed']
    saved = stage1.read(result['evidence_path'])
    assert saved['errors'] == result['errors']
    assert not saved['stage1_complete']


def test_weight_mismatch_stops_before_prepared_validation(inputs, monkeypatch):
    called = []
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', lambda root: called.append(root))
    pointer = stage1.read(inputs['active'])
    pointer['model_sha256'] = '0' * 64
    write(inputs['active'], pointer)
    result = stage1.prepare(**inputs)
    assert result['status'] == 'blocked'
    assert 'mismatch' in result['errors'][0]
    assert called == []


def test_success_is_preflight_only(inputs, monkeypatch):
    calls = []
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', lambda root, *, purpose: calls.append(('verify', root)))
    def candidate_check(root, manifest):
        assert calls == [('verify', root)]
        assert manifest == {'fixture': True}
        calls.append(('candidate', root))
    monkeypatch.setattr(player_icon_circle_v2, '_final_candidate', candidate_check)
    result = stage1.prepare(**inputs)
    assert [name for name, _ in calls] == ['verify', 'candidate']
    assert result['status'] == 'preflight_passed_pipeline_unimplemented'
    assert not result['stage1_complete']
    assert not result['model_runs_performed']
    assert result['evaluation_exposure'] == {
        'planned_rounds': [2, 13, 17], 'inference_performed': False,
        'evaluation_performed': False,
        'r13_historical_holdout': 'retired_for_future_development_diagnostics'}


def test_final_candidate_failure_blocks_after_provenance(inputs, monkeypatch):
    calls = []
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', lambda root, *, purpose: calls.append('verify'))
    def fail(root, manifest):
        assert calls == ['verify']
        raise ValueError('Final candidate fold mismatch')
    monkeypatch.setattr(player_icon_circle_v2, '_final_candidate', fail)
    result = stage1.prepare(**inputs)
    assert result['status'] == 'blocked'
    assert result['errors'] == ['Final candidate fold mismatch']


def test_manifest_drift_blocks(inputs, monkeypatch):
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', lambda root: pytest.fail('must not reach model'))
    write(inputs['stage0'] / 'run-manifest.json', {'changed': True})
    assert stage1.prepare(**inputs)['status'] == 'blocked'


def test_cli_failure_exit(inputs, monkeypatch, capsys):
    def fail(root, *, purpose):
        raise ValueError('Protected input changed: source_batch_reviews')
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', fail)
    argv = ['prepare']
    for key, value in inputs.items():
        argv.extend(['--' + key, str(value)])
    assert stage1.main(argv) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'blocked'


def test_semantic_review_drift_blocks_before_inference(inputs, monkeypatch):
    write(inputs['stage0'] / 'reviews.json', {'rows': {'changed': {}}})
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared',
                        lambda *a, **k: pytest.fail('must not infer with changed reference'))
    result = stage1.prepare(**inputs)
    assert result['status'] == 'blocked'
    assert 'semantically' in result['errors'][0]


def test_evaluation_rejects_unfrozen_predictions(tmp_path):
    assert stage1.main(['evaluate', '--run', str(tmp_path)]) == 2


def test_run_resumes_receipted_evidence_and_rejects_drift(tmp_path, monkeypatch, capsys):
    import sys
    import types
    from src.vod_enrichment import trajectory_stage1_video as video
    from src.vod_enrichment import trajectory_stage1_outputs as outputs
    media = tmp_path / 'video.mp4'
    media.write_bytes(b'video')
    digest = stage1.pin(media)['sha256']
    candidate = write(tmp_path / 'candidate.json', {})
    root = tmp_path / 'stage0'
    write(root / 'run-manifest.json', {'sources': [{'map_id': 'map', 'media_sha256': digest}]})
    write(root / 'selection.json', {'rows': []})
    pre = dict(errors=[], stage0=str(root), provenance={
        'snapshot': {'path': 'unused'}, 'backup': {'path': 'unused'},
        'active': {'path': 'unused'}, 'weights': {'sha256': 'weights'},
        'candidate': {'path': str(candidate)}},
        inference_inputs={'map': {'rounds': [{'round_uid': 'r2', 'round_num': 2}]}})
    preflight = write(tmp_path / 'preflight.json', pre)
    layout = write(tmp_path / 'layout.json', {})
    config = write(tmp_path / 'config.json', {'sources': {'map': {
        'media_path': str(media), 'media_sha256': digest, 'registration': {}}},
        'hud_options': {'layout': str(layout)}})
    monkeypatch.setattr(stage1, 'prepare', lambda **kw: pre)
    monkeypatch.setattr(stage1, 'verify_inference_preflight', lambda pre: None)
    monkeypatch.setattr(stage1, 'assisted_inputs', lambda inp: [])
    expected = {f'map:r2:{m}': {'asset_id': 'asset', 'round_uid': 'r2', 'mode': m}
                for m in ('video_only', 'rib_assisted')}
    pre['selection_metadata'] = {'challenges': [], 'frames': []}
    write(preflight, pre)
    monkeypatch.setattr(stage1, 'execution_contract', lambda *a: (expected, {('map', 'r2'): []}))
    monkeypatch.setattr(stage1, 'runtime_identity', lambda options: {'fixture': True})
    calls = []
    def run_round(inp, media, candidate, folder, **kw):
        calls.append(kw['round_uid'])
        write(folder / 'video-evidence.json', {'observations': []})
        return {'observations': []}
    monkeypatch.setattr(video, 'run_round', run_round)
    adapter = types.ModuleType('src.vod_enrichment.trajectory_stage1_adapter')
    def bundle(mode):
        return {'mode': mode, 'rounds': {'r2': {'asset_id': 'asset'}}, 'states': [{}]}
    adapter.video_bundle = lambda *a: bundle('video_only')
    adapter.assisted_bundle = lambda *a: bundle('rib_assisted')
    adapter.diagnostics_bundle = lambda *a: []
    adapter.assisted_provenance = lambda *a: []
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setattr(outputs, 'check', lambda b: {'errors': [], 'status': 'passed'})
    monkeypatch.setattr(outputs, 'report', lambda b: {'stage1_complete': False})
    monkeypatch.setattr(outputs, 'review', lambda *a, **kw: None)
    kwargs = dict(preflight=preflight, config=config, output=tmp_path / 'out')
    first = stage1.run(**kwargs)
    second = stage1.run(**kwargs)
    progress = capsys.readouterr()
    assert progress.out == ''
    assert '"cache_hit": false' in progress.err and '"cache_hit": true' in progress.err
    assert '"runtime_seconds":' in progress.err
    assert calls == ['r2']
    assert first == second
    assert len(stage1.read(Path(first['run']) / 'predictions.json')) == 2
    evidence = next(Path(first['run']).rglob('video-evidence.json'))
    write(evidence, {'changed': True})
    with pytest.raises(ValueError, match='Resume evidence drift'):
        stage1.run(**kwargs)


def test_inference_preserves_manual_pause_and_strips_life():
    raw = {'schema_version': 'trajectory-input-3', 'asset_id': 'asset',
           'map_uid': 'map', 'map_name': 'split', 'rounds': [{
               'round_uid': 'r2', 'round_num': 2, 'video_start_ms': 0,
               'video_end_ms': 1000, 'verified': True,
               'reviewer': 'human', 'reviewer_type': 'human',
               'evidence': [{'asset_id': 'asset', 'video_ms': 0, 'frame_ms': 20}],
               'spans': [dict(video_start_ms=a, video_end_ms=b, kind=k, source='manual_video')
                         for a, b, k in [(0, 400, 'live'), (400, 600, 'pause'), (600, 1000, 'live')]],
               'life_changes': [{'manual': 'must disappear'}],
               'ledger': [{'manual': 'must disappear'}]}]}
    result = stage1.inference_inputs({'inputs': {'map': raw}})['map']
    assert result['input_profile'] == 'manual_video'
    assert [s['kind'] for s in result['rounds'][0]['spans']] == ['live', 'pause', 'live']
    assert all(s['source'] == 'manual_video' for s in result['rounds'][0]['spans'])
    assert not result['rounds'][0]['life_changes']
    assert not result['rounds'][0]['ledger']
    assert raw['rounds'][0]['life_changes']


def test_python_identity_uses_metadata_only():
    import sys
    result = stage1.python_identity(sys.executable)
    assert result['binary']['sha256'] == stage1.pin(sys.executable)['sha256']
    assert result['environment']['version'] == sys.version
    assert any(name.lower() == 'pytest' for name, version in result['environment']['packages'])


def test_inference_guard_never_parses_reference_or_reviews(inputs, monkeypatch):
    monkeypatch.setattr(player_icon_circle_v2, 'verify_prepared', lambda *a, **kw: True)
    monkeypatch.setattr(player_icon_circle_v2, '_final_candidate', lambda *a: {})
    pre = stage1.prepare(**inputs)
    assert not pre['errors']
    forbidden = {Path(pre['provenance'][key]['path']) for key in ('snapshot', 'reviews', 'backup')}
    original = stage1.read
    def guarded(path):
        assert Path(path) not in forbidden, 'inference parsed reference material'
        return original(path)
    monkeypatch.setattr(stage1, 'read', guarded)
    monkeypatch.setattr(stage1, 'prepare', lambda **kw: pytest.fail('run must not call prepare'))
    stage1.verify_inference_preflight(pre)
    write(inputs['stage0'] / 'reviews.json', {'changed': True})
    with pytest.raises(ValueError, match='Pinned input changed'):
        stage1.verify_inference_preflight(pre)


def test_nearby_diagnostic_is_explicit_missing():
    binding = {'mode': 'video_only', 'asset_id': 'a', 'round_uid': 'r'}
    row = {'requested_video_ms': 100, 'actual_video_ms': 100.1,
           'observation': {'video_ms': 100.1, 'asset_id': 'a', 'round_uid': 'r'}}
    records, filtered = stage1.diagnostic_receipt({'diagnostics': [row]}, [100, 200], binding)
    assert [r['status'] for r in records] == ['missing', 'missing']
    assert filtered['diagnostics'] == []
    with pytest.raises(ValueError, match='Duplicate'):
        stage1.diagnostic_receipt({'diagnostics': [row, row]}, [100], binding)


def contract_fixture():
    inputs, sources, frames = {}, {}, []
    for key in sorted(stage1.EXPECTED_SOURCES):
        asset = 'asset-' + key
        inputs[key] = {'asset_id': asset, 'rounds': [
            {'round_uid': f'{key}-r{n}', 'round_num': n, 'video_start_ms': 0, 'video_end_ms': 100}
            for n in sorted(stage1.EXPECTED_ROUNDS)]}
        sources[key] = {'diagnostic_pts': {'2': list(range(50)), '13': [], '17': []}}
        frames.extend({'map_id': key, 'asset_id': asset, 'round_num': 2, 'video_ms': t} for t in range(50))
    return {'inference_inputs': inputs, 'selection_metadata': {'frames': frames}}, {'sources': sources}


def test_contract_requires_all_sources_rounds_and_100_selection_pts():
    pre, cfg = contract_fixture()
    expected, requests = stage1.execution_contract(pre, cfg, 'both')
    assert len(expected) == 12
    assert sum(map(len, requests.values())) == 100
    cfg['sources']['270-m1']['diagnostic_pts']['2'][0] = .1
    with pytest.raises(ValueError, match='Diagnostic requests differ'):
        stage1.execution_contract(pre, cfg, 'both')
    pre, cfg = contract_fixture()
    del cfg['sources']['274-m2']
    with pytest.raises(ValueError, match='two Stage 1 sources'):
        stage1.execution_contract(pre, cfg, 'both')


def test_pair_check_rejects_missing_round_wrong_asset_and_empty_states():
    expected = {'key': {'asset_id': 'a', 'round_uid': 'r', 'mode': 'video_only'}}
    with pytest.raises(ValueError, match='Missing or extra'):
        stage1.check_pairs({}, expected)
    for asset, states in [('wrong', [{}]), ('a', [])]:
        with pytest.raises(ValueError, match='binding mismatch or empty'):
            stage1.check_pairs({'key': {'mode': 'video_only', 'rounds': {'r': {'asset_id': asset}},
                                      'states': states}}, expected)


def test_auxiliary_pin_rejects_replay_or_alignment_drift(tmp_path):
    for name in ('replay.json', 'alignment.json'):
        path = write(tmp_path / name, {'original': True})
        receipt = stage1.pin(path)
        write(path, {'changed': True})
        with pytest.raises(ValueError, match='Pinned input changed'):
            stage1.verify_pin(receipt)


def test_runtime_identity_pins_worker_home_ocr_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(stage1, 'python_identity', lambda executable: {
        'binary': {'path': str(executable)}, 'environment': {'home': str(tmp_path)}})
    for model in ('PP-OCRv5_mobile_det', 'en_PP-OCRv5_mobile_rec'):
        root = tmp_path / '.paddlex/official_models' / model
        write(root / 'inference.json', {'config': True})
        (root / 'inference.pdiparams').write_bytes(b'weights-v1')
    options = {'ocr': True, 'python_executable': 'worker-python'}
    before = stage1.runtime_identity(options)
    weight = tmp_path / '.paddlex/official_models/en_PP-OCRv5_mobile_rec/inference.pdiparams'
    weight.write_bytes(b'weights-v2')
    assert before != stage1.runtime_identity(options)
    assert before['ocr_models']['en_PP-OCRv5_mobile_rec']['path'] == str(weight.parent)
    weight.unlink()
    with pytest.raises(ValueError, match='Cached OCR weights missing'):
        stage1.runtime_identity(options)
    assert 'ocr_models' not in stage1.runtime_identity({'ocr': False})


def test_diagnostic_coverage_requires_each_mode_and_explicit_missing():
    pre, cfg = contract_fixture()
    expected, requests = stage1.execution_contract(pre, cfg, 'both')
    records = []
    for binding in expected.values():
        for pts in requests[(binding['source'], binding['round_uid'])]:
            records.append({**binding, 'requested_video_ms': pts, 'status': 'missing'})
    stage1.check_diagnostic_coverage(records, {}, expected, pre['selection_metadata']['frames'])
    assert len(records) == 200
    with pytest.raises(ValueError, match='coverage mismatch'):
        stage1.check_diagnostic_coverage(records[:-1], {}, expected, pre['selection_metadata']['frames'])
    records[0]['status'] = 'exact'
    with pytest.raises(ValueError, match='disagrees'):
        stage1.check_diagnostic_coverage(records, {}, expected, pre['selection_metadata']['frames'])
