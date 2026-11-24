"""Stage 1 orchestration with provenance gates and frozen prediction receipts.

No training, fallback, or protected-input rebaselining is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import copy
import subprocess
import sys
import time
import shutil
from pathlib import Path

from .media_digest import media_sha256
from . import store

DEFAULT_ACTIVE = store.ROOT / 'yolo/player-icons-finetune/active.json'
DEFAULT_OUTPUT = store.ROOT / 'trajectory/stage1'
EXPECTED_MODEL = '3037c8a71bc37c5eaa1262e8c9f08c43abf69df17b7dd99cf77a0d92685cd4e5'
EXPECTED_SOURCES = {'270-m1', '274-m2'}
EXPECTED_ROUNDS = {2, 13, 17}
EXPECTED_DIAGNOSTICS = 100
DERIVED_MODULES = {'trajectory_stage1.py', 'trajectory_stage1_adapter.py', 'trajectory_stage1_outputs.py'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def pin(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def inference_inputs(setup):
    """Allowlist video inputs; human life/view annotations never enter inference."""
    from .trajectory_schema import VideoInput
    result = {}
    for key, raw in setup['inputs'].items():
        inp = {k: copy.deepcopy(raw[k]) for k in (
            'schema_version', 'asset_id', 'map_uid', 'map_name', 'roster',
            'roster_verified', 'roster_evidence', 'roster_reviewer',
            'roster_prefill', 'roster_confirmation') if k in raw}
        inp.update(mode='video_only', input_profile='manual_video', rounds=[])
        for rnd in raw['rounds']:
            start, end = rnd['video_start_ms'], rnd['video_end_ms']
            spans = copy.deepcopy(rnd['spans'])
            if rnd.get('verified'):
                for span in spans:
                    span['source'] = 'manual_video'
            inp['rounds'].append(dict(round_uid=rnd['round_uid'], round_num=rnd['round_num'],
                video_start_ms=start, video_end_ms=end,
                spans=spans, verified=rnd.get('verified', False),
                **{k: copy.deepcopy(rnd[k]) for k in ('reviewer', 'reviewer_type', 'evidence') if k in rnd}))
        result[key] = VideoInput.model_validate(inp).model_dump(mode='json')
    return result


def code_identity():
    root = Path(__file__).parent
    paths = set(root.glob('trajectory_stage1*.py')) | set(root.glob('hud*.py'))
    paths |= {root / name for name in ('trajectory_schema.py', 'schema.py', 'alignment.py',
                                      'media.py', 'smoke_layout.py', 'store.py',
                                      'recognition_data.py', 'recognition_crops.py', 'team_binding.py')}
    return {p.name: pin(p)['sha256'] for p in sorted(paths)}


def python_identity(executable):
    """Inspect package metadata without importing torch, Paddle or initializing CUDA."""
    executable = Path(executable).resolve()
    script = (
        'import importlib.metadata as m,json,sys,pathlib; '
        'print(json.dumps(dict(version=sys.version, executable=sys.executable, '
        'home=str(pathlib.Path.home()), '
        'packages=sorted((d.metadata.get("Name", ""),d.version) for d in m.distributions()))))')
    result = subprocess.run([str(executable), '-c', script], check=True,
        capture_output=True, text=True, encoding='utf-8', timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
    return {'binary': pin(executable), 'environment': json.loads(result.stdout)}


def runtime_identity(hud_options):
    result = {'inference_python': python_identity(sys.executable)}
    if hud_options.get('python_executable'):
        result['hud_python'] = python_identity(hud_options['python_executable'])
    if hud_options.get('dependency'):
        root = Path(hud_options['dependency']).resolve()
        if not root.is_dir():
            raise ValueError('HUD dependency directory missing')
        result['hud_dependency'] = {'path': str(root), 'files': {
            p.relative_to(root).as_posix(): pin(p)['sha256'] for p in sorted(root.rglob('*'))
            if p.is_file() and not any(part in ('.git', '__pycache__') for part in p.relative_to(root).parts)
            and p.suffix != '.pyc'}}
    if hud_options.get('ocr', True):
        worker = result.get('hud_python', result['inference_python'])
        cache = Path(worker['environment']['home']) / '.paddlex/official_models'
        result['ocr_models'] = {}
        for name in ('PP-OCRv5_mobile_det', 'en_PP-OCRv5_mobile_rec'):
            root = cache / name
            files = {p.relative_to(root).as_posix(): pin(p)['sha256'] for p in sorted(root.rglob('*'))
                     if p.is_file() and p.suffix.lower() in ('.json', '.yml', '.yaml', '.pdiparams')}
            if not files or not any(Path(p).suffix.lower() == '.pdiparams' for p in files):
                raise ValueError(f'Cached OCR weights missing: {root}')
            result['ocr_models'][name] = {'path': str(root), 'files': files}
    return result


def immutable(path, value):
    path = Path(path)
    if path.exists() and read(path) != value:
        raise ValueError(f'Refusing to replace frozen artifact: {path}')
    if not path.exists():
        store.atomic_json(path, value)


def reusable_evidence(producer, consumer_identity, inputs):
    """Bounded raw-cache import. No training, label reads, inference or producer writes."""
    root = Path(producer).resolve()
    identity_pin = pin(root / 'identity.json')
    identity = read(identity_pin['path'])
    if identity.get('reuse_evidence'):
        raise ValueError('Evidence reuse chains are not permitted')
    for key in ('config', 'config_file', 'device', 'model', 'runtime', 'preflight',
                'mode', 'prototype_files', 'hud_layout', 'auxiliary', 'expected_pairs'):
        if identity.get(key) != consumer_identity.get(key):
            raise ValueError(f'Producer identity mismatch: {key}')
    def raw_code(value):
        return {k: v for k, v in value['code'].items() if k not in DERIVED_MODULES}
    if raw_code(identity) != raw_code(consumer_identity):
        raise ValueError('Producer video/worker/HUD/media/schema code mismatch')
    frozen_path = root / 'frozen-predictions.json'
    frozen = read(frozen_path) if frozen_path.exists() else None
    if frozen is not None and frozen.get('identity') != identity_pin:
        raise ValueError('Producer frozen identity mismatch')
    for record in identity['auxiliary'] + identity['prototype_files'] + [
            identity['config_file'], identity['hud_layout'], identity['preflight'], identity['model']]:
        verify_pin(record)
    rounds, artifacts = {}, [identity_pin]
    if frozen is not None:
        artifacts.append(pin(frozen_path))
    for key, inp in inputs.items():
        for rnd in inp['rounds']:
            rid = rnd['round_uid']
            folder = root / key / rid
            if not (folder / 'receipt.json').is_file():
                raise ValueError('Producer not fully ready: missing round receipt')
            receipt_pin = pin(folder / 'receipt.json')
            receipt = read(receipt_pin['path'])
            evidence_pin = pin(folder / 'video-evidence.json')
            if receipt.get('evidence') != evidence_pin:
                raise ValueError('Producer evidence hash drift')
            if frozen is not None and any(p not in frozen.get('artifacts', []) for p in (receipt_pin, evidence_pin)):
                raise ValueError('Producer raw artifacts absent from frozen receipt')
            evidence = read(evidence_pin['path'])
            if (evidence.get('asset_id') != inp['asset_id'] or evidence.get('round_uid') != rid
                    or not evidence.get('observations')):
                raise ValueError('Producer raw round binding mismatch or empty evidence')
            prototype_pins = []
            for entry in evidence.get('identity_prototypes', []):
                proof = entry.get('evidence', {})
                if isinstance(proof, dict) and proof.get('image_path'):
                    record = {'path': str(Path(proof['image_path']).resolve()), 'sha256': proof['image_sha256']}
                    verify_pin(record)
                    prototype_pins.append(record)
            rounds[(key, rid)] = {'evidence': evidence_pin, 'receipt': receipt_pin,
                                  'prototypes': prototype_pins}
            artifacts.extend([receipt_pin, evidence_pin, *prototype_pins])
    # Require ALL source rounds before importing even the first one.
    verify_pin(identity_pin)
    return {'identity': identity_pin, 'identity_digest': store.digest(identity),
            'readiness': 'frozen' if frozen else 'all_raw_round_receipts_ready',
            'artifacts': artifacts}, rounds


def verify_pin(record):
    if pin(record['path']) != record:
        raise ValueError(f"Pinned input changed: {record['path']}")


def verify_inference_preflight(pre):
    """Hash reference/reviews as opaque bytes; never parse their labels in run."""
    from .player_icon_circle_v2 import verify_prepared, _final_candidate
    if not {'snapshot', 'reviews', 'selection', 'stage0_manifest', 'active', 'candidate', 'weights', 'backup'} <= set(pre['provenance']):
        raise ValueError('Preflight lacks raw input pins; prepare again')
    for record in pre['provenance'].values():
        verify_pin(record)
    pointer = read(pre['provenance']['active']['path'])
    candidate = read(pre['provenance']['candidate']['path'])
    if (pointer.get('status') != 'enabled' or pointer.get('protocol') != 'circle-center-v2'
            or not (pointer.get('model_sha256') == candidate.get('model_sha256')
                    == pre['provenance']['weights']['sha256'] == EXPECTED_MODEL)
            or pin(candidate['weights']) != pre['provenance']['weights']):
        raise ValueError('Model provenance changed')
    root = Path(pointer['run'])
    verify_prepared(root, purpose='inference')
    _final_candidate(root, read(root / 'manifest.json'))


def assisted_inputs(inputs):
    """Resolve exactly the catalog paths the assisted adapter reads; lazy RIB access."""
    from .discovery import read_catalog
    repo = Path(__file__).resolve().parents[2]
    catalog = {row['map_id']: row for row in read_catalog(repo)}
    base = (repo / 'exports/vct_2026').resolve()
    files = [pin(base / 'catalog.jsonl')]
    for key in inputs:
        path = (base / catalog[key]['rel_path']).resolve()
        if not path.is_relative_to(base):
            raise ValueError('Replay escapes dataset')
        files.extend([pin(path), pin(store.ROOT / 'configs' / (key + '.json'))])
    return files


def execution_contract(pre, cfg, mode):
    inputs = pre['inference_inputs']
    if set(inputs) != EXPECTED_SOURCES or set(cfg['sources']) != EXPECTED_SOURCES:
        raise ValueError('Expected exactly the two Stage 1 sources')
    modes = ['video_only', 'rib_assisted'] if mode == 'both' else [mode]
    pairs, requests = {}, {}
    frames = pre['selection_metadata']['frames']
    if len(frames) != EXPECTED_DIAGNOSTICS or len({(f['asset_id'], f['video_ms']) for f in frames}) != len(frames):
        raise ValueError('Expected 100 unique selection diagnostic PTS')
    for key, inp in inputs.items():
        if set(cfg['sources'][key].get('diagnostic_pts', {})) != {str(n) for n in EXPECTED_ROUNDS}:
            raise ValueError('Unexpected diagnostic round keys')
        if {r['round_num'] for r in inp['rounds']} != EXPECTED_ROUNDS or len(inp['rounds']) != len(EXPECTED_ROUNDS):
            raise ValueError('Expected R2/R13/R17 exactly once per source')
        for rnd in inp['rounds']:
            pts = sorted(f['video_ms'] for f in frames if f['map_id'] == key and f['asset_id'] == inp['asset_id'] and f['round_num'] == rnd['round_num'])
            configured = cfg['sources'][key].get('diagnostic_pts', {}).get(str(rnd['round_num']), [])
            if sorted(configured) != pts or any(not rnd['video_start_ms'] <= t < rnd['video_end_ms'] for t in pts):
                raise ValueError('Diagnostic requests differ from frozen selection metadata')
            requests[(key, rnd['round_uid'])] = pts
            for selected in modes:
                pairs[f"{key}:{rnd['round_uid']}:{selected}"] = {
                    'source': key, 'round_num': rnd['round_num'],
                    'asset_id': inp['asset_id'], 'round_uid': rnd['round_uid'], 'mode': selected}
    if sum(map(len, requests.values())) != len(frames):
        raise ValueError('Unbound diagnostic selection frame')
    return pairs, requests


def check_pairs(bundles, expected):
    if set(bundles) != set(expected):
        raise ValueError('Missing or extra mode/source/round pairs')
    for key, binding in expected.items():
        bundle = bundles[key]
        ctx = bundle.get('rounds', {}).get(binding['round_uid'])
        if (bundle.get('mode') != binding['mode'] or ctx is None
                or set(bundle['rounds']) != {binding['round_uid']}
                or ctx.get('asset_id') != binding['asset_id'] or not bundle.get('states')):
            raise ValueError('Mode/source/round binding mismatch or empty round')


def diagnostic_receipt(evidence, requested, binding):
    rows = evidence.get('diagnostics', [])
    indexed = {r['requested_video_ms']: r for r in rows}
    if len(indexed) != len(rows) or set(indexed) - set(requested):
        raise ValueError('Duplicate or unexpected diagnostic response')
    receipts, exact = [], []
    for pts in requested:
        row = indexed.get(pts, {})
        obs = row.get('observation')
        valid = (row.get('actual_video_ms') == pts and obs is not None
                 and obs.get('video_ms') == pts and obs.get('asset_id') == binding['asset_id']
                 and obs.get('round_uid') == binding['round_uid'])
        receipts.append({**binding, 'requested_video_ms': pts, 'status': 'exact' if valid else 'missing',
                         'actual_video_ms': row.get('actual_video_ms'),
                         'reason': None if valid else row.get('missing_reason', 'exact_pts_unavailable')})
        if valid:
            exact.append(row)
    return receipts, dict(evidence, diagnostics=exact)


def check_diagnostic_coverage(records, bundles, expected, frames):
    modes = {b['mode'] for b in expected.values()}
    wanted = {(m, f['asset_id'], b['round_uid'], f['video_ms'])
              for f in frames for b in expected.values() for m in [b['mode']]
              if b['asset_id'] == f['asset_id'] and b['source'] == f['map_id'] and b['round_num'] == f['round_num']}
    # Bind using saved request records, with explicit source/round identities.
    keys = [(r['mode'], r['asset_id'], r['round_uid'], r['requested_video_ms']) for r in records]
    allowed = {(b['mode'], b['asset_id'], b['round_uid']) for b in expected.values()}
    frame_keys = {(f['asset_id'], f['video_ms']) for f in frames}
    if (len(keys) != len(frames) * len(modes) or len(set(keys)) != len(keys)
            or any(k[:3] not in allowed or (k[1], k[3]) not in frame_keys for k in keys)):
        raise ValueError('Diagnostic mode/source/round request coverage mismatch')
    if wanted and set(keys) != wanted:
        raise ValueError('Diagnostic round binding mismatch')
    states = {}
    for bundle in bundles.values():
        for state in bundle.get('states', []):
            ctx = bundle['rounds'][state['round_uid']]
            k = (bundle['mode'], ctx['asset_id'], state['round_uid'], state['video_ms'])
            states[k] = states.get(k, 0) + 1
    if set(states) - set(keys) or any(n != 1 for n in states.values()):
        raise ValueError('Unexpected or duplicate exact diagnostic state')
    for record, key in zip(records, keys):
        if record['status'] not in ('exact', 'missing') or ((record['status'] == 'exact') != (key in states)):
            raise ValueError('Diagnostic receipt disagrees with frozen states')


def validate_frozen(root):
    """Verify every pinned artifact and auxiliary before check/report/evaluate."""
    root = Path(root)
    frozen = read(root / 'frozen-predictions.json')
    for key in ('predictions', 'identity', 'diagnostics', 'completeness'):
        verify_pin(frozen[key])
    for record in frozen['artifacts']:
        verify_pin(record)
    identity = read(root / 'identity.json')
    verify_pin(identity['config_file'])
    verify_pin(identity['preflight'])
    for record in identity['auxiliary'] + identity['prototype_files'] + [identity['hud_layout']]:
        verify_pin(record)
    if identity['code'] != code_identity() or identity['runtime'] != runtime_identity(identity['config']['hud_options']):
        raise ValueError('Run code or runtime environment changed')
    pre = read(identity['preflight']['path'])
    verify_inference_preflight(pre)
    for source in identity['config']['sources'].values():
        if media_sha256(source['media_path']) != source['media_sha256']:
            raise ValueError('Frozen media changed')
    bundles = read(root / 'predictions.json')
    check_pairs(bundles, identity['expected_pairs'])
    completeness = read(root / 'completeness.json')
    modes = {b['mode'] for b in identity['expected_pairs'].values()}
    if (completeness['expected_pairs'] != identity['expected_pairs']
            or len(completeness['diagnostics']) != EXPECTED_DIAGNOSTICS * len(modes)):
        raise ValueError('Incomplete diagnostic receipt coverage')
    if completeness['missing_diagnostics'] != sum(r['status'] == 'missing' for r in completeness['diagnostics']):
        raise ValueError('Diagnostic missing count mismatch')
    check_diagnostic_coverage(completeness['diagnostics'], read(root / 'diagnostic-predictions.json'),
                              identity['expected_pairs'], pre['selection_metadata']['frames'])
    return frozen, identity, completeness, bundles


def prepare(*, stage0, snapshot, backup, active=DEFAULT_ACTIVE, output=DEFAULT_OUTPUT):
    """Persist success/failure of existing preparation validation; never infer."""
    from .player_icon_circle_v2 import verify_prepared, _final_candidate

    result = {'version': 'trajectory-stage1-preflight-1', 'status': 'blocked',
              'stage1_complete': False, 'model_runs_performed': False,
              'training_performed': False, 'errors': [],
              'evaluation_exposure': {
                  'planned_rounds': [2, 13, 17],
                  'inference_performed': False, 'evaluation_performed': False,
                  'r13_historical_holdout': 'retired_for_future_development_diagnostics'},
              'implemented_scope': 'CLI orchestration available; execution requires video and states adapters',
              'provenance': {}}
    try:
        stage0 = Path(stage0).resolve()
        reference = read(snapshot)
        result['provenance'] = {k: pin(v) for k, v in
                                [('snapshot', snapshot), ('backup', backup), ('active', active)]}
        if reference['quality'].get('status') != 'ready_for_stage1' or not reference['quality'].get('stage0_complete'):
            raise ValueError('Frozen Stage 0 is not ready_for_stage1')
        if pin(stage0 / 'run-manifest.json')['sha256'] != reference['manifest_sha256']:
            raise ValueError('Stage 0 manifest differs from frozen reference')
        if pin(stage0 / 'selection.json')['sha256'] != reference['selection_sha256']:
            raise ValueError('Stage 0 selection differs from frozen reference')
        pointer = read(active)
        if pointer.get('status') != 'enabled' or pointer.get('protocol') != 'circle-center-v2':
            raise ValueError('Expected enabled circle-center-v2 model')
        model_root = Path(pointer['run'])
        candidate_path = model_root / 'folds/final-all-27/candidate-model.json'
        candidate = read(candidate_path)
        result['provenance']['candidate'] = pin(candidate_path)
        weights = pin(candidate['weights'])
        result['provenance']['weights'] = weights
        if not (weights['sha256'] == pointer.get('model_sha256') == candidate.get('model_sha256') == EXPECTED_MODEL):
            raise ValueError('Model SHA256 mismatch; fallback forbidden')
        # This verifies protected labels/reviews as well as the weight identity.
        # Matching weights alone are insufficient authorization for inference.
        from .player_icon_circle_v2 import protected_input_audit
        result['protected_input_audit'] = protected_input_audit(model_root)
        result['historical_review_limitation'] = (
            'Exact historical reviews unavailable; full historical delta unavailable. '
            'Current history records the 274 import.')
        current_reviews = read(stage0 / 'reviews.json')
        if current_reviews != reference['reviews']:
            raise ValueError('Stage 0 reviews differ semantically from frozen reference')
        result['provenance']['reviews'] = pin(stage0 / 'reviews.json')
        result['reviews_semantic_digest'] = store.digest(current_reviews)
        verify_prepared(model_root, purpose='inference')
        _final_candidate(model_root, read(model_root / 'manifest.json'))
        result['stage0'] = str(stage0)
        result['inference_inputs'] = inference_inputs(reference['setup'])
        result['provenance']['stage0_manifest'] = pin(stage0 / 'run-manifest.json')
        result['provenance']['selection'] = pin(stage0 / 'selection.json')
        selection = read(stage0 / 'selection.json')
        result['selection_metadata'] = {
            'frames': [{k: row[k] for k in ('id', 'map_id', 'asset_id', 'round_num', 'video_ms')}
                       for row in selection.get('rows', []) if row.get('kind') == 'frame'],
            'challenges': [{k: row[k] for k in ('id', 'map_id', 'asset_id', 'round_num', 'start_ms',
                            'end_ms', 'video_start_ms', 'video_end_ms') if k in row}
                           for row in selection.get('rows', []) if row.get('kind') == 'clip']}
        result['status'] = 'preflight_passed_pipeline_unimplemented'
    except (ValueError, OSError, KeyError) as exc:
        result['errors'].append(str(exc))
    root = Path(output) / 'preflight' / store.digest(result)
    store.atomic_json(root / 'preflight.json', result)
    return {**result, 'evidence_path': str(root / 'preflight.json')}


def run(*, preflight, config, mode='both', output=DEFAULT_OUTPUT, device='cpu', reuse_evidence=None):
    """Resume only exact configuration/code/model/input identities; freeze before scoring."""
    from . import trajectory_stage1_outputs as outputs
    pre = read(preflight)
    if pre['errors'] or not pre.get('inference_inputs'):
        raise ValueError('Successful inference preflight required')
    verify_inference_preflight(pre)
    cfg = read(config)
    expected, requests = execution_contract(pre, cfg, mode)
    # External configuration cannot substitute different media for the frozen source.
    stage0_manifest = read(Path(pre['stage0']) / 'run-manifest.json')
    for source in stage0_manifest['sources']:
        configured = cfg['sources'][source['map_id']]
        if configured['media_sha256'] != source['media_sha256']:
            raise ValueError('Configured media differs from frozen Stage 0 source')
    identity = dict(config=cfg, code=code_identity(), model=pre['provenance']['weights'],
                    preflight=pin(preflight), mode=mode, device=device)
    identity['config_file'] = pin(config)
    identity['prototype_files'] = [pin(entry['image_path'])
        for source in cfg['sources'].values() for entry in source.get('prototypes', [])]
    for record in cfg.get('experiment_reports',{}).values():
        verify_pin(record)
        identity['prototype_files'].append(record)
    for source in cfg['sources'].values():
        agent = source.get('agent_identity')
        if agent:
            if agent['method']=='template':
                identity['prototype_files'].append(pin(agent['manifest']))
                identity['prototype_files'].extend(pin(r['image_path']) for r in read(agent['manifest'])['samples'])
            elif agent['method']=='resnet18':
                identity['prototype_files'].extend(pin(Path(agent['candidate'])/name) for name in ('candidate.json','last.pt'))
            else:
                raise ValueError('Unknown independent agent identity method')
    identity['hud_layout'] = pin(cfg['hud_options']['layout'])
    if cfg.get('life_options'):
        folder = Path(cfg['life_options']['candidate'])
        identity['prototype_files'].extend(pin(folder/name) for name in ('candidate.json', 'best.pt'))
    identity['runtime'] = runtime_identity(cfg['hud_options'])
    identity['auxiliary'] = assisted_inputs(pre['inference_inputs']) if mode in ('both', 'rib_assisted') else []
    identity['expected_pairs'] = expected
    imported_rounds = {}
    if reuse_evidence is not None:
        lineage, imported_rounds = reusable_evidence(reuse_evidence, identity, pre['inference_inputs'])
        identity['reuse_evidence'] = lineage
    root = Path(output) / 'runs' / store.digest(identity)
    immutable(root / 'identity.json', identity)
    candidate = read(pre['provenance']['candidate']['path'])
    # Adapters consume only sanitized inputs and machine evidence.
    from .trajectory_stage1_adapter import video_bundle, diagnostics_bundle
    if mode in ('both', 'rib_assisted'):
        from .trajectory_stage1_adapter import assisted_bundle, assisted_provenance
    bundles, sources, diagnostic_bundles = {}, {}, {}
    diagnostic_records, artifacts = [], list(identity.get('reuse_evidence', {}).get('artifacts', []))
    for key, inp in pre['inference_inputs'].items():
        source = cfg['sources'][key]
        prototypes = []
        for entry in ([] if reuse_evidence is not None else source.get('prototypes', [])):
            import cv2
            image = cv2.imread(entry['image_path'])
            if image is None:
                raise ValueError('Unreadable video prototype')
            prototypes.append({**entry, 'image': image})
        if media_sha256(source['media_path']) != source['media_sha256']:
            raise ValueError('Media identity mismatch')
        for rnd in inp['rounds']:
            rid = rnd['round_uid']
            round_started = time.perf_counter()
            folder = root / key / rid
            evidence_path = folder / 'video-evidence.json'
            receipt = folder / 'receipt.json'
            cache_hit = receipt.exists()
            if cache_hit:
                saved = read(receipt)
                if pin(evidence_path) != saved['evidence']:
                    raise ValueError('Resume evidence drift')
                evidence = read(evidence_path)
            else:
                if evidence_path.exists():
                    raise ValueError('Unreceipted evidence; use a fresh run identity')
                if reuse_evidence is not None:
                    origin = imported_rounds[(key, rid)]
                    for record in [origin['evidence'], origin['receipt'], *origin['prototypes']]:
                        verify_pin(record)
                    folder.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(origin['evidence']['path'], evidence_path)
                    if pin(evidence_path)['sha256'] != origin['evidence']['sha256']:
                        raise ValueError('Imported evidence hash mismatch')
                    evidence = read(evidence_path)
                    immutable(receipt, {'evidence': pin(evidence_path), 'cache_provenance': origin,
                                       'producer_identity': identity['reuse_evidence']['identity'],
                                       'producer_identity_digest': identity['reuse_evidence']['identity_digest']})
                    cache_hit = True
                else:
                    from .trajectory_stage1_video import run_round
                    from .trajectory_stage1_guard import independent_files
                    with independent_files(roots=[store.ROOT.parent/'vct_2026',
                            Path(pre['provenance']['snapshot']['path']).parent],
                            files=[Path(pre['stage0'])/'reviews.json']):
                        evidence = run_round(inp, source['media_path'], candidate, folder,
                            round_uid=rid, registration=source['registration'],
                            hud_options=cfg['hud_options'], device=device,
                            prototypes=prototypes,
                            **({'agent_identity': source['agent_identity']} if source.get('agent_identity') else {}),
                            **({'recognition_policy': cfg['recognition_policy']} if cfg.get('recognition_policy') else {}),
                            **({'life_options': cfg['life_options']} if cfg.get('life_options') else {}),
                            diagnostic_pts=source.get('diagnostic_pts', {}).get(str(rnd['round_num']), []))
                    evidence['independent_input_audit'] = {
                        'python_file_guard_passed': True,
                        'blocked_inputs': ['RIB replay tree','frozen reference directory','Stage 0 reviews'],
                        'limitation': 'Python file audit; not an OS/native-library sandbox'}
                    store.atomic_json(evidence_path,evidence)
                    immutable(receipt, {'evidence': pin(evidence_path)})
            print('[trajectory-stage1] ' + json.dumps({
                'map_id': key, 'round_uid': rid, 'cache_hit': cache_hit,
                'observations': len(evidence.get('observations', [])),
                'detections': sum(len(o.get('detections', [])) for o in evidence.get('observations', [])),
                'diagnostics': len(evidence.get('diagnostics', [])),
                'runtime_seconds': round(time.perf_counter() - round_started, 3)}),
                file=sys.stderr, flush=True)
            artifacts.extend([pin(evidence_path), pin(receipt)])
            for selected in (['video_only', 'rib_assisted'] if mode == 'both' else [mode]):
                name = f'{key}:{rid}:{selected}'
                bundle = video_bundle(inp, evidence) if selected == 'video_only' else assisted_bundle(inp, evidence, source)
                bundles[name] = bundle.model_dump(mode='json') if hasattr(bundle, 'model_dump') else bundle
                sources[name] = source.get('video_url', Path(source['media_path']).resolve().as_uri())
                records, diagnostic_evidence = diagnostic_receipt(evidence, requests[(key, rid)], expected[name])
                diagnostic_records.extend(records)
                for index, diagnostic in enumerate(diagnostics_bundle(inp, diagnostic_evidence, source if selected == 'rib_assisted' else None)):
                    diagnostic_bundles[f'{name}:diagnostic:{index}'] = diagnostic.model_dump(mode='json')
                if selected == 'rib_assisted':
                    store.atomic_json(folder / 'assisted-provenance.json', assisted_provenance(inp, evidence, source))
                    artifacts.append(pin(folder / 'assisted-provenance.json'))
    check_pairs(bundles, expected)
    # An exact decode still needs an exact output state (e.g. a pause may abstain).
    diagnostic_states = {}
    for bundle in diagnostic_bundles.values():
        for state in bundle.get('states', []):
            ctx = bundle['rounds'][state['round_uid']]
            key = (bundle['mode'], ctx['asset_id'], state['round_uid'], state['video_ms'])
            diagnostic_states[key] = diagnostic_states.get(key, 0) + 1
    for record in diagnostic_records:
        key = (record['mode'], record['asset_id'], record['round_uid'], record['requested_video_ms'])
        if diagnostic_states.get(key, 0) != 1 and record['status'] == 'exact':
            record.update(status='missing', reason='exact_output_state_unavailable')
    check_diagnostic_coverage(diagnostic_records, diagnostic_bundles, expected, pre['selection_metadata']['frames'])
    for record in identity['auxiliary'] + identity['prototype_files'] + [identity['config_file']]:
        verify_pin(record)
    for record in identity.get('reuse_evidence', {}).get('artifacts', []):
        verify_pin(record)
    if code_identity() != identity['code']:
        raise ValueError('Code changed during inference')
    checked = outputs.check(bundles)
    if checked['errors']:
        raise ValueError('; '.join(checked['errors']))
    diagnostics_check = outputs.check(diagnostic_bundles)
    if diagnostics_check['errors']:
        raise ValueError('; '.join(diagnostics_check['errors']))
    immutable(root / 'predictions.json', bundles)
    immutable(root / 'diagnostic-predictions.json', diagnostic_bundles)
    frozen = dict(predictions=pin(root / 'predictions.json'), identity=pin(root / 'identity.json'),
                  stage1_complete=False, training_performed=False)
    frozen['diagnostics'] = pin(root / 'diagnostic-predictions.json')
    completeness = {'expected_pairs': expected, 'diagnostics': diagnostic_records,
                    'missing_diagnostics': sum(r['status'] == 'missing' for r in diagnostic_records),
                    'stage1_complete': False}
    immutable(root / 'completeness.json', completeness)
    frozen['completeness'] = pin(root / 'completeness.json')
    frozen['artifacts'] = artifacts
    immutable(root / 'frozen-predictions.json', frozen)
    store.atomic_json(root / 'check.json', checked)
    store.atomic_json(root / 'report.json', outputs.report(bundles))
    challenges = pre['selection_metadata']['challenges']
    outputs.review(bundles, sources, root / 'review.html', challenge_windows=challenges)
    return {'status': 'predictions_frozen_diagnostics_incomplete' if completeness['missing_diagnostics'] else 'predictions_frozen',
            'missing_diagnostics': completeness['missing_diagnostics'], 'run': str(root), **frozen}


def evaluate(*, run):
    from .trajectory_stage1_outputs import evaluate as score
    root = Path(run)
    frozen, identity, completeness, _ = validate_frozen(root)
    if pin(root / 'identity.json') != frozen['identity']:
        raise ValueError('Frozen run identity changed')
    pre_path = identity['preflight']['path']
    if pin(pre_path) != identity['preflight']:
        raise ValueError('Preflight receipt changed')
    pre = read(pre_path)
    snapshot = pre['provenance']['snapshot']
    if pin(snapshot['path']) != snapshot:
        raise ValueError('Frozen reference changed')
    diagnostic_file = root / 'diagnostic-predictions.json'
    if pin(diagnostic_file) != frozen['diagnostics']:
        raise ValueError('Frozen diagnostics changed')
    result = score(diagnostic_file, expected_sha256=frozen['diagnostics']['sha256'],
        selection=Path(pre['stage0']) / 'selection.json', reference=snapshot['path'],
        slot_uids={v['asset_id']: [p['player_uid'] for p in v['roster']]
                   for v in pre['inference_inputs'].values()})
    store.atomic_json(root / 'evaluation.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Validate provenance only; no model inference')
    for name in ('stage0', 'snapshot', 'backup'):
        prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--active', type=Path, default=DEFAULT_ACTIVE)
    prep.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    runner = sub.add_parser('run')
    runner.add_argument('--preflight', type=Path, required=True)
    runner.add_argument('--config', type=Path, required=True)
    runner.add_argument('--mode', choices=['both', 'video_only', 'rib_assisted'], default='both')
    runner.add_argument('--device', default='cpu')
    runner.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    runner.add_argument('--reuse-evidence', type=Path, help='Reuse a fully ready compatible producer; never fall back to inference')
    for name in ('evaluate', 'report', 'check'):
        sub.add_parser(name).add_argument('--run', type=Path, required=True)
    audit = sub.add_parser('audit-samples', help='Validate experiment sample isolation before training')
    audit.add_argument('--manifest', type=Path, required=True)
    audit.add_argument('--policy', choices=('legacy', 'recognition'), default='legacy')
    inventory = sub.add_parser('recognition-inventory', help='Inventory existing human crops without promoting labels')
    inventory.add_argument('--manifests', type=Path, nargs='+', required=True)
    experiment_commands = {
        'detector-curves': ('trajectory_stage1_baseline','curves',('baseline','candidate','output')),
        'baseline': ('trajectory_stage1_baseline','run',('preflight','output')),
        'train-detector': ('stage1_detector_experiment','train',('fold','candidate','negatives','output')),
        'prepare-identity-review': ('trajectory_stage1_identity','prepare_review',('preflight','output')),
        'prepare-error-review': ('trajectory_stage1_identity','prepare_errors',('preflight','baseline','output')),
        'import-identity-reviews': ('trajectory_stage1_identity','import_reviews',('review_file','batch','output')),
        'train-identity': ('trajectory_stage1_identity','train',('manifest','output')),
        'evaluate-identity': ('trajectory_stage1_templates','evaluate',('manifest','baseline','preflight','output')),
    }
    for name, (_, function, required) in experiment_commands.items():
        experiment=sub.add_parser(name)
        for field in required:
            experiment.add_argument('--'+field.replace('_','-'),type=Path,required=True)
        if name in ('baseline','train-identity','evaluate-identity'):
            experiment.add_argument('--device',default='cpu')
        if name in ('baseline','evaluate-identity'):
            experiment.add_argument('--'+('candidate' if name=='baseline' else 'classifier'),type=Path)
        if name=='train-identity':
            experiment.add_argument('--epochs',type=int,default=10)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    try:
        if command in experiment_commands:
            import importlib
            module,function,_=experiment_commands[command]
            result=getattr(importlib.import_module('.'+module,__package__),function)(**args)
            result.setdefault('status','experiment_completed')
        elif command == 'recognition-inventory':
            from .recognition_data import legacy_inventory
            result = legacy_inventory([read(path) for path in args['manifests']])
        elif command == 'audit-samples':
            if args['policy'] == 'recognition':
                from .recognition_data import audit
                result = audit(read(args['manifest']))
            else:
                from .trajectory_stage1_experiments import audit_samples
                result = audit_samples(read(args['manifest'])['samples'])
        elif command in ('prepare', 'run', 'evaluate'):
            result = globals()[command](**args)
        else:
            from . import trajectory_stage1_outputs as outputs
            root = args['run']
            frozen, identity, completeness, bundles = validate_frozen(root)
            result = getattr(outputs, command)(bundles)
            result['expected_pair_count'] = len(identity['expected_pairs'])
            result['missing_diagnostics'] = completeness['missing_diagnostics']
            if command == 'check' and completeness['missing_diagnostics']:
                result['status'] = 'incomplete'
            store.atomic_json(root / (command + '.json'), result)
    except (ValueError, OSError, KeyError, ImportError, subprocess.SubprocessError) as exc:
        result = {'status': 'blocked', 'errors': [str(exc)], 'stage1_complete': False}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result['status'] in ('blocked', 'failed', 'incomplete', 'predictions_frozen_diagnostics_incomplete') else 0


if __name__ == '__main__':
    raise SystemExit(main())
