"""Explicit, read-only migration from a frozen stage-0 batch to a current batch.

This module never changes the source batch. It creates a successor source plan,
copies only explicitly accepted setup/review records, and records every binding
and digest used during the transfer.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import store, trajectory_stage0 as stage
from .trajectory_schema import VideoInput

MIGRATION_VERSION = "trajectory-successor-1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read(path: Path):
    return stage.read(path)


def _sha256(path: Path) -> str:
    return stage.sha256(path)


def _tree_entries(root: Path) -> list[dict]:
    root = Path(root).resolve()
    entries = []
    for path in sorted(root.rglob('*')):
        if path.is_file():
            entries.append({'path': path.relative_to(root).as_posix(),
                            'size': path.stat().st_size, 'sha256': _sha256(path)})
    return entries


def _copy_file(source: Path, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {'source': str(source.resolve()), 'destination': destination.as_posix(),
            'size': destination.stat().st_size, 'sha256': _sha256(destination)}


def _verify_entries(entries: list[dict], root: Path | None = None) -> list[dict]:
    errors = []
    for entry in entries:
        path = Path(entry['destination'])
        if not path.is_file():
            errors.append({**entry, 'error': 'missing'})
            continue
        if path.stat().st_size != entry['size'] or _sha256(path) != entry['sha256']:
            errors.append({**entry, 'error': 'content_changed'})
    return errors


def backup(source_batch: Path, downloads: Path, output: Path | None = None,
           challenge_selector: Path | None = None, review_intake: Path | None = None) -> dict:
    """Copy the v4 evidence needed to audit a migration, with per-file hashes."""
    source_batch = Path(source_batch).resolve()
    downloads = Path(downloads).resolve()
    challenge_selector = Path(challenge_selector or (stage.DEFAULT_ROOT / 'challenge-selector-stage0-4')).resolve()
    if output is None:
        output = stage.DEFAULT_ROOT / 'stage0-backups' / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-v4-pre-v5'
    output = Path(output).resolve()
    manifest_path = output / 'backup-manifest.json'
    if manifest_path.exists():
        existing = _read(manifest_path)
        errors = _verify_entries(existing.get('entries', []))
        if errors:
            raise ValueError(f'Existing backup is incomplete: {errors[:3]}')
        return {'backup': str(output), 'manifest': str(manifest_path), 'resumed': True,
                'files': len(existing.get('entries', [])), 'tree_digest': existing.get('tree_digest')}
    if output.exists() and any(output.iterdir()):
        raise ValueError('Backup destination is not empty and has no manifest')

    manifest = _read(source_batch / 'run-manifest.json')
    if source_batch.name != store.digest(manifest)[:20]:
        raise ValueError('Source batch manifest digest mismatch')
    source_plan = _read(source_batch / 'source-plan.json')
    reviews = _read(source_batch / 'reviews.json')['rows']
    packet_ids = sorted({row['packet_id'] for row in reviews.values() if row.get('packet_id')})
    selector_id = (source_plan.get('challenge_window_intake') or {}).get('selector_id')
    if not selector_id:
        raise ValueError('Source plan has no challenge selector id')

    candidate_files = []
    for packet_id in packet_ids:
        matches = sorted(downloads.glob(f'body-review-{packet_id[:12]}*.json'))
        if not matches:
            raise ValueError(f'Missing downloaded review export for packet {packet_id}')
        candidate_files.extend(matches)
    submission = downloads / f'challenge-windows-submission-{selector_id[:12]}.json'
    if not submission.is_file():
        raise ValueError('Missing downloaded challenge-window submission')

    directories = [('v4-batch', source_batch),
                   ('review-intake', review_intake or (stage.DEFAULT_ROOT / 'review-intake')),
                   ('challenge-selector', challenge_selector)]
    entries = []
    for label, source in directories:
        source = Path(source).resolve()
        if not source.is_dir():
            raise ValueError(f'Backup source directory is missing: {source}')
        destination = output / label
        for path in sorted(source.rglob('*')):
            if not path.is_file():
                continue
            target = destination / path.relative_to(source)
            copied = _copy_file(path, target)
            copied['label'] = label
            copied['relative'] = path.relative_to(source).as_posix()
            entries.append(copied)
    for path in candidate_files + [submission]:
        copied = _copy_file(path.resolve(), output / 'downloads' / path.name)
        copied['label'] = 'downloads'
        copied['relative'] = path.name
        entries.append(copied)

    payload = {'version': MIGRATION_VERSION, 'kind': 'stage0-v4-pre-v5-backup',
               'created_at': _now(), 'source_batch': str(source_batch),
               'source_batch_id': source_batch.name, 'source_protocol': manifest.get('version'),
               'downloads': str(downloads), 'challenge_selector_id': selector_id,
               'entries': entries, 'tree_digest': store.digest(entries)}
    store.atomic_json(manifest_path, payload)
    errors = _verify_entries(entries)
    if errors:
        raise ValueError(f'Backup verification failed: {errors[:3]}')
    return {'backup': str(output), 'manifest': str(manifest_path), 'resumed': False,
            'files': len(entries), 'tree_digest': payload['tree_digest'],
            'source_batch': str(source_batch), 'downloads': str(downloads)}


def successor_plan(source_batch: Path, output: Path | None = None) -> dict:
    """Create a v5 source plan from the frozen v4 plan without resampling."""
    source_batch = Path(source_batch).resolve()
    output = Path(output or (stage.DEFAULT_ROOT / 'source-plan.stage0-5.json')).resolve()
    manifest = _read(source_batch / 'run-manifest.json')
    if source_batch.name != store.digest(manifest)[:20]:
        raise ValueError('Source batch manifest digest mismatch')
    if manifest.get('version') == stage.VERSION or stage.formal_verdict_allowed(manifest.get('version')):
        raise ValueError('Source batch is not a legacy archive batch')
    quality_path = source_batch / 'quality.json'
    if quality_path.exists():
        quality = _read(quality_path)
        if quality.get('validation_origin') != 'production' or quality.get('status') == 'synthetic_validation_only':
            raise ValueError('Synthetic/test material cannot be migrated into a production batch')
    plan = _read(source_batch / 'source-plan.json')
    if plan.get('version') != manifest.get('version'):
        raise ValueError('Source plan protocol differs from its manifest')
    sources = manifest.get('sources') or []
    stage.validate_formal_sampling(plan, sources)
    plan_by_map = {row['map_id']: row for row in plan.get('sources', [])}
    manifest_by_map = {row['map_id']: row for row in sources}
    if set(plan_by_map) != set(manifest_by_map):
        raise ValueError('Source plan and manifest membership differ')
    for map_id, source in plan_by_map.items():
        if stage._source_binding(source) != stage._source_binding(manifest_by_map[map_id]):
            raise ValueError(f'{map_id}: source plan and manifest binding differ')

    successor = copy.deepcopy(plan)
    successor['version'] = stage.VERSION
    successor['parent_batch'] = str(source_batch)
    successor['formal_sampling'] = True
    successor['successor'] = {
        'version': MIGRATION_VERSION,
        'source_batch_id': source_batch.name,
        'source_protocol': manifest.get('version'),
        'source_manifest_sha256': _sha256(source_batch / 'run-manifest.json'),
        'source_plan_sha256': _sha256(source_batch / 'source-plan.json'),
        'source_selection_sha256': _sha256(source_batch / 'selection.json'),
        'source_reviews_sha256': _sha256(source_batch / 'reviews.json') if (source_batch / 'reviews.json').exists() else None,
        'source_setup_sha256': _sha256(source_batch / 'setup-reviewed.json') if (source_batch / 'setup-reviewed.json').exists() else None,
        'created_at': _now(),
    }
    if output.exists():
        existing = _read(output)
        if existing != successor:
            raise ValueError('Successor plan already exists with different content')
        return {'source_plan': str(output), 'sha256': _sha256(output), 'rewritten': False,
                'source_batch_id': source_batch.name, 'protocol': stage.VERSION}
    store.atomic_json(output, successor)
    return {'source_plan': str(output), 'sha256': _sha256(output), 'rewritten': True,
            'source_batch_id': source_batch.name, 'protocol': stage.VERSION}


def _parse_time(value) -> datetime:
    when = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError('Timestamp needs timezone')
    return when


def _source_setup(source_batch: Path, source_manifest: dict) -> dict:
    path = source_batch / 'setup-reviewed.json'
    if not path.is_file():
        raise ValueError('Source batch has no accepted setup')
    setup = _read(path)
    if setup.get('version') != source_manifest.get('version') or setup.get('batch_id') != source_batch.name:
        raise ValueError('Source setup belongs to another batch or protocol')
    if setup.get('reviewer_type') != 'human' or not str(setup.get('reviewer', '')).strip():
        raise ValueError('Source setup has no explicit human reviewer')
    _parse_time(setup.get('reviewed_at'))
    inputs = setup.get('inputs') or {}
    maps = {row['map_id'] for row in source_manifest.get('sources', [])}
    if set(inputs) != maps:
        raise ValueError('Source setup membership differs from its manifest')
    for map_id, payload in inputs.items():
        disk = _read(source_batch / 'inputs' / f'{map_id}.json')
        if payload != disk:
            raise ValueError(f'{map_id}: setup payload differs from frozen input')
        value = VideoInput.model_validate(payload)
        if not stage.formal_verdict_allowed(value.schema_version):
            raise ValueError(f'{map_id}: legacy input schema is not current enough')
        value.require_ready()
        confirmation = payload.get('roster_confirmation')
        if confirmation:
            for path_key, hash_key in (('source_review_path', 'source_review_sha256'),
                                       ('confirmation_path', 'confirmation_sha256')):
                referenced = Path(confirmation[path_key])
                if not referenced.is_file() or _sha256(referenced) != confirmation[hash_key]:
                    raise ValueError(f'{map_id}: roster confirmation source changed or is missing')
    return setup


def _validate_target_inputs(source_setup: dict, target_manifest: dict) -> None:
    target_sources = {row['map_id']: row for row in target_manifest.get('sources', [])}
    if set(source_setup.get('inputs', {})) != set(target_sources):
        raise ValueError('Source and target setup membership differ')
    for map_id, payload in source_setup['inputs'].items():
        value = VideoInput.model_validate(payload)
        expected = stage.draft_input(target_sources[map_id])
        if value.asset_id != target_sources[map_id]['asset_id'] or value.map_uid != expected['map_uid']:
            raise ValueError(f'{map_id}: stable asset or map identity changed')
        if [p.player_uid for p in value.roster] != [p['player_uid'] for p in expected['roster']]:
            raise ValueError(f'{map_id}: roster order changed')
        if [r.round_uid for r in value.rounds] != [r['round_uid'] for r in expected['rounds']]:
            raise ValueError(f'{map_id}: round UID changed')
        for rnd, original in zip(value.rounds, expected['rounds']):
            if rnd.spans[0].video_start_ms != original['spans'][0]['video_start_ms'] or \
                    rnd.spans[-1].video_end_ms != original['spans'][-1]['video_end_ms']:
                raise ValueError(f'{map_id}: outer round boundaries changed')
            if rnd.verified:
                stage.assert_time_ready(rnd)


def _source_rows(source_selection: dict) -> dict[str, dict]:
    return {row['id']: row for row in source_selection.get('rows', [])}


def _target_rows(target_selection: dict) -> dict[str, dict]:
    return {row['id']: row for row in target_selection.get('rows', [])}


COMPARE_FIELDS = (
    'map_id', 'kind', 'round_num', 'requested_ms', 'start_ms', 'end_ms', 'video_ms',
    'review_group', 'training_use', 'pilot', 'image_sha256', 'full_image_sha256',
    'clip_sha256', 'width', 'height', 'roi_px',
)


def _compare_selection(source_batch: Path, target_batch: Path,
                       source_manifest: dict, target_manifest: dict) -> None:
    if target_manifest.get('parent_batch_id') != source_batch.name:
        raise ValueError('Target manifest does not name the expected parent')
    if target_manifest.get('parent_protocol') != source_manifest.get('version'):
        raise ValueError('Target parent protocol differs from the source')
    source_plan = _read(source_batch / 'source-plan.json')
    target_plan = _read(target_batch / 'source-plan.json')
    if target_plan.get('version') != stage.VERSION:
        raise ValueError('Target source plan is not the current protocol')
    successor = target_plan.get('successor') or {}
    if successor.get('source_batch_id') != source_batch.name:
        raise ValueError('Target source plan does not record the v4 source')
    source_bindings = {row['map_id']: stage._source_binding(row) for row in source_plan['sources']}
    target_bindings = {row['map_id']: stage._source_binding(row) for row in target_plan['sources']}
    manifest_bindings = {row['map_id']: stage._source_binding(row) for row in target_manifest['sources']}
    if source_bindings != target_bindings or target_bindings != manifest_bindings:
        raise ValueError('Source, plan and target source bindings differ')

    source_selection = _read(source_batch / 'selection.json')
    target_selection = _read(target_batch / 'selection.json')
    source_rows = _source_rows(source_selection)
    target_rows = _target_rows(target_selection)
    if set(source_rows) != set(target_rows):
        raise ValueError('Source and target selection membership differ')
    if len(source_rows) != 138:
        raise ValueError('Expected 138 frozen selection items')
    for item_id, source in source_rows.items():
        target = target_rows[item_id]
        for field in COMPARE_FIELDS:
            if source.get(field) != target.get(field):
                raise ValueError(f'{item_id}: {field} changed during reuse')
        if target.get('reused_from_parent') != item_id:
            raise ValueError(f'{item_id}: target was not reused from its parent item')
    if len(target_selection.get('reused_items', [])) != 138 or target_selection.get('resampled_items'):
        raise ValueError('Target selection is not a full parent reuse')


def _candidate_files(source_batch: Path, downloads: Path | None) -> list[dict]:
    if downloads is None:
        return []
    downloads = Path(downloads).resolve()
    reviews = _read(source_batch / 'reviews.json')['rows']
    packet_ids = sorted({row['packet_id'] for row in reviews.values() if row.get('packet_id')})
    files = []
    for packet_id in packet_ids:
        matches = sorted(downloads.glob(f'body-review-{packet_id[:12]}*.json'))
        if not matches:
            raise ValueError(f'Missing downloaded export for packet {packet_id}')
        for path in matches:
            data = _read(path)
            if data.get('packet_id') != packet_id:
                raise ValueError(f'{path.name}: packet id differs from the source packet')
            rows = {row['id']: row for row in data.get('reviews', [])}
            if set(rows) != {key for key, row in reviews.items() if row.get('packet_id') == packet_id}:
                raise ValueError(f'{path.name}: item membership differs from the source packet')
            files.append({'path': str(path), 'sha256': _sha256(path), 'packet_id': packet_id,
                          'reviews': rows, 'mtime_ns': path.stat().st_mtime_ns})
    return files


def _shape_signature(record: dict) -> list:
    rows = []
    for annotation in record.get('annotations') or []:
        rows.append((annotation.get('class_name'),
                     tuple(round(float(v), 2) for v in annotation.get('box') or []),
                     bool(annotation.get('center_readable')),
                     tuple(round(float(v), 2) for v in annotation.get('center_px') or []),
                     annotation.get('instance_id'),
                     tuple(round(float(v), 2) for v in annotation.get('map_point') or [])
                     if annotation.get('map_point') else None))
    return sorted(rows, key=lambda row: repr(row))


def _behavior_signature(record: dict) -> dict:
    return {'status': record.get('status'), 'fully_checked': record.get('fully_checked'),
            'view_status': record.get('view_status'), 'scenario': record.get('scenario'),
            'clip_fully_watched': record.get('clip_fully_watched'),
            'boundaries_checked_none_found': record.get('boundaries_checked_none_found'),
            'independent_landmarks': record.get('independent_landmarks'),
            'landmark_role': record.get('landmark_role'),
            'shapes': _shape_signature(record), 'life_states': record.get('life_states')}


def _compare_candidates(source_batch: Path, downloads: Path | None) -> dict:
    reviews = _read(source_batch / 'reviews.json')['rows']
    imported_mtime = (source_batch / 'reviews.json').stat().st_mtime_ns
    files = _candidate_files(source_batch, downloads)
    conflicts, later_equivalent, differences = [], [], []
    for file in files:
        for item_id, candidate in file['reviews'].items():
            imported = reviews[item_id]
            candidate_time = _parse_time(candidate['reviewed_at'])
            imported_time = _parse_time(imported['reviewed_at'])
            behavior_diff = _behavior_signature(candidate) != _behavior_signature(imported)
            later = candidate_time > imported_time or (candidate_time == imported_time and file['mtime_ns'] > imported_mtime)
            if behavior_diff:
                differences.append({'id': item_id, 'file': file['path'],
                                    'candidate_reviewed_at': candidate['reviewed_at'],
                                    'imported_reviewed_at': imported['reviewed_at'],
                                    'candidate_file_newer_than_import': file['mtime_ns'] > imported_mtime,
                                    'later': later})
            if later and behavior_diff:
                conflicts.append({'id': item_id, 'file': file['path'],
                                  'reason': 'candidate revision is later than the imported record and changes judgments'})
            elif later:
                later_equivalent.append({'id': item_id, 'file': file['path']})
    return {'files': [{'path': file['path'], 'sha256': file['sha256'],
                       'packet_id': file['packet_id'], 'items': len(file['reviews']),
                       'mtime_ns': file['mtime_ns']} for file in files],
            'imported_reviews_path': str((source_batch / 'reviews.json').resolve()),
            'imported_mtime_ns': imported_mtime,
            'conflicts': conflicts, 'later_equivalent': later_equivalent,
            'informational_differences': differences,
            'resolution': 'imported_records_are_final' if not conflicts else 'blocked'}


def _migrated_review(record: dict, item: dict, config: dict, source_batch: Path,
                     source_reviews_sha256: str, migration_id: str) -> dict:
    if record.get('id') != item.get('id'):
        raise ValueError('Review id differs from target item')
    if record.get('image_sha256') != item.get('image_sha256'):
        raise ValueError(f'{record.get("id")}: image digest differs from target item')
    if record.get('reviewer_type') != 'human' or not str(record.get('reviewer', '')).strip():
        raise ValueError(f'{record.get("id")}: no explicit human reviewer')
    _parse_time(record.get('reviewed_at'))
    if record.get('status') not in ('confirmed', 'negative', 'uncertain'):
        raise ValueError(f'{record.get("id")}: draft cannot be migrated')
    result = copy.deepcopy(record)
    result.pop('packet_id', None)
    result.pop('prediction_exposed', None)
    result.pop('reference_predictions_loaded', None)
    result['prediction_exposed'] = bool(item.get('prediction_exposed'))
    result['reference_predictions_loaded'] = False
    result['migrated_from'] = {
        'batch_id': source_batch.name,
        'item_id': record['id'],
        'packet_id': record.get('packet_id'),
        'reviews_sha256': source_reviews_sha256,
        'record_sha256': store.digest(record),
        'migration_id': migration_id,
        'new_human_review': False,
    }
    stage.validate_review(result, item, config)
    return result


def _write_setup(source_batch: Path, target_batch: Path, source_setup: dict,
                 target_manifest: dict, migration_id: str) -> dict:
    _validate_target_inputs(source_setup, target_manifest)
    payload = {'version': stage.VERSION, 'batch_id': target_batch.name,
               'reviewer': source_setup['reviewer'], 'reviewer_type': 'human',
               'reviewed_at': source_setup['reviewed_at'],
               'inputs': copy.deepcopy(source_setup['inputs']), 'skills': [],
               'migration': {'version': MIGRATION_VERSION, 'migration_id': migration_id,
                             'source_batch_id': source_batch.name,
                             'source_setup_sha256': _sha256(source_batch / 'setup-reviewed.json'),
                             'new_human_reviews': 0}}
    destination = target_batch / 'setup-reviewed.json'
    if destination.exists():
        old = _read(destination)
        if old.get('inputs') != payload['inputs'] or old.get('reviewer') != payload['reviewer'] or \
                old.get('reviewed_at') != payload['reviewed_at']:
            raise ValueError('Target setup already differs from the migrated setup')
    else:
        store.atomic_json(destination, payload)
    digest = store.digest(payload)
    history = target_batch / 'setup-history' / f'{digest}.json'
    if not history.exists():
        store.atomic_json(history, payload)
    for map_id, input_payload in payload['inputs'].items():
        store.atomic_json(target_batch / 'inputs' / f'{map_id}.json', input_payload)
    return payload


def _write_reviews(source_batch: Path, target_batch: Path, target_manifest: dict,
                   config: dict, source_reviews_sha256: str, migration_id: str) -> dict:
    source = _read(source_batch / 'reviews.json')
    target = _read(target_batch / 'reviews.json') if (target_batch / 'reviews.json').exists() else {
        'version': stage.VERSION, 'rows': {}}
    target_rows = _target_rows(_read(target_batch / 'selection.json'))
    items = _source_rows(_read(source_batch / 'selection.json'))
    expected = {f'{mid}-frame-{i:03d}' for mid in (row['map_id'] for row in target_manifest['sources'])
                for i in range(10)}
    migrated = {}
    for item_id, record in source.get('rows', {}).items():
        if item_id not in expected:
            raise ValueError(f'{item_id}: source review is outside the twenty blind frames')
        item = target_rows.get(item_id)
        if not item or item.get('kind') != 'frame' or item.get('review_group') != 'blind':
            raise ValueError(f'{item_id}: target item is not a blind frame')
        if items[item_id].get('video_ms') != item.get('video_ms'):
            raise ValueError(f'{item_id}: real source time changed')
        migrated[item_id] = _migrated_review(record, item, config, source_batch,
                                             source_reviews_sha256, migration_id)
    if set(migrated) != expected:
        raise ValueError('Source batch does not contain exactly the twenty required blind frames')
    rows = target.setdefault('rows', {})
    for item_id, record in migrated.items():
        old = rows.get(item_id)
        if old is not None:
            old_core = {k: v for k, v in old.items() if k not in ('packet_id', 'migration')}
            new_core = {k: v for k, v in record.items() if k not in ('packet_id', 'migration')}
            if old_core != new_core:
                raise ValueError(f'{item_id}: target already has a different review')
        else:
            rows[item_id] = record
    target.setdefault('version', stage.VERSION)
    store.atomic_json(target_batch / 'reviews.json', target)
    payload = {'version': stage.VERSION, 'migration_id': migration_id,
               'source_batch_id': source_batch.name,
               'source_reviews_sha256': source_reviews_sha256,
               'reviews': list(migrated.values()), 'new_human_reviews': 0}
    history = target_batch / 'review-history' / f'{store.digest(payload)}.json'
    if not history.exists():
        store.atomic_json(history, payload)
    return {'records': migrated, 'payload': payload}


def _page_checks(target_batch: Path, target_manifest: dict) -> dict:
    pages = _read(target_batch / 'pages.json')
    expected = {'frame/assisted': 40, 'landmark/blind_landmark': 9, 'frame/blind': 10}
    found = {}
    for page in pages:
        kind = page.get('kind')
        group = page.get('review_group')
        if kind is None or group is None:
            parts = page.get('scope', '').split(' / ')
            if len(parts) == 4:
                kind, group = parts[2], parts[3]
        key = f'{kind}/{group}'
        found.setdefault(key, []).append(page)
        path = target_batch / page['path']
        if not path.is_file():
            raise ValueError(f'Missing review page: {path}')
        packet_path = path.parent / 'packet.json'
        if packet_path.exists():
            packet = _read(packet_path)
            if len(packet.get('images', [])) != page.get('items'):
                raise ValueError(f'{path}: page item count differs from packet')
    checks = {}
    for key, count in expected.items():
        rows = found.get(key, [])
        if len(rows) != 2 or any(row.get('items') != count for row in rows):
            raise ValueError(f'{key}: expected two pages of {count} items')
        checks[key] = [{'path': row['path'], 'items': row['items']} for row in rows]
    landing = (target_batch / 'review.html').read_text(encoding='utf-8')
    if '片段详细标注为可选项' not in landing or '辅助帧' not in landing:
        raise ValueError('Landing page does not expose the optional clip and assisted-frame policy')
    return checks


def _write_entrypoint(target_batch: Path, source_batch: Path, migration_id: str) -> dict | None:
    target_batch = target_batch.resolve()
    try:
        relative = target_batch.relative_to(stage.DEFAULT_ROOT.resolve()).as_posix()
    except ValueError:
        return None
    review_relative = f'{relative}/review.html'
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0; url=' + review_relative + '">'
            '<meta name="viewport" content="width=device-width">'
            '<title>轨迹阶段 0 · v5</title><body><p>正在打开 v5 核验入口…</p>'
            '<p><a href="' + review_relative + '">打开 v5 辅助帧与地标页面</a></p></body></html>')
    stage.DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)
    (stage.DEFAULT_ROOT / 'v5-review.html').write_text(html, encoding='utf-8')
    active = {'version': MIGRATION_VERSION, 'batch_id': target_batch.name,
              'source_batch_id': source_batch.name, 'review_html': review_relative,
              'migration_html': 'v5-review.html', 'migration_id': migration_id,
              'generated_at': _now()}
    store.atomic_json(stage.DEFAULT_ROOT / 'active-v5.json', active)
    return active


def migrate(source_batch: Path, target_batch: Path, downloads: Path | None = None,
            receipt: Path | None = None, *, write_entrypoint: bool = True) -> dict:
    """Copy accepted v4 setup and blind-frame reviews into an already prepared v5 batch."""
    source_batch = Path(source_batch).resolve()
    target_batch = Path(target_batch).resolve()
    if source_batch == target_batch or source_batch in target_batch.parents or target_batch in source_batch.parents:
        raise ValueError('Source and target batches must be separate')
    receipt = Path(receipt or (stage.DEFAULT_ROOT / 'migration-receipt.json')).resolve()
    source_manifest = _read(source_batch / 'run-manifest.json')
    if source_batch.name != store.digest(source_manifest)[:20]:
        raise ValueError('Source batch manifest digest mismatch')
    if source_manifest.get('version') == stage.VERSION or stage.formal_verdict_allowed(source_manifest.get('version')):
        raise ValueError('Source batch is not the expected legacy archive')
    source_quality = _read(source_batch / 'quality.json') if (source_batch / 'quality.json').exists() else {}
    if source_quality.get('validation_origin') != 'production' or source_quality.get('status') == 'synthetic_validation_only':
        raise ValueError('Synthetic/test source cannot be migrated into a production batch')
    target_manifest, target_selection = stage.verify_batch(target_batch, media=True)
    target_config = stage.load_acceptance_config(target_batch, target_manifest)
    if target_manifest.get('version') != stage.VERSION:
        raise ValueError('Target batch is not the current v5 protocol')
    if target_config['reference_sufficiency']['thresholds'] != {
            'min_scorable_centers_per_source': 150,
            'min_named_identities_per_source': 100,
            'min_life_state_decisions_per_source': 100}:
        raise ValueError('Target acceptance thresholds changed')
    if target_config.get('clip_review_required') is not False:
        raise ValueError('Target clip-review policy changed')

    source_before_entries = _tree_entries(source_batch)
    source_before_digest = store.digest(source_before_entries)
    _compare_selection(source_batch, target_batch, source_manifest, target_manifest)
    source_setup = _source_setup(source_batch, source_manifest)
    _validate_target_inputs(source_setup, target_manifest)
    source_reviews_sha256 = _sha256(source_batch / 'reviews.json')
    migration_id = store.digest({'source': source_batch.name, 'target': target_batch.name,
                                 'source_reviews': source_reviews_sha256,
                                 'setup': _sha256(source_batch / 'setup-reviewed.json')})
    candidate_report = _compare_candidates(source_batch, downloads)
    if candidate_report['conflicts']:
        blocked = {'version': MIGRATION_VERSION, 'status': 'blocked',
                   'source_batch_id': source_batch.name, 'target_batch_id': target_batch.name,
                   'migration_id': migration_id, 'candidate_comparison': candidate_report,
                   'new_human_reviews': 0, 'created_at': _now()}
        store.atomic_json(receipt, blocked)
        raise ValueError('Later downloaded revisions conflict with imported judgments: ' +
                         ', '.join(sorted({row['id'] for row in candidate_report['conflicts']})))

    migrated_setup = _write_setup(source_batch, target_batch, source_setup, target_manifest, migration_id)
    migrated_reviews = _write_reviews(source_batch, target_batch, target_manifest, target_config,
                                      source_reviews_sha256, migration_id)
    stage.export_pages(target_batch)
    quality = stage.report(target_batch)
    page_checks = _page_checks(target_batch, target_manifest)
    source_after_entries = _tree_entries(source_batch)
    source_after_digest = store.digest(source_after_entries)
    if source_after_digest != source_before_digest:
        raise ValueError('Source batch changed during migration')
    active = _write_entrypoint(target_batch, source_batch, migration_id) if write_entrypoint else None
    receipt_payload = {
        'version': MIGRATION_VERSION, 'status': 'migrated',
        'created_at': _now(), 'migration_id': migration_id,
        'source_batch': {'path': str(source_batch), 'id': source_batch.name,
                         'protocol': source_manifest.get('version'),
                         'manifest_sha256': _sha256(source_batch / 'run-manifest.json'),
                         'source_plan_sha256': _sha256(source_batch / 'source-plan.json'),
                         'selection_sha256': _sha256(source_batch / 'selection.json'),
                         'reviews_sha256': source_reviews_sha256,
                         'setup_sha256': _sha256(source_batch / 'setup-reviewed.json'),
                         'tree_digest_before': source_before_digest,
                         'tree_digest_after': source_after_digest,
                         'unchanged': source_before_digest == source_after_digest,
                         'quality_status': source_quality.get('status'),
                         'validation_origin': source_quality.get('validation_origin')},
        'target_batch': {'path': str(target_batch), 'id': target_batch.name,
                         'protocol': target_manifest.get('version'),
                         'manifest_sha256': _sha256(target_batch / 'run-manifest.json'),
                         'source_plan_sha256': _sha256(target_batch / 'source-plan.json'),
                         'selection_sha256': _sha256(target_batch / 'selection.json'),
                         'reviews_sha256': _sha256(target_batch / 'reviews.json'),
                         'setup_sha256': _sha256(target_batch / 'setup-reviewed.json')},
        'migrated_setup': {'reviewer': migrated_setup['reviewer'],
                           'reviewer_type': migrated_setup['reviewer_type'],
                           'reviewed_at': migrated_setup['reviewed_at'],
                           'maps': sorted(migrated_setup['inputs'])},
        'migrated_reviews': [{'id': row['id'], 'reviewer': row['reviewer'],
                              'reviewer_type': row['reviewer_type'],
                              'reviewed_at': row['reviewed_at'], 'status': row['status'],
                              'image_sha256': row['image_sha256'],
                              'video_ms': _target_rows(target_selection)[row['id']]['video_ms'],
                              'review_group': _target_rows(target_selection)[row['id']]['review_group'],
                              'migrated_from': row['migrated_from']}
                             for row in migrated_reviews['records'].values()],
        'candidate_comparison': candidate_report,
        'page_checks': page_checks,
        'active_entrypoint': active,
        'new_human_reviews': 0,
        'source_batch_unchanged': source_before_digest == source_after_digest,
        'quality_status': quality.get('status'),
        'reference_complete': quality.get('reference_complete'),
        'stage0_complete': quality.get('stage0_complete'),
        'counts': {row['map_id']: row.get('annotation_counts') for row in quality.get('sources', [])},
    }
    store.atomic_json(target_batch / 'migration-receipt.json', receipt_payload)
    store.atomic_json(receipt, receipt_payload)
    return receipt_payload


def verify(source_batch: Path, target_batch: Path, receipt: Path | None = None) -> dict:
    """Re-read the migration receipt and prove the source and target still match it."""
    source_batch = Path(source_batch).resolve()
    target_batch = Path(target_batch).resolve()
    receipt = Path(receipt or (stage.DEFAULT_ROOT / 'migration-receipt.json')).resolve()
    if not receipt.is_file():
        receipt = target_batch / 'migration-receipt.json'
    if not receipt.is_file():
        raise ValueError('Migration receipt is missing')
    value = _read(receipt)
    if value.get('status') != 'migrated':
        raise ValueError('Migration receipt is not a completed migration')
    source_manifest = _read(source_batch / 'run-manifest.json')
    if source_batch.name != store.digest(source_manifest)[:20]:
        raise ValueError('Source manifest digest changed')
    if source_manifest.get('version') == stage.VERSION or stage.formal_verdict_allowed(source_manifest.get('version')):
        raise ValueError('Source is no longer a legacy archive')
    source_digest = store.digest(_tree_entries(source_batch))
    if source_digest != value['source_batch']['tree_digest_before']:
        raise ValueError('Source batch files changed after migration')
    target_manifest, target_selection = stage.verify_batch(target_batch, media=True)
    if target_manifest.get('version') != stage.VERSION:
        raise ValueError('Target protocol is not v5')
    config = stage.load_acceptance_config(target_batch, target_manifest)
    setup = _read(target_batch / 'setup-reviewed.json')
    if setup.get('reviewer') != value['migrated_setup']['reviewer'] or \
            setup.get('reviewed_at') != value['migrated_setup']['reviewed_at']:
        raise ValueError('Migrated setup provenance changed')
    reviews = _read(target_batch / 'reviews.json')['rows']
    expected = {f'{mid}-frame-{i:03d}' for mid in (row['map_id'] for row in target_manifest['sources'])
                for i in range(10)}
    if set(reviews) != expected:
        raise ValueError('Target migration must contain only the twenty blind-frame records')
    target_rows = _target_rows(target_selection)
    for item_id, record in reviews.items():
        stage.validate_review(record, target_rows[item_id], config)
        if record.get('reviewer') != next(row['reviewer'] for row in value['migrated_reviews'] if row['id'] == item_id):
            raise ValueError(f'{item_id}: migrated reviewer changed')
    page_checks = _page_checks(target_batch, target_manifest)
    quality = _read(target_batch / 'quality.json')
    if not quality.get('software_checks_passed') or quality.get('stage0_complete'):
        raise ValueError('Target quality is not the expected pending production state')
    return {'ok': True, 'source_batch_id': source_batch.name, 'target_batch_id': target_batch.name,
            'source_unchanged': True, 'reviews': len(reviews), 'setup_maps': sorted(setup['inputs']),
            'page_checks': page_checks, 'quality_status': quality.get('status'),
            'new_human_reviews': value.get('new_human_reviews'), 'receipt': str(receipt)}


def progress(batch: Path) -> dict:
    """Report current human reference counts and actionable gaps without writing files."""
    batch = Path(batch).resolve()
    manifest, selection = stage.verify_batch(batch, media=False)
    config = stage.load_acceptance_config(batch, manifest)
    rows = selection['rows']
    reviews = _read(batch / 'reviews.json')['rows'] if (batch / 'reviews.json').exists() else {}
    sources = []
    for source in manifest['sources']:
        items = [row for row in rows if row['map_id'] == source['map_id']]
        accepted = {row['id'] for row in items if reviews.get(row['id'], {}).get('status') in ('confirmed', 'negative')}
        blind = [row for row in items if row['kind'] == 'frame' and row['review_group'] == 'blind']
        assisted = [row for row in items if row['kind'] == 'frame' and row['review_group'] == 'assisted']
        landmarks = [row for row in items if row['kind'] == 'landmark']
        centers = identities = life = 0
        landmark_sets = []
        for row in items:
            record = reviews.get(row['id'])
            if not record or record.get('status') != 'confirmed':
                continue
            life += sum(value in ('alive', 'dead') for value in record.get('life_states') or [])
            if row['kind'] == 'frame':
                centers += sum(1 for annotation in record.get('annotations') or [] if annotation.get('center_readable'))
                identities += sum(1 for annotation in record.get('annotations') or [] if annotation.get('player_slot'))
            if row['kind'] == 'landmark':
                landmark_sets.append({annotation['instance_id'] for annotation in record.get('annotations') or []})
        thresholds = config['reference_sufficiency']['thresholds']
        common = len(set.intersection(*landmark_sets)) if landmark_sets else 0
        remaining_assisted = [row['id'] for row in assisted if row['id'] not in accepted]
        remaining_landmarks = [row['id'] for row in landmarks if row['id'] not in accepted]
        sources.append({
            'map_id': source['map_id'], 'split': source['split'],
            'blind_frames_reviewed': sum(row['id'] in accepted for row in blind),
            'blind_frames_total': len(blind),
            'assisted_frames_reviewed': sum(row['id'] in accepted for row in assisted),
            'assisted_frames_total': len(assisted),
            'assisted_frames_remaining': len(remaining_assisted),
            'landmark_frames_reviewed': sum(row['id'] in accepted for row in landmarks),
            'landmark_frames_total': len(landmarks),
            'landmarks_remaining': len(remaining_landmarks),
            'scorable_centers': centers,
            'named_identities': identities,
            'life_state_decisions': life,
            'stable_landmark_ids': common,
            'gaps': {
                'frames': max(0, config['frames_per_source'] - sum(row['id'] in accepted for row in items if row['kind'] == 'frame')),
                'landmarks': max(0, config['landmark_frames_per_source'] - sum(row['id'] in accepted for row in landmarks)),
                'scorable_centers': max(0, thresholds['min_scorable_centers_per_source'] - centers),
                'named_identities': max(0, thresholds['min_named_identities_per_source'] - identities),
                'life_state_decisions': max(0, thresholds['min_life_state_decisions_per_source'] - life),
                'shared_landmark_ids': max(0, config['shared_landmark_ids_per_source'] - common),
            },
            'next_assisted_frame_ids': remaining_assisted[:10],
            'next_landmark_frame_ids': remaining_landmarks[:9],
        })
    all_ready = all(all(value == 0 for value in source['gaps'].values()) for source in sources)
    return {'batch_id': batch.name, 'protocol': manifest.get('version'),
            'sources': sources, 'all_gaps_closed': all_ready,
            'gates_ready_for_report': all_ready, 'stage0_complete': False,
            'next_stage_started': False}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    backup_parser = sub.add_parser('backup')
    backup_parser.add_argument('--source-batch', type=Path, required=True)
    backup_parser.add_argument('--downloads', type=Path, default=Path.home() / 'Downloads')
    backup_parser.add_argument('--output', type=Path)
    backup_parser.add_argument('--challenge-selector', type=Path)
    backup_parser.add_argument('--review-intake', type=Path)
    plan_parser = sub.add_parser('plan')
    plan_parser.add_argument('--source-batch', type=Path, required=True)
    plan_parser.add_argument('--output', type=Path)
    migrate_parser = sub.add_parser('migrate')
    migrate_parser.add_argument('--source-batch', type=Path, required=True)
    migrate_parser.add_argument('--batch', type=Path, required=True)
    migrate_parser.add_argument('--downloads', type=Path, default=Path.home() / 'Downloads')
    migrate_parser.add_argument('--receipt', type=Path)
    verify_parser = sub.add_parser('verify')
    verify_parser.add_argument('--source-batch', type=Path, required=True)
    verify_parser.add_argument('--batch', type=Path, required=True)
    verify_parser.add_argument('--receipt', type=Path)
    progress_parser = sub.add_parser('progress')
    progress_parser.add_argument('--batch', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'backup':
        result = backup(args.source_batch, args.downloads, args.output, args.challenge_selector, args.review_intake)
    elif args.command == 'plan':
        result = successor_plan(args.source_batch, args.output)
    elif args.command == 'migrate':
        result = migrate(args.source_batch, args.batch, args.downloads, args.receipt)
    elif args.command == 'verify':
        result = verify(args.source_batch, args.batch, args.receipt)
    else:
        result = progress(args.batch)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
