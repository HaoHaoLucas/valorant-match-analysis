"""Immutable prediction-free source packets and append-only independent labels."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from . import store
from .schema import ReferenceAssignment, ReferenceSubmission

SOURCE_FIELDS = {'reference_id', 'map_id', 'round_num', 'category', 'evidence', 'video_window_ms',
                 'coordinate_space', 'coordinate_version', 'instruction', 'stratum', 'source_version'}


def holdout_manifest_path(root: Path = store.ROOT) -> Path:
    """Use the producer's export path, with legacy repository path fallback."""
    current = root.resolve() / 'validation' / 'holdout-manifest.json'
    legacy = root.resolve().parents[1] / 'validation' / 'holdout-manifest.json'
    return current if current.exists() or not legacy.exists() else legacy


def assignment_state(root: Path = store.ROOT) -> dict:
    manifest_path = holdout_manifest_path(root)
    if not manifest_path.exists():
        return {'revision': 0, 'manifest_digest': None, 'rows': []}
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    path = manifest_path.parent / 'reference-assignments.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []
    if [row.get('revision') for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Broken reference assignment sequence')
    if len({row['reference_id'] for row in rows}) != len(rows):
        raise ValueError('Reference slot has multiple assignments')
    manifest_digest = store.digest(manifest)
    if any(row['manifest_digest'] != manifest_digest for row in rows):
        raise store.ConflictError('Frozen holdout manifest changed after source assignment')
    return {'revision': len(rows), 'manifest_digest': manifest_digest, 'rows': rows}


def source_tasks(map_id: str | None = None, round_num: int | None = None,
                 root: Path = store.ROOT) -> list[dict]:
    """Return anonymised source-only holdout tasks.

    These rows contain only the frozen video window and asset pointer. They are
    deliberately kept separate from ``items`` because they have no category,
    geometry, player or ability prediction until a reviewer creates a detail
    reference. Unknown manifest fields are never echoed to the browser.
    """
    path = holdout_manifest_path(root)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = payload.get('round_tasks', [])
    if not isinstance(rows, list):
        raise ValueError('Holdout manifest round_tasks must be a list')
    result = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            raise ValueError('Holdout source task has invalid identity')
        if map_id is not None and row.get('map_id') != map_id:
            continue
        if round_num is not None and row.get('round_num') != round_num:
            continue
        try:
            rid = _key(row['id'])
            mid = row['map_id']; rn = int(row['round_num'])
            store.round_dir(mid, rn, root)
            asset_id = row['asset_id']
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,100}', asset_id):
                raise ValueError('invalid asset id')
            start = float(row['video_start_ms']); end = float(row['video_end_ms'])
            if end <= start or start < 0:
                raise ValueError('invalid video window')
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'Invalid holdout source task {row.get("id")}: {exc}') from exc
        result.append({'reference_id': rid, 'map_id': mid, 'round_num': rn,
                       'asset_id': asset_id, 'video_start_ms': start,
                       'video_end_ms': end, 'mode': str(row.get('mode', 'blind')),
                       'status': str(row.get('status', 'pending'))})
    return result


def detail_reference_slots(map_id: str | None = None, round_num: int | None = None,
                           root: Path = store.ROOT) -> list[dict]:
    """Enumerate fixed slots, including a map's still-unassigned quota slots.

    An unassigned slot has ``round_num=None``. It must remain visible for every
    source round in its map until assignment; dropping it would shrink the
    independent sample denominator and prematurely unlock predictions.
    """
    path = holdout_manifest_path(root)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = payload.get('detail_reference_slots', [])
    if not isinstance(rows, list):
        raise ValueError('Holdout manifest detail_reference_slots must be a list')
    tasks = {row['reference_id']: row for row in source_tasks(root=root)}
    task_maps = {task['map_id'] for task in tasks.values()}
    default_map = payload.get('map_id') or (next(iter(task_maps)) if len(task_maps) == 1 else None)
    assignments = {row['reference_id']: row for row in assignment_state(root)['rows']}
    result = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            raise ValueError('Holdout detail slot has invalid identity')
        rid = _key(row['id'])
        if rid in seen:
            raise ValueError(f'Duplicate holdout detail slot {rid}')
        seen.add(rid)
        mid = row.get('map_id')
        rn = row.get('round_num')
        task_id = row.get('round_task_id') or row.get('task_id')
        assignment = assignments.get(rid)
        if assignment:
            if (assignment['category'] != row.get('category')
                    or (task_id is not None and task_id != assignment['source_task_id'])):
                raise ValueError(f'Holdout assignment contradicts fixed slot {rid}')
            task_id = assignment['source_task_id']
        if task_id:
            if task_id not in tasks:
                raise ValueError(f'Holdout detail slot {rid} has an unknown round task')
            task = tasks[task_id]
            if ((mid is not None and mid != task['map_id'])
                    or (rn is not None and int(rn) != task['round_num'])):
                raise ValueError(f'Holdout detail slot {rid} contradicts its round task')
            mid, rn = task['map_id'], task['round_num']
        else:
            mid = mid or default_map
        if mid is None:
            raise ValueError(f'Holdout detail slot {rid} has no map scope')
        rn = int(rn) if rn is not None else None
        store.round_dir(mid, rn if rn is not None else 1, root)
        if map_id is not None and mid != map_id:
            continue
        if round_num is not None and rn is not None and rn != round_num:
            continue
        category = row.get('category')
        if category not in {'smoke', 'wall'}:
            raise ValueError(f'Invalid holdout detail category for {row.get("id")}')
        result.append({'reference_id': rid, 'slot_id': rid,
                       'round_task_id': task_id, 'map_id': mid, 'round_num': rn,
                       'category': category, 'status': 'assigned' if assignment else str(row.get('status', 'unassigned')),
                       'stratum': row.get('stratum')})
    return result


def assign_source(map_id: str, round_num: int, change: ReferenceAssignment, root: Path = store.ROOT) -> dict:
    """Assign a fixed slot to a frozen source round without creating a label."""
    directory = holdout_manifest_path(root).parent
    with store.locked(directory):
        state = assignment_state(root)
        if state['manifest_digest'] != change.manifest_digest or state['revision'] != change.expected_revision:
            raise store.ConflictError('Reference assignment changed; reload before assigning')
        task = next((row for row in source_tasks(map_id, round_num, root) if row['reference_id'] == change.source_task_id), None)
        if task is None:
            raise ValueError('Source task is not fixed for this map and round')
        slot = next((row for row in detail_reference_slots(map_id, root=root) if row['reference_id'] == change.reference_id), None)
        if slot is None or slot['category'] != change.category:
            raise ValueError('Reference slot category does not match the fixed sample')
        if slot['round_task_id'] is not None or slot['round_num'] is not None:
            raise store.ConflictError('Reference slot already assigned; its identity cannot move')
        row = change.model_dump(mode='json') | {'revision': state['revision'] + 1, 'map_id': map_id,
               'round_num': round_num, 'created_at': datetime.now(timezone.utc).isoformat()}
        with (directory / 'reference-assignments.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush(); os.fsync(stream.fileno())
    packet = next(p for p in packets(map_id, round_num, root) if p['source']['reference_id'] == change.reference_id)
    return {'assignment_revision': row['revision'], 'manifest_digest': state['manifest_digest'], 'packet': packet}


def _manifest_source(reference_id: str, map_id: str, round_num: int, root: Path) -> dict | None:
    """Materialise a frozen source packet for a category-assigned manifest slot."""
    slot = next((r for r in detail_reference_slots(map_id, round_num, root) if r['reference_id'] == reference_id), None)
    if slot is None:
        return None
    if slot['round_num'] != round_num or not slot['round_task_id']:
        raise ValueError(f'Holdout detail slot {reference_id} must be assigned before annotation')
    task = next((r for r in source_tasks(map_id, round_num, root) if r['reference_id'] == slot['round_task_id']), None)
    if task is None:
        raise ValueError(f'Holdout detail slot {reference_id} has no round task')
    return {'reference_id': reference_id, 'map_id': map_id, 'round_num': round_num,
            'category': slot['category'], 'stratum': slot.get('stratum'),
            'source_version': 'holdout-manifest-v1',
            'evidence': [{'asset_id': task['asset_id'], 'video_ms': task['video_start_ms'], 'frame_ms': 1000 / 60}],
            'video_window_ms': {'earliest_ms': task['video_start_ms'], 'latest_ms': task['video_end_ms']},
            'instruction': '仅记录原视频中能确认的技能实例；未知保留 unknown'}


def _directory(map_id: str, round_num: int, root: Path) -> Path:
    return store.round_dir(map_id, round_num, root) / 'references'


def _key(reference_id: str) -> str:
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,150}', reference_id):
        raise ValueError('Invalid reference ID')
    return reference_id


def create_source(source: dict, root: Path = store.ROOT) -> dict:
    """Call at sample freeze time. Predictions and inferred geometry are forbidden."""
    if set(source) - SOURCE_FIELDS:
        raise ValueError('Reference source contains non-source fields or predictions')
    required = {'reference_id', 'map_id', 'round_num', 'category', 'evidence', 'source_version'}
    if not required <= set(source) or not source['evidence']:
        raise ValueError('Reference source needs immutable identity and video evidence')
    from .schema import Evidence, BoundaryWindow
    for evidence in source['evidence']:
        Evidence.model_validate(evidence)
    if source.get('video_window_ms'):
        BoundaryWindow.model_validate(source['video_window_ms'])
    if source['category'] not in {'smoke', 'wall'}:
        raise ValueError('Invalid reference category')
    directory = _directory(source['map_id'], source['round_num'], root)
    path = directory / f'{_key(source["reference_id"])}.source.json'
    with store.locked(directory):
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8')) != source:
                raise store.ConflictError('Frozen reference source is immutable')
        else:
            store.atomic_json(path, source)
    return source


def history(directory: Path, reference_id: str) -> list[dict]:
    path = directory / f'{_key(reference_id)}.annotations.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []
    if [row['revision'] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Broken reference annotation sequence')
    return rows


def packets(map_id: str, round_num: int, root: Path = store.ROOT) -> list[dict]:
    directory = _directory(map_id, round_num, root)
    sources = {}
    for path in sorted(directory.glob('*.source.json')):
        source = json.loads(path.read_text(encoding='utf-8'))
        # Whitelist again on read: legacy files cannot accidentally expose predictions.
        source = {k: v for k, v in source.items() if k in SOURCE_FIELDS}
        if source.get('map_id') != map_id or source.get('round_num') != round_num:
            raise ValueError('Reference source identity mismatch')
        sources[source['reference_id']] = source
    # Assigned manifest slots are immutable source packets even before a file
    # or annotation exists. Reading must neither create labels nor omit them.
    for slot in detail_reference_slots(map_id, round_num, root):
        if slot['round_num'] != round_num or not slot['round_task_id']:
            continue
        frozen = _manifest_source(slot['reference_id'], map_id, round_num, root)
        if slot['reference_id'] in sources and sources[slot['reference_id']] != frozen:
            raise ValueError('Reference source contradicts its frozen holdout slot')
        sources[slot['reference_id']] = frozen
    rows = []
    for source in sorted(sources.values(), key=lambda row: row['reference_id']):
        changes = history(directory, source['reference_id'])
        rows.append({'source': source, 'source_digest': store.digest(source), 'revision': len(changes),
                     'submitted': bool(changes), 'annotation': changes[-1]['record'] if changes else None})
    return rows


def prediction_gate(map_id: str, round_num: int, packet_rows: list[dict], *,
                    tasks: list[dict] | None = None, slots: list[dict] | None = None,
                    root: Path = store.ROOT) -> dict:
    """Unlock only after the fixed round sample is actually submitted.

    Manifest status/reference fields are scheduling metadata, not annotation
    evidence. An unknown annotation counts as submitted; a missing one does
    not. Unassigned map slots could still belong to this round and keep it
    blind. Non-manifest fixtures retain the original all-packets rule.
    """
    tasks = source_tasks(map_id, round_num, root) if tasks is None else tasks
    slots = detail_reference_slots(map_id, round_num, root) if slots is None else slots
    submitted = {row['source']['reference_id'] for row in packet_rows if row['submitted']}
    missing_packets = {row['source']['reference_id'] for row in packet_rows if not row['submitted']}
    assigned = [slot for slot in slots if slot['round_num'] == round_num and slot['round_task_id']]
    unassigned = [slot['reference_id'] for slot in slots if slot['round_num'] is None or not slot['round_task_id']]
    required = {slot['reference_id'] for slot in assigned}
    pending = sorted(missing_packets | (required - submitted))
    unfinished_tasks = []
    for task in tasks:
        task_slots = {slot['reference_id'] for slot in assigned if slot['round_task_id'] == task['reference_id']}
        if not task_slots or not task_slots <= submitted:
            unfinished_tasks.append(task['reference_id'])
    manifest_scope = bool(tasks or slots)
    ready = bool(packet_rows) and not pending and not unassigned and not unfinished_tasks
    return {'scope': 'fixed_manifest' if manifest_scope else 'source_packets',
            'predictions_allowed': ready, 'required_slot_count': len(required),
            'submitted_slot_count': len(required & submitted), 'pending_reference_ids': pending,
            'unassigned_slot_ids': sorted(unassigned), 'unfinished_source_task_ids': sorted(unfinished_tasks)}


def append(map_id: str, round_num: int, submission: ReferenceSubmission, root: Path = store.ROOT) -> dict:
    directory = _directory(map_id, round_num, root)
    path = directory / f'{_key(submission.reference_id)}.source.json'
    if not path.exists():
        frozen = _manifest_source(submission.reference_id, map_id, round_num, root)
        if frozen is not None:
            create_source(frozen, root)
    with store.locked(directory):
        path = directory / f'{_key(submission.reference_id)}.source.json'
        source = json.loads(path.read_text(encoding='utf-8'))
        if source.get('map_id') != map_id or source.get('round_num') != round_num:
            raise ValueError('Reference source identity mismatch')
        changes = history(directory, submission.reference_id)
        if store.digest(source) != submission.source_digest or len(changes) != submission.expected_revision:
            raise store.ConflictError('Independent reference changed; reload before saving')
        row = submission.model_dump(mode='json') | {'revision': len(changes) + 1,
               'created_at': datetime.now(timezone.utc).isoformat()}
        with (directory / f'{submission.reference_id}.annotations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return {'reference_id': submission.reference_id, 'submitted': True, 'revision': row['revision'],
                'source_digest': submission.source_digest, 'annotation': row['record']}
