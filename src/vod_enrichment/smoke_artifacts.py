"""Versioned, independent YOLO observations; API reads never import a model."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import store
from .schema import SmokePositionCandidate

VERSION = 'yolo-smoke-observations-1'


def signature(base, config, root=store.ROOT):
    asset = store.asset_path(config['video']['asset_id'], root)
    stat = asset.stat()
    palette=store.round_dir(base['map_id'],base['round_num'],root)/'omen-colours.json'
    flight=store.round_dir(base['map_id'],base['round_num'],root)/'omen-flight.json'
    return store.digest({'alignment': base.get('alignment', []), 'config': config,
                         'omen_flight':flight.read_text(encoding='utf-8') if flight.exists() else None,
                         'palette':palette.read_text(encoding='utf-8') if palette.exists() else None,
                         'asset': [str(asset.resolve()), stat.st_size, stat.st_mtime_ns],
                         'code': {n: Path(__file__).with_name(n).read_text(encoding='utf-8') for n in
                                  ('smoke_yolo.py', 'smoke_registry.py', 'smoke_centers.py','smoke_layout.py',
                                   'vision.py','alignment.py','attribution_features.py','media.py','pipeline.py','omen_colours.py')}})


def apply(base, directory):
    path = directory / 'yolo-smoke.json'
    if not path.exists():
        return base
    result = copy.deepcopy(base)
    artifact = json.loads(path.read_text(encoding='utf-8'))
    root = directory.parents[2]
    if (artifact.get('map_id'), artifact.get('round_num')) != (base['map_id'], base['round_num']):
        raise ValueError('YOLO observation identity mismatch')
    try:
        config = json.loads((root/'configs'/f"{base['map_id']}.json").read_text(encoding='utf-8'))
        current = signature(base, config, root)
    except (FileNotFoundError, KeyError):
        current = None
    valid = artifact.get('version') == VERSION and current == artifact.get('input_digest')
    result.setdefault('coverage', {})['yolo_smoke'] = {
        'status': 'available' if valid else 'stale', 'model_sha256': artifact.get('model_sha256'),
        'acceptance': artifact.get('acceptance', 'candidate'),
        'detections': artifact.get('detections', 0),
        'processing_coverage': artifact.get('processing_coverage', {}),
    }
    result['smoke_positions'] = copy.deepcopy(artifact.get('positions', [])) if valid else []
    for row in result['smoke_positions']:
        SmokePositionCandidate.model_validate(row)
    artifact_digest=store.digest(artifact)
    result['generation'] = store.digest([base['generation'], artifact_digest, current])
    from .smoke_instances import read_layer
    grouping=read_layer(directory,artifact_digest)
    if not valid:grouping={'status':'stale'}
    result['coverage']['smoke_instances']=grouping
    if grouping.get('artifact_digest'):
        result['generation']=store.digest([result['generation'],grouping['artifact_digest'],grouping['status']])
    return result


def write(mid, number, artifact, root=store.ROOT):
    directory = store.round_dir(mid, number, root)
    if artifact.get('version') != VERSION or (artifact['map_id'], artifact['round_num']) != (mid, number):
        raise ValueError('Invalid YOLO artifact')
    for row in artifact['positions']:
        SmokePositionCandidate.model_validate(row)
    if len({row['id'] for row in artifact['positions']}) != len(artifact['positions']):
        raise ValueError('Duplicate YOLO position ID')
    with store.locked(directory):
        # Validate edits against the candidate generation before replacing anything.
        base = json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
        upstream = store.attributed_base(store.visual_base(base, directory), directory)
        layered = store.skill_base(upstream, directory)
        config = json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        if artifact['input_digest'] != signature(layered, config, root):
            raise store.ConflictError('YOLO source changed during inference')
        candidate = copy.deepcopy(layered)
        candidate['smoke_positions'] = artifact['positions']
        store.materialize(candidate, store.journal(directory))
        store.atomic_json(directory/'yolo-generations'/f'{store.digest(artifact)}.json', artifact)
        store.atomic_json(directory/'yolo-smoke.json', artifact)


def manual_conflicts(base, corrections, disabled):
    original = {p['id']: p for p in base.get('smoke_positions', [])}
    conflicts = []
    for row in corrections:
        if row['revision'] in disabled or row.get('collection') != 'smoke_positions' or row['operation'] != 'upsert':
            continue
        if row.get('position_input_digest') != store.digest(original.get(row['record_id'])):
            conflicts.append({'kind': 'position_input_changed', 'collection': 'smoke_positions',
                              'record_id': row['record_id'], 'revision': row['revision'],
                              'reason': 'YOLO source changed; manual correction preserved for review'})
    return conflicts
