"""Compose versioned mechanism, map scale and round evidence without mutating them.

Legacy per-round models remain readable. Shared bindings pin content digests;
changing a clock invalidates dependent measurements, not official constants.
"""
from __future__ import annotations

import copy
import json
import re

from . import store
from .store import digest

MECHANICS = {'version', 'status', 'ability_id', 'match_patch', 'patch_evidence',
             'applicable_maps', 'parameters', 'parameter_sources', 'calibration_references',
             'event_semantics', 'event_semantics_evidence', 'alignment_dependencies'}
SCALE = {'version', 'status', 'map_id', 'coordinate_version', 'metric_scale_evidence',
         'distance_unit', 'plot_to_game_units', 'distance_error_units'}
ROUND = {'input_alignment_version', 'distances', 'height_bounds'}


def _read(path):
    row = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(row, dict):
        raise ValueError('Parameter artifact must be an object')
    return row


def _artifact(root, folder, ref, allowed):
    name = ref.get('id', '')
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,120}', name):
        raise ValueError('Invalid parameter artifact identifier')
    row = _read(root / 'calibration' / folder / f'{name}.json')
    if set(row) - allowed:
        raise ValueError(f'Unexpected {folder} fields: {sorted(set(row) - allowed)}')
    if not row.get('version') or ref.get('digest') != digest(row):
        raise ValueError(f'Stale {folder} content binding: {name}')
    return row


def resolve_models(payload, root):
    """Read-only composition. No binding means the old on-disk contract applies."""
    mid, rn = payload['map_id'], payload['round_num']
    binding = root / 'calibration/smoke-rounds' / mid / f'r{rn:03d}.json'
    if not binding.exists():
        legacy = root / 'calibration/smoke-mechanisms' / mid / f'r{rn:03d}.json'
        models = _read(legacy) if legacy.exists() else {}
        if any(not isinstance(model, dict) for model in models.values()):
            raise ValueError('Mechanism model must be an object')
        return models
    packet = _read(binding)
    if packet.get('schema_version') != 1 or not isinstance(packet.get('models'), dict):
        raise ValueError('Unknown smoke parameter binding schema')
    result = {}
    for ability, refs in packet['models'].items():
        if not isinstance(refs, dict) or any(not isinstance(refs.get(key), dict)
                for key in ('mechanics', 'map_scale', 'round_evidence')):
            raise ValueError('Incomplete shared parameter binding')
        mechanism = _artifact(root, 'mechanics', refs['mechanics'], MECHANICS)
        scale = _artifact(root, 'map-scales', refs['map_scale'], SCALE)
        evidence = refs['round_evidence']
        if set(evidence) - ROUND:
            raise ValueError('Round evidence cannot override mechanism or map parameters')
        blockers = []
        if mechanism.get('ability_id') != ability:
            blockers.append('mechanism_ability_conflict')
        if scale.get('map_id') != mid:
            blockers.append('scale_map_mismatch')
        if scale.get('status') != 'reviewed':
            blockers.append('metric_scale_unverified')
        dependencies = mechanism.get('alignment_dependencies', [])
        # Calibrated shared values must name the clocks used to fit them.
        has_fit = any(p.get('kind') == 'calibrated' for p in mechanism.get('parameter_sources', {}).values())
        calibrated_refs = [r for r in mechanism.get('calibration_references', [])
                           if any(r.get('id') in p.get('reference_ids', [])
                                  for p in mechanism.get('parameter_sources', {}).values()
                                  if p.get('kind') == 'calibrated')]
        dependency_keys = {(d.get('map_id'), d.get('round_num')) for d in dependencies}
        if has_fit and (not calibrated_refs or any((r.get('map_id'), r.get('round_num')) not in dependency_keys
                                                   for r in calibrated_refs)):
            blockers.append('calibration_alignment_dependencies_missing')
        for dep in dependencies:
            if dep.get('map_id') not in {'270-m1', '270-m2'} or not isinstance(dep.get('round_num'), int):
                blockers.append('calibration_source_scope_conflict')
                continue
            current, _ = store.load(dep['map_id'], dep['round_num'], root)
            if not current or digest(current['alignment']) != dep.get('alignment_version'):
                blockers.append('calibration_source_alignment_changed')
            elif current.get('coverage', {}).get('alignment_review', {}).get('status') == 'pending_reprocess':
                blockers.append('calibration_source_alignment_changed')
        model = copy.deepcopy(mechanism)
        model.update({key: value for key, value in scale.items() if key not in {'version', 'status', 'map_id'}})
        model.update(copy.deepcopy(evidence))
        model['version'] = digest([mechanism, scale, evidence])
        model['component_versions'] = {'mechanics': mechanism['version'], 'map_scale': scale['version'],
                                       'round_evidence': digest(evidence)}
        model['dependency_blockers'] = sorted(set(blockers))
        result[ability] = model
    return result
