"""Immutable Veto refresh bundle: assisted human labels and opt-in assistant weak candidates.

This experimental build preserves original ledgers and held-out allocations. Neither
public nor assistant candidates become human ground truth or independent benchmarks.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image
from .agent_identity_bundle_loader import (PREPROCESSING_CONTRACT, IGNORE_IDENTITY,
    _expected_targets, compact_square_rgb128_v1, file_sha256, pixel_sha256,
    AgentIdentityBundleDataset)


def normalized_series(value):
    return str(value).replace('vlr-', '').replace('rib-', '').split('-m')[0]


def source_aliases(row):
    raw = row.get('provenance', {}).get('original_record', {})
    aliases = {normalized_series(record.get(key)) for record in (row, raw)
        for key in ('series_id', 'rib_series_id', 'map_id', 'rib_map_id') if record.get(key)}
    if not aliases and row.get('group_id'):
        aliases.add(normalized_series(row['group_id']))
    return aliases


def embargoed(row):
    values = [row.get('series_id'), row.get('rib_series_id'), row.get('map_id'), row.get('rib_map_id')]
    return any(normalized_series(v) in ('288', '698913', '272', '912', '274', '1866', '270') for v in values)


def assign_targets(row, classes):
    identity, readability = _expected_targets(row, classes)
    if not row['geometry_eligible'] or row['pool'] in ('review', 'excluded'):
        identity, readability = IGNORE_IDENTITY, -1.0
    row.update(identity_target=identity, identity_mask=identity != IGNORE_IDENTITY,
               readability_target=readability, readability_mask=readability >= 0)


def protect_new_rows(old, added):
    """Human corrections precede all weak data; duplicate/conflicting pixels never train."""
    added_ids = {id(r) for r in added}
    tables = {k: {} for k in ('native_pixel_sha256', 'pixel_sha256')}
    human_frame_exceptions = {}
    for r in old + added:
        raw = r.get('provenance', {}).get('original_record', {})
        provenance = raw.get('provenance', {})
        frame = r.get('source_frame_sha256') or raw.get('source_frame_sha256') or provenance.get('source_frame_sha256')
        if r['trust'] == 'human' and not r.get('geometry_eligible', True) and frame:
            human_frame_exceptions[frame] = r['sample_id']
    parent = {}
    def find(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]
    for record in old + added:
        aliases = sorted(source_aliases(record))
        if aliases:
            for alias in aliases[1:]:
                parent[find(alias)] = find(aliases[0])
    embargo_components = {find(value) for value in tuple(parent)
        if embargoed({'series_id': value})}
    groups = {}
    ordered = sorted(old + added, key=lambda r: (r['trust'] != 'human', r['split'] != 'development'))
    for r in ordered:
        reasons = []
        if r['trust'] == 'assistant_weak' and r.get('source_frame_sha256') in human_frame_exceptions:
            reasons.append('human_geometry_exception_source_frame_preserved')
        for key, table in tables.items():
            value = r.get(key)
            if value and value in table:
                prior = table[value]
                if id(r) not in added_ids and id(prior) not in added_ids:
                    continue
                if prior.get('agent') != r.get('agent'):
                    # A human label never becomes a weak override. Conflicting
                    # human references are retained outside supervised training.
                    reasons.append('duplicate_pixel_label_conflict')
                    if prior['trust'] == 'human' and r['trust'] == 'human':
                        prior.update(split=None, pool='review', training_eligible=False)
                        prior.setdefault('allocation_reasons', []).append('duplicate_pixel_label_conflict')
                elif id(r) in added_ids or id(prior) in added_ids:
                    reasons.append('duplicate_pixels_preserved_not_trained')
            if value:
                table.setdefault(value, r)
        aliases = {find(alias) for alias in source_aliases(r)}
        if id(r) in added_ids and r['split'] == 'train' and (embargoed(r) or aliases & embargo_components):
            reasons.append('heldout_series_embargo')
        if r['split'] and any(alias in groups and groups[alias] != r['split'] for alias in aliases):
            reasons.append('source_series_cross_split')
        if reasons:
            r.update(split=None, pool='review', training_eligible=False)
            r.setdefault('allocation_reasons', []).extend(reasons)
        if r['split']:
            for alias in aliases:
                groups[alias] = r['split']


def build(old_manifest, human_manifest, weak_manifests, out, *, allow_assistant_weak=False):
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output must be empty')
    out.mkdir(parents=True, exist_ok=True)
    old_path, human_path = Path(old_manifest).resolve(), Path(human_manifest).resolve()
    old = json.loads(old_path.read_text(encoding='utf-8-sig'))
    manifest = copy.deepcopy(old)
    classes = sorted(old['target_agents']) + ['non_player']
    manifest.update(experimental_classes=classes, available_agents=classes[:-1], missing_agents=[])
    receipts = []
    for p in [old_path, human_path, *map(Path, weak_manifests)]:
        receipts.append(dict(path=str(p.resolve()), sha256=file_sha256(p)))
    rows = manifest['samples']
    jobs = {}
    for r in rows:
        for field in ('native_crop_path', 'crop_path'):
            relative = r.get(field)
            if not relative:
                continue
            relative_path = Path(relative)
            if relative_path.is_absolute() or '..' in relative_path.parts or not (old_path.parent / relative_path).resolve().is_relative_to(old_path.parent):
                raise ValueError('Old crop path escapes source bundle')
            expected = r.get('native_crop_sha256' if field == 'native_crop_path' else 'crop_sha256')
            jobs[relative] = (old_path.parent / relative, expected)
    def copy_old(job):
        relative, (source, expected) = job
        if not expected or file_sha256(source) != expected:
            raise ValueError('Old source crop hash mismatch')
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_sha256(target) != expected:
            raise ValueError('Copied crop hash mismatch')
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(copy_old, jobs.items()))
    added = []
    for path, human in [(human_path, True), *[(Path(p).resolve(), False) for p in weak_manifests]]:
        packet = json.loads(path.read_text(encoding='utf-8-sig'))
        for raw in packet['samples'] + packet.get('excluded', []):
            label = raw.get('label', {})
            agent = label.get('agent') if human else raw.get('agent', 'veto')
            geometry = raw.get('geometry_eligible', raw.get('eligible_for_weak_training', raw.get('eligible', False)))
            ready = raw.get('reviewed', False) if human else allow_assistant_weak and raw.get('eligible_for_weak_training', raw.get('eligible', False))
            origin = raw.get('split', 'train')
            split = 'development' if origin in ('development', 'development_candidate', 'validation', 'test', 'independent_test') or embargoed(raw) else 'train'
            readable = ('readable' if label.get('agent_readable') is True else 'unreadable' if label.get('agent_readable') is False else None) if human else None
            pool = ('development' if split == 'development' else 'strong_train' if agent in classes else 'readability') if human else 'weak_train'
            if not geometry or not ready or (not human and split == 'development'):
                split, pool = None, 'review'
            native = Path(raw['native_path'])
            if not native.is_absolute():
                native = path.parent / native
            r = dict(sample_id=('refresh-human:' if human else 'refresh-assistant:')+raw['sample_id'],
                agent=agent, candidate_agent=raw.get('candidate_agent', agent) if human else agent, is_player=label.get('is_player') if human else None,
                readability=readable, trust='human' if human else 'assistant_weak',
                label_trust='human' if human else 'assistant_weak', split=split, pool=pool,
                origin_split=origin, series_id=raw.get('series_id'), rib_series_id=raw.get('rib_series_id'),
                map_id=raw.get('map_id'), rib_map_id=raw.get('rib_map_id'),
                group_id=raw.get('series_id', raw.get('map_id', raw['sample_id'])),
                geometry_eligible=bool(geometry), identity_eligible=bool(raw.get('identity_eligible', agent in classes)),
                training_eligible=split=='train', allocation_reasons=[raw['exclusion_reason']] if raw.get('exclusion_reason') else [], source='veto_refresh_human' if human else 'veto_refresh_assistant',
                provenance=dict(original_record=raw, input_manifest_sha256=file_sha256(path)),
                source_frame_sha256=raw.get('source_frame_sha256', raw.get('provenance', {}).get('source_frame_sha256')),
                source_box_xyxy=raw.get('source_box_xyxy', raw.get('provenance', {}).get('source_box_xyxy')),
                color=raw.get('color', raw.get('colour', 'unknown')), event=raw.get('event', raw.get('event_block', 'unknown')))
            if native.exists():
                digest = file_sha256(native)
                expected = raw.get('native_sha256', raw.get('provenance', {}).get('native_sha256'))
                if not expected or expected != digest:
                    raise ValueError('Native source changed')
                relative = 'images/native/'+digest+'.png'
                target = out / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(native, target)
                with Image.open(native) as im:
                    standard = compact_square_rgb128_v1(im)
                    npix, spix = pixel_sha256(im), pixel_sha256(standard)
                standard_relative = 'images/rgb128/'+spix+'.png'
                standard_path = out / standard_relative
                standard_path.parent.mkdir(parents=True, exist_ok=True)
                standard.save(standard_path)
                r.update(native_crop_path=relative, native_crop_sha256=digest, native_pixel_sha256=npix,
                    crop_path=standard_relative, crop_sha256=file_sha256(standard_path), pixel_sha256=spix)
            else:
                r.update(split=None, pool='review', training_eligible=False, geometry_eligible=False)
                r['allocation_reasons'].append('source_native_missing_preserved')
            added.append(r)
    protect_new_rows(rows, added)
    rows.extend(added)
    for r in rows:
        assign_targets(r, classes)
    manifest['classes'] = classes
    manifest['readiness'] = dict(experimental_only=True, active_enabled=False, calibrated=False,
        missing_target_agents=[], independent_benchmark=False,
        limitations=['Veto has assisted human and assistant weak labels; no independent benchmark.',
        'Weak supervision is unverified; human training fit is not generalization.',
        'Development is retained and cannot select epochs or calibrate thresholds.'])
    axes = ('agent', 'source', 'color', 'event', 'trust', 'split', 'pool')
    grouped = Counter(tuple(str(r.get(k, 'unknown')) for k in axes) for r in rows)
    manifest['inventory_by_class_source_color_event_trust_split'] = [dict(zip(axes, key), rows=count)
        for key, count in sorted(grouped.items())]
    manifest['training_counts'] = {field: dict(Counter(str(r.get(field)) for r in rows if r['split'] == 'train'))
        for field in ('agent', 'source', 'color', 'event', 'trust', 'pool')}
    manifest.update(records='records.jsonl', source_manifests=receipts,
        refresh_policy=dict(assistant_weak_opt_in=allow_assistant_weak, human_corrections_preserved=True,
            development_never_training=True, independent_benchmark=False),
        counts={field: dict(Counter(str(r.get(field)) for r in rows)) for field in ('agent','source','color','event','trust','pool','split')})
    (out/'records.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    (out/'labels.json').write_text(json.dumps(dict(classes=classes, target_agents=manifest['target_agents']), indent=2), encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Experimental Veto refresh bundle', '',
        f'Classes: {len(classes)-1} agents + non_player; no production activation.',
        'Assisted human labels, public weak labels and assistant weak labels remain distinct.',
        'Native bytes are copied; existing RGB128 bytes are copied; new squares use one bilinear resize.',
        'Held-out source series, duplicate pixels, human geometry exceptions and rejected candidates remain recorded.',
        '', '| Class | Training rows |', '|---|---:|']
    lines += [f'| {agent} | {count} |' for agent, count in sorted(manifest['training_counts']['agent'].items())]
    lines += ['', 'Counts by source, color, event, trust and split, image hashes and packet hashes are in manifest.json.',
        'Training rows measure fitting; weak agreement is not ground truth. Development does not select epochs or thresholds.']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    for receipt in receipts:
        if file_sha256(receipt['path']) != receipt['sha256']:
            raise ValueError('Input manifest changed during build')
    # Semantic/split checks do not mutate any source files.
    AgentIdentityBundleDataset(out/'manifest.json', allow_weak=True, allow_assistant_weak=allow_assistant_weak)
    AgentIdentityBundleDataset(out/'manifest.json', split='development')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-manifest', required=True); p.add_argument('--human-manifest', required=True)
    p.add_argument('--weak-manifest', action='append', default=[]); p.add_argument('--out', required=True)
    p.add_argument('--allow-assistant-weak', action='store_true')
    a = p.parse_args()
    m = build(a.old_manifest, a.human_manifest, a.weak_manifest, a.out, allow_assistant_weak=a.allow_assistant_weak)
    print(json.dumps(m['counts']))

if __name__ == '__main__':
    main()
