"""Portable, auditable identity crop package; organization never confirms labels.

Public candidates remain weak supervision. All source rows are retained, including
excluded rows, and all usable squares are copied together with one RGB128 resize.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

from .agent_identity_data import LABEL_AGENTS
from .agent_identity_bundle_loader import PREPROCESSING_CONTRACT, compact_square_rgb128_v1, pixel_sha256

VERSION = 'agent-identity-unified-bundle-1'
TARGET_AGENTS = tuple(a for a in LABEL_AGENTS if a != 'miks')
POOLS = ('strong_train', 'weak_train', 'development', 'readability', 'negative', 'review', 'excluded')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _provenance(path, row):
    return dict(input_manifest_path=str(Path(path).resolve()), original_record=row)


def public_record(row, path):
    crop = row.get('compact_crop', {})
    reasons = []
    if row.get('candidate_agent') not in TARGET_AGENTS:
        reasons.append('outside_target_agents')
    if not crop.get('path'):
        reasons.append('compact_square_unavailable:' + crop.get('status', 'not_processed'))
    eligible = (bool(crop.get('path')) and crop.get('default_gallery_eligible') is True
                and (crop.get('model_score') or 0) >= .75 and not reasons)
    if not eligible and crop.get('path') and not reasons:
        reasons.append('mandatory_geometry_or_low_confidence_review')
    flags = sorted(set(crop.get('flags', []) + row.get('cleaning', {}).get('warnings', [])
                       + row.get('cleaning', {}).get('assistant_visual_flags', [])))
    agent = row.get('candidate_agent')
    return dict(sample_id='public:' + row['sample_id'], origin_sample_id=row['sample_id'], source='public',
                agent=agent, candidate_agent=agent, is_player=None, readability=None,
                label_trust='public_weak', trust='public_weak', review_state='pending',
                origin_split=row.get('original_split', row.get('split')), series_id=row.get('series_id'),
                group_id=row.get('group_id', row.get('source_id')),
                quota_group_id=row.get('quota_group_id') or ':'.join(str(row.get(k) or '') for k in ('source_id', 'parent_frame', 'candidate_agent')),
                parent_frame=row.get('parent_frame'), pool='weak_train' if eligible else ('review' if crop.get('path') and agent in TARGET_AGENTS else 'excluded'),
                allocation_reasons=reasons, risk_flags=flags, geometry_eligible=eligible,
                identity_eligible=eligible, training_eligible=eligible,
                _native_path=crop.get('path'), _native_sha256=crop.get('sha256'),
                _pixel_sha256=crop.get('pixel_sha256'), provenance=_provenance(path, row))


def local_record(row, path):
    agent = row.get('agent')
    player, readability = row.get('is_player'), row.get('readability')
    native = row.get('native_path') or row.get('native_crop_path')
    masks = row.get('target_masks', {})
    reasons = list(row.get('exclusion_reasons', []))
    if row.get('exclusion_reason'):
        reasons.append(row['exclusion_reason'])
    identity = bool(row.get('identity_eligible')) and agent in TARGET_AGENTS and player is True and readability == 'readable'
    is_human = row.get('label_trust') in ('human', 'human_verified', 'human_confirmed')
    if not is_human:
        reasons.append('local_label_not_human_confirmed')
    split = row.get('split')
    if not native or not is_human:
        pool = 'excluded'
    elif split in ('development', 'validation', 'independent_test', 'test'):
        pool = 'development'
    elif player is False and masks.get('is_player', True):
        pool = 'negative'
    elif readability == 'unreadable' and masks.get('readability', True):
        pool = 'readability'
    elif identity:
        pool = 'strong_train'
    elif player is True and readability == 'readable' and masks.get('readability', True):
        pool = 'readability'
        reasons.append('identity_unknown_readability_supervision_only')
    else:
        pool = 'review'
        reasons.append('identity_target_unavailable')
    return dict(sample_id='local:' + row['sample_id'], origin_sample_id=row['sample_id'], source='local',
                agent=agent, is_player=player, readability=readability, label_trust='human' if is_human else row.get('label_trust'),
                trust='human' if is_human else row.get('label_trust'), review_state='human_verified' if is_human else 'pending',
                origin_split=split, series_id=row.get('series_id'), group_id=row.get('group_id') or row.get('event_block'),
                quota_group_id=row.get('quota_group_id') or row.get('group_id') or row['sample_id'],
                parent_frame=row.get('parent_frame'), pool=pool, allocation_reasons=reasons,
                risk_flags=row.get('risk_flags', []), identity_eligible=identity,
                geometry_eligible=bool(native), training_eligible=pool in ('strong_train', 'negative', 'readability'),
                _native_path=native, _native_sha256=row.get('native_sha256'),
                _pixel_sha256=row.get('pixel_sha256'), provenance=_provenance(path, row))


def materialize(row, source_manifest, out):
    """Verify each recorded source hash before producing two self-contained images."""
    source_path = row.pop('_native_path', None)
    expected_hash = row.pop('_native_sha256', None)
    expected_pixels = row.pop('_pixel_sha256', None)
    if not source_path:
        return
    path = Path(source_path)
    if not path.is_absolute():
        path = Path(source_manifest).parent / path
    if not expected_hash or digest(path) != expected_hash:
        raise ValueError(f"Native source hash mismatch or absent: {row['sample_id']}")
    with Image.open(path) as opened:
        if opened.mode != 'RGB':
            raise ValueError(f"Native source must already be RGB: {row['sample_id']}")
        image = opened.copy()
    if image.width != image.height:
        raise ValueError(f"Native image is not square: {row['sample_id']}")
    native_pixel = pixel_sha256(image)
    if expected_pixels and expected_pixels != native_pixel:
        raise ValueError(f"Native pixel hash mismatch: {row['sample_id']}")
    standard = compact_square_rgb128_v1(image)
    standard_pixel = pixel_sha256(standard)
    native_relative = f'images/native/{expected_hash}.png'
    standard_relative = f'images/rgb128/{standard_pixel}.png'
    if not (out/native_relative).exists():
        shutil.copyfile(path, out/native_relative)
    if not (out/standard_relative).exists():
        standard.save(out/standard_relative)
    row.update(native_crop_path=native_relative, native_path=native_relative,
               native_crop_sha256=digest(out/native_relative), native_sha256=digest(out/native_relative),
               native_pixel_sha256=native_pixel, native_size_px=list(image.size),
               crop_path=standard_relative, standard_path=standard_relative,
               crop_sha256=digest(out/standard_relative), standard_sha256=digest(out/standard_relative),
               crop_pixel_sha256=standard_pixel, pixel_sha256=standard_pixel, standard_pixel_sha256=standard_pixel)
    row['provenance'].update(source_native_path=str(path.resolve()), source_native_sha256=expected_hash,
                             source_native_mode='RGB', native_copy_byte_verified=True)


def deduplicate(rows):
    """Quarantine both sides of conflicts; development wins harmless duplicates."""
    groups = defaultdict(list)
    for row in rows:
        if row.get('native_pixel_sha256'):
            groups[('native', row['native_pixel_sha256'])].append(row)
            groups[('standard', row['crop_pixel_sha256'])].append(row)
    conflicts = set()
    for peers in groups.values():
        labels = {('agent', r['agent']) if r.get('agent') else ('non_player', False)
                  if r.get('is_player') is False else ('unknown', None) for r in peers}
        known = {label for label in labels if label[0] != 'unknown'}
        if len(known) > 1:
            conflicts.update(r['sample_id'] for r in peers)
    for row in rows:
        if row['sample_id'] in conflicts:
            row.update(pool='excluded', training_eligible=False)
            row['allocation_reasons'].append('identical_pixels_conflicting_labels')
    # Connected components include standard-only collisions as well as native duplicates.
    representatives = {r['sample_id']: r['sample_id'] for r in rows}
    def find(key):
        while representatives[key] != key:
            key = representatives[key]
        return key
    for peers in groups.values():
        for row in peers[1:]:
            a, b = find(peers[0]['sample_id']), find(row['sample_id'])
            representatives[b] = a
    components = defaultdict(list)
    for row in rows:
        components[find(row['sample_id'])].append(row)
    for peers in components.values():
        if len(peers) < 2 or any(r['sample_id'] in conflicts for r in peers):
            continue
        winner = min(peers, key=lambda r: (r['pool'] != 'development', r['label_trust'] != 'human',
                                          not r['training_eligible'], r['sample_id']))
        winner['alias_sample_ids'] = [r['sample_id'] for r in peers if r is not winner]
        for row in peers:
            if row is not winner:
                row['pre_dedup_pool'] = row['pool']
                row.update(pool='excluded', training_eligible=False, duplicate_of=winner['sample_id'])
                row['allocation_reasons'].append('identical_pixels_same_label_alias')
    # Frame-family overlap is excluded rather than inventing an independent split.
    dev_groups = {r['group_id'] for r in rows if r['pool'] == 'development' and r.get('group_id')}
    for row in rows:
        if row['training_eligible'] and row.get('group_id') in dev_groups:
            row.update(pool='excluded', training_eligible=False)
            row['allocation_reasons'].append('development_group_overlap')


def gallery(rows, out):
    entries = [{k: r.get(k) for k in ('sample_id', 'agent', 'source', 'label_trust', 'split', 'pool',
                                     'native_crop_path', 'crop_path', 'risk_flags', 'allocation_reasons')} for r in rows]
    page = '''<!doctype html><meta charset="utf-8"><title>Unified identity data</title>
<style>body{font:15px system-ui;background:#eef1f4;margin:20px}header{position:sticky;top:0;background:white;padding:12px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(325px,1fr));gap:10px}article{background:white;padding:12px;overflow-wrap:anywhere}img{width:128px;height:128px;object-fit:contain;image-rendering:auto}figure{display:inline-block;margin:5px}figcaption{font-size:12px}select,button{padding:5px;margin:4px}</style>
<header><b>Identity data: experimental candidates</b><p>Public labels remain weak; no independent test or training result is claimed. Native squares and explicit RGB128 resize.</p><span id="filters"></span><button id="prev">Previous</button><button id="next">Next</button><span id="count"></span></header><main></main>
<script>const rows=__DATA__;let page=0;const filters={};for(const key of ['source','label_trust','split','pool','agent']){const select=document.createElement('select');select.add(new Option('All '+key,''));for(const value of [...new Set(rows.map(r=>r[key]).filter(Boolean))].sort())select.add(new Option(value,value));select.onchange=()=>{page=0;render()};filters[key]=select;document.querySelector('#filters').append(select)}
function render(){const selected=rows.filter(r=>Object.entries(filters).every(([k,s])=>!s.value||r[k]===s.value));const pages=Math.max(1,Math.ceil(selected.length/40));page=Math.min(Math.max(0,page),pages-1);const main=document.querySelector('main');main.replaceChildren();for(const r of selected.slice(page*40,page*40+40)){const a=document.createElement('article'),t=document.createElement('b');t.textContent=(r.agent||'unknown')+' / '+r.pool;a.append(t);for(const [path,label] of [[r.native_crop_path,'原生像素方图（最近邻放大预览）'],[r.crop_path,'训练输入128：一次双线性缩放']])if(path){const f=document.createElement('figure'),im=new Image(),c=document.createElement('figcaption');im.src=path;im.style.imageRendering=path===r.native_crop_path?'pixelated':'auto';im.loading='lazy';c.textContent=label;f.append(im,c);a.append(f)}const p=document.createElement('p');p.textContent=[r.sample_id,r.source,r.label_trust,r.split,...r.risk_flags,...r.allocation_reasons].filter(Boolean).join(' · ');a.append(p);main.append(a)}document.querySelector('#count').textContent=selected.length+' rows / '+(page+1)+' of '+pages;document.querySelector('#prev').disabled=page===0;document.querySelector('#next').disabled=page===pages-1}document.querySelector('#prev').onclick=()=>{page--;render()};document.querySelector('#next').onclick=()=>{page++;render()};render();</script>'''
    (out/'index.html').write_text(page.replace('__DATA__', json.dumps(entries, ensure_ascii=False).replace('</', '<\\/')), encoding='utf-8')


def run(public, local, out, cleaning_ledger=None, full_audit=None):
    public, local, out = Path(public), Path(local), Path(out)
    paths = [p for p in (public, local, Path(cleaning_ledger) if cleaning_ledger else None,
                         Path(full_audit) if full_audit else None) if p]
    source_hashes = {str(p.resolve()): digest(p) for p in paths}
    public_data, local_data = read(public), read(local)
    rows = [public_record(r, public) for r in public_data['samples']]
    rows += [local_record(r, local) for r in local_data['samples'] + local_data.get('excluded', [])]
    # Keep every original public row even if cleaning discarded it before compact cropping.
    seen = {r['origin_sample_id'] for r in rows if r['source'] == 'public'}
    for ledger_path in (cleaning_ledger, full_audit):
        if not ledger_path:
            continue
        for raw in read(ledger_path)['samples']:
            if raw['sample_id'] in seen:
                continue
            seen.add(raw['sample_id'])
            row = public_record(raw, ledger_path)
            row.update(pool='excluded', training_eligible=False)
            row['allocation_reasons'].extend(raw.get('cleaning', {}).get('reasons', []))
            row['allocation_reasons'].append('not_selected_for_compact_candidate_pool')
            rows.append(row)
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source sample IDs')
    out.mkdir(parents=True, exist_ok=False)
    (out/'images/native').mkdir(parents=True)
    (out/'images/rgb128').mkdir(parents=True)
    for index, row in enumerate(rows):
        materialize(row, row['provenance']['input_manifest_path'], out)
        row['provenance']['input_manifest_sha256'] = source_hashes[row['provenance']['input_manifest_path']]
        if index and index % 2000 == 0:
            print(f'Packaged {index}/{len(rows)} records', flush=True)
    deduplicate(rows)
    available = [a for a in TARGET_AGENTS if any(r['agent'] == a and r['pool'] in ('strong_train', 'weak_train') for r in rows)]
    # Keep the historical target contract unless the bundle has Hush supervision.
    targets = [a for a in TARGET_AGENTS if a != 'hush' or a in available]
    experimental = available + ['non_player']
    for row in rows:
        row['split'] = 'development' if row['pool'] == 'development' else 'train' if row['training_eligible'] else None
        # Identity and readability are separate targets. Weak public identity never asserts readability truth.
        target = row['agent'] if row['agent'] in available and row['identity_eligible'] else 'non_player' if row.get('is_player') is False else None
        row['identity_mask'] = target is not None and row['pool'] in ('strong_train', 'weak_train', 'development', 'negative')
        row['identity_target'] = experimental.index(target) if row['identity_mask'] else -100
        row['readability_mask'] = row['label_trust'] == 'human' and row['is_player'] is True and row['readability'] in ('readable', 'unreadable') and row['pool'] not in ('review', 'excluded')
        row['readability_target'] = int(row['readability'] == 'readable') if row['readability_mask'] else -1
        row['preprocessing_contract'] = PREPROCESSING_CONTRACT['version']
        row['formal_geometry_accepted'] = False
        row['human_scale_verified'] = (row['source'] == 'local' and
            row['provenance']['original_record'].get('crop', {}).get('scale_verified') is True)
    counts = dict(total=len(rows), pools={pool: sum(r['pool'] == pool for r in rows) for pool in POOLS},
                  sources=dict(Counter(r['source'] for r in rows)),
                  unique_native_images=len({r['native_crop_path'] for r in rows if r.get('native_crop_path')}),
                  unique_standard_images=len({r['crop_path'] for r in rows if r.get('crop_path')}),
                  classes={agent: {pool: sum(r['agent'] == agent and r['pool'] == pool for r in rows) for pool in POOLS} for agent in TARGET_AGENTS},
                  independent_quota_groups={pool: len({r['quota_group_id'] for r in rows if r['pool'] == pool}) for pool in POOLS})
    labels = dict(target_agents=targets, excluded_agents=['miks'], classes=targets+['non_player'],
                  experimental_classes=experimental, available_agents=available,
                  missing_agents=[a for a in targets if a not in available])
    manifest = dict(schema_version=VERSION, version=VERSION, **labels, preprocessing_contract=PREPROCESSING_CONTRACT,
                    records='records.jsonl', source_manifests=source_hashes, counts=counts, samples=rows,
                    readiness=dict(experimental_data_only=True, formal_acceptance=False, independent_test_available=False,
                                   training_started=False, public_labels_human_confirmed=False,
                                   blockers=['Human identity/geometry coverage and independent evaluation remain incomplete'] + ['Missing agent: '+a for a in labels['missing_agents']]))
    for path, value in (('manifest.json', manifest), ('labels.json', labels), ('preprocessing.json', PREPROCESSING_CONTRACT),
                        ('counts.json', counts), ('report.json', {k:v for k,v in manifest.items() if k != 'samples'})):
        write(out/path, value)
    with (out/'records.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    for pool in POOLS:
        write(out/(pool+'.json'), dict(sample_ids=[r['sample_id'] for r in rows if r['pool'] == pool]))
    gallery(rows, out)
    write_report(manifest, out)
    if any(digest(path) != value for path, value in source_hashes.items()):
        raise ValueError('Source metadata changed during package creation')
    return manifest


def write_report(manifest, out):
    counts = manifest['counts']
    lines = ['# Unified identity data package', '',
             '[Browse native and RGB128 images](index.html) · [Manifest](manifest.json) · [Counts and classes](counts.json) · [Preprocessing](preprocessing.json)', '',
             'Experimental data organization only. No training was started and no independent evaluation is claimed.',
             'Public identity remains pending weak supervision; human labels retain their original provenance.',
             'Native RGB squares are copied byte for byte. Training inputs use exactly one Pillow BILINEAR resize to 128×128.', '',
             '| Disjoint pool | Records |', '|---|---:|']
    lines += [f'| {pool} | {counts["pools"][pool]} |' for pool in POOLS]
    lines += ['', f'Total source ledger records: {counts["total"]}. Every record has exactly one pool.',
              'Negative/readability pools hold separate supervision targets; they are not additional positive identity classes.',
              'Independent quota-group counts in counts.json are separate from row counts. Augmentation aliases do not add independent quota.',
              'Identical native/standardized pixels with conflicting labels are excluded on both sides; harmless aliases prefer human/development records.',
              'Public raw train/valid/test labels are provenance only and never establish an independent test.', '',
              f"HUD records retained separately in the source ledger: {sum(r['source'] == 'local' and 'hud_life_separate_task' in r['allocation_reasons'] for r in manifest['samples'])}. Their original references remain preserved; HUD pixels are not copied into identity tensor inputs.", '',
              f"Target agents: {len(manifest['target_agents'])}. Missing experimental identity classes: "+', '.join(manifest['missing_agents'])+'.',
              'Formal acceptance still requires human identity/geometry coverage and independent evaluation. A missing class has no experimental learned head.',
              'Use AgentIdentityBundleDataset for verified RGB tensors. Public weak training requires explicit allow_weak=True.', '']
    (Path(out)/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', required=True)
    parser.add_argument('--local', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--cleaning-ledger')
    parser.add_argument('--full-audit')
    args = parser.parse_args()
    result = run(args.public, args.local, args.out, args.cleaning_ledger, args.full_audit)
    print(json.dumps(result['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
