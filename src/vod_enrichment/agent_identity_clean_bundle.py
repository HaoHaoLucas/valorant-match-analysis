"""Materialize a trainable bundle from frozen geometry and quality overlays.

The original ledger remains intact. Rejected rows retain their original labels
and allocation in provenance, but have no effective split or supervision targets.
Development images and membership are unchanged; no held-out row can be promoted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shutil

from PIL import Image

from .agent_identity_bundle_loader import (AgentIdentityBundleDataset, compact_square_rgb128_v1,
                                          file_sha256, pixel_sha256)
from .agent_identity_veto_refresh import assign_targets


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def reject(row,reason):
    row.setdefault('cleaning_parent_allocation',{k:row.get(k) for k in
        ('split','pool','training_eligible','geometry_eligible','identity_target','identity_mask',
         'readability_target','readability_mask')})
    row.update(split=None,pool='excluded',training_eligible=False)
    row.setdefault('allocation_reasons',[]).append(reason)


def deduplicate(rows):
    """Check BOTH native and standard pixels; development always wins."""
    for field in ('native_pixel_sha256','pixel_sha256'):
        groups=defaultdict(list)
        for r in rows:
            if r['split'] in ('train','development') and r.get(field):groups[r[field]].append(r)
        for members in groups.values():
            if len(members)<2:continue
            train=[r for r in members if r['split']=='train']
            if any(r['split']=='development' for r in members):
                for r in train:reject(r,'clean_pixels_overlap_development')
            elif len({r.get('agent') for r in train})>1:
                for r in train:reject(r,'clean_pixel_label_conflict')
            else:
                ordered=sorted(train,key=lambda r:({'human':0,'assistant_weak':1,'public_weak':2}[r['trust']],r['sample_id']))
                for r in ordered[1:]:reject(r,'clean_duplicate_pixels')


def build(parent_path,quality_path,out):
    parent_path,quality_path,out=map(lambda p:Path(p).resolve(),(parent_path,quality_path,out))
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh output directory')
    hashes={str(p):file_sha256(p) for p in (parent_path,quality_path)}
    parent=json.loads(parent_path.read_text(encoding='utf-8-sig'))
    quality=json.loads(quality_path.read_text(encoding='utf-8-sig'))
    recrop_path=Path(quality['parent_manifest_path'])
    hashes[str(recrop_path)]=file_sha256(recrop_path)
    recrop=json.loads(recrop_path.read_text(encoding='utf-8-sig'))
    if (hashes[str(recrop_path)]!=quality['parent_manifest_sha256']
            or recrop['parent_manifest_sha256']!=hashes[str(parent_path)]):
        raise ValueError('Overlay ancestry mismatch')
    overlays={r['sample_id']:r for r in quality['samples']}
    train_ids={r['sample_id'] for r in parent['samples'] if r['split']=='train'}
    if len(overlays)!=len(quality['samples']) or set(overlays)!=train_ids:
        raise ValueError('Quality overlay must cover original training snapshot exactly')
    # The development loader validates the full ledger's semantics, without
    # serially re-rendering all old training images. Copy-time hashes below
    # verify every source, and final loaders verify all retained train/dev pixels.
    AgentIdentityBundleDataset(parent_path,split='development')
    print(json.dumps(dict(stage='parent_ledger_validated',rows=len(parent['samples']))),flush=True)
    result=copy.deepcopy(parent);rows=result['samples'];jobs={};changed=[]
    for r in rows:
        for field,hashfield in (('native_crop_path','native_crop_sha256'),('crop_path','crop_sha256')):
            value=r.get(field)
            if not value:continue
            rel=Path(value);p=(parent_path.parent/rel).resolve()
            if rel.is_absolute() or not p.is_relative_to(parent_path.parent):raise ValueError('Parent crop path escape')
            jobs[value]=(p,r[hashfield])
        q=overlays.get(r['sample_id'])
        if q is None:continue
        if any(r.get(k)!=q.get(k) for k in ('agent','trust','split','pool','group_id','identity_mask','readability_mask','readability')):
            raise ValueError('Overlay changed original labels/allocation')
        if q['old_native_sha256']!=r['native_crop_sha256']:raise ValueError('Overlay old crop mismatch')
        r['cleaning_overlay']=dict(manifest_sha256=hashes[str(quality_path)],
            quality=q['quality'],quality_review=q.get('quality_review'),recrop_status=q['recrop_status'],
            geometry=q.get('geometry'),visual_geometry_pending=q.get('visual_geometry_pending',False))
        reasons=[]
        if q['recrop_status']=='quarantined':reasons.append('geometry_quarantine')
        if q.get('visual_geometry_pending'):reasons.append('visual_geometry_pending')
        decision=(q.get('quality_review') or {}).get('decision')
        if decision=='too_blurry':reasons.append('user_rejected_blur')
        elif q['quality']['status']=='blur_suspect' and decision!='readable':reasons.append('unresolved_blur_suspect')
        if r['identity_mask'] and not q['identity_training_eligible']:reasons.append('overlay_identity_excluded')
        if reasons:
            for reason in reasons:reject(r,reason)
            continue
        if q['recrop_status']=='candidate':
            p=Path(q['quality']['native_path']).resolve()
            if file_sha256(p)!=q['quality']['native_sha256'] or file_sha256(p)!=q['candidate_native_sha256']:
                raise ValueError('New crop hash mismatch')
            with Image.open(p) as image:
                standard=compact_square_rgb128_v1(image)
                npix,spix=pixel_sha256(image),pixel_sha256(standard)
            native_relative='images/clean-native/'+q['candidate_native_sha256']+'.png'
            standard_relative='images/clean-rgb128/'+spix+'.png'
            r['cleaning_parent_pixels']={k:r.get(k) for k in ('native_crop_path','native_crop_sha256',
                'native_pixel_sha256','crop_path','crop_sha256','pixel_sha256')}
            r.update(native_crop_path=native_relative,native_crop_sha256=q['candidate_native_sha256'],
                     native_pixel_sha256=npix,crop_path=standard_relative,pixel_sha256=spix)
            jobs[native_relative]=(p,q['candidate_native_sha256'])
            changed.append((r,standard))
    deduplicate(rows)
    for r in rows:assign_targets(r,result['experimental_classes'])
    # Counts reflect actual supervision, not merely a head with all class names.
    counts=Counter(r['agent'] for r in rows if r['split']=='train' and r['identity_mask'] and r.get('is_player') is not False)
    missing=[a for a in result['target_agents'] if not counts[a]]
    if missing:raise ValueError('Clean training has no samples for target classes: '+', '.join(missing))
    out.mkdir(parents=True,exist_ok=True)
    print(json.dumps(dict(stage='copying_verified_images',files=len(jobs))),flush=True)
    def copy_file(job):
        relative,(source,expected)=job
        if file_sha256(source)!=expected:raise ValueError('Source crop changed')
        target=out/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        if file_sha256(target)!=expected:raise ValueError('Copied bytes differ')
    with ThreadPoolExecutor(max_workers=8) as executor:list(executor.map(copy_file,jobs.items()))
    for r,image in changed:
        path=out/r['crop_path'];path.parent.mkdir(parents=True,exist_ok=True);image.save(path)
        r['crop_sha256']=file_sha256(path)
    result.update(version='clean-identity-bundle-1',records='records.jsonl',
        source_manifests=[dict(path=p,sha256=h) for p,h in hashes.items()],
        cleaning_policy=dict(version='quality-and-recrop-overlay-1',source_code_sha256=file_sha256(__file__),
            parent_manifest_sha256=hashes[str(parent_path)],quality_manifest_sha256=hashes[str(quality_path)],
            development_unchanged=True,training_never_promotes_heldout=True,excluded_original_allocation_preserved=True,
            borderline_quality_keeps_original_eligibility=True,training_performed=False,active_enabled=False))
    fields=('agent','source','color','event','trust','pool','split')
    result['counts']={k:dict(Counter(str(r.get(k)) for r in rows)) for k in fields}
    result['training_counts']={k:dict(Counter(str(r.get(k)) for r in rows if r['split']=='train')) for k in fields}
    result['inventory_by_class_source_color_event_trust_split']=[dict(zip(fields,key),rows=count) for key,count in
        sorted(Counter(tuple(str(r.get(k)) for k in fields) for r in rows).items())]
    result['readiness']=dict(experimental_only=True,active_enabled=False,calibrated=False,missing_target_agents=missing,
        independent_benchmark=False,limitations=['Only retained weak/human candidates train; geometry is not fully human-verified.',
        'Several classes have very few crops; class coverage is not class-level accuracy.',
        'Development remains exposed and cannot select epochs.'])
    (out/'records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    write(out/'labels.json',dict(classes=result['experimental_classes'],target_agents=result['target_agents']))
    write(out/'manifest.json',result)
    print(json.dumps(dict(stage='verifying_materialized_bundle')),flush=True)
    train=AgentIdentityBundleDataset(out/'manifest.json',allow_weak=True,allow_assistant_weak=True)
    dev=AgentIdentityBundleDataset(out/'manifest.json',split='development')
    for path,expected in hashes.items():
        if file_sha256(path)!=expected:raise ValueError('Input manifest changed during build')
    report=dict(train_rows=len(train),development_rows=len(dev),ledger_rows=len(rows),new_crop_rows=len(changed),
        per_class=dict(counts),missing_classes=missing,low_support_classes={k:v for k,v in counts.items() if v<10},
        train_pools=dict(Counter(r['pool'] for r in train.rows)),
        excluded_from_original_train=sum(r['sample_id'] in train_ids and r['split'] is None for r in rows),
        exclusion_reasons=dict(Counter(reason for r in rows if r['sample_id'] in train_ids and r['split'] is None
            for reason in r.get('allocation_reasons',[]) if reason.startswith(('clean_','geometry_','visual_','user_','unresolved_','overlay_')))),
        strict_loader_passed=True,development_unchanged=True,training_performed=False,active_enabled=False)
    write(out/'report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',required=True);p.add_argument('--quality',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(build(a.parent,a.quality,a.out),ensure_ascii=False))


if __name__=='__main__':main()
