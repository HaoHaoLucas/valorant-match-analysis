"""Read-only reconciliation of current references with historical seven-agent labels."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import cv2
from .recognition_review import read,sha,check_source
from .recognition_data import ANNOTATION_AGENTS
from . import store


def run(root,output):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    current=read(root/'CURRENT.json');sources=[root/current['combined_dataset']]
    experiments=root.parents[1]/'experiments'
    sources += [experiments/'identity-import-001/training-manifest.json',experiments/'error-import-002/training-manifest.json']
    rows=[];duplicates=[];seen={};pins=[]
    for path in sources:
        manifest=read(path);pins.append(dict(path=str(path.resolve()),sha256=sha(path)))
        for row in manifest['samples']:
            if sha(row['image_path'])!=row['image_sha256']:raise ValueError('Image drift')
            pixels=cv2.imread(row['image_path'])
            digest=hashlib.sha256(pixels.tobytes()).hexdigest()
            if digest in seen:
                before=seen[digest]
                if before['split']!=row['split']:raise ValueError('Identical pixels cross splits')
                duplicates.append(dict(sample_id=row['sample_id'],same_as=before['sample_id']));continue
            legacy='task' not in row
            common=dict(sample_id=row['sample_id'],split=row['split'],map_id=row['map_id'],round_num=row['round_num'],
                event_block=row.get('event_block') or f'{row["map_id"]}:r{row["round_num"]}',
                series_id=row['map_id'].split('-')[0],image_path=row['image_path'],
                image_sha256=row['image_sha256'],pixel_sha256=digest,source_manifest_sha256=sha(path),
                original_record=row,legacy=legacy)
            check_source(row['map_id'],row['split'],row['round_num'])
            if legacy:
                if row.get('verified') is not True or row.get('reviewer_type')!='human':raise ValueError('Unverified legacy sample')
                common.update(task='agent',is_player=row['label']!='non_player',
                    agent=row['label'] if row['label'] not in ('non_player','unknown') else None,
                    agent_readable=row.get('visually_identifiable') is True,
                    colour=None,colour_readable=None,occlusion=None,observer_enlarged=None,
                    label_scope='historical crop class/readability only; other labels unavailable')
            else:
                common.update({k:row.get(k) for k in ('task','is_player','agent','agent_readable','colour','colour_readable','occlusion','observer_enlarged')})
            rows.append(common);seen[digest]=common
    matrix={}
    for agent in ANNOTATION_AGENTS:
        matrix[agent]={}
        for split in ('train','development','calibration','independent_test'):
            subset=[r for r in rows if r['task']=='agent' and r['agent']==agent and r['is_player'] and r['agent_readable'] and r['split']==split]
            matrix[agent][split]=dict(clear_samples=len(subset),event_blocks=len({r['event_block'] for r in subset}),
                series=sorted({r['series_id'] for r in subset}),known_colours=dict(Counter(r['colour'] for r in subset if r['colour_readable'])),
                colour_unlabeled=sum(r['colour_readable'] is None for r in subset),
                occlusion_unlabeled=sum(r['occlusion'] is None for r in subset),
                observer_scale_unlabeled=sum(r['observer_enlarged'] is None for r in subset))
    report=dict(version='recognition-unified-inventory-1',purpose='train_development_inventory',
        sources=pins,unique_crops=len(rows),duplicates=duplicates,counts=dict(Counter(r['task'] for r in rows)),
        nonplayer_crops=sum(r['task']=='agent' and not r['is_player'] for r in rows),coverage=matrix,
        human_review_units=current['human_review_units'],
        continuous_all_slot_reference=False,
        unavailable_metrics=['Whole-clip false deaths','Whole-clip death recall','Whole-screen identity accuracy',
            'Unlabeled legacy colour/occlusion/observer scale','Independent model precision and confidence intervals'])
    output.mkdir(parents=True);store.atomic_json(output/'samples.json',dict(samples=rows,sources=pins))
    store.atomic_json(output/'report.json',report)
    lines=['# Unified recognition coverage','','Current authoritative batches plus preserved historical seven-agent materials. Vyse is an annotation label, outside the nine-class model.','',
        '|Agent|Train clear|Train blocks|Train series|Development clear|Calibration|Independent test|',
        '|---|---:|---:|---|---:|---:|---:|']
    for a,m in matrix.items():lines.append(f'|{a}|{m["train"]["clear_samples"]}|{m["train"]["event_blocks"]}|{", ".join(m["train"]["series"])}|{m["development"]["clear_samples"]}|{m["calibration"]["clear_samples"]}|{m["independent_test"]["clear_samples"]}|')
    lines += ['',f'Unique crops: {len(rows)}. Exact pixel duplicates: {len(duplicates)}. Nonplayers: {report["nonplayer_crops"]}.',
        'Legacy labels remain limited to class/readability; missing fields are not invented.',
        'Calibration/test source reservations are separate from having collected human test samples.']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {k:v for k,v in report.items() if k not in ('coverage','sources')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','output'):p.add_argument('--'+k,type=Path,required=True)
    print(run(**vars(p.parse_args())))
