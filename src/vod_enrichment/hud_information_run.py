"""Materialize field evidence from frozen video-only observations, without re-decoding VODs."""
import argparse
from pathlib import Path
from collections import Counter
import cv2
from .hud_information import HudInformation
from .hud_field_evaluation import evaluate
from .recognition_review import read,sha
from .recognition_fullscreen import roster_for
from . import store


def run(root,output,clips=None,life_policy='visual',field_reference=None):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    source=root/'fullscreen-001';receipt=read(source/'predictions.json')
    jobs={j['clip_id']:j for j in read(source/'jobs.json')}
    selected=set(clips or ['13-270-m2-r01','18-270-m2-r01','19-270-m2-r02'])
    if not selected<=set(jobs):raise ValueError('Unknown source clip')
    output.mkdir(parents=True)
    layout=Path(__file__).with_name('hud_americas2026.json')
    current=read(source/'input-current.json')
    # Copy only source-side scheduling metadata into inference preparation.
    originals={r['sample_id']:r for b in current['authoritative_imports']
               for r in read(root/b/'review-manifest.json')['samples']}
    receipts=[];anchor_keys={};counts=Counter();policy_conflicts=Counter()
    for pin in receipt['clips']:
        clip=read(pin['path'])
        if clip['clip_id'] not in selected:continue
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Frozen reader observations changed')
        original=originals[clip['source_sample_id']];roster,aliases,roster_pin=roster_for(clip['map_id'])
        adapter=HudInformation(layout,roster,output/'evidence',asset_id=original['asset_id'],
            round_uid=f'{clip["map_id"]}:r{original["round_num"]}',aliases=aliases,life_policy=life_policy,death_input=True)
        rows=[]
        for obs,frame in zip(clip['observations'],jobs[clip['clip_id']]['frames']):
            if obs['video_ms']!=frame['video_ms']:raise ValueError('Input timeline mismatch')
            if sha(frame['path'])!=frame['sha256']:raise ValueError('Frame bytes changed')
            raw=dict(video_ms=obs['video_ms'],layout=obs['layout'],slots=[s['raw'] for s in obs['slots']])
            result=adapter.observe(cv2.imread(frame['path']),raw);rows.append(result)
            for slot in result['slots']:
                counts['slot_observations']+=1
                for name,f in slot['fields'].items():
                    if f['value'] is not None:counts[name+':candidate_present']+=1
                if slot['fields']['health_life_conflict']['value'] is True:policy_conflicts['health_vs_card']+=1
        path=output/'clips'/f'{clip["clip_id"]}.json';store.atomic_json(path,dict(observations=rows))
        receipts.append(dict(clip_id=clip['clip_id'],source_sample_id=clip['source_sample_id'],path=str(path.resolve()),sha256=sha(path),
            input_clip_sha256=pin['sha256'],roster_pin=roster_pin))
        anchor_keys[clip['source_sample_id']]=(original['asset_id'],original['slot_id'])
        print(clip['clip_id'],len(rows),'frames',flush=True)
    producer=dict(schema_version='hud-information-run-1',clips=receipts,life_policy=life_policy,
        raw_reader_reuse=dict(receipt=str((source/'predictions.json').resolve()),sha256=sha(source/'predictions.json'),
            scope='Frozen video-only raw readings only; structured adapter and state run anew'),
        code_sha256={name:sha(Path(__file__).with_name(name)) for name in ('hud_information.py','hud_information_run.py','hud_field_evaluation.py')},
        dedicated_card_classifier=False,gradient_training=False,independent_acceptance=False)
    store.atomic_json(output/'observations.json',producer)
    # Field references are opened after the structured output is serialized.
    refs=[]
    for folder in current['authoritative_imports'].values():
        for ref in read(root/folder/'human-manifest.json')['samples']:
            if ref['sample_id'] not in anchor_keys:continue
            asset,slot=anchor_keys[ref['sample_id']];side,n=slot.split('-');index=int(n)-1+(5 if side=='right' else 0)
            label=dict(verified=True,reviewer=ref['reviewer'],reviewer_type='human',label_source='human_video')
            labels={'life':dict(label,value=ref['life_state'])}
            # Legacy card-level confirmation does not verify HP or skill values.
            if ref.get('health_label_verified') is True:
                labels['health']=dict(label,readable=ref['health_readable'],value=ref.get('health_value'))
            refs.append(dict(sample_id=ref['sample_id'],asset_id=asset,slot_index=index,video_ms=ref['annotation_video_ms'],labels=labels))
    if field_reference is not None:
        supplied=read(field_reference)
        if supplied.get('version')!='hud-field-reference-1':raise ValueError('Unsupported field-reference version')
        for ref in supplied['references']:
            if ref.get('sample_id') not in anchor_keys:raise ValueError('Field reference belongs to an unselected clip')
            if ref['asset_id']!=anchor_keys[ref['sample_id']][0]:raise ValueError('Field reference source asset changed')
        refs.extend(supplied['references'])
    # Clips can overlap in source PTS; score each reference against its own clip.
    evaluations=[]
    for pin in receipts:
        rows=read(pin['path'])['observations']
        sample=next(r for folder in current['authoritative_imports'].values()
                    for r in read(root/folder/'human-manifest.json')['samples'] if r['sample_id']==pin['source_sample_id'])
        selected_refs=[r for r in refs if r.get('sample_id')==pin['source_sample_id']]
        evaluations.append(dict(clip_id=pin['clip_id'],result=evaluate(rows,selected_refs)))
    total=Counter()
    for item in evaluations:total.update(item['result']['counts'])
    numeric=total['health_numeric_outputs'];readable=total['health_readable_references']
    report=dict(purpose='structured_HUD_adapter_development',clips=len(receipts),counts=dict(counts),conflicts=dict(policy_conflicts),
        field_evaluations=evaluations,numeric_health_accuracy=total['health_exact_correct']/numeric if numeric else None,
        numeric_health_coverage=numeric/readable if readable else None,verified_health_references=total['health_references'],
        health_label_status='verified_field_references_present' if total['health_references'] else 'Existing human references label life/card states, not numeric HP',
        observations_sha256=sha(output/'observations.json'),independent_acceptance=False,
        remaining=['Verified numeric HP/readability references','Dedicated card classifier and independent calibration',
            'Armor accuracy evaluation','Verified ability slot semantics','Skill/ultimate resource events'])
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k!='field_evaluations'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clips',nargs='+');p.add_argument('--life-policy',choices=['visual','legacy','rule_candidate'],default='visual')
    p.add_argument('--field-reference',type=Path,help='Optional explicitly verified per-field human reference sidecar')
    print(run(**vars(p.parse_args())))
