"""Re-read pinned development frames for resource candidates, preserving old runs."""
import argparse
from collections import Counter
from pathlib import Path
import cv2
from . import store
from .recognition_review import read, sha, check_source
from .recognition_fullscreen import roster_for
from .hud_full_reader import FullReader
from .hud_information import HudInformation
from .hud_information_report import run as render
from .valoscribe_backend import DEFAULT_CACHE, lock_data


FIELDS=['health','armor','credits']+[f'ability_{n}_{kind}' for n in range(1,4)
    for kind in ('visible_marks','resource','display_state')]+['ultimate_points','ultimate_required','ultimate_ready']


def run(root, output, clips=None, all_development=False, frames_per_clip=None):
    root,output=Path(root),Path(output)
    if frames_per_clip is not None and frames_per_clip<1:raise ValueError('Positive scouting frame limit required')
    if output.exists():raise ValueError('Use a new output directory')
    source=root/'fullscreen-001'
    current=read(source/'input-current.json')
    originals={s['sample_id']:s for b in current['authoritative_imports']
               for s in read(root/b/'review-manifest.json')['samples']}
    jobs=read(source/'jobs.json')
    if clips and all_development:raise ValueError('Choose clips or all-development')
    selected=set(clips or ([j['clip_id'] for j in jobs if j['fps']==5] if all_development else
        ['13-270-m2-r01','18-270-m2-r01','19-270-m2-r02']))
    if not selected <= {j['clip_id'] for j in jobs}:raise ValueError('Unknown development clip')
    jobs=[j for j in jobs if j['clip_id'] in selected]
    if frames_per_clip:
        jobs=[{**j,'frames':j['frames'][:frames_per_clip]} for j in jobs]
    for job in jobs:
        original=originals[job['source_sample_id']]
        check_source(job['map_id'],original['split'],job['round_num'])
        for frame in job['frames']:
            if sha(frame['path'])!=frame['sha256']:raise ValueError('Pinned frame drift')
    output.mkdir(parents=True)
    code_names=('hud_full_reader.py','hud_information.py','hud_resources.py','hud_resource_run.py',
        'hud_resource_profiles.json','hud_americas2026.json','hud_resource_display.py','hud_resource_display_policy.json')
    code_pins={}
    for name in code_names:
        source_path=Path(__file__).with_name(name)
        code_pins[name]=sha(source_path)
        target=output/'producer'/name;target.parent.mkdir(exist_ok=True)
        target.write_bytes(source_path.read_bytes())
    layout=Path(__file__).with_name('hud_americas2026.json')
    profiles=Path(__file__).with_name('hud_resource_profiles.json')
    reader=FullReader(DEFAULT_CACHE/lock_data()['commit'],layout,[],ocr=True)
    receipts=[];counts=Counter();unknown=Counter();layouts=Counter();agents=Counter();strata={};seen=set();raw_receipts=[]
    for job in jobs:
        original=originals[job['source_sample_id']]
        roster,aliases,roster_pin=roster_for(job['map_id'])
        reader.identity={};reader.last_layout=None;reader.last_ocr=-1e12
        adapter=HudInformation(layout,roster,output/'evidence',reader=reader,aliases=aliases,
            asset_id=original['asset_id'],round_uid=f'{job["map_id"]}:r{job["round_num"]}',
            semantic_config=profiles,game_version='unverified')
        rows=[];raws=[]
        for f in job['frames']:
            key=(original['asset_id'],f['video_ms'])
            if key in seen:continue
            seen.add(key)
            image=cv2.imread(f['path'])
            raw=reader.read(image,f['video_ms']);raws.append(raw)
            result=adapter.observe(image,raw)
            result['source_frame']=f
            result['source_group']=dict(map_id=job['map_id'],round_num=job['round_num'],split=original['split'])
            rows.append(result);layouts[result['layout']['value']]+=1
            for slot in result['slots']:
                counts['slot_observations']+=1
                agent=raw.get('slots',[])[slot['slot_index']].get('agent',{}).get('value')
                agents[agent or 'unknown']+=1
                keys=['agent:'+(agent or 'unknown'),'layout:'+result['layout']['value'],'side:'+slot['screen_side']]
                for key in keys:strata.setdefault(key,Counter())['slot_observations']+=1
                for name in FIELDS:
                    field=slot['fields'][name]
                    if field['value'] is not None:counts[name]+=1
                    else:unknown[name+':'+str(field['unknown_reason'])]+=1
                    for key in keys:strata[key][name]+=field['value'] is not None
        if not rows:continue
        path=output/'clips'/f'{job["clip_id"]}.json'
        store.atomic_json(path,dict(observations=rows))
        raw_path=output/'raw'/path.name
        store.atomic_json(raw_path,dict(observations=raws))
        raw_receipts.append(dict(path=str(raw_path.resolve()),sha256=sha(raw_path)))
        receipts.append(dict(clip_id=job['clip_id'],path=str(path.resolve()),sha256=sha(path),roster_pin=roster_pin))
        print(job['clip_id'],len(rows),'resource frames',flush=True)
    n=counts['slot_observations']
    if any(sha(Path(__file__).with_name(name))!=digest for name,digest in code_pins.items()):
        raise ValueError('Producer source changed during run; retain partial evidence and use a new run')
    store.atomic_json(output/'observations.json',dict(clips=receipts,independent_acceptance=False,
        code_sha256=code_pins,
        profile_sha256=sha(profiles),jobs=jobs,source_index_sha256=sha(source/'input-current.json')))
    store.atomic_json(output/'provenance-note.json',dict(raw_receipts=raw_receipts,
        duplicate_frame_policy='one_prediction_per_asset_pts',life_policy='visual_unchanged'))
    report=dict(purpose='resource_annotation_scouting' if frames_per_clip else 'resource_development_candidates',
        temporal_evaluation_available=frames_per_clip is None,frames_per_clip_limit=frames_per_clip,
        slot_observations=n,layouts=dict(layouts),agents=dict(agents),
        availability={name:dict(outputs=counts[name],total=n,coverage=counts[name]/n if n else None) for name in FIELDS},
        unknown_reasons=dict(unknown),human_resource_references=0,independent_acceptance=False,
        availability_by_stratum={k:{name:dict(outputs=c[name],total=c['slot_observations'],
            coverage=c[name]/c['slot_observations']) for name in FIELDS} for k,c in strata.items()},
        acceptance_status='insufficient_human_field_references',
        source_allocation=read(Path(__file__).with_name('recognition_source_splits.json')),
        blockers=['Match patch and per-side/per-phase skill mapping require verification',
                  'Resource human labels and blind calibration/test references missing',
                  'Display-state classifier and task-specific model comparison pending labels'])
    store.atomic_json(output/'report.json',report)
    render(output)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--clips',nargs='+')
    p.add_argument('--all-development',action='store_true',help='All existing 5 fps windows; protected inputs remain forbidden')
    p.add_argument('--frames-per-clip',type=int,help='Bounded annotation scouting only; not a continuous replay evaluation')
    print(run(**vars(p.parse_args())))
