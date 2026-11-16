"""Expand life supervision without propagating labels to adjacent frames."""
from pathlib import Path
from collections import Counter
import hashlib
import math
from .recognition_review import read,sha,check_source
from . import store


def weak_positive_life(raw):
    hp=raw.get('health',{});score=hp.get('score')
    return (type(hp.get('value')) is int and 0<hp['value']<=100 and
            type(score) in (float,int) and math.isfinite(score) and score>=.95 and
            raw.get('health_bar_evidence',{}).get('active_candidate') is True and
            raw.get('death_card') is False)


def prepare(root,output):
    import cv2
    from .recognition_crops import hud_card
    from .hud_information import native_regions
    from .hud_card_pilot import validate_partition
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a fresh dataset directory')
    output.mkdir(parents=True);cfgpath=Path(__file__).with_name('hud_americas2026.json');cfg=read(cfgpath)
    jobs={j['clip_id']:j for j in read(root/'fullscreen-001/jobs.json')}
    reference=read(root/'card-clips-001/report.json');rows=[];seen={};excluded=[]
    def emit(path,digest,mid,rn,pts,slot,state,supervision,refhash):
        check_source(mid,'train',rn)
        if sha(path)!=digest:raise ValueError('Source frame drift')
        role='development' if mid=='270-m2' else 'validation' if mid=='270-m1' and rn in {5,15,27} else 'train'
        image=cv2.imread(str(path));b=native_regions(cfg,'active',slot,image.shape)
        x,y,w,h=b['card'];nx,ny,nw,nh=b['player_name'];native=image[y:y+h,x:x+w]
        pixel=hashlib.sha256(native.tobytes()).hexdigest()
        if pixel in seen:
            prev=seen[pixel]
            if prev['role']!=role or prev['life_state']!=state:raise ValueError('Pixel/label conflict')
            excluded.append(dict(source=str(path),slot=slot,reason='exact_pixel_duplicate',supervision=supervision));return
        sid=f'life-{len(rows):04d}';folder=output/'images';folder.mkdir(exist_ok=True)
        n=folder/f'{sid}-native.png';p=folder/f'{sid}-masked.png';cv2.imwrite(str(n),native)
        rgb,transform=hud_card(native,[nx-x,ny-y,nw,nh]);cv2.imwrite(str(p),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        row=dict(sample_id=sid,map_id=mid,round_num=rn,group=f'{mid}:r{rn}',role=role,original_split='train',
            label=state+'_visible',life_state=state,annotation_video_ms=pts,slot_index=slot,
            native_path=str(n.resolve()),native_sha256=sha(n),input_path=str(p.resolve()),input_sha256=sha(p),
            transform=transform,supervision=supervision,source_reference_sha256=refhash,
            source_frame_path=str(Path(path).resolve()),source_frame_sha256=digest)
        rows.append(row);seen[pixel]=row
    # Existing explicit life labels include annotation and independently labeled
    # boundary endpoints. Card appearance labels are not invented for endpoints.
    for f in reference['findings']:
        if f['expected'] not in ('alive','dead'):continue
        job=jobs[f['clip_id']];frame=next(x for x in job['frames'] if x['video_ms']==f['video_ms'])
        emit(frame['path'],frame['sha256'],job['map_id'],job['round_num'],f['video_ms'],f['slot_index'],f['expected'],
            'explicit_human_life_at_exact_pts',sha(root/'card-clips-001/report.json'))
    human_rows=list(rows)
    hp_units=read(root/'health-review-001/review-manifest.json')['samples']
    for ref in read(root/'health-import-001/field-references.json')['references']:
        hp=ref['labels']['health'];rn=int(ref['event_block'].split(':r')[1])
        # Positive numeric supervision is a separate training-only ablation,
        # never a human appearance label or additional evaluation truth.
        if ref['map_id']!='270-m1' or rn in {5,15,27}:continue
        if not(hp.get('verified') and hp.get('human_checked') and hp.get('readable') and hp.get('validity')=='applicable' and type(hp.get('value')) is int and 0<hp['value']<=100):continue
        u=next(u for u in hp_units if u['source_sample_id']==ref['sample_id'] and u['slot_index']==ref['slot_index'] and u['video_ms']==ref['video_ms'])
        if sha(root/'health-review-001'/u['health_path'])!=hp['crop_sha256']:raise ValueError('HP reference drift')
        emit(u['source_frame_path'],u['source_frame_sha256'],ref['map_id'],rn,ref['video_ms'],ref['slot_index'],'alive',
            'human_numeric_positive_hp_derived_life_not_appearance',sha(root/'health-import-001/field-references.json'))
    weakfile=root/'hud-expansion-source-001/readings.json'
    if weakfile.exists():
        for f in read(weakfile)['frames']:
            if f['reading']['layout']!='active':continue
            for slot,s in enumerate(f['reading']['slots']):
                if not weak_positive_life(s):continue
                emit(f['path'],f['sha256'],'910-m1',f['round_hint'],f['video_ms'],slot,'alive',
                    'machine_hp_bar_weak_label_NOT_HUMAN',sha(weakfile))
    for variant,subset in [('human',human_rows),('expanded',rows)]:
        validate_partition(subset)
        manifest=dict(version='hud-life-supervision-v2',samples=subset,classes=['alive_visible','dead_visible'],
            counts={role:dict(Counter(r['label'] for r in subset if r['role']==role)) for role in ('train','validation','development')},
            training_supervision=dict(Counter(r['supervision'] for r in subset if r['role']=='train')),
            task='binary life evidence from card images; logit names retained for v1 adapter compatibility',
            layout_sha256=sha(cfgpath),no_adjacent_frame_label_propagation=True,excluded_duplicates=excluded,
            independent_acceptance=False,calibrated=False)
        d=output/variant;d.mkdir();store.atomic_json(d/'dataset.json',manifest)
    return {v:read(output/v/'dataset.json')['counts'] for v in ('human','expanded')}
