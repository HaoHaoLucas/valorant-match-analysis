"""Targeted assisted review: new-source portraits and unresolved card appearances."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil

from . import store
from .recognition_review import read,sha,check_source


def prepare(root,output):
    import cv2
    from .recognition_crops import agent_crop
    from .recognition_preannotate import generate
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new review directory')
    output.mkdir(parents=True)
    samples=[];suggestions={};selection=[]
    def copy(source,target,digest):
        if sha(source)!=digest:raise ValueError('Frozen evidence drift')
        path=output/target;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,path)
        return sha(path)
    def save(target,image):
        path=output/target;path.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(path),image):raise OSError(path)
        return sha(path)
    frames=read(root/'chamber-source-002/source-frames.json')
    proposals=read(root/'chamber-source-002/detector-proposals.json')
    # Assistant visual selections from the native proposal contact sheet. These
    # are editable suggestions, never human labels or RIB-derived identity truth.
    picks={'chamber':[7,5,6,6,0,2], 'omen':[1,2,3,5,3,1], 'viper':[8,6,1,9,9,8]}
    for agent,indices in picks.items():
        for f,det,index in zip(frames['frames'],proposals['frames'],indices):
            rn=f['round_hint'];sid=f'{len(samples)+1:02d}-910-m1-r{rn:02d}';folder=f'evidence/{sid}'
            check_source('910-m1','train',rn)
            context=f'{folder}/context.png';files={context:copy(f['path'],context,f['sha256'])}
            image=cv2.imread(f['path']);mini=f'{folder}/minimap.png';files[mini]=save(mini,image[20:480,:460])
            d=det['detections'][index];crop=agent_crop(image,d['center_px'],d['diameter_px'])
            pixels=[p for s in crop['ring'] for p in s['hsv_pixels']]
            red=sum(p[0]<=10 or p[0]>=170 for p in pixels);teal=sum(70<=p[0]<=110 for p in pixels)
            colour='red' if red>teal else 'teal'
            row=dict(sample_id=sid,task='agent',map_id='910-m1',series_id='910',round_num=rn,
                event_block=f'910-m1:r{rn}',split='train',asset_id='video-kstncYQf1dw-prefix',
                video_ms=f['video_ms'],requested_video_ms=f['requested_ms'],source_path=frames['partial_video'],
                source_size_bytes=frames['partial_video_size'],context_path=context,files=files,
                verified=False,reviewer=None,reviewer_type=None,label_source=None,prediction_seen=None,
                minimap_path=mini,minimap_box=[0,20,460,460],proposal_center_px=d['center_px'])
            row.update({k:None for k in ('center_px','diameter_px','is_player','agent','agent_readable',
                'colour_readable','colour','occlusion','observer_enlarged')})
            warnings=['预填来自助手看图及圆检测器，需人工确认；可改为其他特工或不可辨']
            if agent=='chamber' and rn==6:warnings.append('头像重叠，不能为了 Chamber 配额勉强标为清晰')
            values=dict(center_px=d['center_px'],diameter_px=d['diameter_px'],is_player=True,
                agent=agent,agent_readable=True,colour=colour,colour_readable=True,
                occlusion='partial' if agent=='chamber' and rn==6 else 'none',observer_enlarged=d['diameter_px']>27)
            suggestions[sid]=dict(values=values,warnings=warnings,summary='圆心／直径：检测器候选；特工：助手看图建议。均待人工确认，不是已核验标签。',sources=dict(
                geometry='circle-center-v2; editable',agent='assistant native-image visual suggestion, not human reference',
                colour='visible eight-sector HSV majority; uncalibrated',quality='editable assistant visual presets'))
            samples.append(row);selection.append(dict(sample_id=sid,proposal_index=index,sampling_agent=agent,
                reason='New training series and cross-event support; no development Chamber prototype'))
    current=read(root/'CURRENT.json');jobs={j['clip_id']:j for j in read(root/'fullscreen-001/jobs.json')}
    candidates=[]
    for batch,imp in current['authoritative_imports'].items():
        for original in read(root/imp/'human-manifest.json')['samples']:
            if original['task']!='hud_life':continue
            job=jobs[original['sample_id']]
            clip=read(root/'fullscreen-001/clips'/f'{job["clip_id"]}.json')
            side,n=original['slot_id'].split('-');slot=int(n)-1+(5 if side=='right' else 0)
            choices=[]
            for i,o in enumerate(clip['observations']):
                if o['video_ms']==original['annotation_video_ms']:continue
                raw=o['slots'][slot]['raw'];hp=raw.get('health',{}).get('value')
                weak=hp is None and not raw.get('death_card')
                if not weak and o['layout']=='active':continue
                priority=(100 if o['layout']!='active' else 10)-abs(o['video_ms']-original['annotation_video_ms'])/10000
                choices.append((priority,i))
            if choices:
                priority,i=max(choices);candidates.append((priority,original,batch,job,clip,slot,i))
    used=set();chosen=[]
    for item in sorted(candidates,key=lambda x:x[0],reverse=True):
        group=item[1]['event_block']
        if group in used:continue
        used.add(group);chosen.append(item)
        if len(chosen)==12:break
    if len(chosen)!=12:raise ValueError('Not enough distinct unresolved card events')
    for priority,old,batch,job,clip,slot,i in chosen:
        row=deepcopy(old);sid=f'{len(samples)+1:02d}-{old["map_id"]}-r{old["round_num"]:02d}'
        folder=f'evidence/{sid}';files={};timeline=[]
        x,y,w,h=old['card_box']
        for j in range(max(0,i-3),min(len(job['frames']),i+4)):
            f=job['frames'][j];full=f'{folder}/frame-{j:03d}.jpg';card=f'{folder}/card-{j:03d}.png'
            files[full]=copy(f['path'],full,f['sha256']);image=cv2.imread(f['path'])
            files[card]=save(card,image[y:y+h,x:x+w])
            timeline.append(dict(video_ms=f['video_ms'],context_path=full,card_path=card))
        pt=clip['observations'][i]['video_ms'];selected=next(f for f in timeline if f['video_ms']==pt)
        row.update(sample_id=sid,video_ms=pt,requested_video_ms=pt,context_path=selected['context_path'],
            files=files,timeline=timeline,verified=False,cold_start=False)
        for key in ('reviewer','reviewer_type','label_source','prediction_seen','reviewed_at','annotation_mode',
            'assistance_provenance','annotation_video_ms','player_uid','player_name','team_name','card_state',
            'life_state','readable','special_state','last_alive_ms','first_dead_ms','layout_supported','notes'):
            row[key]=None
        suggestions[sid]=dict(values=dict(annotation_video_ms=pt,player_name=old['player_name'],team_name=old['team_name'],
            layout_supported=clip['observations'][i]['layout']=='active',special_state='none_observed'),
            summary='身份沿用同槽位已有人工参考，请核对；当前帧外观尚未标注。无需重复标死亡边界。',
            sources=dict(identity='previous human identity in this same slot/event; inspect again',
                selection='missing numeric read and economic proxy, or non-active layout; NOT a card-state label'),
            warnings=['请看卡片选 A/D/U；读数失败不等于不可读，仍清楚可辨时请标存活或死亡',
                '本项只补当前帧外观，无需重新标死亡边界；按 U 可预填未知后确认'])
        samples.append(row);selection.append(dict(sample_id=sid,source_sample_id=old['sample_id'],
            source_batch=batch,reason='unresolved appearance or layout; label remains empty',
            experiment_role='development' if old['map_id']=='270-m2' else 'validation' if old['round_num'] in {5,15,27} else 'train'))
    manifest=dict(version='recognition-review-1',samples=samples,
        sources={s:dict(split='train',protected=False,previously_used=True) for s in ('270','910')},
        status='awaiting_human_review',labels_are_candidates=False,
        provenance=dict(purpose='18 new-source portraits + 12 distinct unresolved card events',
            no_automatic_human_labels=True,independent_acceptance=False,
            portrait_selection_sha256=sha(root/'chamber-source-002/detector-proposals.json')))
    store.atomic_json(output/'review-manifest.json',manifest);store.atomic_json(output/'selection-provenance.json',selection)
    store.atomic_json(output/'preannotations.json',dict(version='recognition-preannotations-1',
        manifest_sha256=sha(output/'review-manifest.json'),samples=suggestions))
    return generate(output,'render')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    print(prepare(**vars(p.parse_args())))
