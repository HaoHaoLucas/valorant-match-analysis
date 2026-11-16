"""Fixed-clip model ablation. Experimental argmax admission is NOT calibration."""
import argparse
from copy import deepcopy
from pathlib import Path
from collections import Counter

from .recognition_review import read,sha
from . import store


def run(root,output,candidates=None,corpus=None):
    import cv2
    import torch
    import torchvision
    from .hud_information import native_regions
    from .recognition_crops import hud_card
    from .hud_life_state import VisualLifeTracker,LifePolicy
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new experiment directory')
    output.mkdir(parents=True);torch.set_num_threads(4)
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    cfgpath=Path(__file__).with_name('hud_americas2026.json');cfg=read(cfgpath)
    models={};pins={}
    candidates=candidates or {m:root/'card-pilot-001'/m for m in ('frozen','partial')}
    for mode,folder in candidates.items():
        folder=Path(folder);c=read(folder/'candidate.json')
        if sha(folder/'best.pt')!=c['weights_sha256']:raise ValueError('Model drift')
        model=torchvision.models.resnet18(weights=None);model.fc=torch.nn.Linear(model.fc.in_features,2)
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
        models[mode]=model.eval().to(device);pins[mode]=c['weights_sha256']
    corpus=Path(corpus) if corpus else root/'fullscreen-001'
    jobs=read(corpus/'jobs.json');clips=[]
    receipts={Path(c['path']).stem:c for c in read(corpus/'predictions.json')['clips']}
    mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
    for job in jobs:
        receipt=receipts[job['clip_id']]
        if sha(receipt['path'])!=receipt['sha256']:raise ValueError('Reader evidence drift')
        original=read(receipt['path']);records=[]
        trackers={m:VisualLifeTracker(allow_rule_proxy=m=='rule') for m in ('rule',*models)}
        for frame,obs in zip(job['frames'],original['observations']):
            if frame['video_ms']!=obs['video_ms'] or sha(frame['path'])!=frame['sha256']:raise ValueError('Frame drift')
            image=cv2.imread(frame['path']);tensors=[]
            # All methods see exactly the same source frames and slot bindings.
            for slot in range(10):
                b=native_regions(cfg,'active',slot,image.shape);x,y,w,h=b['card'];nx,ny,nw,nh=b['player_name']
                rgb,_=hud_card(image[y:y+h,x:x+w],[nx-x,ny-y,nw,nh])
                tensors.append((torch.from_numpy(rgb).permute(2,0,1).float()/255-mean)/std)
            batch=torch.stack(tensors).to(device)
            with torch.inference_mode():scores={m:model(batch).softmax(1).cpu().tolist() for m,model in models.items()}
            slots=[]
            for slot,s in enumerate(obs['slots']):
                binding=s.get('candidate_binding') or {};uid=binding.get('player_uid');raw=s['raw']
                results={};visual={}
                for mode in ('rule',*models):
                    evidence=deepcopy(raw);evidence.pop('card_visual',None)
                    if mode!='rule':
                        prob=scores[mode][slot];state=('alive_visible','dead_visible')[int(prob[1]>prob[0])]
                        visual[mode]=dict(state=state,scores=prob)
                        # Deliberate harness-only gate bypass to isolate visual benefit.
                        # This token is explicitly not a real calibration receipt.
                        evidence['card_visual']=dict(state=state,accepted=True,calibration_id='EXPERIMENT_ONLY_NOT_CALIBRATED')
                    result=trackers[mode].observe(uid,binding.get('agent'),obs['video_ms'],evidence,
                        live=obs['layout']=='active',identity_ok=bool(uid))
                    result['experimental_uncalibrated']=True
                    if result.get('reason')=='calibrated_card_and_temporal_support':result['reason']='experimental_argmax_and_shared_temporal_support'
                    results[mode]=result
                slots.append(dict(slot_index=slot,player_uid=uid,visual=visual,results=results))
            records.append(dict(video_ms=obs['video_ms'],layout=obs['layout'],slots=slots))
        path=output/'clips'/f'{job["clip_id"]}.json';path.parent.mkdir(exist_ok=True)
        store.atomic_json(path,dict(clip_id=job['clip_id'],fps=job['fps'],observations=records))
        clips.append(dict(clip_id=job['clip_id'],path=str(path.resolve()),sha256=sha(path)))
        print(job['clip_id'],len(records),flush=True)
    receipt=dict(clips=clips,models=pins,device=device,layout_sha256=sha(cfgpath),
        producer_sha256=sha(__file__),policy=vars(LifePolicy()),
        rule='Existing positive HP/bar + economic proxy; no short-gap bridge for ANY method',
        model_admission='Uncalibrated binary argmax, harness only; HP/bar conflict guard shared; not deployable acceptance',
        source_jobs_sha256=sha(corpus/'jobs.json'),default_changed=False)
    store.atomic_json(output/'predictions.json',receipt)
    score(root,output)


def score(root,output):
    index=read(output/'predictions.json');clips={c['clip_id']:read(c['path']) for c in index['clips']}
    current=read(root/'CURRENT.json');selection={x['sample_id']:x for x in read(root/'review-004/selection-provenance.json')}
    refs={};boundaries=[]
    for batch,folder in current['authoritative_imports'].items():
        for row in read(root/folder/'human-manifest.json')['samples']:
            if row['task']!='hud_life':continue
            clipid=selection[row['sample_id']]['source_sample_id'] if batch=='review-004' else row['sample_id']
            side,n=row['slot_id'].split('-');slot=int(n)-1+(5 if side=='right' else 0)
            refs[(clipid,slot,row['annotation_video_ms'])]=row['life_state']
            for key,state in (('last_alive_ms','alive'),('first_dead_ms','dead')):
                if row.get(key) is not None:refs[(clipid,slot,row[key])]=state
            if row.get('first_dead_ms') is not None:boundaries.append((clipid,slot,row['first_dead_ms']))
    findings=[]
    for (clipid,slot,pts),expected in refs.items():
        if clipid not in clips:continue
        obs=next(o for o in clips[clipid]['observations'] if o['video_ms']==pts)
        findings.append(dict(clip_id=clipid,slot_index=slot,video_ms=pts,expected=expected,
            outputs={m:x['value'] for m,x in obs['slots'][slot]['results'].items()}))
    summary={}
    for mode in ('rule',*index['models']):
        confusion=Counter(x['expected']+'->'+x['outputs'][mode] for x in findings)
        total_ms=unknown_ms=0;events=0;delays=[]
        for clip in clips.values():
            for before,after in zip(clip['observations'],clip['observations'][1:]):
                dt=after['video_ms']-before['video_ms'];total_ms+=dt*10
                unknown_ms+=dt*sum(s['results'][mode]['value']=='unknown' for s in before['slots'])
            for obs in clip['observations']:
                events+=sum(s['results'][mode]['value']=='dead' and s['results'][mode].get('confirmed_at_ms')==obs['video_ms'] for s in obs['slots'])
        for clipid,slot,pts in sorted(set(boundaries)):
            if clipid not in clips:continue
            seen=next((o['video_ms'] for o in clips[clipid]['observations'] if o['video_ms']>=pts and o['slots'][slot]['results'][mode]['value']=='dead'),None)
            delays.append(dict(clip_id=clipid,slot_index=slot,reference_first_dead_ms=pts,first_confirmed_dead_after_reference_ms=seen,delay_ms=seen-pts if seen is not None else None))
        summary[mode]=dict(sparse_reference_confusion=dict(confusion),unknown_slot_time_fraction=unknown_ms/total_ms,
            confirmed_dead_outputs=events,boundary_diagnostics=delays)
    store.atomic_json(output/'report.json',dict(summary=summary,findings=findings,sparse_reference_points=len(findings),
        prediction_sha256=sha(output/'predictions.json'),independent_acceptance=False,
        whole_clip_false_deaths=None,whole_clip_missed_deaths=None,readable_life_unknown_rate=None,
        limitations=['No continuous human life intervals; unknown time is output occupancy, not validated coverage',
            'Overlapping clips and training event groups are not independent samples',
            'Boundary delay uses sparse 5fps human labels, not newly labeled 15fps reference',
            'Same candidate bindings, active-layout gate, positive-HP conflict guard and temporal policy for all arms']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',action='append',help='Experiment name=folder containing candidate.json and best.pt')
    p.add_argument('--corpus',type=Path)
    a=p.parse_args();candidates=dict(s.split('=',1) for s in a.candidate) if a.candidate else None
    if candidates and ('rule' in candidates or len(candidates)!=len(a.candidate)):raise ValueError('Duplicate/reserved experiment names')
    run(a.root,a.output,candidates,a.corpus)
