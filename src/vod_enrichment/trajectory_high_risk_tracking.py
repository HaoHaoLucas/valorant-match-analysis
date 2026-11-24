"""Batch local high-risk finite targets; preserve strong published observations."""
from __future__ import annotations
from collections import Counter
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from .media_digest import media_sha256
from .trajectory_compact_video import read
from .trajectory_adaptive_vision import atomic_write,digest,resume_valid
from .trajectory_adaptive_tracking import build_plan
from .trajectory_adaptive_schedule import immediate_reasons
from .trajectory_point_tracking import file_sha256
from .trajectory_rooted_tracking import verifiable_endpoint,consistent_samples
from .trajectory_visual_trials import transform

POLICY=dict(target='all finite prior_only or explicit constraint/forward-backward conflict; preserve observed/tracked',
    feature_chunk_frames=16,agreement_px=8,round_trip_required=True,confidence_calibrated=False)


def high_risk(player):
    return (player.get('life_state')!='dead' and player.get('position') is not None
        and player.get('position_source') not in ('observed','tracked')
        and (player.get('position_source')=='prior_only'
             or bool(immediate_reasons(player)&{'constraint_conflict','forward_backward_disagreement'})))


def run_high_risk(manifest,config,seeds,known_seeds,record_pts,scopes,inputs,output,checkpoint,source_root,sources,*,plan_only=False):
    base=build_plan(manifest,config,seeds,record_pts,scopes);jobs=[];frames={};cells=set()
    for window in base['windows']:
        m=next(w for w in manifest['windows'] if w['window_id']==window['window_id']);rid=window['round_uid']
        if rid not in frames:frames[rid]=read(m['baseline'])['frames']
        for ci,chunk in enumerate(window['chunks']):
            lo,hi=chunk['native_pts'][0],chunk['native_pts'][-1];tasks=[]
            for uid,pair in chunk['seed_pairs'].items():
                pts=[f['video_ms'] for f in frames[rid] if lo<=f['video_ms']<=hi for p in f['players']
                    if p['player_uid']==uid and high_risk(p) and any(r['player_uid']==uid and r['start_video_ms']<=f['video_ms']<r['end_video_ms'] for r in m['action_ranges'])]
                if not pts:continue
                cells.update((rid,t,uid) for t in pts)
                task=dict(round_uid=rid,map_uid=window['map_uid'],player_uid=uid,native_pts=chunk['native_pts'],roots=pair,null_pts=pts,
                    target_kind='finite_high_risk',root_source='validated_roster_completion' if pair[0].get('provider')=='roster_completion' else 'frozen_native_compact_visual')
                task['path_id']='risk-'+digest(task)[:20];tasks.append(task)
            if tasks:jobs.append(dict(window_id=window['window_id'],chunk_index=ci,map_uid=window['map_uid'],round_uid=rid,native_pts=chunk['native_pts'],tasks=tasks))
    plan=dict(policy=POLICY,jobs=jobs,unique_target_cells=len(cells),estimated_model_calls=2*len(jobs),gold_opened=False)
    atomic_write(output/'plan.json',plan);print(json.dumps({k:v for k,v in plan.items() if k!='jobs'}),flush=True)
    if plan_only:return plan
    for w in manifest['windows']:inputs[w['baseline']]=w['baseline_sha256']
    for source in config['sources'].values():
        inputs[source['media_path']]=media_sha256(source['media_path'])
        if inputs[source['media_path']]!=source['media_sha256']:raise ValueError('Media drift')
    if any(file_sha256(p)!=sha for p,sha in sources.items()):raise ValueError('Source changed during planning')
    tracker_sources={str(p):file_sha256(p) for p in sorted(Path(source_root).rglob('*.py'))}
    capture=output/'source-capture';capture.mkdir(exist_ok=True)
    for path,sha in sources.items():
        target=capture/Path(path).name
        if target.exists() and file_sha256(target)!=sha:raise ValueError('Captured source drift')
        target.write_bytes(Path(path).read_bytes())
    launch=dict(inputs=inputs,sources=sources,tracker_sources=tracker_sources,policy=POLICY,plan_sha256=file_sha256(output/'plan.json'),gold_opened=False)
    launchpath=output/'launch-receipt.json'
    if launchpath.exists() and read(launchpath)!=launch:raise ValueError('Launch drift')
    atomic_write(launchpath,launch)
    import torch
    from .media import frames as decode_frames
    from .trajectory_point_tracking import CoTracker3OfflineAdapter,PointQuery
    torch.set_num_threads(4)
    tracker=CoTracker3OfflineAdapter(checkpoint,source_root=source_root,expected_sha256='2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834')
    tracker.model.model.forward=partial(tracker.model.model.forward,fmaps_chunk_size=16)
    completed=[]
    for ji,job in enumerate(jobs):
        path=output/f'chunk-{ji:04}.json';receiptpath=path.with_suffix('.receipt.json');signature=digest(dict(job=job,launch=launch))
        if resume_valid(path,receiptpath,signature):completed.append(read(receiptpath));continue
        source=config['sources'][job['map_uid']];x,y,w,h=source['registration']['rect'];native=job['native_pts'];wanted={round(t,3) for t in native}
        decoded=[(t,f[y:y+h,x:x+w]) for t,f in decode_frames(Path(source['media_path']),native[0],native[-1]+.002,fps=None) if round(t,3) in wanted]
        if len(decoded)!=len(native) or any(abs(t-n)>.001 for (t,_),n in zip(decoded,native)):raise ValueError('Native PTS mismatch')
        queries=[];indices=[]
        for task in job['tasks']:
            ri=[]
            for root in task['roots']:
                i=next(i for i,t in enumerate(native) if abs(t-root['video_ms'])<.001);ri.append(i)
                if hashlib.sha256(decoded[i][1].tobytes()).hexdigest()!=root['source_frame_sha256']:raise ValueError('Root pixel hash mismatch')
                queries.append(PointQuery(root['evidence_id'],tuple(root['center_px']),i,task['root_source'],task['player_uid']))
            indices.append(ri)
        forward=tracker.track_window([f for t,f in decoded],queries,backward_tracking=True)
        projected=[];return_queries=[];return_map={}
        for ti,task in enumerate(job['tasks']):
            rows=[SimpleNamespace(xy=r.xy[ti*2:ti*2+2],visible=r.visible[ti*2:ti*2+2]) for r in forward];projected.append(rows)
            ei=verifiable_endpoint(task,rows,known_seeds)
            if ei is not None:
                return_map[ti]=(len(return_queries),ei)
                return_queries.extend(PointQuery(q.query_id,tuple(rows[ei].xy[k]),ei,'continuation_of_original_root_path',q.player_uid) for k,q in enumerate(queries[ti*2:ti*2+2]))
        returned=tracker.track_window([f for t,f in decoded],return_queries,backward_tracking=True) if return_queries else []
        candidates=[];diagnostics=Counter();passes={}
        for ti,task in enumerate(job['tasks']):
            if ti not in return_map:diagnostics['no_verifiable_target_endpoint']+=1;continue
            qi,ei=return_map[ti];back=[SimpleNamespace(xy=r.xy[qi:qi+2],visible=r.visible[qi:qi+2]) for r in returned]
            accepted,root_ok=consistent_samples(projected[ti],back,task['roots'],indices[ti],ei);passes[task['path_id']]=root_ok
            for i,point in enumerate(accepted):
                if point is None:diagnostics['visibility_return_or_path_disagreement']+=1;continue
                conflicts=[s for (rid,uid),rows in known_seeds.items() if rid==task['round_uid'] and uid!=task['player_uid'] for s in rows if abs(s['video_ms']-native[i])<.001 and math.dist(s['center_px'],point)<=8]
                own=[s for s in known_seeds.get((task['round_uid'],task['player_uid']),[]) if abs(s['video_ms']-native[i])<.001]
                if conflicts or any(math.dist(s['center_px'],point)>8 for s in own):diagnostics['known_uid_raw_conflict']+=1;continue
                if not all(math.isfinite(v) and 0<=v<bound for v,bound in zip(point,(w,h))):diagnostics['out_of_crop']+=1;continue
                ids=[s['evidence_id'] for s in task['roots']]
                candidates.append(dict(candidate_id=f"{task['path_id']}:{i}",path_id=task['path_id'],root_evidence_ids=ids,round_uid=task['round_uid'],video_ms=native[i],player_uid=task['player_uid'],center_px=point,position=transform(point,source['registration']),visible=True,usable_for_position=True,
                    provenance=dict(root_source=task['root_source'],identity_machine_evidence_ids=ids,anchor_pts_ms=[s['video_ms'] for s in task['roots']],independent_direction_agreement=True,independent_seed_paths=True,round_trip_root_consistency=True,agreement_contract='two_real_root_paths_and_root_return_consistency_not_statistical_independence',observation_status='model_estimate',confidence_calibrated=False,visibility_is_life_state=False,estimates_used_as_new_identity_anchors=False)))
        atomic_write(path,dict(job=job,queries=[q.__dict__ for q in queries],return_queries=[q.__dict__ for q in return_queries],raw_tracks=[r.to_dict() for r in forward],return_tracks=[r.to_dict() for r in returned],root_return_passed=passes,native_samples=candidates,rejections=dict(diagnostics)))
        receipt=dict(input_signature=signature,output=str(path.resolve()),output_sha256=file_sha256(path),samples=len(candidates),model_calls=1+bool(returned))
        atomic_write(receiptpath,receipt);completed.append(receipt);atomic_write(output/'progress.json',dict(chunks=completed))
        print(ji+1,'/',len(jobs),len(candidates),flush=True)
        del decoded,forward,returned;torch.cuda.empty_cache()
    if any(file_sha256(p)!=sha for p,sha in {**sources,**tracker_sources}.items()):raise ValueError('Source changed during inference')
    atomic_write(output/'summary.json',dict(chunks=completed,launch_sha256=file_sha256(launchpath),estimated_model_calls=plan['estimated_model_calls'],actual_model_calls=sum(c['model_calls'] for c in completed),gold_opened=False))
