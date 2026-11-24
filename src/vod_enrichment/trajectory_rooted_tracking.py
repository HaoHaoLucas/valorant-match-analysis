"""Long offline paths rooted in two real identity observations, with return checks."""
from __future__ import annotations
from collections import defaultdict,Counter
from functools import partial
import hashlib
import json
import math
from pathlib import Path

from .media_digest import media_sha256
from .trajectory_compact_video import read
from .trajectory_adaptive_vision import atomic_write,digest,resume_valid
from .trajectory_point_tracking import file_sha256
from .trajectory_visual_trials import transform
from .trajectory_adaptive_tracking import seed_pair

POLICY=dict(sample_fps=15,max_sample_gap_ms=250,agreement_px=8,feature_chunk_frames=16,
    root_source='frozen_native_compact_visual',selection='all remaining non-dead null runs with two real roots in the same life/view scope',
    estimates_are_new_identity_anchors=False)


def shortest_pair(rows,start,end):
    """Minimize total real span covering both roots and the entire null run."""
    rows=sorted(rows,key=lambda r:r['video_ms']);options=[]
    for i,left in enumerate(rows):
        for right in rows[i+1:]:
            pair=seed_pair([left,right])
            if pair:
                span=max(end,right['video_ms'])-min(start,left['video_ms'])
                options.append((span,abs(start-left['video_ms'])+abs(end-right['video_ms']),left,right))
                # With fixed left, the earliest valid right minimizes the span;
                # later right can only tie it, with no advantage to span length.
                break
    if not options:return []
    best=min(options,key=lambda row:(row[0],row[1],row[2]['evidence_id'],row[3]['evidence_id']))
    return [best[2],best[3]]


def rooted_plan(manifest,seeds,scope_by_round):
    tasks=[];counts=Counter();seen=set()
    for window in manifest['windows']:
        rid=window['round_uid']
        if rid in seen:continue
        seen.add(rid);baseline=read(window['baseline'])
        if file_sha256(window['baseline'])!=window['baseline_sha256']:raise ValueError('Baseline drift')
        frames=baseline['frames'];scope=scope_by_round[rid];runs=defaultdict(list)
        for i,f in enumerate(frames):
            for p in f['players']:
                if p['life_state']=='dead' or p['position'] is not None:continue
                counts['all_null_cells']+=1;epoch=scope(rid,p['player_uid'],f['video_ms'])
                if epoch is None:counts['blocked_scope_cells']+=1;continue
                key=p['player_uid'],epoch
                if not runs[key] or runs[key][-1][-1][0]!=i-1:runs[key].append([])
                runs[key][-1].append((i,f['video_ms']))
        for (uid,epoch),groups in runs.items():
            roots=[s for s in seeds.get((rid,uid),[]) if tuple(s['epoch'])==tuple(epoch)]
            for group in groups:
                start,end=group[0][1],group[-1][1];pair=shortest_pair(roots,start,end)
                if not pair:counts['no_same_scope_two_raw_roots_cells']+=len(group);continue
                lo=min(start,*(s['video_ms'] for s in pair));hi=max(end,*(s['video_ms'] for s in pair))
                traversed=[f for f in frames if lo-.001<=f['video_ms']<=hi+.001]
                if any(scope(rid,uid,f['video_ms'])!=epoch for f in traversed):
                    counts['traversal_scope_barrier_cells']+=len(group);continue
                pts=[];next_time=lo
                for f in traversed:
                    t=f['video_ms']
                    if t+.001>=next_time:pts.append(t);next_time=t+1000/POLICY['sample_fps']
                pts=sorted(set(pts+[start,end]+[s['video_ms'] for s in pair]))
                if any(b-a>POLICY['max_sample_gap_ms'] for a,b in zip(pts,pts[1:])):
                    counts['native_sampling_gap_cells']+=len(group);continue
                task=dict(round_uid=rid,map_uid=window['map_uid'],player_uid=uid,epoch=epoch,
                    baseline=window['baseline'],baseline_sha256=window['baseline_sha256'],
                    native_pts=pts,roots=pair,null_pts=[r[1] for r in group],covered_null_cells=len(group))
                task['path_id']='rooted-'+digest(task)[:20];tasks.append(task)
                counts['potential_supported_null_cells']+=len(group)
    return dict(policy=POLICY,tasks=tasks,counts=dict(counts),estimated_model_calls=2*len(tasks),
        max_input_frames=max((len(t['native_pts']) for t in tasks),default=0),gold_opened=False)


def consistent_samples(forward,returned,roots,root_indices,endpoint_index):
    """Two root paths, cross-root check and a target -> original-root return."""
    root_ok=[]
    for qi,(root,ri) in enumerate(zip(roots,root_indices)):
        root_ok.append(returned[ri].visible[qi] and math.dist(returned[ri].xy[qi],root['center_px'])<=POLICY['agreement_px'])
    accepted=[]
    for i,(a,b) in enumerate(zip(forward,returned)):
        points=a.xy+b.xy
        okay=(all(root_ok) and all(a.visible) and all(b.visible)
            and all(math.dist(x,y)<=POLICY['agreement_px'] for x in points for y in points))
        accepted.append([sum(p[j] for p in points)/len(points) for j in (0,1)] if okay else None)
    return accepted,root_ok


def verifiable_endpoint(task,forward,known_seeds):
    """Pick the farthest verifiable target, keeping occluded targets missing."""
    choices=[];targets={round(t,3) for t in task['null_pts']}
    for i,row in enumerate(forward):
        t=task['native_pts'][i]
        if round(t,3) not in targets or not all(row.visible) or math.dist(*row.xy)>POLICY['agreement_px']:
            continue
        point=[sum(p[j] for p in row.xy)/2 for j in (0,1)]
        conflicts=[s for (rid,uid),rows in known_seeds.items() if rid==task['round_uid'] and uid!=task['player_uid'] for s in rows
            if abs(s['video_ms']-t)<.001 and math.dist(s['center_px'],point)<=POLICY['agreement_px']]
        own=[s for s in known_seeds.get((task['round_uid'],task['player_uid']),[]) if abs(s['video_ms']-t)<.001]
        if conflicts or any(math.dist(s['center_px'],point)>POLICY['agreement_px'] for s in own):continue
        choices.append(i)
    return max(choices,key=lambda i:min(abs(task['native_pts'][i]-s['video_ms']) for s in task['roots'])) if choices else None


def run_rooted(manifest,config,seeds,scope_by_round,inputs,output,checkpoint,source_root,sources,*,plan_only=False,root_source=None,conflict_seeds=None):
    root_source=root_source or POLICY['root_source'];known_seeds=conflict_seeds if conflict_seeds is not None else seeds
    policy=dict(POLICY,root_source=root_source)
    plan=rooted_plan(manifest,seeds,scope_by_round);plan['policy']=policy;atomic_write(output/'rooted-plan.json',plan)
    print(json.dumps({k:v for k,v in plan.items() if k!='tasks'}),flush=True)
    if plan_only:return plan
    for w in manifest['windows']:inputs[w['baseline']]=w['baseline_sha256']
    for source in config['sources'].values():
        inputs[source['media_path']]=media_sha256(source['media_path'])
        if inputs[source['media_path']]!=source['media_sha256']:raise ValueError('Media drift')
    if any(file_sha256(p)!=sha for p,sha in sources.items()):raise ValueError('Source changed during plan')
    tracker_sources={str(p):file_sha256(p) for p in sorted(Path(source_root).rglob('*.py'))}
    capture=output/'source-capture';capture.mkdir(exist_ok=True)
    for path,sha in sources.items():
        target=capture/Path(path).name
        if target.exists() and file_sha256(target)!=sha:raise ValueError('Captured source drift')
        target.write_bytes(Path(path).read_bytes())
    launch=dict(inputs=inputs,sources=sources,tracker_sources=tracker_sources,policy=policy,
        plan_sha256=file_sha256(output/'rooted-plan.json'),gold_opened=False)
    launchpath=output/'launch-receipt.json'
    if launchpath.exists() and read(launchpath)!=launch:raise ValueError('Launch drift; choose fresh output')
    atomic_write(launchpath,launch)
    import torch
    from .media import frames
    from .trajectory_point_tracking import CoTracker3OfflineAdapter,PointQuery
    torch.set_num_threads(4)
    tracker=CoTracker3OfflineAdapter(checkpoint,source_root=source_root,
        expected_sha256='2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834')
    # Official model's feature extraction batch parameter bounds activation
    # memory while retaining the full offline temporal window and checkpoint.
    tracker.model.model.forward=partial(tracker.model.model.forward,fmaps_chunk_size=POLICY['feature_chunk_frames'])
    completed=[]
    for task in plan['tasks']:
        path=output/(task['path_id']+'.json');receiptpath=path.with_suffix('.receipt.json');signature=digest(dict(task=task,launch=launch))
        if resume_valid(path,receiptpath,signature):completed.append(read(receiptpath));continue
        source=config['sources'][task['map_uid']];x,y,w,h=source['registration']['rect'];native=task['native_pts'];wanted={round(t,3) for t in native}
        decoded=[(t,f[y:y+h,x:x+w]) for t,f in frames(Path(source['media_path']),native[0],native[-1]+.002,fps=None) if round(t,3) in wanted]
        if len(decoded)!=len(native) or any(abs(t-n)>.001 for (t,_),n in zip(decoded,native)):raise ValueError('Native PTS mismatch')
        indices=[];queries=[]
        for root in task['roots']:
            i=next(i for i,t in enumerate(native) if abs(t-root['video_ms'])<.001);indices.append(i)
            if hashlib.sha256(decoded[i][1].tobytes()).hexdigest()!=root['source_frame_sha256']:raise ValueError('Root native pixels mismatch')
            queries.append(PointQuery(root['evidence_id'],tuple(root['center_px']),i,'fresh_raw_native_identity',task['player_uid']))
        print(task['path_id'],'BEGIN',len(native),'frames',task['covered_null_cells'],'null cells',flush=True)
        forward=tracker.track_window([f for t,f in decoded],queries,backward_tracking=True)
        ei=verifiable_endpoint(task,forward,known_seeds)
        return_queries=[]
        if ei is not None:
            return_queries=[PointQuery(q.query_id,tuple(forward[ei].xy[j]),ei,'continuation_of_original_root_path',q.player_uid) for j,q in enumerate(queries)]
            returned=tracker.track_window([f for t,f in decoded],return_queries,backward_tracking=True)
            accepted,root_ok=consistent_samples(forward,returned,task['roots'],indices,ei)
        else:
            returned=[];accepted=[None]*len(forward);root_ok=[False,False]
        candidates=[];rejections=Counter()
        for i,point in enumerate(accepted):
            if point is None:rejections['visibility_root_return_or_path_disagreement']+=1;continue
            conflicts=[s for (rid,uid),rows in known_seeds.items() if rid==task['round_uid'] and uid!=task['player_uid'] for s in rows
                if abs(s['video_ms']-native[i])<.001 and math.dist(s['center_px'],point)<=POLICY['agreement_px']]
            own=[s for s in known_seeds.get((task['round_uid'],task['player_uid']),[]) if abs(s['video_ms']-native[i])<.001]
            if conflicts or any(math.dist(s['center_px'],point)>POLICY['agreement_px'] for s in own):
                rejections['known_uid_raw_conflict']+=1;continue
            if not all(math.isfinite(v) and 0<=v<bound for v,bound in zip(point,(w,h))):rejections['out_of_crop']+=1;continue
            root_ids=[s['evidence_id'] for s in task['roots']]
            candidates.append(dict(candidate_id=f"{task['path_id']}:{i}",path_id=task['path_id'],root_evidence_ids=root_ids,
                round_uid=task['round_uid'],video_ms=native[i],player_uid=task['player_uid'],position=transform(point,source['registration']),center_px=point,
                visible=True,usable_for_position=True,provenance=dict(independent_direction_agreement=True,independent_seed_paths=True,
                    round_trip_root_consistency=True,observation_status='model_estimate',root_source=root_source,
                    identity_machine_evidence_ids=root_ids,anchor_pts_ms=[s['video_ms'] for s in task['roots']],
                    agreement_contract='two_real_root_paths_and_root_return_consistency_not_statistical_independence',
                    visibility_is_life_state=False,estimates_used_as_new_identity_anchors=False,confidence_calibrated=False)))
        atomic_write(path,dict(task=task,queries=[q.__dict__ for q in queries],return_queries=[q.__dict__ for q in return_queries],
            raw_tracks=[r.to_dict() for r in forward],return_tracks=[r.to_dict() for r in returned],root_return_passed=root_ok,native_samples=candidates,rejections=dict(rejections)))
        receipt=dict(input_signature=signature,output=str(path.resolve()),output_sha256=file_sha256(path),samples=len(candidates),covered_null_cells=task['covered_null_cells'],root_return_passed=root_ok,model_calls=1+bool(returned))
        atomic_write(receiptpath,receipt);completed.append(receipt);atomic_write(output/'progress.json',dict(chunks=completed))
        print(task['path_id'],'DONE',len(candidates),dict(rejections),flush=True)
        del forward,returned,decoded;torch.cuda.empty_cache()
    if any(file_sha256(p)!=sha for p,sha in {**sources,**tracker_sources}.items()):raise ValueError('Source changed during inference')
    atomic_write(output/'summary.json',dict(chunks=completed,launch_sha256=file_sha256(launchpath),estimated_model_calls=plan['estimated_model_calls'],actual_model_calls=sum(c['model_calls'] for c in completed),gold_opened=False))
