"""Scoped, raw-seeded CoTracker evidence for remaining adaptive repair windows.

Null trajectory targets are allowed. Every model query is an actual detector
center, never a previously reconstructed or tracked position. Tracking outputs
remain model estimates, with two independent raw query paths retained.
"""
from __future__ import annotations
import argparse
import bisect
import hashlib
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from .media_digest import media_sha256
from .trajectory_compact_video import read, write
from .trajectory_point_tracking import file_sha256
from .trajectory_visual_trials import transform, consensus_positions
from .trajectory_adaptive_vision import atomic_write, digest, resume_valid, sampled_pts

POLICY=dict(chunk_frames=60,overlap_frames=16,min_seed_separation_ms=200.,
            consensus_tolerance_px=8.,max_speed_percent_s=18.,observation_radius_percent=2.)


def continuous_target_scope(frames, uid):
    """Known death, real life changes, invalid views and cuts are hard barriers.

    Missing position/life metadata is not itself a death or a revival event.
    The first known life label initializes the same uninterrupted episode.
    """
    if not frames or len({f['round_uid'] for f in frames})!=1:
        return False
    known=None
    for frame in frames:
        validity=frame.get('validity',{})
        if (frame.get('view_valid') is not True or validity.get('layout_valid') is not True
            or validity.get('registration_valid') is not True or validity.get('cut') is True):
            return False
        player=next((p for p in frame['players'] if p['player_uid']==uid),None)
        if player is None or player.get('life_state')=='dead':
            return False
        segment=player.get('life_segment_id')
        if segment is not None:
            if known is not None and known!=segment:
                return False
            known=segment
    return True


def seed_pair(rows):
    """Two distinct native crops in separate temporal bins, physically compatible."""
    ordered=sorted(rows,key=lambda r:(r['video_ms'],r['evidence_id']))
    for left in ordered:
        for right in reversed(ordered):
            dt=right['video_ms']-left['video_ms']
            if (dt>=POLICY['min_seed_separation_ms'] and left['crop_sha256']!=right['crop_sha256']
                and left.get('epoch')==right.get('epoch')
                and left.get('provider','raw_direct')==right.get('provider','raw_direct')
                and math.dist(left['position'],right['position']) <=
                    POLICY['max_speed_percent_s']*dt/1000+POLICY['observation_radius_percent']):
                return [left,right]
    return []


def build_plan(manifest, config, seeds, record_pts=None, scope_by_round=None):
    plans=[]
    for window in manifest['windows']:
        selected=sampled_pts(window)
        native_set=set(window['native_pts'])
        available=sorted(t for t in (record_pts or {}).get(window['round_uid'],[]) if t in native_set)
        if available:
            # Preserve exact existing raw-image PTS despite a changed window's
            # cadence origin; fill only actual sampling gaps, never resnap seeds.
            additions=[]
            for t in selected:
                i=bisect.bisect_left(available,t)
                neighbors=available[max(0,i-1):i+1]
                if min(abs(t-v) for v in neighbors)>50:
                    additions.append(t)
            selected=sorted(set(available+additions+[selected[0],selected[-1]]))
        baseline=read(window['baseline'])
        if file_sha256(window['baseline'])!=window['baseline_sha256']:
            raise ValueError('Baseline drift')
        frames=baseline['frames'];pts={round(t,3):i for i,t in enumerate(selected)}
        chunks=[]
        for start in range(0,len(selected),POLICY['chunk_frames']-POLICY['overlap_frames']):
            chunk_pts=selected[start:start+POLICY['chunk_frames']]
            if len(chunk_pts)<2:
                continue
            traversed=[f for f in frames if chunk_pts[0]-.001<=f['video_ms']<=chunk_pts[-1]+.001]
            pairs={};rejected={}
            for uid in window['target_uids']:
                ranges=[r for r in window.get('action_ranges',[]) if r['player_uid']==uid]
                if ranges and not any(r['start_video_ms']<=chunk_pts[-1] and r['end_video_ms']>chunk_pts[0] for r in ranges):
                    continue
                if not continuous_target_scope(traversed,uid):
                    rejected[uid]='cut_invalid_view_death_or_real_life_boundary';continue
                if scope_by_round:
                    scope=scope_by_round[window['round_uid']]
                    epochs={scope(window['round_uid'],uid,f['video_ms']) for f in traversed}
                    if None in epochs or len(epochs)!=1:
                        rejected[uid]='source_evidence_scope_boundary';continue
                candidates=[r for r in seeds.get((window['round_uid'],uid),[])
                    if round(r['video_ms'],3) in pts and chunk_pts[0]-.001<=r['video_ms']<=chunk_pts[-1]+.001]
                pair=seed_pair(candidates)
                if pair:pairs[uid]=pair
                else:rejected[uid]='no_two_distinct_raw_identity_seeds_in_chunk'
            chunks.append(dict(start=start,native_pts=chunk_pts,seed_pairs=pairs,rejected=rejected))
        plans.append(dict(window_id=window['window_id'],map_uid=window['map_uid'],round_uid=window['round_uid'],chunks=chunks))
    return dict(policy=POLICY,windows=plans,model_calls=sum(bool(c['seed_pairs']) for w in plans for c in w['chunks']),
        supported_uid_chunks=sum(len(c['seed_pairs']) for w in plans for c in w['chunks']),
        rejected_uid_chunks=dict(Counter(reason for w in plans for c in w['chunks'] for reason in c['rejected'].values())))


def remote_null_coverage(manifest,seeds,scope_by_round):
    """Feasibility only: count null cells with two real roots anywhere in scope.

    This does not claim paths exist or that CoTracker visibility/return checks
    have succeeded. Distant raw roots are not replaced with trajectory estimates.
    """
    reports=[];details=[];visited=set()
    for window in manifest['windows']:
        rid=window['round_uid']
        if rid in visited:continue
        visited.add(rid)
        frames=read(window['baseline'])['frames'];scope=scope_by_round[rid]
        by_epoch=defaultdict(list)
        for (round_uid,uid),rows in seeds.items():
            if round_uid==rid:
                for row in rows:by_epoch[uid,tuple(row['epoch'])].append(row)
        pairs={key:seed_pair(rows) for key,rows in by_epoch.items()}
        counts=Counter()
        for f in frames:
            for player in f['players']:
                if player['life_state']=='dead' or player['position'] is not None:continue
                counts['null_cells']+=1
                uid=player['player_uid'];epoch=scope(rid,uid,f['video_ms'])
                if epoch is None:counts['blocked_scope_cells']+=1;continue
                pair=pairs.get((uid,tuple(epoch)),[])
                if not pair:counts['no_two_raw_roots_in_same_scope_cells']+=1;continue
                counts['same_scope_remote_two_root_cells']+=1
                details.append(dict(round_uid=rid,video_ms=f['video_ms'],player_uid=uid,epoch=epoch,
                    roots=[dict(evidence_id=s['evidence_id'],video_ms=s['video_ms'],center_px=s['center_px'],crop_sha256=s['crop_sha256']) for s in pair],
                    distance_to_nearest_root_ms=min(abs(f['video_ms']-s['video_ms']) for s in pair)))
        reports.append(dict(round_uid=rid,**counts))
    totals={key:sum(r.get(key,0) for r in reports) for key in ('null_cells','blocked_scope_cells','no_two_raw_roots_in_same_scope_cells','same_scope_remote_two_root_cells')}
    return dict(totals=totals,rounds=reports,supported_null_cells=details,inference_performed=False,gold_opened=False,
        limitation='Same-scope root existence only; path visibility, propagation, overlap/round-trip consistency and UID conflicts remain untested.')


def run(manifest_path,vision_summary,output,checkpoint,source_root,*,plan_only=False,original_run=None,rooted=False,roster_provider=None,high_risk=False):
    sources_at_entry={str(p):file_sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    m=read(manifest_path);config=read(m['config']);summary=read(vision_summary)
    if file_sha256(m['config'])!=m['config_sha256']:raise ValueError('Config drift')
    inputs={str(p):file_sha256(p) for p in [manifest_path,vision_summary,m['config'],checkpoint]}
    records=[]
    for entry in summary['windows']:
        path=entry['output']
        if file_sha256(path)!=entry['output_sha256']:raise ValueError('Raw evidence drift')
        inputs[path]=entry['output_sha256'];records.extend(read(path))
    from .trajectory_adaptive_repair import collect_reliable_visual_anchors
    record_pts=defaultdict(set)
    for r in records:record_pts[r['round_uid']].add(r['video_ms'])
    from .trajectory_occlusion_recovery import _identity_scope_lookup
    seeds=defaultdict(list);scope_by_round={};completion_seeds=defaultdict(list)
    provider=read(roster_provider) if roster_provider else None
    if provider:
        inputs[roster_provider]=file_sha256(roster_provider)
        for path,sha in provider['inputs_sha256'].items():
            if file_sha256(path)!=sha:raise ValueError('Roster provider input drift')
            inputs[path]=sha
    for rid in {w['round_uid'] for w in m['windows']}:
        window=next(w for w in m['windows'] if w['round_uid']==rid)
        baseline=read(window['baseline'])
        clip=next(c for c in config['clips'] if rid in c['key'])
        source_bundle=read(clip['evidence']);inputs[clip['evidence']]=file_sha256(clip['evidence'])
        if inputs[clip['evidence']]!=clip['evidence_sha256']:raise ValueError('Source scope evidence drift')
        originals=[]
        if original_run:
            audit_path=Path(window['baseline']).with_name('repair-audit.json')
            prior_inputs=read(audit_path)['inputs_sha256'];inputs[str(audit_path)]=file_sha256(audit_path)
            original_dir=Path(original_run)/window['map_uid']/rid
            verified={}
            for filename in ('classification.json','direct-bindings.json'):
                path=original_dir/filename
                expected=next((h for p,h in prior_inputs.items() if Path(p).resolve()==path.resolve()),None)
                actual=file_sha256(path)
                if expected is None or actual!=expected:raise ValueError('Original raw evidence lacks matching freeze receipt')
                inputs[str(path)]=actual;verified[filename]=read(path)
            classes=verified['classification.json'];bindings=verified['direct-bindings.json']
            originals=[dict(round_uid=rid,video_ms=o['video_ms'],observation=o,
                classifications={d['detection_id']:classes.get(d['detection_id'],{}) for d in o['detections']},
                bindings={d['detection_id']:bindings.get(d['detection_id'],{}) for d in o['detections']})
                for o in source_bundle['observations'] if o['round_uid']==rid]
            record_pts[rid].update(r['video_ms'] for r in originals)
        reliable,_,_=collect_reliable_visual_anchors(baseline['roster'],baseline['frames'],
            [r for r in records if r['round_uid']==rid],source_bundle=source_bundle,original_records=originals,identity_policy=config['identity_policy'])
        scope_by_round[rid]=_identity_scope_lookup(baseline['frames'],source_bundle)
        for (round_uid,uid,epoch),anchors in reliable.items():
            seeds[round_uid,uid].extend(dict(evidence_id=a['id'],player_uid=uid,video_ms=a['video_ms'],center_px=a['center_px'],
                position=a['position'],crop_sha256=a['digest'],source_frame_sha256=a.get('source_frame_sha256'),support_ids=a['support_ids'],epoch=epoch) for a in anchors)
        if provider:
            from .trajectory_roster_completion import validate_candidates
            validated=validate_candidates(provider,[r for r in records if r['round_uid']==rid],baseline['roster'],baseline['frames'],
                avatar_diameter_px=config['sources'][window['map_uid']]['avatar_diameter_px'],identity_policy=config['identity_policy'])
            groups={g['group_id']:g for g in provider['groups']}
            for candidate in validated:
                uid=candidate['player_uid'];t=candidate['video_ms'];epoch=scope_by_round[rid](rid,uid,t)
                if epoch is None:continue
                group=groups[candidate['provenance']['group_id']]
                center=next(c for f in group['frames'] if f['video_ms']==t for c in f['centers'] if c['detection_id']==candidate['detection_id'])
                completion_seeds[rid,uid].append(dict(evidence_id=candidate['evidence_id'],player_uid=uid,video_ms=t,
                    center_px=center['center_px'],position=center['position'],crop_sha256=center['native_pixel_sha256'],
                    source_frame_sha256=center['source_frame_sha256'],epoch=epoch,provider='roster_completion',
                    completion_group=group,completion_provenance=candidate['provenance']))
    del records
    if high_risk:
        from .trajectory_high_risk_tracking import run_high_risk
        planning_seeds={key:list(rows) for key,rows in seeds.items()}
        for key,rows in completion_seeds.items():planning_seeds.setdefault(key,[]).extend(rows)
        return run_high_risk(m,config,planning_seeds,seeds,record_pts,scope_by_round,inputs,output,checkpoint,source_root,sources_at_entry,plan_only=plan_only)
    if rooted:
        from .trajectory_rooted_tracking import run_rooted
        return run_rooted(m,config,completion_seeds if provider else seeds,scope_by_round,inputs,output,checkpoint,source_root,sources_at_entry,
            plan_only=plan_only,root_source='validated_roster_completion' if provider else None,conflict_seeds=seeds)
    remote=remote_null_coverage(m,seeds,scope_by_round)
    atomic_write(output/'remote-null-coverage.json',remote)
    print(json.dumps(dict(remote_scope_null_coverage=remote['totals'])),flush=True)
    plan=build_plan(m,config,seeds,record_pts,scope_by_round);atomic_write(output/'plan.json',plan)
    print(json.dumps({k:v for k,v in plan.items() if k!='windows'}),flush=True)
    if plan_only:return plan
    for window in m['windows']:inputs[window['baseline']]=window['baseline_sha256']
    for source in config['sources'].values():
        inputs[source['media_path']]=media_sha256(source['media_path'])
        if inputs[source['media_path']]!=source['media_sha256']:raise ValueError('Media drift')
    sources=sources_at_entry
    if any(file_sha256(p)!=sha for p,sha in sources.items()):
        raise ValueError('Source changed during planning; restart with frozen source')
    tracker_sources={str(p):file_sha256(p) for p in sorted(Path(source_root).rglob('*.py'))}
    capture=output/'source-capture';capture.mkdir(exist_ok=True)
    for path,sha in sources.items():
        target=capture/Path(path).name
        if target.exists() and file_sha256(target)!=sha:raise ValueError('Captured source drift')
        target.write_bytes(Path(path).read_bytes())
    launch=dict(inputs=inputs,sources=sources,tracker_sources=tracker_sources,policy=POLICY,
                plan_sha256=file_sha256(output/'plan.json'),gold_opened=False)
    launchpath=output/'launch-receipt.json'
    if launchpath.exists() and read(launchpath)!=launch:raise ValueError('Launch drift; use fresh output')
    atomic_write(launchpath,launch)
    import torch
    from .media import frames
    from .trajectory_point_tracking import CoTracker3OfflineAdapter,PointQuery
    torch.set_num_threads(4)
    tracker=CoTracker3OfflineAdapter(checkpoint,source_root=source_root,
        expected_sha256='2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834')
    completed=[]
    for window in plan['windows']:
        source=config['sources'][window['map_uid']];x,y,w,h=source['registration']['rect']
        for ci,chunk in enumerate(window['chunks']):
            if not chunk['seed_pairs']:continue
            path=output/f"{window['window_id']}-chunk-{ci:04}.json";receiptpath=path.with_suffix('.receipt.json')
            signature=digest(dict(launch=launch,window=window['window_id'],chunk=chunk))
            if resume_valid(path,receiptpath,signature):completed.append(read(receiptpath));continue
            native=chunk['native_pts'];wanted={round(t,3) for t in native}
            decoded=[(t,f[y:y+h,x:x+w]) for t,f in frames(Path(source['media_path']),native[0],native[-1]+.002,fps=None) if round(t,3) in wanted]
            if len(decoded)!=len(native) or any(abs(t-n)>.001 for (t,_),n in zip(decoded,native)):raise ValueError('Native PTS mismatch')
            queries=[]
            for uid,pair in sorted(chunk['seed_pairs'].items()):
                for seed in pair:
                    index=next(i for i,t in enumerate(native) if abs(t-seed['video_ms'])<.001)
                    if hashlib.sha256(decoded[index][1].tobytes()).hexdigest()!=seed['source_frame_sha256']:
                        raise ValueError('Decoded raw seed pixels do not match frozen evidence')
                    queries.append(PointQuery(seed['evidence_id'],tuple(seed['center_px']),index,'fresh_raw_native_identity',uid))
            tracks=tracker.track_window([f for t,f in decoded],queries,backward_tracking=True)
            consensus=consensus_positions(tracks,queries,tolerance_px=POLICY['consensus_tolerance_px'])
            candidates=[]
            for i,values in enumerate(consensus):
                for uid,point in values.items():
                    candidates.append(dict(candidate_id=f"{window['window_id']}:{ci}:{i}:{uid}",round_uid=window['round_uid'],video_ms=native[i],player_uid=uid,
                        center_px=point,position=transform(point,source['registration']),visible=True,usable_for_position=True,
                        provenance=dict(independent_direction_agreement=True,independent_seed_paths=True,observation_status='model_estimate',
                            identity_machine_evidence_ids=[s['evidence_id'] for s in chunk['seed_pairs'][uid]],
                            anchor_pts_ms=[s['video_ms'] for s in chunk['seed_pairs'][uid]],visibility_is_life_state=False,estimates_used_as_seeds=False)))
            atomic_write(path,dict(window_id=window['window_id'],chunk_index=ci,native_pts=native,queries=[q.__dict__ for q in queries],
                raw_tracks=[r.to_dict() for r in tracks],native_samples=candidates))
            receipt=dict(input_signature=signature,output=str(path.resolve()),output_sha256=file_sha256(path),samples=len(candidates))
            atomic_write(receiptpath,receipt);completed.append(receipt);atomic_write(output/'progress.json',dict(chunks=completed))
            print(window['window_id'],ci,len(candidates),flush=True)
            del tracks,decoded;torch.cuda.empty_cache()
    if any(file_sha256(p)!=sha for p,sha in {**sources,**tracker_sources}.items()):raise ValueError('Source changed during run')
    atomic_write(output/'summary.json',dict(chunks=completed,launch_sha256=file_sha256(launchpath),gold_opened=False))


def main():
    p=argparse.ArgumentParser()
    for name in ('manifest','vision-summary','output','checkpoint','source-root'):p.add_argument('--'+name,required=True)
    p.add_argument('--original-run')
    p.add_argument('--rooted',action='store_true')
    p.add_argument('--roster-provider')
    p.add_argument('--high-risk',action='store_true')
    p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    run(a.manifest,a.vision_summary,a.output,a.checkpoint,a.source_root,plan_only=a.plan_only,original_run=a.original_run,rooted=a.rooted,roster_provider=a.roster_provider,high_risk=a.high_risk)


if __name__=='__main__':main()
