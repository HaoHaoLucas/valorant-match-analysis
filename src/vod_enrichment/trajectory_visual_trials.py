"""Paired native-window visual experiments; no reference input is accepted.

Dense detections use the pinned raw classifier gates. Offline tracking is an
independent arm seeded only by frozen current raw direct identity evidence.
All patches remain experimental machine estimates and preserve baseline life.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import numpy as np
from .trajectory_compact_video import read, write, classify_frame, reject_duplicate_uids
from .trajectory_point_tracking import file_sha256


def eligible(frame, uid):
    validity=frame.get('validity',{})
    return (frame.get('view_valid') is True and validity.get('layout_valid') is True
        and validity.get('registration_valid') is True and validity.get('cut') is not True
        and any(p['player_uid']==uid and
        p.get('life_state')!='dead' and p.get('position') is not None for p in frame['players'])
    )


def continuous_scope(frames, uid):
    """Every traversed native frame must preserve validity and the life segment.

    A wholly unknown segment remains conditional on survival; a transition from
    unknown to a named life segment cannot be bridged automatically.
    """
    if not frames or not all(eligible(f,uid) for f in frames):
        return False
    players=[next(p for p in f['players'] if p['player_uid']==uid) for f in frames]
    return (len({f['round_uid'] for f in frames})==1
        and len({p.get('life_segment_id') for p in players})==1)


def transform(xy, registration, inverse=False):
    matrix=np.asarray(registration['homography'],float)
    if inverse:
        matrix=np.linalg.inv(matrix)
    x,y,w,h=registration['rect']
    v=matrix@np.array([xy[0],xy[1],1.] if inverse else [xy[0]+x,xy[1]+y,1.])
    point=(v[:2]/v[2]).tolist()
    return [point[0]-x,point[1]-y] if inverse else point


def consensus_positions(results, queries, *, tolerance_px=8):
    """Require two independent-in-time raw seeds to agree at each output frame."""
    by_uid=defaultdict(list)
    for i,q in enumerate(queries):
        by_uid[q.player_uid].append(i)
    accepted=[]
    for r in results:
        row={}
        for uid,indices in by_uid.items():
            if len(indices)!=2 or not all(r.visible[i] for i in indices):
                continue
            a,b=[r.xy[i] for i in indices]
            if math.dist(a,b)<=tolerance_px:
                row[uid]=[(a[0]+b[0])/2,(a[1]+b[1])/2]
        accepted.append(row)
    return accepted


def normalize_patches(raw_path, manifest_path, output_path):
    """Derive a separately receipted comparison file without coverage promotion.

    Raw predictions stay untouched. Only frozen baseline eligibility and source
    metadata are used; coordinates are copied exactly and no labels are read.
    """
    windows=read(manifest_path)['windows']
    receipt=dict(raw_sha256=file_sha256(raw_path),manifest_sha256=file_sha256(manifest_path),
        coordinates_changed=False,gold_opened=False,accepted=0,rejected=Counter())
    active_round=None;frames={}
    output_path=Path(output_path)
    if output_path.exists():raise ValueError('Comparison patch output already exists')
    with Path(raw_path).open(encoding='utf8') as incoming,output_path.open('w',encoding='utf8') as outgoing:
        for line in incoming:
            row=json.loads(line);uid=row['round_uid']
            if uid!=active_round:
                window=next(w for w in windows if w['round_uid']==uid)
                if file_sha256(window['baseline'])!=window['baseline_sha256']:raise ValueError('Baseline drift')
                frames={round(f['video_ms'],3):f for f in read(window['baseline'])['frames']}
                active_round=uid
            f=frames.get(round(row['video_ms'],3))
            if f is None or not eligible(f,row['player_uid']):
                receipt['rejected']['baseline_eligibility']+=1;continue
            if not any(w['round_uid']==uid and w['start_video_ms']-.001<=row['video_ms']<w['end_video_ms'] for w in windows):
                receipt['rejected']['outside_frozen_window']+=1;continue
            player=next(p for p in f['players'] if p['player_uid']==row['player_uid'])
            row['provenance']['proposal_source']=row['provenance'].get('proposal_source','fresh_detector_observation')
            row['provenance']['original_proposal_position_source']=row.get('position_source')
            row['position_source']=player['position_source']
            outgoing.write(json.dumps(row)+'\n');receipt['accepted']+=1
    receipt['comparison_sha256']=file_sha256(output_path)
    write(output_path.with_suffix('.receipt.json'),receipt)
    return receipt


def run(manifest, output, arm, *, current_run, checkpoint=None, source_root=None):
    import torch
    from .media import frames
    torch.set_num_threads(4)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    patchpath=output/f'{arm}-patches.jsonl'
    if patchpath.exists():
        raise ValueError('Use a fresh patch output')
    m=read(manifest);config=read(m['config'])
    if file_sha256(m['config'])!=m['config_sha256']:
        raise ValueError('Config drift')
    cache={};summary=dict(arm=arm,manifest_sha256=file_sha256(manifest),
        config_sha256=file_sha256(m['config']),windows=[],gold_opened=False,
        model_hashes={k:v for k,v in config.items() if k.endswith('sha256')},
        chunk_frames=60,chunk_overlap_frames=16,consensus_tolerance_px=8)
    if arm=='dense':
        from .trajectory_stage1_video import _load_detector, _detect
        from .trajectory_compact_identity import CompactIdentity
        from .agent_team_color import TeamColor
        model=CompactIdentity(config['checkpoint'],config['checkpoint_sha256'],'cuda')
        color=TeamColor(config['team_color_checkpoint'],config['team_color_checkpoint_sha256'],device='cuda')
    else:
        from .trajectory_point_tracking import CoTracker3OfflineAdapter, PointQuery
        tracker=CoTracker3OfflineAdapter(checkpoint,source_root=source_root)
        summary['tracker']=tracker.metadata
    with patchpath.open('w',encoding='utf8') as handle:
      for window in m['windows']:
        uid=window['round_uid'];source=config['sources'][window['map_uid']]
        clip=next(c for c in config['clips'] if uid in c['key'])
        if uid not in cache:
            if file_sha256(clip['evidence'])!=clip['evidence_sha256']:
                raise ValueError('Evidence drift')
            evidence=read(clip['evidence'])
            cache[uid]=evidence
        evidence=cache[uid]
        if file_sha256(window['baseline'])!=window['baseline_sha256']:
            raise ValueError('Baseline drift')
        baseline=read(window['baseline'])
        bf={round(f['video_ms'],3):f for f in baseline['frames']}
        native=window['native_pts'];wanted={round(t,3) for t in native}
        decoded=[(t,f) for t,f in frames(Path(source['media_path']),native[0],native[-1]+.002,fps=None) if round(t,3) in wanted]
        if len(decoded)!=len(native) or any(abs(t-n)> .001 for (t,_),n in zip(decoded,native)):
            raise ValueError('Native PTS mismatch')
        x,y,w,h=source['registration']['rect']
        crops=[f[y:y+h,x:x+w] for t,f in decoded]
        stats=dict(window_id=window['window_id'],native_frames=len(native),model_calls=0,detections=0,patches=0,accepted_uid=Counter())
        rows=[]
        def patch(i,puid,point,provenance):
            if not eligible(bf[round(native[i],3)],puid) or not all(math.isfinite(v) and 0<=v<=100 for v in point):
                return
            rows.append(dict(round_uid=uid,video_ms=native[i],player_uid=puid,position=point,
                position_source=next(p['position_source'] for p in bf[round(native[i],3)]['players'] if p['player_uid']==puid),
                provenance=dict(method='dense_current_raw_direct' if arm=='dense' else 'cotracker_dual_anchor_consensus',
                    proposal_source='fresh_detector_observation' if arm=='dense' else 'point_tracking_model_estimate',
                    experimental_only=True,human_confirmed=False,visibility_is_life_state=False,**provenance)))
        rundir=Path(current_run)/window['map_uid']/uid
        if arm=='dense':
            if 'detector' not in locals():
                if evidence['model_candidate']['model_sha256']!=config['center_model_sha256']:
                    raise ValueError('Unexpected detector')
                detector=_load_detector(evidence['model_candidate'])
            from .trajectory_round_team_mapping import mapped_detail
            mapping=read(rundir/'round-team-mapping.json')
            classifications=[]
            for i,(t,full) in enumerate(decoded):
                frame=bf[round(t,3)]
                if not frame.get('view_valid'):
                    continue
                obs=dict(round_uid=uid,video_ms=t,view_valid=True,detections=[])
                for j,d in enumerate(_detect(detector,crops[i],0)):
                    a,b,c,d2=d['box']; center=[(a+c)/2,(b+d2)/2]
                    obs['detections'].append(dict(detection_id=f'dense:{uid}:{t:.6f}:{j}',center_px=center,center_plot=transform(center,source['registration']),detector_score=d['score']))
                detail=mapped_detail(obs,{},mapping)
                classified,bindings=classify_frame(model,crops[i],obs,detail,source,config['identity_policy'],color)
                bindings=reject_duplicate_uids([obs],bindings)
                stats['model_calls']+=3;stats['detections']+=len(obs['detections'])
                for network in ('detector_calls','identity_calls','color_calls'):
                    stats[network]=stats.get(network,0)+1
                classifications.append(dict(video_ms=t,observation=obs,classifications=classified,bindings=bindings))
                for d in obs['detections']:
                    binding=bindings[d['detection_id']]
                    if binding.get('player_uid'):
                        patch(i,binding['player_uid'],d['center_plot'],dict(evidence_id=d['detection_id'],identity_binding=binding))
            write(output/f"{window['window_id']}-dense-evidence.json",classifications)
        else:
            direct=read(rundir/'direct-bindings.json')
            observations=evidence['observations']
            seeds=defaultdict(list)
            for obs in observations:
                idx=next((i for i,t in enumerate(native) if abs(t-obs['video_ms'])<.001),None)
                if idx is None or not obs.get('view_valid'):continue
                counts=Counter(direct.get(d['detection_id'],{}).get('player_uid') for d in obs['detections'])
                for d in obs['detections']:
                    puid=direct.get(d['detection_id'],{}).get('player_uid')
                    if puid and counts[puid]==1 and eligible(bf[round(native[idx],3)],puid):
                        seeds[puid].append((idx,d))
            # Short native-frame chunks bound 8GB GPU use; each chunk restarts
            # from original raw anchors, never from a previous model estimate.
            estimates=defaultdict(list);chunk_reports=[]
            for start in range(0,len(native),44):
                end=min(start+60,len(native));queries=[]
                for puid,ss in sorted(seeds.items()):
                    if not continuous_scope([bf[round(t,3)] for t in native[start:end]],puid):continue
                    subset=[(i,d) for i,d in ss if start<=i<end]
                    if len(subset)<2 or subset[-1][0]-subset[0][0]<6:continue
                    for i,d in (subset[0],subset[-1]):
                        queries.append(PointQuery(d['detection_id'],tuple(d['center_px']),i,'frozen_current_raw_direct',puid))
                if not queries:continue
                result=tracker.track_window(crops[start:end],queries,first_frame_index=start)
                stats['model_calls']+=1
                accepted=consensus_positions(result,queries)
                chunk_reports.append(dict(start=start,end=end,queries=[q.__dict__ for q in queries],accepted=sum(len(x) for x in accepted)))
                for j,vals in enumerate(accepted):
                    for puid,point in vals.items():estimates[(start+j,puid)].append(point)
                del result;torch.cuda.empty_cache()
            for (i,puid),points in estimates.items():
                if any(math.dist(a,b)>8 for a in points for b in points):continue
                patch(i,puid,transform(np.mean(points,axis=0),source['registration']),dict(anchor_source='frozen_current_raw_direct',chunk_overlap_consensus=True))
            write(output/f"{window['window_id']}-cotracker-evidence.json",chunk_reports)
        for row in rows:
            handle.write(json.dumps(row)+'\n');stats['accepted_uid'][row['player_uid']]+=1
        handle.flush();stats['patches']=len(rows);summary['windows'].append(stats)
        write(output/f'{arm}-summary.json',summary)
        print(window['window_id'],stats['model_calls'],len(rows),flush=True)
    summary['patch_sha256']=file_sha256(patchpath)
    summary['patch_count']=sum(w['patches'] for w in summary['windows'])
    write(output/f'{arm}-summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--arm',choices=['dense','cotracker'],required=True);p.add_argument('--current-run',required=True)
    p.add_argument('--checkpoint');p.add_argument('--source-root');a=p.parse_args()
    run(a.manifest,a.output,a.arm,current_run=a.current_run,checkpoint=a.checkpoint,source_root=a.source_root)

if __name__=='__main__':main()
