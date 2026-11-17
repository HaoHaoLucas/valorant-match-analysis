"""Multi-frame, ten-center roster completion candidates from frozen raw evidence.

No reference input, raw-classification mutation or life-state inference occurs.
The remaining UID is a machine deduction, never a single-frame identity anchor.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from .trajectory_adaptive_schedule import valid
from .trajectory_compact_identity import bind_frame_identity
from .trajectory_experiment_audit import point, read, sha256
from .trajectory_occlusion_recovery import _identity_scope_lookup


POLICY=dict(detector_min=.75,nonplayer_max=.1,near_duplicate_avatar_fraction=.5,
    max_link_px=12.,max_gap_ms=250.,min_span_ms=200.,time_bin_ms=200.,
    min_support_bins=2,min_distinct_pixels_per_uid=2)


def complete(records, roster, frames, *, avatar_diameter_px, identity_policy=None):
    ids={p['player_uid'] for p in roster}; agents={p['player_uid']:p['agent'] for p in roster}
    if len(ids)!=10 or not math.isfinite(avatar_diameter_px) or avatar_diameter_px<=0:
        raise ValueError('Ten unique roster slots and measured avatar geometry required')
    scope=_identity_scope_lookup(frames,{})
    native={};latched=defaultdict(bool);last={}
    for frame in frames:
        rid,t=frame['round_uid'],frame['video_ms']
        if rid in last and t<=last[rid]:raise ValueError('Strict native PTS order required')
        last[rid]=t
        if {p['player_uid'] for p in frame['players']}!=ids:raise ValueError('Roster drift')
        for p in frame['players']:
            if p['life_state']=='dead':latched[rid,p['player_uid']]=True
            elif p['life_state']=='alive':latched[rid,p['player_uid']]=False
        native[rid,t]=(frame,{u for u in ids if latched[rid,u]})
    counts=Counter();eligible=[];seen={}
    for record in sorted(records,key=lambda r:(r['round_uid'],r['video_ms'])):
        rid,t=record['round_uid'],record['video_ms'];obs=record['observation']
        key=(rid,t)
        digest=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
        if key in seen:
            if seen[key]!=digest:raise ValueError('Competing raw records at exact native PTS')
            counts['duplicate_raw_frame']+=1;continue
        seen[key]=digest;counts['raw_frames']+=1
        if key not in native or obs.get('round_uid')!=rid or obs.get('video_ms')!=t:
            counts['non_native_or_mismatched_frame']+=1;continue
        frame,dead=native[key]
        if not valid(frame) or not valid(obs):counts['invalid_view']+=1;continue
        if dead:counts['any_latched_dead_rejected']+=1;continue
        ds=[]
        for det in obs.get('detections',[]):
            raw=record['classifications'].get(det['detection_id'],{})
            if (det.get('detector_score',0)<POLICY['detector_min']
                    or raw.get('identity_probabilities',{}).get('non_player',1)>POLICY['nonplayer_max']
                    or not raw.get('geometry',{}).get('geometry_eligible')
                    or raw.get('geometry_eligible') is False
                    or not raw.get('native_pixel_sha256') or not raw.get('source_frame_sha256')
                    or raw.get('video_ms')!=t or raw.get('detection_id')!=det['detection_id']
                    or raw.get('source_pixel_hash_contract')!='native_minimap_bgr_bytes'
                    or raw.get('geometry',{}).get('center_px')!=det.get('center_px')
                    or not isinstance(det.get('center_px'),list) or len(det['center_px'])!=2
                    or not all(math.isfinite(x) for x in det['center_px'])
                    or not point(det.get('center_plot'))):continue
            ds.append((det,raw))
        if len(ds)!=10:counts['not_ten_reliable_centers']+=1;continue
        counts['ten_reliable_centers']+=1
        if len({raw['source_frame_sha256'] for _,raw in ds})!=1:
            counts['mixed_source_frames_rejected']+=1;continue
        if any(math.dist(a[0]['center_px'],b[0]['center_px'])<avatar_diameter_px*POLICY['near_duplicate_avatar_fraction']
                for i,a in enumerate(ds) for b in ds[i+1:]):
            counts['near_duplicate_rejected']+=1;continue
        bound=[bind_frame_identity(raw,roster,identity_policy) for _,raw in ds]
        known=[b['player_uid'] for b in bound if b.get('player_uid')]
        if len(known)!=9 or len(set(known))!=9:counts['not_nine_unique_direct_uids']+=1;continue
        if any(b.get('player_uid') and record['bindings'].get(det['detection_id'],{}).get('player_uid')!=b['player_uid']
               for (det,_),b in zip(ds,bound)):
            counts['stored_binding_contradiction']+=1;continue
        counts['nine_unique_plus_one_unbound']+=1
        remaining=next(iter(ids-set(known)));i=next(i for i,b in enumerate(bound) if not b.get('player_uid'))
        det,raw=ds[i];probs=sorted(raw['identity_probabilities'].items(),key=lambda x:-x[1])
        policy=identity_policy or {};strong=(probs[0][1]>=policy.get('score_threshold',.9)
            and probs[0][1]-probs[1][1]>=policy.get('margin_threshold',.2))
        if strong and probs[0][0]!=agents[remaining]:counts['strong_identity_contradiction']+=1;continue
        centers=[]
        for j,((d,rr),binding) in enumerate(zip(ds,bound)):
            centers.append(dict(player_uid=remaining if j==i else binding['player_uid'],
                identity_source='roster_completion' if j==i else 'raw_direct',
                detection_id=d['detection_id'],position=d['center_plot'],center_px=d['center_px'],
                detector_score=d['detector_score'],native_pixel_sha256=rr['native_pixel_sha256'],
                source_frame_sha256=rr['source_frame_sha256'],
                raw_score=rr.get('score'),raw_margin=rr.get('margin'),
                readability_probability=rr.get('readability_probability'),
                non_player_probability=rr['identity_probabilities'].get('non_player'),
                raw_agent_probabilities=rr['identity_probabilities'],
                direct_binding=None if j==i else binding))
        player=next(p for p in frame['players'] if p['player_uid']==remaining)
        eligible.append(dict(round_uid=rid,video_ms=t,player_uid=remaining,
            life_segment_id=player.get('life_segment_id'),conditional_alive=player['life_state']=='unknown',
            centers=centers,remaining_detection_id=det['detection_id']))
        counts['single_frame_feasible']+=1
    chains=[]
    for row in eligible:
        previous=chains[-1][-1] if chains else None
        can=(previous and row['round_uid']==previous['round_uid'] and row['player_uid']==previous['player_uid']
             and row['life_segment_id']==previous['life_segment_id']
             and 0<row['video_ms']-previous['video_ms']<=POLICY['max_gap_ms'])
        if can:
            # The cumulative scope key includes every intervening native
            # frame, even when its raw detections were not eligible here.
            if any(scope(row['round_uid'],u,row['video_ms']) is None or
                   scope(row['round_uid'],u,row['video_ms'])!=scope(previous['round_uid'],u,previous['video_ms'])
                   for u in ids):
                counts['intervening_scope_barrier']+=1;can=False
        if can:
            current={p['player_uid']:p for p in row['centers']};old={p['player_uid']:p for p in previous['centers']}
            # Nine directly recognized centers still require mutually unique
            # geometry, so full-roster correspondence cannot hide a crossing.
            for uid in ids:
                a,b=current[uid]['center_px'],old[uid]['center_px']
                if (math.dist(a,b)>POLICY['max_link_px']
                        or sum(math.dist(a,p['center_px'])<=POLICY['max_link_px'] for p in old.values())!=1
                        or sum(math.dist(b,p['center_px'])<=POLICY['max_link_px'] for p in current.values())!=1):
                    can=False;break
        if not can:chains.append([])
        chains[-1].append(row)
    candidates=[];groups=[]
    for chain in chains:
        if (chain[-1]['video_ms']-chain[0]['video_ms']<POLICY['min_span_ms']
                or len({math.floor(x['video_ms']/POLICY['time_bin_ms']) for x in chain})<POLICY['min_support_bins']):
            counts['insufficient_temporal_chain']+=1;continue
        if any(len({next(p for p in x['centers'] if p['player_uid']==uid)['native_pixel_sha256'] for x in chain})<POLICY['min_distinct_pixels_per_uid'] for uid in ids):
            counts['insufficient_independent_pixels_chain']+=1;continue
        if len({x['centers'][0]['source_frame_sha256'] for x in chain})<2:
            counts['insufficient_independent_frames_chain']+=1;continue
        gid='roster-completion:'+hashlib.sha256(json.dumps(chain,sort_keys=True).encode()).hexdigest()[:24]
        group=dict(group_id=gid,round_uid=chain[0]['round_uid'],player_uid=chain[0]['player_uid'],
            frames=chain,ten_centers_each_frame=True,nine_unique_direct_uids=True,
            all_ten_independent_pixels=True,mutually_unique_continuity=True,
            all_ten_same_native_scope=True,
            no_latched_dead=True,no_strong_identity_or_nonplayer_contradiction=True)
        groups.append(group)
        for row in chain:
            p=next(p for p in row['centers'] if p['detection_id']==row['remaining_detection_id'])
            candidates.append(dict(candidate_id=gid+':'+str(row['video_ms']),round_uid=row['round_uid'],
                video_ms=row['video_ms'],player_uid=row['player_uid'],position=p['position'],center_px=p['center_px'],
                evidence_id=gid+':'+str(row['video_ms']),detection_id=p['detection_id'],
                visible=True,usable_for_position=True,position_source='observed',
                conditional_alive=row['conditional_alive'],identity_status='candidate',
                provenance=dict(provider='roster_completion',method='multi_frame_roster_completion',group_id=gid,
                    identity_source='machine_roster_deduction',identity_evidence_ids=[p['detection_id'] for x in chain for p in x['centers'] if p['identity_source']=='raw_direct'],
                    position_evidence_ids=[p['detection_id']],life_inferred=False,human_confirmed=False,
                    estimates_used_as_anchors=False,independent_direction_agreement=False)))
    counts['accepted_groups']=len(groups);counts['candidates']=len(candidates)
    return copy.deepcopy(dict(schema_version='trajectory-roster-completion-1',policy=POLICY,
        identity_policy=identity_policy,counts=dict(counts),groups=groups,candidates=candidates,
        reference_input_accepted=False,raw_records_mutated=False,life_states_mutated=False,
        experimental_only=True,identity_calibrated=False))


def validate_candidates(provider, records, roster, frames, *, avatar_diameter_px, identity_policy=None):
    """Recompute the evidence contract against the caller's frozen raw inputs."""
    if provider.get('schema_version')!='trajectory-roster-completion-1':
        raise ValueError('Unknown roster completion contract')
    expected=complete(records,roster,frames,avatar_diameter_px=avatar_diameter_px,identity_policy=identity_policy)
    rid={f['round_uid'] for f in frames}
    for field in ('groups','candidates'):
        actual=[x for x in provider[field] if x['round_uid'] in rid]
        if actual!=expected[field]:raise ValueError('Roster completion evidence mismatch: '+field)
    return expected['candidates']


def run(manifest_path, vision_summary_path, output):
    output=Path(output)
    if output.exists():raise ValueError('Use a fresh output')
    manifest=read(manifest_path);summary=read(vision_summary_path);config=read(manifest['config'])
    if sha256(manifest['config'])!=manifest['config_sha256']:raise ValueError('Config drift')
    launch_path=Path(vision_summary_path).with_name('launch-receipt.json')
    if sha256(launch_path)!=summary.get('launch_sha256'):raise ValueError('Vision launch receipt drift')
    launch=read(launch_path)
    launch_inputs={str(Path(p).resolve()):digest for p,digest in launch['inputs'].items()}
    if launch_inputs.get(str(Path(manifest['config']).resolve()))!=manifest['config_sha256']:
        raise ValueError('Vision launch config mismatch')
    modules=[Path(__file__).with_name(name+'.py') for name in
             ('trajectory_occlusion_recovery','trajectory_compact_identity','trajectory_adaptive_schedule')]
    inputs={str(Path(p).resolve()):sha256(p) for p in
            (manifest_path,vision_summary_path,manifest['config'],launch_path,__file__,*modules)}
    by_round=defaultdict(list)
    for w in summary['windows']:
        if sha256(w['output'])!=w['output_sha256']:raise ValueError('Vision output drift')
        inputs[str(Path(w['output']).resolve())]=w['output_sha256']
        for row in read(w['output']):
            if any(raw.get('checkpoint_sha256')!=config['checkpoint_sha256'] for raw in row['classifications'].values()):
                raise ValueError('Raw classifier checkpoint mismatch')
            by_round[row['round_uid']].append(row)
    rounds=[];groups=[];candidates=[];counts=Counter();seen=set()
    for w in manifest['windows']:
        rid=w['round_uid']
        if rid in seen:continue
        seen.add(rid)
        if sha256(w['baseline'])!=w['baseline_sha256']:raise ValueError('Baseline drift')
        inputs[w['baseline']]=w['baseline_sha256'];b=read(w['baseline'])
        result=complete(by_round[rid],b['roster'],b['frames'],
            avatar_diameter_px=config['sources'][w['map_uid']]['avatar_diameter_px'],identity_policy=config['identity_policy'])
        rounds.append(dict(round_uid=rid,counts=result['counts']));counts.update(result['counts'])
        groups+=result['groups'];candidates+=result['candidates']
    for p,digest in inputs.items():
        if sha256(p)!=digest:raise ValueError('Inputs changed during provider run')
    result=dict(schema_version='trajectory-roster-completion-1',stage='candidates_frozen',
        policy=POLICY,identity_policy=config['identity_policy'],inputs_sha256=inputs,
        counts=dict(counts),rounds=rounds,groups=groups,candidates=candidates,
        reference_input_accepted=False,raw_records_mutated=False,life_states_mutated=False,
        exposed_development=True,independent_acceptance=False)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','vision-summary','out'):p.add_argument('--'+name,required=True)
    a=p.parse_args();result=run(a.manifest,a.vision_summary,a.out);print(json.dumps(result['counts']))


if __name__=='__main__':main()
