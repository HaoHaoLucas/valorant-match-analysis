"""Opt-in raw identity collision resolution using frozen bidirectional roots.

All scores and margins are explicit heuristics, not calibrated probabilities.
Resolved observations never become roots for another decision in this pass.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter,defaultdict

from .trajectory_compact_identity import _policy,bind_frame_identity
from .trajectory_gap_recovery import _barrier,_point


POLICY=dict(detector_min=.75,max_bracket_ms=2000.,root_context_ms=2000.,
    max_speed_percent_s=18.,acceleration_percent_s2=8.,position_noise_percent=2.,
    physical_center_tolerance_px=2.,physical_center_tolerance_percent=.5,
    min_distinct_source_frames=2,
    motion_weight=.60,detector_weight=.25,identity_weight=.15,
    min_score_margin=.15,min_residual_advantage_percent=.5)
RECONSIDER_REASONS={'same_frame_uid_collision'}


def policy_receipt():
    return dict(policy=POLICY,sha256=hashlib.sha256(json.dumps(POLICY,sort_keys=True).encode()).hexdigest(),
        scores_calibrated=False,resolved_candidates_used_as_roots=False)


def _finite(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)


def _same_pixels(a,b):
    shared=(a['source_frame_sha256'] and a['source_frame_sha256']==b['source_frame_sha256']
        or a['native_pixel_sha256']==b['native_pixel_sha256'])
    return bool(shared and math.dist(a['center_px'],b['center_px'])<=POLICY['physical_center_tolerance_px']
        and math.dist(a['position'],b['position'])<=POLICY['physical_center_tolerance_percent'])


def resolve_raw_collisions(records,roster,*,scope,identity_policy=None):
    """Return immutable-input binding overrides, aliases and complete collision audit.

    Only a still-consistent binding or an explicit same-frame collision rejection
    can be reconsidered. Invalid-view, wrong-binding and unrelated abstention
    reasons remain blocked. Roots come exclusively from originally independent,
    non-colliding raw observations with repeated native pixels/time bins.
    """
    identity_policy=_policy(identity_policy)
    rows,seen,counts=[],{},Counter()
    for record in records:
        obs=record['observation'];rid,t=record['round_uid'],record['video_ms']
        if obs.get('round_uid')!=rid or obs.get('video_ms')!=t or _barrier(obs):
            counts['invalid_observation']+=1;continue
        for det in obs.get('detections',[]):
            did=det['detection_id'];raw=record['classifications'].get(did,{})
            bound=bind_frame_identity(raw,roster,identity_policy);uid=bound.get('player_uid')
            stored=record['bindings'].get(did,{})
            digest=raw.get('native_pixel_sha256') or raw.get('geometry',{}).get('native_pixel_sha256')
            if (not uid or raw.get('video_ms')!=t or raw.get('detection_id')!=did
                    or raw.get('geometry',{}).get('center_px')!=det.get('center_px')
                    or raw.get('center_px')!=det.get('center_px') or raw.get('geometry_eligible') is False
                    or raw.get('geometry',{}).get('geometry_eligible') is False
                    or not (raw.get('geometry_eligible') is True or raw.get('geometry',{}).get('geometry_eligible') is True)
                    or not digest or not _point(det.get('center_plot'))
                    or not isinstance(det.get('center_px'),(tuple,list)) or len(det['center_px'])!=2
                    or not all(_finite(v) for v in det['center_px'])
                    or not _finite(det.get('detector_score')) or not 0<=det['detector_score']<=1
                    or not raw.get('source_frame_sha256')
                    or raw.get('source_pixel_hash_contract')!='native_minimap_bgr_bytes'):
                counts['raw_contract_or_identity_rejected']+=1;continue
            allowed=(stored.get('player_uid')==uid or stored.get('player_uid') is None
                and stored.get('reason') in RECONSIDER_REASONS)
            epoch=scope(rid,uid,t)
            if not allowed or epoch is None:
                counts['binding_contract_blocked' if not allowed else 'scope_blocked']+=1;continue
            row=dict(detection_id=did,round_uid=rid,video_ms=t,player_uid=uid,epoch=epoch,
                position=list(det['center_plot']),center_px=list(det['center_px']),
                detector_score=float(det['detector_score']),identity_score=bound['score'],
                identity_margin=bound['margin'],readability=raw.get('readability_probability'),
                native_pixel_sha256=digest,source_frame_sha256=raw.get('source_frame_sha256'),
                original_binding=copy.deepcopy(stored),rebound=bound)
            if did in seen:
                if seen[did]!=row:raise ValueError('Conflicting raw collision detection ID')
                continue
            seen[did]=row;rows.append(row)
    # Complete-link clusters have a bounded diameter: A~B and B~C must not
    # silently bridge A and C when those two are separate physical detections.
    by_time=defaultdict(list)
    for row in rows:by_time[row['round_uid'],row['video_ms']].append(row)
    physical=[];aliases={};overrides={};alias_audit=[];resource_conflicts=[]
    for _,timed in sorted(by_time.items()):
        clusters=[]
        for row in sorted(timed,key=lambda r:r['detection_id']):
            cluster=next((g for g in clusters if all(_same_pixels(row,other) for other in g)),None)
            if cluster is None:clusters.append([row])
            else:cluster.append(row)
        for group in clusters:
            ids=sorted(r['detection_id'] for r in group)
            uids={r['player_uid'] for r in group}
            if len(uids)!=1:
                counts['physical_resource_identity_conflict']+=len(group)
                for r in group:overrides[r['detection_id']]=dict(r['rebound'],player_uid=None,identity_status='unassigned',reason='physical_resource_identity_conflict')
                resource_conflicts.append(dict(round_uid=group[0]['round_uid'],video_ms=group[0]['video_ms'],
                    candidate_uids=sorted(uids),candidate_ids=ids,reason='physical_resource_identity_conflict',
                    candidates=[{k:r[k] for k in ('detection_id','player_uid','position','center_px','detector_score',
                        'identity_score','native_pixel_sha256','source_frame_sha256','original_binding')} for r in group]))
                continue
            representative=min(group,key=lambda r:(-r['detector_score'],r['detection_id']))
            rid=representative['detection_id']
            aliases.update({did:rid for did in ids if did!=rid})
            physical.append(dict(representative,alias_ids=ids))
            counts['physical_aliases_collapsed']+=len(ids)-1
            if len(ids)>1:alias_audit.append(dict(round_uid=representative['round_uid'],video_ms=representative['video_ms'],
                player_uid=representative['player_uid'],representative_id=rid,aliases=[{k:r[k] for k in
                    ('detection_id','position','center_px','detector_score','native_pixel_sha256','source_frame_sha256','original_binding')} for r in sorted(group,key=lambda r:r['detection_id'])]))
    groups=defaultdict(list)
    for row in physical:groups[row['round_uid'],row['video_ms'],row['player_uid']].append(row)
    raw_roots=defaultdict(list)
    for group in groups.values():
        if len(group)!=1:continue
        row=group[0]
        original=[seen[did] for did in row['alias_ids'] if seen[did]['original_binding'].get('player_uid')==row['player_uid']
            and seen[did]['detector_score']>=POLICY['detector_min']]
        if not original:continue
        root=min(original,key=lambda r:(-r['detector_score'],r['detection_id']))
        raw_roots[row['round_uid'],row['player_uid'],row['epoch']].append(root)
    roots=defaultdict(list)
    for key,candidates in raw_roots.items():
        for row in candidates:
            nearby=[r for r in candidates if abs(r['video_ms']-row['video_ms'])<=POLICY['root_context_ms']
                and math.dist(r['position'],row['position'])<=POLICY['max_speed_percent_s']*abs(r['video_ms']-row['video_ms'])/1000+POLICY['position_noise_percent']]
            if (len({math.floor(r['video_ms']/identity_policy['time_bin_ms']) for r in nearby})>=identity_policy['min_support_bins']
                    and len({r['native_pixel_sha256'] for r in nearby})>=identity_policy['min_distinct_crop_hashes']
                    and len({r['source_frame_sha256'] for r in nearby})>=POLICY['min_distinct_source_frames']):
                roots[key].append(row)
        roots[key].sort(key=lambda r:(r['video_ms'],r['detection_id']))
    audits=[]
    for key,candidates in sorted(groups.items()):
        alias_only=len(candidates)==1
        original_aliases=[seen[did] for row in candidates for did in row['alias_ids']
            if seen[did]['original_binding'].get('player_uid')==row['player_uid'] and seen[did]['detector_score']>=POLICY['detector_min']]
        if alias_only and original_aliases:
            representative=candidates[0]
            if representative['original_binding'].get('player_uid')!=representative['player_uid']:
                overrides[representative['detection_id']]=dict(representative['rebound'],
                    reason='same_physical_raw_alias_representative',identity_source_ids=sorted(r['detection_id'] for r in original_aliases))
                counts['physical_alias_representative_rebindings']+=1
            continue
        rid,t,uid=key;epoch=candidates[0]['epoch']
        independent=roots[rid,uid,epoch]
        pairs=[(a,b) for a in independent if 0<t-a['video_ms']<POLICY['max_bracket_ms']
            for b in independent if 0<b['video_ms']-t<POLICY['max_bracket_ms']
            and b['video_ms']-a['video_ms']<=POLICY['max_bracket_ms']
            and a['native_pixel_sha256']!=b['native_pixel_sha256']
            and a['source_frame_sha256']!=b['source_frame_sha256']
            and math.floor(a['video_ms']/identity_policy['time_bin_ms'])!=math.floor(b['video_ms']/identity_policy['time_bin_ms'])
            and math.dist(a['position'],b['position'])<=POLICY['max_speed_percent_s']*(b['video_ms']-a['video_ms'])/1000+POLICY['position_noise_percent']]
        pairs.sort(key=lambda p:(p[1]['video_ms']-p[0]['video_ms'],max(t-p[0]['video_ms'],p[1]['video_ms']-t),p[0]['detection_id'],p[1]['detection_id']))
        left,right=pairs[0] if pairs else (None,None)
        bracket=bool(pairs)
        scored=[]
        for row in candidates:
            residual=None;motion=0.;consistent=False
            if bracket:
                ldt=(t-left['video_ms'])/1000;rdt=(right['video_ms']-t)/1000
                alpha=ldt/(ldt+rdt)
                expected=[a*(1-alpha)+b*alpha for a,b in zip(left['position'],right['position'])]
                residual=math.dist(row['position'],expected)
                radius=POLICY['position_noise_percent']+POLICY['acceleration_percent_s2']*ldt*rdt
                consistent=(residual<=radius and math.dist(row['position'],left['position'])<=POLICY['max_speed_percent_s']*ldt+POLICY['position_noise_percent']
                    and math.dist(row['position'],right['position'])<=POLICY['max_speed_percent_s']*rdt+POLICY['position_noise_percent'])
                motion=max(0.,1-residual/radius)
            score=POLICY['motion_weight']*motion+POLICY['detector_weight']*row['detector_score']+POLICY['identity_weight']*row['identity_score']
            scored.append(dict(detection_id=row['detection_id'],alias_ids=row['alias_ids'],position=row['position'],
                center_px=row['center_px'],detector_score=row['detector_score'],identity_score=row['identity_score'],
                identity_margin=row['identity_margin'],readability=row['readability'],residual_percent=residual,
                motion_score=motion,heuristic_score=score,motion_consistent=consistent,
                detector_eligible=row['detector_score']>=POLICY['detector_min'],
                native_pixel_sha256=row['native_pixel_sha256'],source_frame_sha256=row['source_frame_sha256']))
        scored.sort(key=lambda r:(-r['heuristic_score'],r['detection_id']))
        best=scored[0];second=scored[1] if len(scored)>1 else None
        margin=best['heuristic_score']-second['heuristic_score'] if second else None
        advantage=(second['residual_percent']-best['residual_percent']) if bracket and second else None
        resolved=bool(bracket and best['detector_eligible'] and best['motion_consistent']
            and (alias_only or margin>=POLICY['min_score_margin'] and advantage>=POLICY['min_residual_advantage_percent']))
        reason=('same_physical_raw_collision_resolved' if alias_only else 'bidirectional_raw_collision_resolved') if resolved else 'no_independent_bidirectional_roots' if not bracket else 'ambiguous_or_inconsistent_raw_candidates'
        aid='identity-collision:'+hashlib.sha256(json.dumps([rid,t,uid,sorted(r['detection_id'] for r in candidates)]).encode()).hexdigest()[:24]
        for row in candidates:
            winner=resolved and row['detection_id']==best['detection_id']
            for did in row['alias_ids']:
                overrides[did]=dict(seen[did]['rebound'],player_uid=uid if winner and did==row['detection_id'] else None,
                    identity_status='candidate' if winner and did==row['detection_id'] else 'unassigned',
                    reason=reason if winner else 'raw_collision_candidate_not_selected' if resolved else reason,
                    collision_audit_id=aid,collision_candidate_ids=sorted(r['detection_id'] for r in candidates))
        audits.append(dict(audit_id=aid,round_uid=rid,video_ms=t,player_uid=uid,
            resolved=resolved,winner_detection_id=best['detection_id'] if resolved else None,reason=reason,
            score_margin=margin,residual_advantage_percent=advantage,candidates=scored,physical_alias_only=alias_only,
            eligible_candidate_count=sum(r['detector_eligible'] for r in scored),
            resolution_mode='deduplicated_physical_observation' if alias_only else
                'single_detector_eligible_with_bidirectional_support' if sum(r['detector_eligible'] for r in scored)==1 else
                'multiple_detector_eligible_candidates',
            before_root_id=left['detection_id'] if left else None,after_root_id=right['detection_id'] if right else None,
            before_root_pts=left['video_ms'] if left else None,after_root_pts=right['video_ms'] if right else None,
            scores_calibrated=False,roots_from_original_noncolliding_raw=True))
        counts['resolved_collisions' if resolved else 'unresolved_collisions']+=1
    # Aliases remain evidence pointers, never a second assigned physical icon.
    for did,representative in aliases.items():
        if did not in overrides:
            overrides[did]=dict(seen[did]['rebound'],player_uid=None,identity_status='unassigned',
                reason='same_physical_raw_alias',physical_representative_id=representative)
    return dict(bindings=overrides,aliases=aliases,physical_alias_audit=alias_audit,
        physical_resource_identity_conflicts=resource_conflicts,audit=audits,diagnostics=dict(counts),
        independent_root_ids=sorted(r['detection_id'] for rs in roots.values() for r in rs),**policy_receipt())
