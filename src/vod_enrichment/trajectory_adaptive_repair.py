"""Generic evidence-only repair of triggered reconstruction windows.

The frozen policy is shared across every map, UID and timestamp. Reference
coordinates are never accepted. Missing visual support remains a missing point.
"""
from __future__ import annotations

import bisect
import copy
import hashlib
import json
import math
from collections import Counter, defaultdict

from .trajectory_compact_identity import _policy, bind_frame_identity
from .trajectory_gap_recovery import _point, _polygon, _barrier, _anchor
from .trajectory_occlusion_recovery import _identity_scope_lookup, prune_resolved_group_members
from .trajectory_reconstruction_schema import validate_reconstruction


REPAIR_POLICY = dict(context_ms=2000., max_bracket_ms=2000.,
                     max_speed_percent_s=18., observation_radius_percent=2.)
IDENTITY_POLICY = dict(time_bin_ms=200, min_support_bins=2, min_distinct_crop_hashes=2)
TRACK_POLICY = dict(max_resample_ms=250., max_speed_percent_s=18.,
    conflicting_visual_center_radius_percent=.5,overlap_agreement_percent=.5,require_independent_seed_paths=True)


def policy_receipt(identity_policy=None, *, resolve_identity_collisions=False):
    policy = dict(repair=REPAIR_POLICY, identity=_policy(dict(IDENTITY_POLICY, **(identity_policy or {}))),
        scope=dict(first_identity_initialization_is_boundary=False, missing_id_clears_known_segment=False,
            changed_known_id_is_boundary=True, death_revival_cut_invalid_are_boundaries=True,
            unknown_revives_dead=False),window_end_exclusive=True,tracking=TRACK_POLICY,
        supported_prior=dict(extrapolation_ms=500.,radius_growth_percent_s=18.,calibrated=False))
    if resolve_identity_collisions:
        from .trajectory_identity_conflicts import policy_receipt as collision_policy
        policy['identity_collisions'] = collision_policy()
        policy['identity_collision_targets'] = 'accepted_winner_independent_root_bracket_half_open'
        policy['identity_collision_occupancy'] = 'exclude_raw_claims_at_other_protected_current_centers'
    return dict(policy=policy, sha256=hashlib.sha256(
        json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        reference_coordinates_used=False, estimates_used_as_anchors=False)


def collect_reliable_visual_anchors(roster, frames, records, *, source_bundle=None,
                                    original_records=(), identity_policy=None, collision_resolution=None):
    """Return (same-scope raw anchors, evidence catalog, rejection counters).

    The same implementation seeds anonymous tracking and direct repair; neither
    caller may count generated positions or duplicate pixels as new evidence.
    """
    policy = _policy(dict(IDENTITY_POLICY, **(identity_policy or {})))
    scope = _identity_scope_lookup(frames, source_bundle or {})
    anchors, counts, evidence = defaultdict(list), Counter(), {}
    # No PTS snapping: a fresh observation is exact only at its decoded PTS.
    seen = {}
    for record in list(original_records) + list(records):
        obs = record['observation']
        rid, pts = record['round_uid'], record['video_ms']
        if obs.get('round_uid') != rid or obs.get('video_ms') != pts or _barrier(obs):
            counts['invalid_observation_scope'] += 1
            continue
        candidates = []
        for det in obs.get('detections', []):
            did = det['detection_id']
            raw = record['classifications'].get(did, {})
            binding = (collision_resolution or {}).get('bindings', {}).get(did, record['bindings'].get(did, {}))
            uid = bind_frame_identity(raw, roster, policy)['player_uid']
            digest = raw.get('native_pixel_sha256') or raw.get('geometry', {}).get('native_pixel_sha256')
            if raw.get('source_pixel_hash_contract', 'native_minimap_bgr_bytes') != 'native_minimap_bgr_bytes':
                counts['invalid_source_pixel_contract'] += 1
                continue
            if (not uid or binding.get('player_uid') != uid or raw.get('video_ms') != pts
                    or not digest or not _point(det.get('center_plot'))
                    or det.get('detector_score', 0) < .75):
                counts['rejected_raw_anchor'] += 1
                continue
            epoch = scope(rid, uid, pts)
            if epoch is not None:
                candidates.append(dict(id=did, round_uid=rid, video_ms=pts,
                    player_uid=uid, position=list(det['center_plot']), digest=digest, epoch=epoch,
                    source_frame_sha256=raw.get('source_frame_sha256'),center_px=det.get('center_px')))
        collisions = Counter(a['player_uid'] for a in candidates)
        for anchor in candidates:
            if collisions[anchor['player_uid']] != 1:
                counts['same_frame_uid_collision'] += 1
                continue
            did = anchor['id']
            if did in seen:
                if seen[did] != anchor:
                    raise ValueError('Conflicting repeated detection ID')
                continue
            seen[did] = anchor
            anchors[rid, anchor['player_uid'], anchor['epoch']].append(anchor)
    # A run of identical pixels is not independent temporal identity evidence.
    reliable = defaultdict(list)
    resource_uids=defaultdict(set)
    def resources(a):
        out=[(a['round_uid'],a['video_ms'],'crop',a['digest'],tuple(a['position']))]
        if a['source_frame_sha256'] and a['center_px']:
            out.append((a['round_uid'],a['video_ms'],'frame',a['source_frame_sha256'],tuple(a['center_px'])))
        return out
    for rows in anchors.values():
        for a in rows:
            for resource in resources(a):
                resource_uids[resource].add(a['player_uid'])
    for key, rows in anchors.items():
        rows=[a for a in rows if all(len(resource_uids[r])==1 for r in resources(a))]
        unique = {}
        for a in sorted(rows,key=lambda a:a['id']):
            # Original sparse and new dense passes may decode the very same
            # image. Count that image once; retain actual competing locations.
            fingerprint=(a['video_ms'],a['digest'],tuple(a['position']))
            unique.setdefault(fingerprint,a)
        rows=list(unique.values())
        simultaneous=Counter((a['round_uid'], a['player_uid'], a['video_ms']) for a in rows)
        rows = [a for a in rows if simultaneous[a['round_uid'],a['player_uid'],a['video_ms']] == 1]
        rows.sort(key=lambda a: (a['video_ms'], a['id']))
        times = [a['video_ms'] for a in rows]
        for anchor in rows:
            t = anchor['video_ms']
            nearby = rows[bisect.bisect_left(times, t-REPAIR_POLICY['context_ms']):
                          bisect.bisect_right(times, t+REPAIR_POLICY['context_ms'])]
            support = [a for a in nearby if math.dist(a['position'], anchor['position']) <=
                REPAIR_POLICY['max_speed_percent_s']*abs(t-a['video_ms'])/1000 +
                REPAIR_POLICY['observation_radius_percent']]
            if (len({math.floor(a['video_ms']/policy['time_bin_ms']) for a in support}) < policy['min_support_bins']
                    or len({a['digest'] for a in support}) < policy['min_distinct_crop_hashes']):
                counts['uncorroborated_anchor'] += 1
                continue
            anchor['support_ids'] = [a['id'] for a in support]
            reliable[key].append(anchor)
            for a in support:
                evidence[a['id']] = dict(evidence_id=a['id'], source='native_compact_visual',
                    round_uid=a['round_uid'], video_ms=a['video_ms'],
                    player_uid=a['player_uid'], native_pixel_sha256=a['digest'], position=a['position'])
    if collision_resolution:
        decisions = {d['winner_detection_id']: d for d in collision_resolution['audit'] if d.get('resolved')}
        raw_by_id = {det['detection_id']: (r, det) for r in list(original_records)+list(records)
                     for det in r['observation'].get('detections', [])}
        for rows in reliable.values():
            for a in rows:
                decision = decisions.get(a['id'])
                if not decision:
                    continue
                roots = [decision[k] for k in ('before_root_id', 'after_root_id')]
                a['support_ids'] = sorted(set(a['support_ids'] + roots))
                evidence[a['id']]['identity_collision_audit_id'] = decision['audit_id']
                evidence[a['id']]['identity_root_ids'] = roots
                for eid in roots:
                    if eid not in evidence:
                        record, det = raw_by_id[eid]
                        evidence[eid] = dict(evidence_id=eid, source='native_compact_visual',
                            round_uid=record['round_uid'], video_ms=record['video_ms'],
                            player_uid=a['player_uid'], position=det['center_plot'],
                            native_pixel_sha256=record['classifications'][eid].get('native_pixel_sha256'))
    return reliable, evidence, counts


def _guard_protected_centers(records, roster, frames, policy):
    """Keep contradictory new raw claims out of both decisions and root pools.

    This produces a derived binding view; raw pixels, predictions and frozen
    baseline positions are untouched. Shared/estimated positions are not owners.
    """
    occupied = {(f['round_uid'], f['video_ms']): [p for p in f['players']
        if p.get('life_state') != 'dead' and _anchor(p)] for f in frames if not _barrier(f)}
    derived, conflicts = [], []
    for record in records:
        bindings = dict(record['bindings'])
        for det in record['observation'].get('detections', []):
            did = det['detection_id']
            uid = bind_frame_identity(record['classifications'].get(did, {}), roster, policy)['player_uid']
            if not uid or not _point(det.get('center_plot')):
                continue
            owners = [p for p in occupied.get((record['round_uid'], record['video_ms']), [])
                if p['player_uid'] != uid and math.dist(p['position'], det['center_plot']) <=
                TRACK_POLICY['conflicting_visual_center_radius_percent']]
            if not owners:
                continue
            conflicts.append(dict(round_uid=record['round_uid'], video_ms=record['video_ms'],
                detection_id=did, candidate_uid=uid, position=det['center_plot'],
                reason='other_protected_current_center', owners=[dict(player_uid=p['player_uid'],
                    position=p['position'], position_source=p['position_source'],
                    observation_ids=p.get('observation_ids', [])) for p in owners]))
            bindings[did] = dict(bindings.get(did, {}), player_uid=None, candidate_uid=uid,
                identity_status='unassigned', reason='other_protected_current_center')
        derived.append(dict(record, bindings=bindings))
    return derived, conflicts


def repair_reconstruction(baseline, windows, records, *, source_bundle=None,
                          original_records=(), identity_policy=None, roster_completions=None,
                          native_samples=(), allow_supported_priors=False, run_id=None,
                          avatar_diameter_px=18., resolve_identity_collisions=False):
    """Repair a full bundle from existing classify_frame raw records.

    Callers verify file hash receipts before supplying original_records. Raw
    original classifications are rebound, timestamp checked and scoped exactly
    like fresh ones. Baseline estimates are never anchors. Every baseline frame
    and player slot survives, including unresolved non-dead players.
    """
    result = copy.deepcopy(baseline)
    result['schema_version'] = 'trajectory-reconstruction-3'
    result.setdefault('groups', [])
    result.setdefault('revisions', [])
    if run_id:
        result['provenance']['parent_run_id']=baseline['run_id']
        result['provenance']['parent_revision']=baseline.get('revision',1)
        result['run_id']=run_id
        result['revision']=baseline.get('revision',1)+1
    policy = _policy(dict(IDENTITY_POLICY, **(identity_policy or {})))
    scope = _identity_scope_lookup(result['frames'], source_bundle or {})
    roster = result['roster']
    roster_ids = {p['player_uid'] for p in roster}
    targets = defaultdict(list)
    for window in windows:
        if window.get('map_uid', result['map_uid']) != result['map_uid']:
            continue
        ranges = window.get('action_ranges') or [dict(player_uid=uid,
            start_video_ms=window['start_video_ms'], end_video_ms=window['end_video_ms'])
            for uid in window['target_uids']]
        for row in ranges:
            if row['player_uid'] not in roster_ids:
                raise ValueError('Window UID outside roster')
            targets[window['round_uid'], row['player_uid']].append(
                (row['start_video_ms'], row['end_video_ms']))
    collision_resolution = None
    legacy_anchors, legacy_evidence = {}, {}
    effective_records, effective_originals = records, original_records
    if resolve_identity_collisions:
        from .trajectory_identity_conflicts import resolve_raw_collisions
        effective_records, dense_conflicts = _guard_protected_centers(records, roster, result['frames'], policy)
        effective_originals, sparse_conflicts = _guard_protected_centers(original_records, roster, result['frames'], policy)
        collision_resolution = resolve_raw_collisions(list(effective_originals)+list(effective_records), roster,
            scope=scope, identity_policy=policy)
        collision_resolution['protected_center_conflicts'] = sparse_conflicts + dense_conflicts
        if native_samples:
            legacy, legacy_evidence, _ = collect_reliable_visual_anchors(roster, result['frames'], records,
                source_bundle=source_bundle, original_records=original_records, identity_policy=policy)
            legacy_anchors = {a['id']: a for rows in legacy.values() for a in rows}
    collector_options = dict(collision_resolution=collision_resolution) if collision_resolution else {}
    reliable, evidence, counts = collect_reliable_visual_anchors(roster, result['frames'], effective_records,
        source_bundle=source_bundle, original_records=effective_originals, identity_policy=policy, **collector_options)
    evidence.update({eid: row for eid, row in legacy_evidence.items() if eid not in evidence})
    collision_targets = []
    if collision_resolution:
        accepted = {a['id'] for rows in reliable.values() for a in rows}
        for decision in collision_resolution['audit']:
            if not decision.get('resolved') or decision['winner_detection_id'] not in accepted:
                continue
            # A newly resolved raw collision is itself a repair trigger. Old
            # schedules cannot know about it. Only its independently validated
            # root bracket is eligible; existing strong outputs stay protected.
            lo, hi = decision['before_root_pts'], decision['after_root_pts']
            rid, uid = decision['round_uid'], decision['player_uid']
            targets[rid, uid].append((lo, hi))
            collision_targets.append(dict(round_uid=rid, player_uid=uid,
                start_video_ms=lo, end_video_ms=hi, end_exclusive=True,
                collision_audit_id=decision['audit_id'], winner_detection_id=decision['winner_detection_id'],
                root_ids=[decision['before_root_id'], decision['after_root_id']]))
        counts['accepted_collision_trigger_brackets'] = len(collision_targets)
    visual_at=defaultdict(list)
    for rows in reliable.values():
        for a in rows:visual_at[a['round_uid'],a['video_ms']].append(a)
    if roster_completions:
        from .trajectory_roster_completion import validate_candidates
        validated=validate_candidates(roster_completions,records,roster,result['frames'],
            avatar_diameter_px=avatar_diameter_px,identity_policy=policy)
        geometry={p['detection_id']:p for g in roster_completions['groups'] for frame in g['frames'] for p in frame['centers']}
        conflicted_groups=set();duplicates=set()
        for row in validated:
            same=visual_at[row['round_uid'],row['video_ms']]
            own=[a for a in same if a['player_uid']==row['player_uid']]
            other=[a for a in same if a['player_uid']!=row['player_uid']]
            radius=TRACK_POLICY['conflicting_visual_center_radius_percent']
            if (any(math.dist(a['position'],row['position'])>radius for a in own)
                    or any(math.dist(a['position'],row['position'])<=radius for a in other)):
                conflicted_groups.add(row['provenance']['group_id'])
            elif own:duplicates.add(row['evidence_id'])
        for row in validated:
            rid,uid,t=row['round_uid'],row['player_uid'],row['video_ms']
            epoch=scope(rid,uid,t)
            if epoch is None:
                counts['roster_completion_blocked_scope']+=1
                continue
            if row['provenance']['group_id'] in conflicted_groups:
                counts['roster_completion_conflicts_with_raw_visual']+=1
                continue
            if row['evidence_id'] in duplicates:
                counts['roster_completion_duplicate_raw_visual']+=1
                continue
            eid=row['evidence_id']
            anchor=dict(id=eid,round_uid=rid,player_uid=uid,video_ms=t,
                position=row['position'],center_px=row['center_px'],epoch=epoch,
                support_ids=[eid],provider='roster_completion',digest=geometry[row['detection_id']]['native_pixel_sha256'])
            reliable[rid,uid,epoch].append(anchor)
            visual_at[rid,t].append(anchor)
            evidence[eid]=dict(evidence_id=eid,round_uid=rid,video_ms=t,source='roster_completion',
                player_uid=uid,position=row['position'],provenance=copy.deepcopy(row['provenance']),
                detections=[dict(detection_id=row['detection_id'],center_plot=row['position'],center_px=row['center_px'])])
            counts['validated_roster_completion_anchor']+=1
    for key in reliable:
        reliable[key].sort(key=lambda a:(a['video_ms'],a['id']))
    by_anchor_id={a['id']:a for rows in reliable.values() for a in rows}
    tracking_roots={eid: a for eid, a in by_anchor_id.items()
                    if not resolve_identity_collisions or a.get('provider') == 'roster_completion'}
    # Frozen tracking keeps its original root meaning even when a new pass
    # chooses a different physical alias. New winners do not re-seed old tracks.
    by_anchor_id.update(legacy_anchors)
    tracking_roots.update(legacy_anchors)
    native_keys={(f['round_uid'],f['video_ms']) for f in result['frames']}
    tracked=defaultdict(list)
    seen_tracking={}
    for sample in native_samples:
        rid,uid,t=sample.get('round_uid'),sample.get('player_uid'),sample.get('video_ms')
        prov=sample.get('provenance',{})
        ids=sample.get('root_evidence_ids') or prov.get('identity_machine_evidence_ids',[])
        roots=[tracking_roots.get(eid) for eid in ids]
        epoch=scope(rid,uid,t) if uid in roster_ids and isinstance(t,(int,float)) else None
        valid=(sample.get('visible') is True and sample.get('usable_for_position') is True
            and _point(sample.get('position')) and bool(sample.get('path_id'))
            and prov.get('independent_direction_agreement') is True
            and prov.get('independent_seed_paths') is True and len(set(ids))>=2
            and prov.get('round_trip_root_consistency') is True
            and (rid,t) in native_keys
            and epoch is not None and all(a and a['round_uid']==rid and a['player_uid']==uid and a['epoch']==epoch for a in roots))
        if valid:
            kinds={a.get('provider','native_compact_visual') for a in roots}
            expected_source='validated_roster_completion' if kinds=={'roster_completion'} else 'frozen_native_compact_visual' if kinds=={'native_compact_visual'} else None
            valid=bool(expected_source) and prov.get('root_source')==expected_source
        if valid:
            bins={math.floor(a['video_ms']/policy['time_bin_ms']) for a in roots}
            hashes={a.get('digest') for a in roots if a.get('digest')}
            valid=len(bins)>=policy['min_support_bins'] and len(hashes)>=policy['min_distinct_crop_hashes']
        if not valid:
            counts['rejected_native_tracking_support']+=1
            continue
        eid=sample['candidate_id']
        signature=(rid,uid,t,tuple(sample['position']),sample['path_id'],tuple(sorted(ids)))
        if eid in seen_tracking:
            if seen_tracking[eid]!=signature:raise ValueError('Conflicting tracking evidence ID')
            counts['duplicate_tracking_evidence']+=1
            continue
        seen_tracking[eid]=signature
        evidence[eid]=dict(evidence_id=eid,source='bidirectional_native_tracking',round_uid=rid,video_ms=t,
            player_uid=uid,position=sample['position'],provenance=copy.deepcopy(prov))
        tracked[rid,uid,epoch].append(dict(sample,id=eid,support_ids=sorted(set(ids)),epoch=epoch))
        counts['validated_native_tracking_sample']+=1
    for key,rows in tracked.items():
        by_time=defaultdict(list)
        for row in rows:by_time[row['video_ms']].append(row)
        kept=[]
        for pts,samples in by_time.items():
            if any(math.dist(a['position'],b['position'])>TRACK_POLICY['overlap_agreement_percent'] for a in samples for b in samples):
                counts['conflicting_tracking_overlap_samples']+=len(samples)
            else:
                kept.append(min(samples,key=lambda a:a['id']))
        tracked[key]=sorted(kept,key=lambda a:(a['video_ms'],a['id']))
    tracking_times={key:[a['video_ms'] for a in rows] for key,rows in tracked.items()}
    times = {key: [a['video_ms'] for a in rows] for key, rows in reliable.items()}
    def tracking_proposal(key,t):
        paths=tracked.get(key,[]);pts=tracking_times.get(key,[])
        j=bisect.bisect_left(pts,t);pair=[]
        if j<len(paths) and pts[j]==t:pair=[paths[j]]
        elif 0<j<len(paths):
            a,b=paths[j-1],paths[j];dt=b['video_ms']-a['video_ms']
            if (0<dt<=TRACK_POLICY['max_resample_ms'] and a['path_id']==b['path_id']
                    and a['support_ids']==b['support_ids'] and math.dist(a['position'],b['position'])<=
                    TRACK_POLICY['max_speed_percent_s']*dt/1000):pair=[a,b]
        if not pair:return None
        alpha=(t-pair[0]['video_ms'])/(pair[-1]['video_ms']-pair[0]['video_ms']) if len(pair)>1 else 0
        return pair,[a*(1-alpha)+b*alpha for a,b in zip(pair[0]['position'],pair[-1]['position'])]
    for frame in result['frames']:
        rid, t = frame['round_uid'], frame['video_ms']
        proposals={}
        if not _barrier(frame):
            for player in frame['players']:
                uid=player['player_uid'];epoch=scope(rid,uid,t)
                if (epoch is None or not any(lo<=t<hi for lo,hi in targets[rid,uid])
                        or player.get('position_source') in ('observed','tracked') and _anchor(player)
                        or any(a['player_uid']==uid for a in visual_at[rid,t])):continue
                proposal=tracking_proposal((rid,uid,epoch),t)
                if proposal:proposals[uid]=proposal
        colliding=set()
        for uid,(_,point) in proposals.items():
            for other,(_,other_point) in proposals.items():
                if uid<other and math.dist(point,other_point)<=TRACK_POLICY['conflicting_visual_center_radius_percent']:
                    colliding.update((uid,other))
        if colliding:
            counts['tracking_uid_collision']+=len(colliding)
            counts['tracking_uid_collision_frames']+=1
        for player in frame['players']:
            uid = player['player_uid']
            target = any(lo <= t < hi for lo, hi in targets[rid, uid])
            before = player.get('position_source')
            if uid in colliding:continue
            # Strong unrelated baseline evidence is preserved byte for byte.
            if player.get('life_state') == 'dead':
                continue
            if before in ('observed', 'tracked') and _anchor(player):
                counts['strong_target_preserved'] += int(target)
                continue
            if not target and before in ('observed', 'tracked'):
                continue
            if not target and before != 'prior_only':
                continue
            epoch = scope(rid, uid, t)
            key = rid, uid, epoch
            rows, ts = reliable.get(key, []), times.get(key, [])
            i = bisect.bisect_left(ts, t)
            chosen, point, source = [], None, None
            provider=None
            if target and not _barrier(frame) and epoch is not None:
                if i < len(rows) and ts[i] == t:
                    chosen, point, source = [rows[i]], rows[i]['position'], 'observed'
                    provider=rows[i].get('provider','native_compact_visual')
                elif 0 < i < len(rows):
                    left, right = rows[i-1], rows[i]
                    dt = right['video_ms']-left['video_ms']
                    if (0 < dt <= REPAIR_POLICY['max_bracket_ms'] and
                            math.dist(left['position'], right['position']) <=
                            REPAIR_POLICY['max_speed_percent_s']*dt/1000):
                        alpha = (t-left['video_ms'])/dt
                        chosen, source = [left, right], 'interpolated'
                        provider='visual_anchor_bracket'
                        point = [a*(1-alpha)+b*alpha for a,b in zip(left['position'],right['position'])]
            # Tracking is geometric model evidence, never a new identity anchor.
            # Prefer real exact observations; model paths supersede straight
            # visual-anchor interpolation when independently supported.
            if target and source!='observed' and epoch is not None and not _barrier(frame):
                proposal=proposals.get(uid)
                if proposal:
                    pair,proposed=proposal
                    conflicts=[a for a in visual_at[rid,t] if a['player_uid']!=uid
                        and math.dist(a['position'],proposed)<=TRACK_POLICY['conflicting_visual_center_radius_percent']]
                    if not conflicts:
                        chosen,point,source,provider=pair,proposed,'tracked','bidirectional_native_tracking'
                    else:counts['tracking_conflicts_with_other_visual_uid']+=1
            if (point is None and player.get('position') is None and target and epoch is not None
                    and rows and allow_supported_priors and not _barrier(frame)):
                near=min(rows,key=lambda a:abs(a['video_ms']-t))
                chosen,point,source,provider=[near],list(near['position']),'prior_only','same_scope_supported_prior'
                if (i==0 or i==len(rows)) and abs(t-near['video_ms'])<=500:
                    source='extrapolated'
            # An unresolved repair must not erase bounded documented baseline
            # estimates or credible shared regions. Only a truly evidence-free
            # placeholder becomes an honest missing point.
            gap = player.get('provenance', {}).get('gap_recovery', {})
            uncertainty_before = player.get('uncertainty') or {}
            no_anchor = (before == 'prior_only' and not gap.get('anchor_pts_ms')
                and gap.get('reason') in ('no_same_segment_anchor', 'unresolved_no_anchor')
                and uncertainty_before.get('radius_percent', 100) >= 100
                and not gap.get('diagnostic_prior_position')
                and not player.get('group_evidence_ids'))
            if point is None and not no_anchor:
                counts['retained_unresolved_baseline'] += int(target)
                continue
            reason = ('roster_completion_native_observation' if provider=='roster_completion' else
                'fresh_direct_native_observation') if source=='observed' else (
                'dual_root_native_tracking' if source=='tracked' else
                'same_scope_supported_prior' if source in ('prior_only','extrapolated') else
                'short_same_scope_visual_bracket' if source else 'unresolved_no_supported_anchor')
            ids = sorted({eid for a in chosen for eid in a['support_ids']})
            provenance = dict(player.get('provenance', {}))
            root_sources=sorted({by_anchor_id[eid].get('provider','native_compact_visual') for eid in ids if eid in by_anchor_id})
            identity_source=('machine_roster_deduction' if provider=='roster_completion' else
                'machine_roster_rooted_tracking' if source=='tracked' and root_sources==['roster_completion'] else
                'machine_roster_supported_prior' if source in ('prior_only','extrapolated') and root_sources==['roster_completion'] else
                'machine_roster_visual_bracket' if source=='interpolated' and root_sources==['roster_completion'] else
                'machine_mixed_visual_sources' if len(root_sources)>1 else
                'machine_visual_anchor_bracket' if source=='interpolated' else 'machine_native_compact_visual')
            provenance['adaptive_repair'] = dict(reason=reason, evidence_ids=ids,
                anchor_pts_ms=sorted({by_anchor_id[eid]['video_ms'] for eid in ids}) if source=='tracked' else [a['video_ms'] for a in chosen],
                diagnostic_previous_position=player.get('position'), before_source=before,
                estimates_used_as_anchors=False, confidence_calibrated=False,identity_provider=provider,
                provider=provider,identity_source=identity_source,root_sources=root_sources,human_confirmed=False,
                position_is_model_estimate=source=='tracked',
                tracking_sample_pts_ms=[a['video_ms'] for a in chosen] if source=='tracked' else [],
                tracking_agreement_contract='two_real_root_paths_and_root_return_consistency_not_statistical_independence' if source=='tracked' else None,
                tracking_sample_ids=[a['id'] for a in chosen] if source=='tracked' else [])
            provenance['human_confirmed']=False
            provenance['evidence_ids']=[a['id'] for a in chosen] if source=='tracked' else ids
            if source=='tracked':
                # A supported model trajectory is not a newly observed visual
                # anchor, even when stale baseline anchor flags were present.
                provenance.update(anchor_verified=False,machine_anchor_verified=False,
                    identity_machine_evidence_ids=ids)
            if point is None:
                provenance['method'] = 'unresolved_no_anchor'
            else:
                provenance['method'] = ('adaptive_native_tracking' if source=='tracked' else
                    'adaptive_supported_motion_prior' if source in ('prior_only','extrapolated') else 'adaptive_native_visual_repair')
            radius = (REPAIR_POLICY['observation_radius_percent'] +
                (REPAIR_POLICY['max_speed_percent_s']*(chosen[-1]['video_ms']-chosen[0]['video_ms'])/2000
                 if len(chosen)>1 else 0))
            if source in ('prior_only','extrapolated'):
                radius=min(100.,REPAIR_POLICY['observation_radius_percent']+18*abs(t-chosen[0]['video_ms'])/1000)
                provenance['gap_recovery']=dict(method='nearest_same_scope_real_anchor_prior',
                    reason=reason,anchor_pts_ms=[a['video_ms'] for a in chosen],confidence_calibrated=False,
                    estimates_used_as_anchors=False)
            uncertainty = dict(regions=[_polygon(point, radius)] if point else
                [[[0.,0.],[100.,0.],[100.,100.],[0.,100.]]],
                radius_percent=radius if point else 100., basis=reason, confidence=None)
            player.update(position=list(point) if point else None, position_source=source,
                conditional_alive=point is not None and player.get('life_state') == 'unknown',
                uncertainty=uncertainty, observation_ids=[a['id'] for a in chosen] if source == 'observed' else [],
                identity_status='assigned' if point else player.get('identity_status', 'unassigned'),
                identity_candidates=[] if point else player.get('identity_candidates', []),
                group_id=None, group_evidence_ids=[], shared_observation_id=None, provenance=provenance)
            counts[reason] += 1
    existing = {o.get('evidence_id') or o.get('obs_id') or o.get('observation_id') for o in result['observations']}
    result['observations'].extend(row for eid,row in evidence.items() if eid not in existing)
    group_audit = prune_resolved_group_members(result)
    result['provenance']['adaptive_repair'] = dict(**policy_receipt(policy, resolve_identity_collisions=resolve_identity_collisions), diagnostics=dict(counts),
        group_publication=group_audit, coordinate_completeness_required=False)
    if collision_resolution:
        result['provenance']['adaptive_repair']['identity_collisions'] = dict(
            audit_file='identity-conflicts.json', diagnostics=collision_resolution['diagnostics'],
            policy_sha256=collision_resolution['sha256'])
    result = validate_reconstruction(result)
    unknown = sum(p['position'] is None and p['life_state'] != 'dead' for f in result['frames'] for p in f['players'])
    return result, dict(diagnostics=dict(counts), record_complete=all(len(f['players']) == 10 for f in result['frames']),
        unknown_non_dead_positions=unknown, coordinate_complete=unknown == 0,
        reliable_anchor_count=sum(map(len, reliable.values())),
        identity_conflicts=collision_resolution,
        collision_target_intervals=collision_targets,
        policy=policy_receipt(policy, resolve_identity_collisions=resolve_identity_collisions))


def run(manifest_path, vision_summary_path, config_path, original_run, output, *, reuse_manifest=None,
        baseline_root=None,roster_provider=None,tracking_summary=None,supported_priors=False,
        resolve_identity_collisions=False):
    """Apply all scheduled rounds, recording hashes before opening any inputs."""
    from pathlib import Path
    from .trajectory_compact_association import file_sha256, read, write
    from .trajectory_occlusion_recovery import display_occlusion_reconstruction
    output = Path(output).resolve()
    manifest, summary, config = read(manifest_path), read(vision_summary_path), read(config_path)
    inputs = {str(p): file_sha256(p) for p in (manifest_path, vision_summary_path, config_path)}
    provider_hashes={}
    completions=None;tracking=[];parents={}
    if roster_provider:
        inputs[str(roster_provider)]=file_sha256(roster_provider)
        provider_hashes[str(roster_provider)]=inputs[str(roster_provider)]
        completions=read(roster_provider)
        if completions.get('stage')!='candidates_frozen':raise ValueError('Roster provider is not frozen')
        for path,digest in completions['inputs_sha256'].items():
            if file_sha256(path)!=digest:raise ValueError('Roster provider input drift')
    if tracking_summary:
        indexes=tracking_summary if isinstance(tracking_summary,(list,tuple)) else [tracking_summary]
        for index in indexes:
            inputs[str(index)]=file_sha256(index)
            provider_hashes[str(index)]=inputs[str(index)]
            track_index=read(index)
            for chunk in track_index['chunks']:
                if file_sha256(chunk['output'])!=chunk['output_sha256']:raise ValueError('Tracking output drift')
                inputs[chunk['output']]=chunk['output_sha256']
                provider_hashes[chunk['output']]=chunk['output_sha256']
                tracking.extend(read(chunk['output'])['native_samples'])
    if baseline_root:
        parent_path=Path(baseline_root)/'summary.json';parent=read(parent_path)
        if parent.get('stage')!='predictions_frozen':raise ValueError('Parent predictions are not frozen')
        inputs[str(parent_path)]=file_sha256(parent_path)
        parents={(p['map_uid'],p['round_uid']):p for p in parent['rounds']}
    if manifest.get('config_sha256') != inputs[str(config_path)]:
        raise ValueError('Manifest configuration hash mismatch')
    dense_by_window = {r['window_id']: r for r in summary['windows']}
    reusable = defaultdict(list)
    reuse_receipt = None
    if reuse_manifest:
        old_manifest=read(reuse_manifest)
        launch_path=Path(vision_summary_path).with_name('launch-receipt.json')
        launch=read(launch_path)
        old_hash=file_sha256(reuse_manifest)
        if (old_manifest['config_sha256'] != inputs[str(config_path)]
                or launch['inputs'].get(str(Path(reuse_manifest).resolve())) != old_hash
                or launch['inputs'].get(str(Path(config_path).resolve())) != inputs[str(config_path)]
                or file_sha256(launch_path) != summary.get('launch_sha256')):
            raise ValueError('Raw reuse requires unchanged source/config and launch/old-manifest receipts')
        inputs[str(reuse_manifest)]=old_hash
        inputs[str(launch_path)]=file_sha256(launch_path)
        for window in old_manifest['windows']:
            if window['window_id'] in dense_by_window:
                reusable[window['map_uid'],window['round_uid']].append(dense_by_window[window['window_id']])
        reuse_receipt=dict(original_manifest=str(Path(reuse_manifest).resolve()),original_manifest_sha256=old_hash,
            launch_sha256=summary['launch_sha256'],same_source_config=True,window_ids_required_equal=False,
            matching='map_uid + round_uid + exact native PTS + frozen source/config SHA',new_inference_performed=False)
    clips = {c['key'].rsplit(':',1)[0]:c for c in config['clips']}
    round_inputs = []
    for scheduled in manifest['rounds']:
        mid,rid = scheduled['map_uid'],scheduled['round_uid']
        baseline_display = Path(scheduled['baseline'])
        if file_sha256(baseline_display) != scheduled['baseline_sha256']:
            raise ValueError('Changed scheduled baseline')
        inputs[str(baseline_display)]=scheduled['baseline_sha256']
        if baseline_root:
            baseline_display=Path(baseline_root)/mid/rid/'display-reconstruction.json'
        canonical = baseline_display.with_name('reconstruction.json')
        if baseline_root and file_sha256(canonical)!=parents[mid,rid]['output_sha256']:
            raise ValueError('Changed frozen parent round')
        clip = clips[mid+':'+rid]
        if file_sha256(clip['evidence']) != clip['evidence_sha256']:
            raise ValueError('Changed original video evidence')
        classification = Path(original_run)/mid/rid/'classification.json'
        direct = Path(original_run)/mid/rid/'direct-bindings.json'
        windows = [w for w in manifest['windows'] if w['map_uid']==mid and w['round_uid']==rid]
        if not reuse_manifest and not all(w['window_id'] in dense_by_window for w in windows):
            continue
        dense_files = []
        raw_inputs=reusable[mid,rid] if reuse_manifest else [dense_by_window[w['window_id']] for w in windows]
        for raw in raw_inputs:
            if file_sha256(raw['output']) != raw['output_sha256']:
                raise ValueError('Changed dense visual evidence')
            dense_files.append(raw['output'])
        for path in [baseline_display, canonical, clip['evidence'], classification,direct,*dense_files]:
            inputs[str(path)] = file_sha256(path)
        paths=[baseline_display,canonical,clip['evidence'],classification,direct,*dense_files]
        round_inputs.append((mid,rid,canonical,clip,classification,direct,windows,dense_files,
            {str(p):inputs[str(p)] for p in paths}))
    output.mkdir(parents=True,exist_ok=True)
    receipt = dict(policy=policy_receipt(config['identity_policy'], resolve_identity_collisions=resolve_identity_collisions), inputs_sha256=inputs,
        raw_reuse=reuse_receipt,
        features=dict(roster_completion=bool(roster_provider),native_tracking=bool(tracking_summary),
            resolve_identity_collisions=resolve_identity_collisions,
            supported_same_scope_priors=bool(supported_priors),parent_baseline_root=str(baseline_root) if baseline_root else None),
        provider_inputs_sha256=provider_hashes,
        source_code_sha256={path.name:file_sha256(path) for path in sorted(Path(__file__).parent.glob('*.py'))},
        gold_opened=False, stage='policy_and_inputs_frozen_before_repair')
    if (output/'freeze.json').exists():
        prior=read(output/'freeze.json')
        if (prior['policy'] != receipt['policy'] or prior['source_code_sha256'] != receipt['source_code_sha256']
                or prior.get('features')!=receipt['features'] or prior.get('provider_inputs_sha256')!=provider_hashes):
            raise ValueError('Cannot resume with changed frozen policy or code')
    else:
        write(output/'freeze.json',receipt)
    source_capture=output/'source-code'
    source_capture.mkdir(exist_ok=True)
    for name,digest in receipt['source_code_sha256'].items():
        captured=source_capture/name
        if captured.exists():
            if file_sha256(captured)!=digest:raise ValueError('Changed source capture: '+name)
        else:
            captured.write_bytes(Path(__file__).with_name(name).read_bytes())
        if file_sha256(captured)!=digest:raise ValueError('Source changed during capture: '+name)
    reports=[]
    for mid,rid,canonical,clip,classification,direct,windows,dense_files,round_hashes in round_inputs:
        destination=output/mid/rid
        if (destination/'repair-audit.json').exists():
            audit=read(destination/'repair-audit.json')
            if audit['inputs_sha256'] != round_hashes or file_sha256(audit['output']) != audit['output_sha256']:
                raise ValueError('Cannot resume changed round inputs or predictions')
            reports.append(audit)
            continue
        write(destination/'input-freeze.json',dict(inputs_sha256=round_hashes,policy=receipt['policy'],gold_opened=False))
        baseline,bundle = read(canonical),read(clip['evidence'])
        classes,bindings = read(classification),read(direct)
        originals=[dict(round_uid=o['round_uid'],video_ms=o['video_ms'],observation=o,
            classifications={d['detection_id']:classes.get(d['detection_id'],{}) for d in o.get('detections',[])},
            bindings={d['detection_id']:bindings.get(d['detection_id'],{}) for d in o.get('detections',[])})
            for o in bundle['observations'] if o['round_uid']==rid]
        records=[r for path in dense_files for r in read(path)]
        native_pts={f['video_ms'] for f in baseline['frames'] if f['round_uid']==rid}
        if any(r['round_uid']!=rid or r['video_ms'] not in native_pts for r in records):
            raise ValueError('Reused observation is outside exact current round/native source timeline')
        available={r['video_ms'] for r in records}
        requested={t for w in windows for t in w.get('detection_native_pts',w.get('native_pts',[]))}
        result,audit=repair_reconstruction(baseline,windows,records,source_bundle=bundle,
            original_records=originals,identity_policy=config['identity_policy'],roster_completions=completions,
            native_samples=[s for s in tracking if s['round_uid']==rid],allow_supported_priors=supported_priors,
            avatar_diameter_px=config['sources'][mid]['avatar_diameter_px'],run_id=output.name,
            resolve_identity_collisions=resolve_identity_collisions)
        conflicts = audit.pop('identity_conflicts', None)
        if conflicts is not None:
            conflict_path = destination/'identity-conflicts.json'
            write(conflict_path, conflicts)
            audit['identity_conflicts'] = dict(path=str(conflict_path), sha256=file_sha256(conflict_path),
                diagnostics=conflicts['diagnostics'])
        write(destination/'reconstruction.json',result)
        write(destination/'display-reconstruction.json',display_occlusion_reconstruction(result))
        audit.update(map_uid=mid,round_uid=rid,baseline=str(canonical),
            raw_reuse_coverage=dict(available_exact_native_pts=len(available),requested_detection_pts=len(requested),
                requested_exact_pts_available=len(requested&available),requested_exact_pts_unavailable=len(requested-available),
                source_observations_reused=len(records),new_inference_performed=False),
            baseline_sha256=inputs[str(canonical)],output=str(destination/'reconstruction.json'),
            output_sha256=file_sha256(destination/'reconstruction.json'),inputs_sha256=round_hashes,gold_opened=False)
        write(destination/'repair-audit.json',audit)
        reports.append(audit)
        del result,baseline,bundle,classes,bindings,originals,records
    receipt['stage']='predictions_frozen' if len(reports)==len(manifest['rounds']) else 'predictions_partial'
    for path,digest in inputs.items():
        if file_sha256(path)!=digest:raise ValueError('Input changed during repair: '+path)
    for name,digest in receipt['source_code_sha256'].items():
        if file_sha256(Path(__file__).with_name(name))!=digest:raise ValueError('Code changed during repair: '+name)
    summary=dict(**receipt,rounds=reports,
        unknown_non_dead_positions=sum(r['unknown_non_dead_positions'] for r in reports),
        record_complete=all(r['record_complete'] for r in reports))
    write(output/'summary.json',summary)
    return summary


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--vision-summary',required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--original-run',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--reuse-manifest')
    parser.add_argument('--baseline-root')
    parser.add_argument('--roster-provider')
    parser.add_argument('--tracking-summary',action='append')
    parser.add_argument('--supported-priors',action='store_true')
    parser.add_argument('--resolve-identity-collisions',action='store_true')
    args=parser.parse_args()
    run(args.manifest,args.vision_summary,args.config,args.original_run,args.output,reuse_manifest=args.reuse_manifest,
        baseline_root=args.baseline_root,roster_provider=args.roster_provider,tracking_summary=args.tracking_summary,
        supported_priors=args.supported_priors,resolve_identity_collisions=args.resolve_identity_collisions)
