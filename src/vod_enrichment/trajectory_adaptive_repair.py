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


def policy_receipt(identity_policy=None):
    policy = dict(repair=REPAIR_POLICY, identity=_policy(dict(IDENTITY_POLICY, **(identity_policy or {}))),
        scope=dict(first_identity_initialization_is_boundary=False, missing_id_clears_known_segment=False,
            changed_known_id_is_boundary=True, death_revival_cut_invalid_are_boundaries=True,
            unknown_revives_dead=False),window_end_exclusive=True)
    return dict(policy=policy, sha256=hashlib.sha256(
        json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        reference_coordinates_used=False, estimates_used_as_anchors=False)


def collect_reliable_visual_anchors(roster, frames, records, *, source_bundle=None,
                                    original_records=(), identity_policy=None):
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
            binding = record['bindings'].get(did, {})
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
    return reliable, evidence, counts


def repair_reconstruction(baseline, windows, records, *, source_bundle=None,
                          original_records=(), identity_policy=None):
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
    reliable, evidence, counts = collect_reliable_visual_anchors(roster, result['frames'], records,
        source_bundle=source_bundle, original_records=original_records, identity_policy=policy)
    times = {key: [a['video_ms'] for a in rows] for key, rows in reliable.items()}
    for frame in result['frames']:
        rid, t = frame['round_uid'], frame['video_ms']
        for player in frame['players']:
            uid = player['player_uid']
            target = any(lo <= t < hi for lo, hi in targets[rid, uid])
            before = player.get('position_source')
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
            if target and not _barrier(frame) and epoch is not None:
                if i < len(rows) and ts[i] == t:
                    chosen, point, source = [rows[i]], rows[i]['position'], 'observed'
                elif 0 < i < len(rows):
                    left, right = rows[i-1], rows[i]
                    dt = right['video_ms']-left['video_ms']
                    if (0 < dt <= REPAIR_POLICY['max_bracket_ms'] and
                            math.dist(left['position'], right['position']) <=
                            REPAIR_POLICY['max_speed_percent_s']*dt/1000):
                        alpha = (t-left['video_ms'])/dt
                        chosen, source = [left, right], 'interpolated'
                        point = [a*(1-alpha)+b*alpha for a,b in zip(left['position'],right['position'])]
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
            reason = 'fresh_direct_native_observation' if source == 'observed' else (
                'short_same_scope_visual_bracket' if source else 'unresolved_no_supported_anchor')
            ids = sorted({eid for a in chosen for eid in a['support_ids']})
            provenance = dict(player.get('provenance', {}))
            provenance['adaptive_repair'] = dict(reason=reason, evidence_ids=ids,
                anchor_pts_ms=[a['video_ms'] for a in chosen],
                diagnostic_previous_position=player.get('position'), before_source=before,
                estimates_used_as_anchors=False, confidence_calibrated=False)
            if point is None:
                provenance['method'] = 'unresolved_no_anchor'
            else:
                provenance['method'] = 'adaptive_native_visual_repair'
            radius = (REPAIR_POLICY['observation_radius_percent'] +
                (REPAIR_POLICY['max_speed_percent_s']*(chosen[-1]['video_ms']-chosen[0]['video_ms'])/2000
                 if len(chosen)>1 else 0))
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
    result['provenance']['adaptive_repair'] = dict(**policy_receipt(policy), diagnostics=dict(counts),
        group_publication=group_audit, coordinate_completeness_required=False)
    result = validate_reconstruction(result)
    unknown = sum(p['position'] is None and p['life_state'] != 'dead' for f in result['frames'] for p in f['players'])
    return result, dict(diagnostics=dict(counts), record_complete=all(len(f['players']) == 10 for f in result['frames']),
        unknown_non_dead_positions=unknown, coordinate_complete=unknown == 0,
        reliable_anchor_count=sum(map(len, reliable.values())), policy=policy_receipt(policy))


def run(manifest_path, vision_summary_path, config_path, original_run, output, *, reuse_manifest=None):
    """Apply all scheduled rounds, recording hashes before opening any inputs."""
    from pathlib import Path
    from .trajectory_compact_association import file_sha256, read, write
    from .trajectory_occlusion_recovery import display_occlusion_reconstruction
    output = Path(output).resolve()
    manifest, summary, config = read(manifest_path), read(vision_summary_path), read(config_path)
    inputs = {str(p): file_sha256(p) for p in (manifest_path, vision_summary_path, config_path)}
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
        canonical = baseline_display.with_name('reconstruction.json')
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
    receipt = dict(policy=policy_receipt(config['identity_policy']), inputs_sha256=inputs,
        raw_reuse=reuse_receipt,
        source_code_sha256={name:file_sha256(Path(__file__).with_name(name)) for name in
            ('trajectory_adaptive_repair.py','trajectory_gap_recovery.py','trajectory_occlusion_recovery.py')},
        gold_opened=False, stage='policy_and_inputs_frozen_before_repair')
    if (output/'freeze.json').exists():
        prior=read(output/'freeze.json')
        if prior['policy'] != receipt['policy'] or prior['source_code_sha256'] != receipt['source_code_sha256']:
            raise ValueError('Cannot resume with changed frozen policy or code')
    else:
        write(output/'freeze.json',receipt)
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
            original_records=originals,identity_policy=config['identity_policy'])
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
    args=parser.parse_args()
    run(args.manifest,args.vision_summary,args.config,args.original_run,args.output,reuse_manifest=args.reuse_manifest)
