"""Offline overlap/gap sidecars from frozen observations and anonymous geometry.

The selected identity model and original observations are immutable inputs.
Group membership is a machine hypothesis, not a recovered hidden pixel location.
"""
from __future__ import annotations

import argparse
import bisect
import copy
from collections import Counter, defaultdict
from pathlib import Path

from .trajectory_compact_association import (
    read, write, file_sha256, direct_anchor_bundle, states_with_identity,
    display_reconstruction,
)
from .trajectory_gap_recovery import recover_trajectory_gaps
from .trajectory_occlusion_groups import build_occlusion_groups
from .trajectory_reconstruction_schema import validate_complete_reconstruction


def _identity_scope_lookup(frames, bundle):
    """Current native life/view epochs, with source events between native frames.

    Mapping within .001 ms reconciles floating point representations of the
    same decoded PTS only; raw observation identity timestamp guards stay exact.
    A death, invalid frame/span, cut or change between two known life IDs
    forbids using identity evidence from the preceding epoch. Acquiring an
    initial life ID is identity initialization, not a death/revival event.
    Missing life IDs do not erase the last known segment.
    """
    native_times, events, barriers, intervals = defaultdict(list), defaultdict(dict), defaultdict(set), defaultdict(list)
    interval_boundaries = defaultdict(set)
    uids = defaultdict(set)
    for frame in frames:
        native_times[frame['round_uid']].append(frame['video_ms'])
        uids[frame['round_uid']].update(p['player_uid'] for p in frame['players'])
    for rid in native_times:
        native_times[rid] = sorted(set(native_times[rid]))

    def canonical(rid, pts):
        ts = native_times[rid]
        i = bisect.bisect_left(ts, pts)
        nearby = ts[max(0, i-1):i+1]
        match = min(nearby, key=lambda t: abs(t-pts)) if nearby else None
        return match if match is not None and abs(match-pts) <= .001 else pts

    def record(row):
        rid, pts = row['round_uid'], canonical(row['round_uid'], row['video_ms'])
        flags = {**row, **row.get('validity', {})}
        if (row.get('view_valid') is False or flags.get('cut') is True
                or flags.get('layout_valid') is False or flags.get('registration_valid') is False):
            barriers[rid].add(pts)
        for player in row.get('players', []):
            key = rid, player['player_uid']
            event = events[key].setdefault(pts, dict(life=[], segments=set(), segment_present=False))
            event['life'].append(player.get('life_state', 'unknown'))
            event['segment_present'] |= 'life_segment_id' in player
            if player.get('life_segment_id') is not None:
                event['segments'].add(player['life_segment_id'])
    for frame in frames:
        record(frame)
    for state in bundle.get('states', []):
        record(state)
    for observation in bundle.get('observations', []):
        record(observation)
    for rid, context in bundle.get('rounds', {}).items():
        for field in ('invalid_views', 'registration_interruptions'):
            for span in context.get(field, []):
                start = span.get('start_ms', span.get('start_video_ms'))
                end = span.get('end_ms', span.get('end_video_ms'))
                if start is None:
                    continue
                intervals[rid].append((start, end))
                interval_boundaries[rid].add(start)
                if end is not None:
                    interval_boundaries[rid].add(end)

    def invalid_span(rid, pts):
        return any(start <= pts and (end is None or pts < end) for start, end in intervals[rid])

    scoped = {}
    for rid, uid in sorted(set(events) | {(rid, uid) for rid, ids in uids.items() for uid in ids}):
        rows = events[rid, uid]
        times = sorted(set(rows) | barriers[rid] | interval_boundaries[rid])
        scopes, epoch, previous_blocked, previous_dead, segment = [], 0, False, None, None
        current_dead = False
        for pts in times:
            row = rows.get(pts, dict(life=[], segments=set()))
            if 'dead' in row['life']:
                current_dead = True
            elif 'alive' in row['life']:
                current_dead = False
            # Unknown/unreadable is not positive evidence of resurrection.
            segments = row['segments']
            next_segment = next(iter(segments)) if len(segments) == 1 else None
            segment_changed = (len(segments) > 1 or next_segment is not None
                               and segment is not None and next_segment != segment)
            if next_segment is not None:
                segment = next_segment
            blocked = (pts in barriers[rid] or invalid_span(rid, pts) or current_dead or len(segments) > 1)
            if segment_changed or blocked != previous_blocked or previous_dead is not None and current_dead != previous_dead:
                epoch += 1
            scopes.append(None if blocked else (rid, uid, epoch))
            previous_blocked, previous_dead = blocked, current_dead
        scoped[rid, uid] = times, scopes

    def lookup(rid, uid, pts):
        pts = canonical(rid, pts)
        if invalid_span(rid, pts):
            return None
        times, scopes = scoped.get((rid, uid), ([], []))
        i = bisect.bisect_right(times, pts)-1
        return scopes[i] if i >= 0 else None
    return lookup


def display_occlusion_reconstruction(reconstruction):
    """Compact repeated evidence pointers for HTML; preserve canonical data.

    Member and candidate sets, alternatives, native coordinates and uncertainty
    stay intact. Full evidence lists remain in reconstruction.json and groups.
    """
    display = display_reconstruction(reconstruction)
    player_ids_before = revision_ids_before = 0
    for frame, original_frame in zip(display['frames'], reconstruction['frames']):
        for player, original in zip(frame['players'], original_frame['players']):
            adaptive = original.get('provenance', {}).get('adaptive_repair')
            if adaptive:
                player['provenance']['adaptive_repair'] = {k:copy.deepcopy(adaptive[k]) for k in
                    ('reason','anchor_pts_ms','before_source','estimates_used_as_anchors','confidence_calibrated',
                     'identity_provider','position_is_model_estimate','tracking_sample_pts_ms') if k in adaptive}
                for key in ('provider','identity_source','root_sources','human_confirmed'):
                    if key in adaptive:player['provenance']['adaptive_repair'][key]=copy.deepcopy(adaptive[key])
                player['provenance']['adaptive_repair']['root_evidence_ids']=adaptive.get('evidence_ids',[])[:2]
                player['provenance']['adaptive_repair'].update(canonical_evidence_file='reconstruction.json',
                    evidence_count=len(adaptive.get('evidence_ids',[])))
            anchor = original.get('provenance', {}).get('occlusion_anchor')
            if anchor:
                # Regions already live in uncertainty; retain per-member drawing
                # and evidence semantics while avoiding duplicate polygon arrays.
                compact = {k: copy.deepcopy(v) for k, v in anchor.items() if k not in ('before', 'alternatives')}
                compact['alternatives'] = [{k: copy.deepcopy(v) for k, v in row.items() if k != 'region'}
                                           for row in anchor.get('alternatives', [])]
                compact['canonical_evidence_file'] = 'reconstruction.json'
                player['provenance']['occlusion_anchor'] = compact
            ids = player.get('group_evidence_ids', [])
            if ids:
                player_ids_before += len(ids)
                player['group_evidence_ids'] = ids[:1]
                player['provenance'].update(group_evidence_count=len(ids),
                                           display_evidence_ids_truncated=len(ids) > 1)
    for revision in display.get('revisions', []):
        ids = revision.get('evidence_ids', [])
        revision_ids_before += len(ids)
        revision['evidence_ids'] = ids[:1]
        revision.setdefault('provenance', {}).update(
            canonical_evidence_file='reconstruction.json', revision_id=revision['revision_id'],
            evidence_count=len(ids), display_evidence_ids_truncated=len(ids) > 1)
    display['provenance'].update(
        display_only_evidence_pointer_compaction=True,
        canonical_evidence_file='reconstruction.json',
        compacted_player_group_evidence_count=player_ids_before,
        compacted_revision_evidence_count=revision_ids_before,
        group_membership_alternatives_preserved=True)
    return display


def prune_resolved_group_members(result):
    """Published groups describe only currently unresolved player positions.

    Preserve original contextual members in provenance, but never present a
    separately observed/verified tracked player as a current overlap member.
    A single hidden member can retain a region anchored by visible neighbors.
    """
    attached = defaultdict(list)
    for frame in result['frames']:
        for player in frame['players']:
            if player.get('position_source') in ('observed', 'tracked'):
                player.update(group_id=None, group_evidence_ids=[], shared_observation_id=None)
            gid = player.get('group_id')
            if gid and player.get('group_evidence_ids'):
                attached[gid].append((frame, player))
    kept, removed = [], 0
    for group in result['groups']:
        rows = attached.get(group['group_id'], [])
        if not rows:
            removed += 1
            continue
        original = set(group['member_uids']) | set(group['candidate_member_uids'])
        actual = {p['player_uid'] for _, p in rows}
        definite = set(group['member_uids']) & actual
        group['provenance']['context_member_uids'] = sorted(original)
        group['member_uids'], group['candidate_member_uids'] = sorted(definite), sorted(actual-definite)
        group['membership_hypotheses'] = [list(h) for h in sorted({tuple(sorted(set(h)&actual))
            for h in group['membership_hypotheses'] if set(h)&actual})]
        by_frame = defaultdict(set)
        for frame, player in rows:
            by_frame[frame['video_ms']].add(player['player_uid'])
        start, end = min(by_frame), max(by_frame)
        timeline, previous = [], None
        for frame in result['frames']:
            if frame['round_uid'] != group['round_uid'] or not start <= frame['video_ms'] <= end:
                continue
            members = by_frame.get(frame['video_ms'], set())
            current = dict(member_uids=sorted(members&definite), candidate_member_uids=sorted(members-definite),
                           membership_hypotheses=[sorted(members)] if members else [])
            if current != previous:
                timeline.append(dict(video_ms=frame['video_ms'], **current)); previous = current
        group.update(start_video_ms=start, end_video_ms=end)
        group['provenance'].update(membership_timeline=timeline,
            membership_scope='only unresolved positions; visible context is not current overlap membership')
        for frame, player in rows:
            player['identity_candidates'] = [uid for uid in player['identity_candidates'] if uid in by_frame[frame['video_ms']]]
        kept.append(group)
    result['groups'] = kept
    return dict(empty_groups_removed=removed, remaining_groups=len(kept))


def recover_reconstruction(baseline, bundle, classifications, direct, roster, *,
                           native_samples=(), policy=None, clear_tracks=(), gap_config=None):
    """Return v3 reconstruction and a separate raw group/evidence audit.

    No estimate is used as visual identity evidence. A tracked state may support
    a gap only if every claimed identity evidence ID resolves to the same UID in
    the current clear direct classifications. Symmetric groups stay ambiguous.
    """
    from .trajectory_compact_identity import _policy

    policy = _policy(policy)
    result = copy.deepcopy(baseline)
    result.update(schema_version='trajectory-reconstruction-3', groups=[], revisions=[])
    result['observations'] = copy.deepcopy(bundle.get('observations', []))
    source, anchor_filter = direct_anchor_bundle(states_with_identity(bundle, direct),
                                                 direct, classifications, roster, policy)
    identity_scope = _identity_scope_lookup(result['frames'], bundle)
    identity_evidence = defaultdict(set)
    identity_times = {}
    current_direct = defaultdict(list)
    detections = {d['detection_id']: d for o in bundle.get('observations', []) for d in o.get('detections', [])}
    for state in source['states']:
        for player in state['players']:
            for did in player.get('detection_ids', []):
                identity_evidence[did].add(player['player_uid'])
                identity_times[did] = (state['round_uid'], state['video_ms'])
                if did in detections:
                    current_direct[state['round_uid'], state['video_ms'], player['player_uid']].append(did)
    native = [dict(s) for s in native_samples]
    # Every native frame is supplied, including invalid frames with no candidates.
    native.extend(dict(f.get('validity', {}), round_uid=f['round_uid'], video_ms=f['video_ms'],
                       view_valid=f.get('view_valid'))
                  for f in result['frames'])
    groups = build_occlusion_groups(bundle, classifications, direct, roster,
                                    native_samples=native, policy=policy)
    frame_index = {(f['round_uid'], f['video_ms']): f for f in result['frames']}
    published = set(frame_index)
    usable_groups, membership_by_frame = {}, {}
    for episode in groups['episodes']:
        frames = [f for f in episode['frames'] if (episode['round_uid'], f['video_ms']) in published]
        if not frames or not episode['evidence_ids']:
            continue
        gid = episode['group_id']
        entry = {k: copy.deepcopy(episode[k]) for k in (
            'group_id', 'round_uid', 'member_uids', 'candidate_member_uids',
            'membership_hypotheses', 'evidence_ids')}
        membership_timeline, previous_membership = [], None
        definite = set(episode['member_uids'])
        for sample in frames:
            members = sorted(set(sample['member_uids']))
            membership = dict(member_uids=sorted(set(members) & definite),
                              candidate_member_uids=sorted(set(members) - definite),
                              membership_hypotheses=[members])
            membership_by_frame[gid, sample['video_ms']] = members
            if membership != previous_membership:
                membership_timeline.append(dict(video_ms=sample['video_ms'], **membership))
                previous_membership = membership
        entry.update(start_video_ms=frames[0]['video_ms'], end_video_ms=frames[-1]['video_ms'],
                     position=frames[0]['position'], uncertainty=frames[0]['uncertainty'],
                     provenance=dict(method='fresh_entry_exit_overlap_episode',
                         human_confirmed=False, identity_uniqueness_proven=False,
                         entry_evidence=episode['entry_evidence'], exit_evidence=episode['exit_evidence'],
                         membership_scope='top-level sets are lifetime unions; timeline gives current membership',
                         membership_timeline=membership_timeline,
                         unresolved_reasons=episode['unresolved_reasons']))
        result['groups'].append(entry)
        usable_groups[gid] = entry
    before = {}
    for frame in result['frames']:
        for player in frame['players']:
            before[frame['frame_id'], player['player_uid']] = dict(
                position=copy.deepcopy(player.get('position')),
                position_source=player.get('position_source'),
                identity_status=player.get('identity_status'), group_id=player.get('group_id'))
            provenance = player.setdefault('provenance', {})
            ids = provenance.get('identity_machine_evidence_ids', [])
            uid = player['player_uid']
            scope = identity_scope(frame['round_uid'], uid, frame['video_ms'])
            verified = bool(ids) and scope is not None and all(
                identity_evidence.get(eid) == {uid}
                and eid in identity_times
                and identity_scope(identity_times[eid][0], uid, identity_times[eid][1]) == scope
                for eid in ids)
            # The old solver's spatial-anchor flag is not independent identity proof.
            provenance['anchor_verified'] = False
            provenance['machine_anchor_verified'] = verified
            observed_ids = player.get('observation_ids', [])
            current_observed = scope is not None and bool(observed_ids) and all(
                identity_evidence.get(eid) == {player['player_uid']}
                and identity_times.get(eid) == (frame['round_uid'], frame['video_ms']) for eid in observed_ids)
            if player.get('position_source') == 'observed' and not current_observed:
                provenance['rejected_observation_binding'] = dict(
                    observation_ids=observed_ids, position=copy.deepcopy(player['position']))
                player.update(position_source='prior_only', identity_status='ambiguous', observation_ids=[])
                provenance['recovery_rejection'] = 'observation_identity_not_current_clear_direct'
            if player.get('position_source') == 'tracked' and not verified:
                player.update(position_source='prior_only', identity_status='ambiguous')
                provenance['recovery_rejection'] = 'unresolved_current_identity_evidence'
            # Legacy shared groups have no fresh membership contract. Re-estimate.
            if player.get('position_source') == 'group_shared':
                player['position_source'] = 'prior_only'
            # Prior-only gap regions may also carry an old group. Never retain
            # stale membership/anchor choices when rebuilding from a v3 sidecar.
            if player.get('group_id') or player.get('group_evidence_ids'):
                provenance['previous_group_id'] = player.get('group_id')
                player.update(group_id=None, shared_observation_id=None, group_evidence_ids=[])
            if provenance.get('occlusion_anchor'):
                provenance['previous_occlusion_anchor_status'] = provenance.pop('occlusion_anchor').get('status')
            # Fresh unique detector+identity evidence outranks an old group guess.
            # Geometry proximity never suppresses an independently bound center.
            direct_ids = current_direct.get((frame['round_uid'], frame['video_ms'], uid), [])
            if (scope is not None and frame.get('view_valid') is True and player['life_state'] != 'dead'
                    and len(direct_ids) == 1 and identity_evidence[direct_ids[0]] == {uid}):
                det = detections[direct_ids[0]]
                player.update(position=copy.deepcopy(det['center_plot']), position_source='observed',
                    observation_ids=direct_ids[:], identity_status='assigned', identity_candidates=[],
                    group_id=None, group_evidence_ids=[], shared_observation_id=None, uncertainty=None,
                    conditional_alive=player['life_state'] == 'unknown')
                provenance['current_direct_position_preserved'] = True
                provenance['method'] = 'current_raw_direct_observation'
    hints_applied = Counter()
    for hint in groups['frame_hints']:
        frame = frame_index.get((hint['round_uid'], hint['video_ms']))
        group = usable_groups.get(hint['group_id'])
        if frame is None or group is None or frame.get('view_valid') is not True:
            continue
        player = next(p for p in frame['players'] if p['player_uid'] == hint['player_uid'])
        if player['life_state'] == 'dead':
            continue
        if (player.get('position_source') == 'tracked' and player.get('identity_status') == 'assigned'
                and player.get('provenance', {}).get('machine_anchor_verified') is True):
            # Independent, identity-grounded point tracking remains an individual
            # estimate. Shared regions recover members without such a point.
            hints_applied['verified_individual_tracking_preserved'] += 1
            continue
        observed_ids = player.get('observation_ids', [])
        clear_current = bool(observed_ids) and all(
            identity_evidence.get(eid) == {player['player_uid']}
            and identity_times.get(eid) == (frame['round_uid'], frame['video_ms']) for eid in observed_ids)
        if player.get('position_source') == 'observed' and (clear_current or hint['position_status'] == 'observed'):
            # Preserve the actual foreground observation, never clone it for peers.
            hints_applied['foreground_observation_preserved'] += 1
            continue
        old = dict(position=player.get('position'), position_source=player.get('position_source'),
                   observation_ids=player.get('observation_ids', []))
        player.update(position=hint['position'],
            position_source='prior_only' if hint.get('estimated') else 'group_shared',
            group_id=hint['group_id'], group_evidence_ids=hint['group_evidence_ids'],
            shared_observation_id=None, observation_ids=[], uncertainty=hint['uncertainty'],
            identity_status='ambiguous',
            identity_candidates=membership_by_frame[hint['group_id'], hint['video_ms']],
            conditional_alive=player['life_state'] == 'unknown')
        player['provenance'] = dict(method='offline_overlap_region',
            membership_status=hint['membership_status'], identity_uniqueness_proven=False,
            human_confirmed=False, hidden_pixel_position_recovered=False,
            before_overlap=old, native_region=hint['region'],
            observation_binding_review='current_clear_direct_preserved_other_bindings_remain_hypotheses',
            group_missing_detection=hint.get('estimated', False),
            evidence_ids=hint['evidence_ids'])
        hints_applied[player['position_source']] += 1
    recovered = recover_trajectory_gaps(result['frames'], clear_tracks=clear_tracks, config=gap_config)
    result['frames'] = recovered['frames']
    group_publication = prune_resolved_group_members(result)
    # Legacy history may retain a propagated identity that recovery rejected.
    # Rebuild exclusively from current clear observations or verified tracking,
    # and never carry the previous life into a revival or a different round.
    history, history_scope, previous = {}, {}, {}
    for frame in sorted(result['frames'], key=lambda f: f['video_ms']):
        for player in frame['players']:
            uid = player['player_uid']
            segment = (frame['round_uid'], player.get('life_segment_id'))
            scope = identity_scope(frame['round_uid'], uid, frame['video_ms'])
            prior_segment, prior_life = previous.get(uid, (None, None))
            if (segment != prior_segment or (prior_life == 'dead' and player['life_state'] != 'dead')
                    or scope is not None and history_scope.get(uid) not in (None, scope)):
                history.pop(uid, None)
                history_scope.pop(uid, None)
            ids = player.get('observation_ids', [])
            current_clear = bool(ids) and all(
                identity_evidence.get(eid) == {uid}
                and identity_times.get(eid) == (frame['round_uid'], frame['video_ms']) for eid in ids)
            grounded = (player.get('position_source') == 'observed' and current_clear
                        or player.get('position_source') == 'tracked'
                        and player.get('provenance', {}).get('machine_anchor_verified') is True)
            if grounded and scope is not None and player.get('position') is not None and frame.get('view_valid') is True:
                history[uid] = dict(video_ms=frame['video_ms'], position=copy.deepcopy(player['position']),
                    position_source=player['position_source'], life_segment_id=player.get('life_segment_id'),
                    observation_ids=copy.deepcopy(ids))
                history_scope[uid] = scope
            player['last_known'] = copy.deepcopy(history.get(uid))
            previous[uid] = segment, player['life_state']
    known_ids = {o.get('obs_id') for o in result['observations']}
    known_ids |= {d['detection_id'] for o in result['observations'] for d in o.get('detections', [])}
    for frame in result['frames']:
        for player in frame['players']:
            original = before[frame['frame_id'], player['player_uid']]
            after = {k: player.get(k) for k in original}
            if original == after:
                continue
            ids = player.get('group_evidence_ids', []) or player.get('provenance', {}).get('identity_machine_evidence_ids', [])
            result['revisions'].append(dict(
                revision_id=f"recovery:{frame['frame_id']}:{player['player_uid']}",
                player_uid=player['player_uid'], frame_id=frame['frame_id'],
                before_source=original['position_source'], after_source=player.get('position_source'),
                reason='offline_overlap_or_gap_recovery', evidence_ids=[eid for eid in ids if eid in known_ids],
                provenance=dict(before=original, after=after, human_confirmed=False)))
    result.setdefault('provenance', {}).update(
        algorithm='occlusion-gap-recovery-1', original_observations_changed=False,
        identity_model_changed=False, human_initialization=False,
        hidden_position_accuracy_evaluated=False, default_policy_switched=False,
        last_known_rebuilt_from_current_evidence=True,
        gap_parameters=recovered['parameters'])
    validated = validate_complete_reconstruction(result)
    return validated, dict(groups=groups, anchor_filter=anchor_filter,
        applied_hints=dict(hints_applied), group_publication=group_publication, gap_diagnostics=recovered['diagnostics'],
        gap_parameters=recovered['parameters'],
        position_sources=dict(Counter(p['position_source'] for f in validated['frames'] for p in f['players'])))


def run(*, baseline, predictions, config, key, classifications, direct, output, tracking=None):
    paths = dict(baseline=Path(baseline), predictions=Path(predictions), config=Path(config),
                 classifications=Path(classifications), direct=Path(direct))
    if tracking:
        paths['tracking'] = Path(tracking)
    hashes = {k: file_sha256(p) for k, p in paths.items()}
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new output directory')
    cfg = read(config); bundle = read(predictions)[key]
    raw = read(tracking) if tracking else []
    native = raw[key] if isinstance(raw, dict) else raw
    source = cfg['sources'][key.split(':')[0]]
    recovered, audit = recover_reconstruction(read(baseline), bundle, read(classifications), read(direct),
        source['roster'], native_samples=native, policy=cfg['identity_policy'])
    write(out/'reconstruction.json', recovered)
    write(out/'group-audit.json', audit.pop('groups'))
    display = display_occlusion_reconstruction(recovered)
    write(out/'display-reconstruction.json', display)
    from .trajectory_reconstruction_review import review
    from .trajectory_reconstruction import map_image
    review(display, out/'review.html', video_src=source.get('media_path'),
           map_image_src=map_image(source), registration=source.get('registration'))
    if hashes != {k: file_sha256(p) for k, p in paths.items()}:
        raise ValueError('Frozen recovery input changed')
    report = dict(audit, key=key, input_sha256=hashes, native_frames=len(recovered['frames']),
                  groups=len(recovered['groups']), revisions=len(recovered['revisions']),
                  accuracy_accepted=False, default_policy_switched=False,
                  original_labels_changed=False, development_only=True)
    write(out/'report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('baseline', 'predictions', 'config', 'key', 'classifications', 'direct', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--tracking')
    import json
    print(json.dumps(run(**vars(p.parse_args()))))


if __name__ == '__main__':
    main()
