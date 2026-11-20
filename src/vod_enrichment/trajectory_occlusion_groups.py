"""Conservative, offline overlap episodes from fresh visual evidence.

Geometry is native minimap pixels. Plot positions are output coordinates only.
``confirmed_member_uids`` means machine-corroborated membership, never human
ground truth or a uniquely recovered hidden trajectory. No solver assignment,
tracker identity, population deficit, or old bundle identity is evidence here.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from itertools import combinations


def build_occlusion_groups(bundle, classifications, direct, roster, *, native_samples=(),
                           policy=None, avatar_diameter_px=18., max_gap_ms=2000.,
                           merge_persistence_ms=100., context_ms=2000., duplicate_center_px=4.):
    """Return episodes, per-UID frame hints, and fresh graph group candidates.

    Native samples use round_uid/video_ms/center_px/position (or center_plot).
    They contribute geometry only; identity always comes from classifications
    joined to bundle detection IDs. Native sample UIDs and track IDs are ignored.
    Missing entry can be supported backwards by fresh, separate exit evidence.
    Such one-sided memberships remain candidates. Repeated foreground pixels
    cannot corroborate any hidden peer. Input objects are never modified.
    """
    from .trajectory_compact_identity import bind_frame_identity, _policy

    identity_policy = _policy(policy)
    for value in (avatar_diameter_px, max_gap_ms, context_ms, duplicate_center_px):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite overlap geometry/time parameters required')
    if not math.isfinite(merge_persistence_ms) or merge_persistence_ms < 0:
        raise ValueError('Nonnegative finite merge persistence required')
    uids = {p['player_uid'] for p in roster}
    if not 2 <= len(uids) <= 10 or len(uids) != len(roster):
        raise ValueError('Unique roster of two to ten players required')
    diameter = float(avatar_diameter_px)
    frames, anchor_rows, barriers, intervals = {}, defaultdict(list), defaultdict(set), defaultdict(list)
    life = defaultdict(list)
    pixel_scales = defaultdict(list)
    for state in bundle.get('states', []):
        for player in state.get('players', []):
            if player.get('life_state') in ('dead', 'alive'):
                life[state['round_uid'], player['player_uid']].append((state['video_ms'], player['life_state']))
    for key in life:
        life[key] = sorted(set(life[key]))
    for rid, context in bundle.get('rounds', {}).items():
        for field in ('invalid_views', 'registration_interruptions'):
            for span in context.get(field, []):
                start = span.get('start_ms', span.get('start_video_ms'))
                end = span.get('end_ms', span.get('end_video_ms'))
                if start is not None:
                    intervals[rid].append((start, end))
                    barriers[rid].add(start)
                    if end is not None:
                        barriers[rid].add(end)

    def valid_xy(xy):
        return (isinstance(xy, (list, tuple)) and len(xy) == 2
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy))

    def valid_frame(row):
        return all(row.get(k) is not False for k in ('view_valid', 'layout_valid', 'registration_valid'))

    for obs in bundle.get('observations', []):
        rid, pts = obs['round_uid'], obs['video_ms']
        if obs.get('cut') or not valid_frame(obs):
            barriers[rid].add(pts)
        f = frames.setdefault((rid, pts), dict(rows=[], valid=valid_frame(obs)))
        f['valid'] &= valid_frame(obs)
        for det in obs.get('detections', []):
            did = det['detection_id']
            if not valid_xy(det.get('center_px')) or not valid_xy(det.get('center_plot')):
                continue
            raw = classifications.get(did, {})
            bound = bind_frame_identity(raw, roster, identity_policy)
            uid = bound['player_uid']
            # A contradictory frozen direct binding cannot become a fresh anchor.
            if did in direct and direct[did].get('player_uid') != uid:
                uid = None
            row = dict(detection_id=did, px=list(det['center_px']), position=list(det['center_plot']),
                       uid=uid, video_ms=pts, round_uid=rid,
                       center_reliable=bool(uid) or (det.get('detector_score', 1.) or 0.) >= .75)
            f['rows'].append(row)
            if uid and raw.get('geometry_eligible') is not False and valid_frame(obs):
                anchor_rows[rid, uid].append(dict(row, digest=raw.get('native_pixel_sha256'),
                    source_frame_sha256=raw.get('source_frame_sha256')))
        for a, b in zip(f['rows'], f['rows'][1:]):
            distance = math.dist(a['px'], b['px'])
            if distance > 1:
                pixel_scales[rid].append(math.dist(a['position'], b['position']) / distance)
        roi = obs.get('roi_px')
        if roi and len(roi) == 4 and min(roi[2:]) > 0:
            pixel_scales[rid].append(100 / min(roi[2:]))
    # Even when the caller omitted a direct-binding table, reject duplicate raw
    # same-frame UID claims instead of interpreting them as extra people.
    collision_ids = set()
    for f in frames.values():
        counts = defaultdict(list)
        for row in f['rows']:
            if row['uid']:
                counts[row['uid']].append(row)
        for rows in counts.values():
            if len(rows) > 1:
                for row in rows:
                    collision_ids.add(row['detection_id']); row['uid'] = None
    for key, rows in anchor_rows.items():
        anchor_rows[key] = [row for row in rows if row['detection_id'] not in collision_ids]
    for sample in native_samples:
        rid, pts = sample['round_uid'], sample['video_ms']
        if sample.get('cut') or not valid_frame(sample):
            barriers[rid].add(pts)
        f = frames.setdefault((rid, pts), dict(rows=[], valid=valid_frame(sample)))
        f['valid'] &= valid_frame(sample)
        xy, pos = sample.get('center_px'), sample.get('position', sample.get('center_plot'))
        if (sample.get('usable_for_group_geometry', sample.get('usable_for_position', True))
                and valid_xy(xy) and valid_xy(pos)
                and not any(math.dist(xy, r['px']) < diameter / 3 for r in f['rows'])):
            f['rows'].append(dict(detection_id=sample.get('candidate_id', f'native:{rid}:{pts}:{len(f["rows"])}'),
                px=list(xy), position=list(pos), uid=None, video_ms=pts, round_uid=rid,
                center_reliable=sample.get('usable_for_position', True) and sample.get('visible', True)))
    ordered_barriers = {rid: sorted(values) for rid, values in barriers.items()}

    def segment(rid, pts):
        return bisect.bisect_right(ordered_barriers.get(rid, []), pts)

    def dead(rid, uid, pts):
        rows = [(t, state) for t, state in life.get((rid, uid), []) if t <= pts]
        return bool(rows and rows[-1][1] == 'dead')

    def life_epoch(rid, uid, pts):
        previous, changes = None, 0
        for t, state in life.get((rid, uid), []):
            if t > pts:
                break
            if state != previous:
                changes += 1; previous = state
        return changes

    # Corroboration is local to a boundary and barrier segment, not whole-map voting.
    supported = defaultdict(list)
    for (rid, uid), rows in anchor_rows.items():
        rows.sort(key=lambda r: (r['video_ms'], r['detection_id']))
        for row in rows:
            if dead(rid, uid, row['video_ms']):
                continue
            neighbors = [r for r in rows if abs(r['video_ms'] - row['video_ms']) <= context_ms
                         and segment(rid, r['video_ms']) == segment(rid, row['video_ms'])
                         and life_epoch(rid, uid, r['video_ms']) == life_epoch(rid, uid, row['video_ms'])
                         and not dead(rid, uid, r['video_ms'])]
            bins, hashes, source_frames, evidence = set(), set(), set(), []
            for r in neighbors:
                time_bin = math.floor(r['video_ms'] / identity_policy['time_bin_ms'])
                digest, sf = r['digest'], r['source_frame_sha256']
                if digest and digest not in hashes and time_bin not in bins and (not sf or sf not in source_frames):
                    bins.add(time_bin); hashes.add(digest); source_frames.add(sf)
                    evidence.append(r['detection_id'])
            if len(bins) >= identity_policy['min_support_bins'] and len(hashes) >= identity_policy['min_distinct_crop_hashes']:
                supported[rid, uid].append(dict(row, evidence_ids=evidence))

    def boundary(rid, uid, pts, center, before):
        rows = [r for r in supported.get((rid, uid), [])
                if 0 < (pts-r['video_ms'] if before else r['video_ms']-pts) <= context_ms
                and segment(rid, pts) == segment(rid, r['video_ms'])]
        rows = [r for r in rows if life_epoch(rid, uid, pts) == life_epoch(rid, uid, r['video_ms'])]
        if not rows:
            return None
        r = min(rows, key=lambda x: abs(x['video_ms']-pts))
        # Require spatial entry/exit. No nearest-tracker or missing-roster filling.
        if math.dist(r['px'], center) > diameter * 2:
            return None
        return dict(video_ms=r['video_ms'], detection_id=r['detection_id'],
                    center_px=r['px'], evidence_ids=r['evidence_ids'], direction='entry' if before else 'exit')

    def clusters(rows):
        remaining = list(rows)
        result = []
        while remaining:
            component = [remaining.pop(0)]
            changed = True
            while changed:
                changed = False
                for row in remaining[:]:
                    if any(math.dist(row['px'], other['px']) <= diameter for other in component):
                        component.append(row); remaining.remove(row); changed = True
            result.append(component)
        return result

    def boundary_witnesses(evidence, member_set):
        """A changing classification of one visible icon is not two people.

        At least one boundary must contain separate, contemporaneous identities.
        Partial entries may join an existing group, but cannot bootstrap a group
        merely from alternating labels of the same foreground crop.
        """
        for side in ('entry', 'exit'):
            rows = [(uid, evidence[uid][side]) for uid in sorted(member_set & set(evidence))
                    if evidence[uid][side]]
            for i, (uid, a) in enumerate(rows):
                for other_uid, b in rows[i+1:]:
                    if (abs(a['video_ms']-b['video_ms']) <= 250
                            and a['detection_id'] != b['detection_id']
                            and math.dist(a['center_px'], b['center_px']) >= diameter*.75):
                        return True
        return False

    def visible_capacity(component):
        # Intersecting avatar discs can still have independently detected centers.
        # Only near-duplicate centers compete for one visible position; the
        # avatar diameter remains a neighborhood scale, never a visibility gate.
        points = [r['px'] for r in component if r['center_reliable']]
        def packing(indices):
            if not indices:
                return 0
            first, *rest = indices
            compatible = [i for i in rest if math.dist(points[first], points[i]) >= duplicate_center_px]
            return max(packing(rest), 1 + packing(compatible))
        return packing(list(range(len(points))))

    episodes, active, hints, candidates = [], {}, [], []

    def uncertainty(rid, position, radius_px):
        # Conservative local scale envelope. This is an explicit estimate, not
        # calibrated registration error or a guarantee of hidden-player extent.
        radius = radius_px * max(pixel_scales.get(rid) or [1.])
        x, y = position
        return dict(regions=[[[max(0., x-radius), max(0., y-radius)],
                              [min(100., x+radius), max(0., y-radius)],
                              [min(100., x+radius), min(100., y+radius)],
                              [max(0., x-radius), min(100., y+radius)]]],
                    basis='native_overlap_radius_with_local_plot_scale_estimate', confidence=None)

    def finish(ep, reason):
        ep['end_reason'] = reason
        if ep['frames'][-1]['video_ms'] - ep['frames'][0]['video_ms'] < merge_persistence_ms:
            return
        ep['start_ms'], ep['end_ms'] = ep['frames'][0]['video_ms'], ep['frames'][-1]['video_ms']
        ep['confirmed_member_uids'] = sorted(ep.pop('_confirmed'))
        all_members = ep.pop('_members')
        ep['member_uids'] = ep['confirmed_member_uids'][:]
        ep['candidate_member_uids'] = sorted(all_members - set(ep['member_uids']))
        ep['membership_hypotheses'] = sorted({tuple(f['member_uids']) for f in ep['frames']})
        ep['membership_hypotheses'] = [list(h) for h in ep['membership_hypotheses']]
        ep['evidence_ids'] = sorted({eid for f in ep['frames'] for eid in f['evidence_ids']})
        ep['start_video_ms'], ep['end_video_ms'] = ep['start_ms'], ep['end_ms']
        ep['unresolved_reasons'] = sorted(ep.pop('_reasons'))
        ep.pop('_last_px'); ep.pop('_last_seen'); ep.pop('_last_radius'); ep.pop('_segment'); ep.pop('_current_members')
        episodes.append(ep)

    for (rid, pts), frame in sorted(frames.items()):
        current_segment = segment(rid, pts)
        invalid = not frame['valid'] or any(a <= pts and (b is None or pts < b) for a, b in intervals[rid])
        for gid, ep in list(active.items()):
            if ep['round_uid'] != rid or invalid or ep['_segment'] != current_segment or pts-ep['_last_seen'] > max_gap_ms:
                finish(ep, 'cut_or_invalid_view' if invalid or ep['_segment'] != current_segment else 'round_or_gap_boundary')
                del active[gid]
        if invalid:
            continue
        claimed = set()
        for component in clusters(frame['rows']):
            center = [sum(r['px'][i] for r in component)/len(component) for i in (0, 1)]
            pos = [sum(r['position'][i] for r in component)/len(component) for i in (0, 1)]
            matches = [ep for ep in active.values() if ep['group_id'] not in claimed
                       and math.dist(ep['_last_px'], center) <= diameter * 2]
            # Ambiguous geometric continuation must not choose one arbitrary group.
            ep = matches[0] if len(matches) == 1 else None
            evidence = {}
            for uid in sorted(uids):
                if dead(rid, uid, pts):
                    continue
                entry, exit_ = boundary(rid, uid, pts, center, True), boundary(rid, uid, pts, center, False)
                if entry or exit_:
                    evidence[uid] = dict(entry=entry, exit=exit_)
            members = set(evidence)
            if ep:
                members |= ep['_current_members']
            # A clear separate direct observation removes a peer at a partial split.
            visible_elsewhere = {r['uid'] for r in frame['rows'] if r not in component and r['uid']}
            members -= visible_elsewhere
            members = {uid for uid in members if not dead(rid, uid, pts)}
            if not ep:
                # An exiting visible peer cannot bootstrap a second group by
                # stealing members already continuing in a claimed episode.
                continuing = {uid for other in active.values() if other['group_id'] in claimed
                              for uid in other['_current_members']}
                members -= continuing
            visible = {r['uid'] for r in component if r['uid'] in members}
            if len(members) < 2 or members <= visible or visible_capacity(component) >= len(members):
                continue
            if not ep and not boundary_witnesses(evidence, members):
                continue
            if not ep:
                gid = f'occlusion-{rid}-{len(episodes)+len(active):06d}-{pts:g}'
                ep = dict(group_id=gid, round_uid=rid, frames=[], entry_evidence={}, exit_evidence={},
                          membership_confirmed=False, human_confirmed=False, accuracy_accepted=False,
                          _members=set(), _current_members=set(), _confirmed=set(), _reasons={'hidden_individual_positions_unresolved'},
                          _last_px=center, _last_seen=pts, _last_radius=diameter/2, _segment=current_segment)
                active[gid] = ep
            claimed.add(ep['group_id'])
            ep['_members'].update(members)
            ep['_current_members'] = members
            for uid, ev in evidence.items():
                if uid not in members:
                    continue
                if ev['entry']:
                    ep['entry_evidence'].setdefault(uid, ev['entry'])
                if ev['exit']:
                    ep['exit_evidence'][uid] = ev['exit']
            confirmed = {uid for uid in members if uid in ep['entry_evidence'] and uid in ep['exit_evidence']}
            ep['_confirmed'].update(confirmed)
            if members - confirmed:
                ep['_reasons'].add('one_sided_membership_evidence')
            if len(visible) > 1 or len(component) > 1:
                ep['_reasons'].add('foreground_assignment_ambiguous')
            radius = max(math.dist(center, r['px']) for r in component) + diameter / 2
            region = dict(coordinate_space='native_pixels', center_px=center, radius_px=radius,
                          bounds_px=[center[0]-radius, center[1]-radius, center[0]+radius, center[1]+radius],
                          meaning='shared_overlap_region_not_individual_position')
            ev_ids = sorted({eid for uid in members for side in ('entry_evidence', 'exit_evidence')
                             for eid in ep[side].get(uid, {}).get('evidence_ids', [])})
            shared = dict(video_ms=pts, position=pos, region=region,
                          uncertainty=uncertainty(rid, pos, radius), member_uids=sorted(members),
                          resolved_visible={r['uid']: dict(position=r['position'], detection_id=r['detection_id'])
                                            for r in component if r['uid'] in visible},
                          detection_ids=[r['detection_id'] for r in component], evidence_ids=ev_ids,
                          foreground_player_uid=next(iter(visible)) if len(visible) == 1 and len(component) == 1 else None)
            ep['frames'].append(shared)
            ep['_last_px'], ep['_last_seen'] = center, pts
            ep['_last_radius'] = radius
        # Unmatched active groups end at a visible split, rather than swallowing
        # unrelated detections. Short detector gaps retain an explicit estimate.
        for gid, ep in list(active.items()):
            if gid in claimed:
                continue
            if frame['rows']:
                finish(ep, 'split_or_spatial_continuity_lost'); del active[gid]
            elif ep['frames']:
                prior = ep['frames'][-1]
                live = [uid for uid in prior['member_uids'] if not dead(rid, uid, pts)]
                if len(live) < 2:
                    finish(ep, 'death_reduced_group'); del active[gid]
                    continue
                radius = ep['_last_radius'] + diameter*(pts-ep['_last_seen'])/1000
                center = ep['_last_px']
                region = dict(coordinate_space='native_pixels', center_px=center, radius_px=radius,
                              bounds_px=[center[0]-radius, center[1]-radius, center[0]+radius, center[1]+radius],
                              meaning='gap_estimate_region_not_individual_position')
                ep['frames'].append(dict(prior, video_ms=pts, member_uids=live, region=region,
                                         uncertainty=uncertainty(rid, prior['position'], radius),
                                         detection_ids=[], foreground_player_uid=None, resolved_visible={}, estimated=True))
                ep['_reasons'].add('detector_gap_region_estimate')
    for ep in active.values():
        finish(ep, 'timeline_end')
    # Separate spatial alternatives can be compatible with the same boundary
    # evidence. Preserve both episodes as hypotheses, but never emit two actual
    # locations for one UID or resolve the ambiguity by iteration order.
    owners = defaultdict(set)
    for ep in episodes:
        for frame in ep['frames']:
            for uid in frame['member_uids']:
                owners[ep['round_uid'], frame['video_ms'], uid].add(ep['group_id'])
    conflicts = {key for key, group_ids in owners.items() if len(group_ids) > 1}
    for ep in episodes:
        ambiguous = {uid for f in ep['frames'] for uid in f['member_uids']
                     if (ep['round_uid'], f['video_ms'], uid) in conflicts}
        if ambiguous:
            ep['confirmed_member_uids'] = sorted(set(ep['confirmed_member_uids']) - ambiguous)
            ep['member_uids'] = ep['confirmed_member_uids'][:]
            ep['candidate_member_uids'] = sorted(set(ep['candidate_member_uids']) | ambiguous)
            ep['unresolved_reasons'].append('multiple_spatial_group_membership_alternatives')
        hypotheses = set()
        for frame in ep['frames']:
            definite = set(frame['member_uids']) & set(ep['confirmed_member_uids'])
            possible = sorted(set(frame['member_uids']) - definite)
            variants = [sorted(definite | set(extra)) for size in range(len(possible)+1)
                        for extra in combinations(possible, size) if len(definite)+size >= 2]
            frame['membership_hypotheses'] = variants
            hypotheses.update(tuple(v) for v in variants)
        ep['membership_hypotheses'] = [list(v) for v in sorted(hypotheses)]
    for ep in episodes:
        for frame in ep['frames']:
            for uid in frame['member_uids']:
                if (ep['round_uid'], frame['video_ms'], uid) in conflicts:
                    continue
                resolved = frame.get('resolved_visible', {}).get(uid)
                hints.append(dict(round_uid=ep['round_uid'], video_ms=frame['video_ms'], player_uid=uid,
                    group_id=ep['group_id'], position=resolved['position'] if resolved else frame['position'], region=frame['region'],
                    uncertainty=frame['uncertainty'], group_evidence_ids=frame['evidence_ids'],
                    position_status='observed' if resolved else 'group_shared',
                    estimated=frame.get('estimated', False), evidence_ids=frame['evidence_ids'],
                    membership_status='machine_corroborated' if uid in ep['confirmed_member_uids'] else 'candidate',
                    human_confirmed=False, identity_uniqueness_proven=False))
            # Graph capacity only for membership supported independently on BOTH
            # boundaries. Keep candidate-only episodes out of hard constraints.
            if set(frame['member_uids']) <= set(ep['confirmed_member_uids']) and not frame.get('estimated'):
                candidates.append(dict(candidate_id=f'{ep["group_id"]}:{frame["video_ms"]:g}',
                    round_uid=ep['round_uid'], video_ms=frame['video_ms'], position=frame['position'],
                    track_id=ep['group_id']+':'+'|'.join(frame['member_uids']),
                    group_id=ep['group_id'], member_uids=frame['member_uids'],
                    group_evidence_ids=frame['evidence_ids'], usable_for_position=True,
                    provenance=dict(method='fresh_entry_exit_overlap_episode', human_confirmed=False,
                                    identity_uncertainty='unresolved_within_group')))
    return dict(schema_version='trajectory-occlusion-groups-1', episodes=episodes, frame_hints=hints,
                tracking_candidates=candidates, accuracy_accepted=False, labels_changed=False,
                policy=dict(avatar_diameter_px=diameter, max_gap_ms=max_gap_ms,
                            merge_persistence_ms=merge_persistence_ms, context_ms=context_ms,
                            duplicate_center_px=duplicate_center_px,
                            identity_policy=identity_policy))
