"""Recover short overlap-conflict gaps between fixed same-player observations.

Run after overlap constraints and visual refinements. Only unsupported shared
intervals containing an explicit constraint conflict can change. No map/navmesh
feasibility, identity resolution or calibrated uncertainty is claimed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

POLICY = dict(max_gap_ms=2000., max_native_step_ms=300., fallback_speed_plot_s=18.,
              uncertainty_margin_plot=.65)
CONFLICT = 'constraint_conflict_original_retained'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def point(p):
    return isinstance(p, (list, tuple)) and len(p) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 100 for v in p)


def valid(frame, state):
    flags = {**frame, **frame.get('validity', {})}
    return (all(flags.get(k) is True for k in ('view_valid', 'layout_valid', 'registration_valid'))
            and not flags.get('cut') and state.get('life_state') in ('alive', 'unknown')
            and point(state.get('position')))


def scope(frame, state):
    return (frame['round_uid'], state['player_uid'], state.get('life_segment_id'),
            state.get('life_state'), state.get('conditional_alive'))


def anchor(frame, state):
    return (valid(frame, state) and state.get('position_source') == 'observed'
            and state.get('identity_status') == 'assigned' and bool(state.get('observation_ids')))


def conflict(state):
    return (state.get('position_source') == 'group_shared' and not protected(state)
            and state.get('provenance', {}).get('occlusion_anchor', {}).get('status') == CONFLICT)


def protected(state):
    p = state.get('provenance', {})
    return (p.get('human_confirmed') is True or 'cotracker_refinement' in p
            or p.get('method') in ('visually_corroborated_cotracker', 'frozen_visual_second_order_selection'))


def uncertainty(a, b, left_ms, right_ms, pts, speed):
    # Intersection of axis-aligned reachability envelopes. Conservative boxes,
    # not a calibrated likelihood and not a guarantee of a walkable route.
    ra = speed*(pts-left_ms)/1000+POLICY['uncertainty_margin_plot']
    rb = speed*(right_ms-pts)/1000+POLICY['uncertainty_margin_plot']
    low = [max(0., a[i]-ra, b[i]-rb) for i in (0, 1)]
    high = [min(100., a[i]+ra, b[i]+rb) for i in (0, 1)]
    if any(l > h for l, h in zip(low, high)):
        raise ValueError('Accepted interpolation has empty uncertainty envelope')
    return dict(regions=[[[low[0], low[1]], [high[0], low[1]],
                          [high[0], high[1]], [low[0], high[1]]]],
                basis='short_conflict_interpolation_reachability_boxes_uncalibrated',
                confidence=None, calibration_id=None, radius_percent=None)


def recover(document):
    frames = document['frames']
    if not frames:
        raise ValueError('Native frames required')
    if any(b['video_ms'] <= a['video_ms'] for a, b in zip(frames, frames[1:])):
        raise ValueError('Strictly increasing native PTS required')
    uids = [p['player_uid'] for p in document['roster']]
    if len(uids) != len(set(uids)):
        raise ValueError('Unique roster UIDs required')
    states = []
    for frame in frames:
        row = {p['player_uid']: p for p in frame['players']}
        if len(row) != len(frame['players']) or set(row) != set(uids):
            raise ValueError('Identical unique player slots required')
        states.append(row)
    result = copy.deepcopy(document)
    output = [{p['player_uid']: p for p in f['players']} for f in result['frames']]
    cfg = document.get('provenance', {}).get('gap_parameters', {})
    speed = cfg.get('max_speed_percent_s', POLICY['fallback_speed_plot_s'])
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('Positive finite configured speed required')
    max_gap = min(POLICY['max_gap_ms'], cfg.get('max_interpolation_ms', POLICY['max_gap_ms']))
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError('Positive interpolation horizon required')
    counts = Counter(input_conflict_cells=sum(conflict(s) for row in states for s in row.values()))
    cases = []
    for uid in uids:
        anchors = [i for i, frame in enumerate(frames) if anchor(frame, states[i][uid])]
        for left, right in zip(anchors, anchors[1:]):
            middle = list(range(left+1, right))
            failures = [i for i in middle if conflict(states[i][uid])]
            if not failures:
                continue
            counts['candidate_intervals'] += 1
            start, end = frames[left]['video_ms'], frames[right]['video_ms']
            a, b = states[left][uid], states[right][uid]
            reason = None
            if end-start > max_gap:
                reason = 'long_gap'
            elif any(not valid(frames[i], states[i][uid]) or scope(frames[i], states[i][uid]) != scope(frames[left], a)
                     for i in range(left, right+1)):
                reason = 'invalid_or_changed_scope'
            elif any(frames[i+1]['video_ms']-frames[i]['video_ms'] > POLICY['max_native_step_ms'] for i in range(left, right)):
                reason = 'native_timeline_gap'
            elif any(states[i][uid].get('position_source') != 'group_shared' or protected(states[i][uid]) for i in middle):
                reason = 'supported_or_protected_interior'
            elif len({states[i][uid].get('group_id') for i in middle}) != 1 or not states[middle[0]][uid].get('group_id'):
                reason = 'changed_or_missing_group'
            elif any(states[i][uid].get('identity_candidates') and uid not in states[i][uid]['identity_candidates'] for i in middle):
                reason = 'incompatible_identity_candidates'
            elif set(a['observation_ids']) & set(b['observation_ids']):
                reason = 'reused_anchor_evidence'
            elif any(any(set(states[i][uid]['observation_ids']) & set(s.get('observation_ids', []))
                         for other, s in states[i].items() if other != uid) for i in (left, right)):
                reason = 'anchor_evidence_collision'
            elif math.dist(a['position'], b['position']) > speed*(end-start)/1000:
                reason = 'endpoint_speed_conflict'
            if reason:
                counts['rejected_'+reason] += 1
                continue
            counts['repaired_intervals'] += 1
            counts['repaired_conflict_cells'] += len(failures)
            record = dict(player_uid=uid, round_uid=frames[left]['round_uid'],
                          start_video_ms=start, end_video_ms=end, changed_cells=len(middle),
                          conflict_cells=len(failures), anchor_positions=[a['position'], b['position']],
                          anchor_observation_ids=[a['observation_ids'], b['observation_ids']],
                          group_id=states[middle[0]][uid]['group_id'])
            cases.append(record)
            for i in middle:
                old, new = states[i][uid], output[i][uid]
                pts = frames[i]['video_ms']
                fraction = (pts-start)/(end-start)
                position = [a['position'][j]+fraction*(b['position'][j]-a['position'][j]) for j in (0, 1)]
                new.update(position=position, position_source='interpolated',
                           uncertainty=uncertainty(a['position'], b['position'], start, end, pts, speed),
                           revision=old.get('revision', 1)+1)
                p = new.setdefault('provenance', {})
                p['conflict_gap_recovery'] = dict(method='linear_verified_observation_gap_after_overlap_conflict',
                    anchor_pts_ms=[start, end], anchor_positions=[a['position'], b['position']],
                    anchor_observation_ids=[a['observation_ids'], b['observation_ids']],
                    interval_conflict_count=len(failures), before_position=old['position'],
                    before_source=old['position_source'], before_uncertainty=old.get('uncertainty'),
                    before_method=old.get('provenance', {}).get('method'),
                    before_anchor_status=old.get('provenance', {}).get('occlusion_anchor', {}).get('status'),
                    identity_proven=False, hidden_pixel_position_recovered=False,
                    map_feasibility_checked=False, confidence_calibrated=False)
                p['method'] = 'short_conflict_gap_interpolation'
                if 'occlusion_anchor' in p:
                    p['occlusion_anchor'].update(applied=False, status='superseded_by_short_gap_interpolation')
                counts['interpolated_cells'] += 1
    counts['remaining_conflict_cells'] = counts['input_conflict_cells']-counts['repaired_conflict_cells']
    audit = dict(policy=POLICY, effective_max_gap_ms=max_gap, effective_speed_plot_s=speed,
                 counts=dict(counts), intervals=cases,
                 map_feasibility_checked=False, identity_and_life_preserved=True)
    result.setdefault('provenance', {})['conflict_gap_recovery'] = dict(
        policy=POLICY, effective_max_gap_ms=max_gap, effective_speed_plot_s=speed, counts=dict(counts))
    return result, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    inputs = sorted(args.input_root.rglob('display-reconstruction.json'))
    if not inputs:
        raise ValueError('No input reconstruction files')
    hashes = {str(p.resolve()): digest(p) for p in [*inputs, Path(__file__)]}
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(inputs_sha256=hashes, policy=POLICY, outputs_sha256={}, rounds=[],
                   references_read=False, rib_used_for_repair=False)
    (args.output/'input-freeze.json').write_text(json.dumps(hashes, indent=2))
    for path in inputs:
        doc = json.loads(path.read_text(encoding='utf-8'))
        result, audit = recover(doc)
        dest = args.output/'candidate'/path.relative_to(args.input_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
        ap = dest.with_name('conflict-recovery-audit.json')
        ap.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        for file in (dest, ap):
            receipt['outputs_sha256'][str(file.relative_to(args.output))] = digest(file)
        info = dict(round_uid=doc['frames'][0]['round_uid'], **audit['counts'])
        receipt['rounds'].append(info)
        print(json.dumps(info), flush=True)
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError('Input/module drift: '+path)
    (args.output/'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
