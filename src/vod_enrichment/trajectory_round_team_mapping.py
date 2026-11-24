"""Offline, round-local completion of named HUD color mappings.

Cached intervals are evidence once, at their original start PTS. A paired anchor
needs two verified named slots per team. Conflicts quarantine the whole segment;
invalid views and explicit cuts end a segment. Optional round-local continuity
requires fresh named witnesses after a cut and stops at a replay. No avatar
predictions or reference labels are inputs to this module.
"""
from __future__ import annotations

import copy


def build_round_mapping(observations, details, roster, *, min_slots=2, continue_single_side=False):
    if min_slots < 2:
        raise ValueError('Round propagation requires at least two slots per team')
    rounds = {o['round_uid'] for o in observations}
    if len(rounds) != 1:
        raise ValueError('Mapping must be built separately for each round')
    rid = next(iter(rounds))
    times = [o['video_ms'] for o in observations]
    if times != sorted(set(times)):
        raise ValueError('Unique increasing observation PTS required')
    teams = {p['team_uid'] for p in roster}
    if len(teams) != 2:
        raise ValueError('Exactly two roster teams required')
    segments, current = [], []
    for obs in observations:
        detail = details.get(obs['video_ms'], {})
        layout = detail.get('layout', {})
        blocked = (obs.get('view_valid') is not True or obs.get('cut') is True
                   or obs.get('broadcast_replay') or obs.get('validity', {}).get('broadcast_replay')
                   or layout.get('coordinate_transform_valid') is False
                   or obs.get('registration_valid') is False)
        if blocked:
            if current:
                segments.append(current)
                current = []
            continue
        current.append(obs)
    if current:
        segments.append(current)
    intervals = []
    witnesses = []
    for index, segment in enumerate(segments):
        start, end = segment[0]['video_ms'], segment[-1]['video_ms']
        claims = {c: set() for c in ('red', 'teal')}
        anchors = {c: {} for c in claims}
        for obs in segment:
            if continue_single_side:
                for color, named in details.get(obs['video_ms'], {}).get('named_color_claims', {}).items():
                    if color in claims:
                        claims[color].update(named)
            for color, item in details.get(obs['video_ms'], {}).get('team_bindings', {}).items():
                if color not in claims or not isinstance(item, dict):
                    continue
                ev = item.get('evidence', [])
                if not ev or not all(e.get('identity_verified') is True for e in ev):
                    continue
                uid, pts = item.get('team_uid'), item.get('start_ms')
                if uid not in teams:
                    claims[color].add('outside_roster')
                    continue
                claims[color].add(uid)
                # Never re-date a cache hit, or borrow an anchor across a barrier.
                if pts not in details or not start <= pts <= end:
                    continue
                fresh = details[pts].get('team_bindings', {}).get(color, {})
                if fresh.get('start_ms') != pts or fresh.get('team_uid') != uid:
                    continue
                ev = fresh.get('evidence', [])
                if not ev or not all(e.get('identity_verified') is True for e in ev):
                    continue
                slots = {e.get('slot_index') for e in ev if isinstance(e.get('slot_index'), int)}
                if len(slots) < min_slots:
                    continue
                evidence = [dict(e, video_ms=pts, round_uid=rid,
                    evidence_id=f'hud:{rid}:{pts}:{e["slot_index"]}') for e in ev]
                anchors[color][pts] = dict(item, evidence=evidence)
        conflict = (any(len(v) > 1 for v in claims.values())
                    or bool(claims['red'] & claims['teal']))
        usable = not conflict and all(anchors.values())
        mapping = {}
        if usable:
            for color, values in anchors.items():
                # The earliest sufficient independent source is enough; do not
                # inflate support by serializing hundreds of identical cache hits.
                anchor = values[min(values)]
                mapping[color] = dict(anchor, method='offline_round_named_hud',
                    propagation_scope=dict(round_uid=rid, start_ms=start, end_ms=end),
                    evidence_ids=[e['evidence_id'] for e in anchor['evidence']],
                    assumption='team_color_constant_within_valid_round_segment')
        witnesses.append({c: v[min(v)] for c, v in anchors.items() if v})
        intervals.append(dict(segment_id=index, round_uid=rid, start_ms=start, end_ms=end,
            status='resolved' if usable else 'conflicting_named_hud' if conflict else 'insufficient_paired_named_hud',
            claims={c: sorted(v) for c, v in claims.items()},
            distinct_anchor_counts={c: len(v) for c, v in anchors.items()}, mapping=mapping))
    if continue_single_side:
        _continue_single_side(intervals, witnesses, observations)
    return dict(version='round-team-mapping-1', round_uid=rid, min_slots=min_slots,
                intervals=intervals, reference_labels_read=False, human_initialization=False)


def _continue_single_side(intervals, witnesses, observations):
    """Require a fresh two-slot witness and a previous independent paired interval."""
    if any(s['status'] == 'conflicting_named_hud' for s in intervals):
        return
    paired = [s['mapping'] for s in intervals if s['status'] == 'resolved']
    if len({m['red']['team_uid'] for m in paired}) > 1:
        return
    replays = [o['video_ms'] for o in observations
               if o.get('broadcast_replay') or o.get('validity', {}).get('broadcast_replay')]
    previous = None
    for segment, observed in zip(intervals, witnesses, strict=True):
        if segment['status'] == 'resolved':
            previous = segment
            continue
        if previous is None:
            continue
        if any(previous['end_ms'] < t <= segment['start_ms'] for t in replays):
            previous = None
            continue
        prior = previous['mapping']
        if any(set(claims) - {prior[c]['team_uid']} for c, claims in segment['claims'].items()):
            previous = None
            continue
        if len(observed) != 1:
            continue
        color, anchor = next(iter(observed.items()))
        ids = [e['evidence_id'] for e in anchor['evidence']]
        start = anchor['start_ms']
        segment.update(status='continued_single_side', witnessed_from_ms=start,
                       witness_color=color, previous_paired_segment=previous['segment_id'])
        for c, earlier in prior.items():
            segment['mapping'][c] = dict(earlier, method='single_side_named_hud_continuation',
                continuation_witness=dict(color=color, team_uid=anchor['team_uid'],
                                          video_ms=start, evidence_ids=ids),
                propagation_scope=dict(round_uid=segment['round_uid'], start_ms=start, end_ms=segment['end_ms']),
                assumption='previous_paired_colors_confirmed_by_fresh_named_slots')


def mapped_detail(obs, detail, report):
    result = copy.deepcopy(detail)
    if (obs.get('view_valid') is not True or obs['round_uid'] != report['round_uid']
            or obs.get('broadcast_replay') or obs.get('cut') or obs.get('validity', {}).get('broadcast_replay')):
        result['team_bindings'] = {}
        return result
    interval = next((i for i in report['intervals']
        if i['start_ms'] <= obs['video_ms'] <= i['end_ms']), None)
    if interval and (interval['status'] in ('resolved', 'visual_consensus') or (interval['status'] == 'continued_single_side'
                     and obs['video_ms'] >= interval['witnessed_from_ms'])):
        result['team_bindings'] = copy.deepcopy(interval['mapping'])
    elif not interval or interval['status'] == 'conflicting_named_hud':
        result['team_bindings'] = {}
    else:
        result['team_bindings'] = {c: v for c, v in result.get('team_bindings', {}).items()
            if isinstance(v.get('start_ms'), (int, float))
            and interval['start_ms'] <= v['start_ms'] <= obs['video_ms']}
    return result
