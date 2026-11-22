"""Offline, round-local completion of named HUD color mappings.

Cached intervals are evidence once, at their original start PTS. A paired anchor
needs two verified named slots per team. Conflicts quarantine the whole segment;
invalid views and explicit cuts prohibit propagation. No avatar predictions or
reference labels are inputs to this module.
"""
from __future__ import annotations

import copy
from .trajectory_repeated_hud import repeated_mapping


def build_round_mapping(observations, details, roster, *, min_slots=2):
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
    for index, segment in enumerate(segments):
        start, end = segment[0]['video_ms'], segment[-1]['video_ms']
        claims = {c: set() for c in ('red', 'teal')}
        anchors = {c: {} for c in claims}
        for obs in segment:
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
        intervals.append(dict(segment_id=index, round_uid=rid, start_ms=start, end_ms=end,
            status='resolved' if usable else 'conflicting_named_hud' if conflict else 'insufficient_paired_named_hud',
            claims={c: sorted(v) for c, v in claims.items()},
            distinct_anchor_counts={c: len(v) for c, v in anchors.items()}, mapping=mapping))
        if index and not usable and not conflict:
            mirrors = repeated_mapping(segment, details, roster, intervals[-2], claims, min_slots)
            if mirrors:
                intervals[-1]['mirror_mapping'] = mirrors
    return dict(version='round-team-mapping-1', round_uid=rid, min_slots=min_slots,
                intervals=intervals, reference_labels_read=False, human_initialization=False)


def mapped_detail(obs, detail, report):
    result = copy.deepcopy(detail)
    result.pop('mirror_mapping', None)
    if obs.get('view_valid') is not True or obs['round_uid'] != report['round_uid']:
        result['team_bindings'] = {}
        return result
    interval = next((i for i in report['intervals']
        if i['start_ms'] <= obs['video_ms'] <= i['end_ms']), None)
    if interval and interval['status'] == 'resolved':
        result['team_bindings'] = copy.deepcopy(interval['mapping'])
    elif not interval or interval['status'] == 'conflicting_named_hud':
        result['team_bindings'] = {}
    else:
        result['team_bindings'] = {c: v for c, v in result.get('team_bindings', {}).items()
            if isinstance(v.get('start_ms'), (int, float))
            and interval['start_ms'] <= v['start_ms'] <= obs['video_ms']}
        if interval.get('mirror_mapping'):
            result['mirror_mapping'] = copy.deepcopy(interval['mirror_mapping'])
    return result
