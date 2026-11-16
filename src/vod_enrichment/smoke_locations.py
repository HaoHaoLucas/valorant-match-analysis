"""Pure all-agent presentation: detection, position and identity stay separate."""
from __future__ import annotations

from statistics import median

from src.team_analysis.minimap import rib_to_plot
from .smoke_registry import RULES, VERSION as RULE_VERSION
from .omen_locations import forced_assignments

VERSION = 'smoke-locations-4'
OMEN_POLICY = 'omen-time-unique-or-path-1'
OMEN_LOOKBACK_MS = 30000
OMEN_FORWARD_ALLOWANCE_MS = 2000


def event_coverage(cast, alignment):
    """Coverage at the RIB event, independent of a round's overall result.

    A covered cast does not prove that its later landing is visible. Conversely,
    a previously deployed device may have a matched activation outside its cast
    window; callers retain that match and report this coverage separately.
    """
    if alignment is None:
        return {'status': 'unknown', 'reason': 'alignment_not_supplied'}
    action = cast['action_ms']
    segments = [s for s in alignment if s['action_start_ms'] <= action < s['action_end_ms']]
    live = [s for s in segments if s['kind'] == 'live']
    if live:
        return {'status': 'covered', 'reason': 'cast_in_live_alignment'}
    kinds = sorted({s['kind'] for s in segments})
    return {'status': 'uncovered', 'reason': 'non_live_segment' if kinds else 'outside_aligned_video',
            'segment_kinds': kinds}


def omen_rule_link(position, ids, casts):
    """User-selected OR rule, applied to current offline evidence only.

    A generic circular body retains competing non-Omen candidates. A path must
    already connect this body to a unique cast, not merely be visible nearby.
    """
    if position['quality']['status']=='unknown' or position['quality'].get('method')=='manual':
        return None
    if position['association']['status']=='reviewed':return None
    path_ids=[p for p in position.get('supporting_path_ids',[]) if not p.startswith('deployment-')]
    if (len(ids)==1 and casts[ids[0]]['ability_id']=='dark-cover' and path_ids
            and position['association']['status']=='inferred'):
        return ids[0],'path'
    start=position['samples'][0].get('action_ms')
    if start is None:return None
    # Use the existing 30-second retrieval allowance at first observation.
    # Do not let a long-lived observation admit later casts as its origin.
    error=position['samples'][0].get('alignment_error_ms') or 0
    forward=max(OMEN_FORWARD_ALLOWANCE_MS,error)
    eligible=[cid for cid in ids if casts[cid]['action_ms']<=start+forward
              and (casts[cid]['ability_id']!='dark-cover' or start-OMEN_LOOKBACK_MS<=casts[cid]['action_ms'])]
    if len(eligible)==1 and casts[eligible[0]]['ability_id']=='dark-cover':
        return eligible[0],'time_unique'
    return None


def derive(payload):
    from .smoke_instances import matching_positions
    positions,grouping=matching_positions(payload)
    casts = {c['id']: c for c in payload.get('casts', []) if c['ability_id'] in RULES}
    players = {p['player_id']: p for p in payload.get('players', [])}
    rows, options = [], {}
    for p in positions:
        association = p['association']
        ids = [cid for cid in association['candidate_cast_ids'] if cid in casts
               and casts[cid]['ability_id'] in p['compatible_ability_ids']]
        identities = {(casts[c]['player_id'], casts[c]['ability_id']) for c in ids}
        trusted = association['status'] in {'inferred', 'reviewed'} and p['quality']['status'] != 'unknown'
        identity = next(iter(identities)) if trusted and len(identities) == 1 else (None, None)
        owner = players.get(identity[0], {})
        samples = p['samples']
        row = {'id': p['id'], 'legacy_ids': p.get('legacy_ids', []),
               'center_plot_percent': [median(s['point'][k] for s in samples) for k in (0, 1)],
               'position_basis': p['position_basis'], 'position_quality': p['quality'],
               'player_id': identity[0], 'ability_id': identity[1], 'agent': owner.get('agent'),
               'team': owner.get('team'), 'cast_id': None, 'candidate_cast_ids': ids,
               'ownership_status': 'player' if identity[0] else 'unknown',
               'reason': association['reason'], 'evidence': p['evidence'],
               'source_video_window_ms': [samples[0]['video_ms'], samples[-1]['video_ms']],
               'source': 'yolo', 'cast_pos_rib': None, 'cast_pos_plot_percent': None,
               'supporting_path_ids': p.get('supporting_path_ids', []),
               'conflicts': [c['reason'] for c in payload.get('coverage', {}).get('review_conflicts', [])
                             if c.get('record_id') == p['id']],
               'detection_confidence': p.get('detection_confidence'),
               'association_confidence': p.get('association_confidence'),
               'center_basis': p.get('center_basis'),
               'center_native': p.get('center_native') if p['quality'].get('method')!='manual' else None,
               'center_dispersion_native_px': p.get('center_dispersion_native_px'),
               'candidate_event_group': sorted(ids) if len(ids)>1 else None}
        row['cast_link_status']=p.get('cast_link_status')
        row.update(instance_id=p.get('instance_id'),member_position_ids=p.get('member_position_ids',[p['id']]),
                   observed_frame_count=p.get('observed_frame_count'),
                   possible_same_instance_ids=p.get('possible_same_instance_ids',[]))
        row['conflicts'].extend(c['reason'] for c in grouping.get('conflicts',[]) if isinstance(c,dict)
                                and p['id'] in c.get('member_position_ids',[]))
        if association['status'] == 'reviewed' and len(ids) == 1 and trusted:
            row.update(cast_id=ids[0], ownership_status='reviewed')
        elif trusted and identity[0] and p.get('cast_link_status')!='needs_semantic_review' and grouping['status']!='stale':
            options[p['id']] = ids
        rows.append(row)
    reserved = {r['cast_id'] for r in rows if r['cast_id']}
    # Omen needs either unique timing OR a connected unique path. In particular,
    # coarse alignment, missing colour, and missing paths do not veto time-only
    # uniqueness. Multiple observation fragments may reference the same event.
    source_positions={p['id']:p for p in positions}
    stage=payload.get('coverage',{}).get('yolo_smoke',{})
    for row in rows:
        row['association_basis']='manual' if row['ownership_status']=='reviewed' else None
        if row['cast_id'] or row['conflicts'] or stage.get('status')!='available' or grouping['status']=='stale':continue
        decision=omen_rule_link(source_positions[row['id']],row['candidate_cast_ids'],casts)
        if decision is None or decision[0] in reserved:continue
        cid,basis=decision;cast=casts[cid];owner=players.get(cast['player_id'],{})
        row.update(cast_id=cid,player_id=cast['player_id'],ability_id='dark-cover',
                   agent=owner.get('agent','omen'),team=owner.get('team'),ownership_status='cast',
                   cast_link_status='supported',association_basis=basis,
                   reason='Omen：可见路径对应到唯一施放条目。' if basis=='path' else
                          'Omen：首次观测时间窗口内仅一条兼容施放事件，按时间唯一规则关联。')
        options.pop(row['id'],None)
    # Duplicate visual evidence cannot establish multiple casts. Persistent
    # activations share a cast only with a common positively observed deployment.
    one_to_one = {rid: [c for c in ids if c not in reserved] for rid, ids in options.items()}
    assigned = forced_assignments(one_to_one)
    for row in rows:
        if row['cast_id'] is None and row['id'] in assigned:
            row.update(cast_id=assigned[row['id']], ownership_status='cast')
        if row['cast_id'] is None and len(options.get(row['id'], [])) == 1:
            cid = options[row['id']][0]
            peers = [r for r in rows if options.get(r['id']) == [cid]]
            shared = {p for p in row['supporting_path_ids'] if p.startswith('deployment-')}
            for peer in peers:
                shared.intersection_update(peer['supporting_path_ids'])
            if RULES[casts[cid]['ability_id']].repeatable and shared and cid not in reserved:
                row.update(cast_id=cid, ownership_status='cast')
        if row['cast_id']:
            cast = casts[row['cast_id']]
            row['cast_pos_rib'] = cast.get('cast_pos_rib')
            point = cast.get('cast_pos_rib')
            if point:
                g = payload['geometry']
                row['cast_pos_plot_percent'] = list(rib_to_plot(point['x'], point['y'], g['bounds'], g['map_name']))
    stage = payload.get('coverage', {}).get('yolo_smoke', {'status': 'not_processed'})
    cast_rows = []
    for cast in casts.values():
        coverage = event_coverage(cast, payload.get('alignment'))
        matched = [r['id'] for r in rows if r['cast_id'] == cast['id']]
        candidates = [r['id'] for r in rows if cast['id'] in r['candidate_cast_ids']]
        reason = ('matched' if matched else
                  'positions_stale' if stage['status'] == 'stale' else
                  'not_processed' if stage['status'] != 'available' else
                  'event_video_uncovered' if coverage['status'] == 'uncovered' else
                  'ambiguous' if candidates else
                  'video_coverage_incomplete' if stage.get('processing_coverage',{}).get('status') not in (None,'processed') else 'no_visual_match')
        point=cast.get('cast_pos_rib');g=payload.get('geometry')
        origin=list(rib_to_plot(point['x'],point['y'],g['bounds'],g['map_name'])) if point and g else None
        cast_rows.append({**cast, 'agent': RULES[cast['ability_id']].agent,
                          'cast_pos_plot_percent':origin,
                          'mechanism': RULES[cast['ability_id']].mechanism,
                          'position_ids': matched, 'candidate_position_ids': candidates, 'status': reason,
                          'video_coverage': coverage})
    return {'version': VERSION, 'registry_version': RULE_VERSION, 'attribution_policy_version': OMEN_POLICY,
            'raw_position_count':len(payload.get('smoke_positions',[])), 'instance_count':len(rows),
            'instance_grouping':grouping,
            'omen_time_window': {'lookback_ms':OMEN_LOOKBACK_MS,'forward_allowance_ms':OMEN_FORWARD_ALLOWANCE_MS},
            'generation': payload.get('generation'),
            'revision': payload.get('revision', 0), 'coordinate_space': 'plot_percent',
            'status': stage['status'], 'model_sha256': stage.get('model_sha256'),
            'acceptance': stage.get('acceptance', 'not_evaluated'), 'rows': rows}, cast_rows
