"""Pure post-correction assignment of native tracks, with explicit legacy fallback."""
from __future__ import annotations

import copy
import math
import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .attribution_features import inverse_points
from . import omen_instances as legacy

VERSION = 'omen-cast-instances-3'


def selector_digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def initial_rows(payload, config, model, points):
    """Build cast rows and manual constraints without invoking legacy matching."""
    obs={o['cast_id']:o for o in payload.get('ability_observations',[])}
    rows=[]
    for cast in payload.get('casts',[]):
        if cast['ability_id']!='dark-cover':continue
        pos=obs.get(cast['id'],{}).get('cast_pos_rib')
        origin=list(legacy.rib_to_plot(pos['x'],pos['y'],payload['geometry']['bounds'],payload['geometry']['map_name'])) if pos else None
        rows.append(dict(id='omen-'+cast['id'],cast_id=cast['id'],player_id=cast['player_id'],
            player=next((p for p in payload.get('players',[]) if p['player_id']==cast['player_id']),None),
            origin_plot_percent=origin,cast_action_ms=cast['action_ms'],center_plot_percent=None,position_basis=None,
            status='missing_position',confidence='unknown',reason='no_compatible_visual_position',observation_ids=[],
            evidence=[],estimate=None,alternatives=[],association_alternatives=[],revision=payload.get('revision',0)))
    manual=[p for p in points if p['manual']]
    scores=np.full((len(rows),len(manual)+len(rows)),-1.)
    scores[:,len(manual):]=0
    bindings=payload.get('manual_cast_bindings',{})
    for i,r in enumerate(rows):
        for j,p in enumerate(manual):
            binding=bindings.get(p['id'],{})
            # A migration preserves the existing display of a position-only
            # correction, including casts reconstructed by the old matcher.
            # Changed association evidence invalidates it; reviewed ownership
            # always wins, and undo removes the manual point entirely.
            migrated=(p['association']!='reviewed' and isinstance(binding,dict) and
                binding.get('association_digest')==legacy.digest([p['association'],p['casts']]))
            allowed=[binding['cast_id']] if migrated else p['casts']
            if r['cast_id'] not in allowed:continue
            scores[i,j]=(1000000 if p['association']=='reviewed' else 1000)+1/(1+abs(p['start']-r['cast_action_ms']))
    assigned=zip(*linear_sum_assignment(scores,maximize=True)) if rows else []
    for i,j in assigned:
        if j>=len(manual) or scores[i,j]<=0:continue
        r,p=rows[i],manual[j]
        cast=next(c for c in payload['casts'] if c['id']==r['cast_id'])
        timing=legacy.estimate(cast,p['point'],r['origin_plot_percent'],config,model)
        r.update(center_plot_percent=p['point'],position_basis='manual',status='estimated' if timing else 'located',
            confidence='reviewed' if p['association']=='reviewed' else 'low',reason='manual_review' if p['association']=='reviewed' else 'manual_position_only',
            observation_ids=[p['id']],evidence=p['evidence'],estimate=timing)
    return rows


def interval(item):
    samples = item.get('samples', [])
    times = [p['video_ms'] for p in samples]
    return (min(times), max(times)) if times else (0, 0)


def overlap(a, b, tolerance=100):
    return max(a[0], b[0]) <= min(a[1], b[1])+tolerance


def derive(payload, config, model, artifact):
    points = legacy.observations(payload, config) if config.get('minimap') else []
    rows=initial_rows(payload,config,model,points)
    result = {'version': VERSION, 'status':'available' if payload['map_id'] in legacy.MAPS else 'not_processed',
              'coordinate_space':'plot_percent','time_origin':'rib_action_phase_ms','parameters':model,
              'parameter_digest':legacy.digest(model),'generation':payload.get('generation'),
              'revision':payload.get('revision',0),'rows':rows,'research_confirmed':False,
              'selector_digest':selector_digest(), 'association_algorithm': 'cast_anchored_native',
              'track_artifact_status': artifact.get('status', 'not_processed'),
              'track_fingerprint': artifact.get('fingerprint'), 'historical_timing_in_new_assignment': False}
    if not rows:
        result['counts']={};result['basis_counts']={}
        return result
    diagnostics = {r['cast_id']: r for r in artifact.get('casts', [])}
    original_records = {p['id']: p for p in payload.get('smoke_position_candidates', [])}
    def aliases(ids):
        return set(ids) | {alias for pid in ids for alias in original_records.get(pid, {}).get('legacy_ids', [])}
    tracks = artifact.get('tracks', []) if artifact.get('status') == 'available' else []
    cast_lookup = {c['id']: c for c in payload['casts']}
    candidates = []
    body_rejected={}
    for t in tracks:
        if (t.get('center_plot_percent') is None or
                t.get('end_reason') in ('not_live', 'ambiguous_branch')):
            continue
        candidates.append({'id': t['id'], 'point': t['center_plot_percent'],
            'native': inverse_points([t['center_plot_percent']], config['minimap'])[0].tolist(),
            'span': interval(t), 'evidence': t['evidence'], 'observation_ids': [t['id']],
            'track_ids': [t['id']], 'arrival': t.get('arrival_observation'),
            'edges': {e['cast_id']: e for e in t['edges']}, 'kind': 'track'})
    for p in points:
        if not p['body'] or not p['onset'] or p['manual']:
            continue
        record = original_records.get(p['id'])
        if not record:
            continue
        edges = {}
        for cast in payload['casts']:
            if cast['ability_id'] != 'dark-cover':
                continue
            if p['association']=='reviewed' and cast['id'] not in p['casts']:
                continue
            if cast['action_ms']-p['error'] <= p['start'] <= cast['action_ms']+4000+p['error']:
                other=[c for c in payload['casts'] if c['ability_id']!='dark-cover' and
                    c['ability_id'] in record.get('compatible_ability_ids',[]) and
                    c['action_ms']-p['error']<=p['start']<=c['action_ms']+4000+p['error']]
                if other and p['association']!='reviewed':
                    body_rejected.setdefault(cast['id'],[]).append({'center_plot_percent':p['point'],
                        'observation_ids':[p['id']],'confidence':'low','reason':'other_ability_competition',
                        'reserved_by_other_cast':False,'competing_cast_ids':[c['id'] for c in other]})
                    continue
                edges[cast['id']] = {'basis': 'body_fallback', 'confidence': 'low',
                    'score': 1/(1+abs(p['start']-cast['action_ms'])/1000)}
        boundary = record.get('appearance', {}).get('video_window_ms', {})
        appearance_span = (boundary['earliest_ms'], boundary['latest_ms']) if isinstance(boundary,dict) and 'earliest_ms' in boundary else (interval(record)[0], interval(record)[0])
        candidates.append({'id': p['id'], 'point': p['point'], 'native': p['native'],
            'span': appearance_span, 'evidence': p['evidence'], 'observation_ids': [p['id']],
            'track_ids': [], 'arrival': None, 'edges': edges, 'kind': 'body'})
    candidates.sort(key=lambda p: p['id'])
    # Resource components stop overlapping fragments/observations of one
    # release from becoming multiple assignments under different identifiers.
    parents = list(range(len(candidates)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i
    for i, a in enumerate(candidates):
        for j, b in enumerate(candidates[:i]):
            tolerance = 2500 if a['kind'] != b['kind'] else 100
            if math.dist(a['native'], b['native']) <= 3 and overlap(a['span'], b['span'], tolerance):
                left = [c for k,c in enumerate(candidates) if find(k)==find(i) and c['kind']=='track']
                right = [c for k,c in enumerate(candidates) if find(k)==find(j) and c['kind']=='track']
                if any(not overlap(c['span'],d['span']) for c in left for d in right):
                    continue  # a persistent body must not bridge independent same-place recasts
                parents[find(i)] = find(j)
    groups = {}
    for i, c in enumerate(candidates):
        groups.setdefault(find(i), []).append(c)
    resources = [groups[k] for k in sorted(groups)]
    # Reviewed ownership is a hard constraint even when no manual coordinate
    # was supplied. It applies to the release resource, not just its old ID.
    for group in resources:
        reviewed = [p for p in points if p['association']=='reviewed' and any(
            aliases([p['id']]).intersection(aliases(c['observation_ids'])) or
            (p['id'] in original_records and math.dist(p['native'],c['native']) <= 3
             and overlap(interval(original_records[p['id']]),c['span'],2500)) for c in group)]
        for c in group:
            c['edges'] = {cid:e for cid,e in c['edges'].items() if all(cid in p['casts'] for p in reviewed)}
    for row in rows:
        diag = diagnostics.get(row['cast_id'], {})
        row.update(basis='manual' if row['position_basis']=='manual' else None,
                   track_ids=[], arrival_observation=None,
                   diagnostics={'reason_codes': list(diag.get('reasons', [])),
                                'track_count': len(diag.get('track_ids', [])),
                                'artifact_status': artifact.get('status', 'not_processed')})
        if body_rejected.get(row['cast_id']):
            row['alternatives']+=body_rejected[row['cast_id']]
            row['diagnostics']['reason_codes'].append('other_ability_competition')
        if artifact.get('status') != 'available':
            row['diagnostics']['reason_codes'].append('tracks_'+artifact.get('status', 'not_processed'))
    manual = [r for r in rows if r['basis']=='manual' and r['center_plot_percent'] is not None]

    def row_resources(row):
        center = row.get('center_plot_percent')
        if center is None:
            return []
        native = inverse_points([center], config['minimap'])[0]
        ids = aliases(row['observation_ids'])
        spans = []
        for pid in ids:
            rec = original_records.get(pid)
            if rec:
                spans.append(interval(rec))
        if not spans and row.get('evidence'):
            times = [e['video_ms'] for e in row['evidence']]
            spans.append((min(times), max(times)))
        return [j for j, group in enumerate(resources) if any(
            ids.intersection(aliases(c['observation_ids'])) or
            (math.dist(native, c['native']) <= 3 and any(overlap(s, c['span'], 2500) for s in spans))
            for c in group)]

    reserved = {j for row in manual for j in row_resources(row)}
    remaining = sorted((r for r in rows if r not in manual), key=lambda r: r['cast_id'])
    base = (len(rows)+1)*100
    matrix = np.zeros((len(remaining), len(resources)+len(remaining)))
    matrix[:, :len(resources)] = -1
    edges = {}
    def level(e):
        return 1 if e['basis']=='body_fallback' else 3 if e['confidence']=='supported' else 2
    for i, row in enumerate(remaining):
        for j, group in enumerate(resources):
            if j in reserved:
                continue
            options = [(c, c['edges'][row['cast_id']]) for c in group if row['cast_id'] in c['edges']]
            if not options:
                continue
            c, e = sorted(options, key=lambda pair: (-level(pair[1]),-pair[1]['score'],pair[0]['id']))[0]
            edges[i,j] = c,e
            matrix[i,j] = base**level(e) + e['score']/1000000 + (len(resources)-j)*1e-8
    assigned = {int(i):int(j) for i,j in zip(*linear_sum_assignment(matrix, maximize=True)) if (int(i),int(j)) in edges} if remaining else {}
    occupied = reserved | set(assigned.values())
    selected_observations = {pid for row in manual for pid in aliases(row['observation_ids'])}
    for i, row in enumerate(remaining):
        chosen = assigned.get(i)
        options = sorted(((j,*v) for (ci,j),v in edges.items() if ci==i), key=lambda p: (-matrix[i,p[0]],p[1]['id']))
        new_alternatives = [{'center_plot_percent': c['point'], 'observation_ids': c['observation_ids'],
            'reason': e['basis'], 'confidence': e['confidence'], 'reserved_by_other_cast': j in occupied}
            for j,c,e in options if j != chosen]
        if chosen is None and new_alternatives:
            row['alternatives'] = new_alternatives + row['alternatives']
            row['diagnostics']['reason_codes'].append('evidence_occupied')
        if chosen is not None:
            c,e = edges[i,chosen]
            competing = [(remaining[ci],other[1]) for (ci,j),other in edges.items() if j==chosen and ci!=i]
            same_tier = any(level(other) >= level(e) for _,other in competing)
            position_tie = any(level(alt_e) >= level(e) for j,_,alt_e in options if j!=chosen)
            confidence = 'low' if same_tier or position_tie else e['confidence']
            if same_tier or position_tie:
                row['diagnostics']['reason_codes'].append('ambiguous_competition')
            row['diagnostics']['reason_codes']+=e.get('reason_codes',[])
            row['diagnostics']['path_evidence']={k:v for k,v in e.items() if k not in ('cast_id','score')}
            prior = {'center_plot_percent': row['center_plot_percent'], 'observation_ids': row['observation_ids'],
                     'reason': 'legacy_fallback', 'confidence': 'low', 'reserved_by_other_cast': False} if row['center_plot_percent'] else None
            timing = legacy.estimate(cast_lookup[row['cast_id']], c['point'], row['origin_plot_percent'], config, model)
            row.update(center_plot_percent=c['point'], position_basis='smoke_body' if e['basis']=='body_fallback' else 'terminal_marker',
                basis=e['basis'], confidence=confidence, reason=e['basis'], track_ids=c['track_ids'],
                arrival_observation=c['arrival'], observation_ids=c['observation_ids'], evidence=c['evidence'],
                estimate=timing, status='estimated' if timing else 'located',
                alternatives=new_alternatives+([prior] if prior else [])+row['alternatives'],
                association_alternatives=[{'cast_id': r['cast_id'], 'player_id':r['player_id'], 'reason': other['basis']} for r,other in competing])
            selected_observations.update(aliases(c['observation_ids']))
    # Only now consult the legacy assignment, exclusively for unmatched casts.
    unassigned=[r for i,r in enumerate(remaining) if i not in assigned]
    fallback_payload={**payload,'casts':[c for c in payload.get('casts',[]) if c['ability_id']!='dark-cover' or c['id'] in {r['cast_id'] for r in unassigned}]}
    fallbacks={r['cast_id']:r for r in legacy.derive(fallback_payload,config,model)['rows']} if unassigned else {}
    for i,row in enumerate(remaining):
        if i in assigned:
            continue
        old=fallbacks.get(row['cast_id'])
        if old:
            for k in ('center_plot_percent','position_basis','status','confidence','reason','observation_ids','evidence','estimate'):
                row[k]=old[k]
            row['alternatives']+=old['alternatives']
        conflict = bool(selected_observations.intersection(aliases(row['observation_ids'])) or occupied.intersection(row_resources(row)))
        if conflict:
            if row['center_plot_percent']:
                row['alternatives'].insert(0, {'center_plot_percent':row['center_plot_percent'], 'observation_ids':row['observation_ids'],
                    'reason':'legacy_evidence_occupied', 'confidence':'low', 'reserved_by_other_cast':True})
            row.update(center_plot_percent=None, estimate=None, status='missing_position', confidence='unknown',
                       observation_ids=[], evidence=[], position_basis=None, basis=None, reason='evidence_occupied')
            row['diagnostics']['reason_codes'].append('evidence_occupied')
        elif row['center_plot_percent'] is not None:
            row.update(basis='legacy_fallback', confidence='low', reason='legacy_fallback')
            selected_observations.update(aliases(row['observation_ids']))
            occupied.update(row_resources(row))
    result['rows'] = rows
    result['counts'] = dict(Counter(r['status'] for r in rows))
    result['basis_counts'] = dict(Counter(r['basis'] or 'missing' for r in rows))
    return result
