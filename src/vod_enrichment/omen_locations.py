"""Position-first Omen overview. Pure identity resolution precedes timing."""
from __future__ import annotations

import math
from collections import Counter

from . import store, omen_instances as legacy, omen_cast_tracks, omen_colours
from .attribution_features import inverse_points

VERSION = 'omen-locations-1'


def forced_assignments(options):
    """Keep only edges present in every maximum one-to-one matching.

    No distance, speed or timing prior breaks ownership ties.
    """
    def matching(excluded=None):
        owned={}
        def visit(position,seen):
            for cast in options[position]:
                if (position,cast)==excluded or cast in seen: continue
                seen.add(cast)
                if cast not in owned or visit(owned[cast],seen):
                    owned[cast]=position
                    return True
            return False
        for position in options: visit(position,set())
        return {position:cast for cast,position in owned.items()}
    best=matching()
    return {position:cast for position,cast in best.items()
            if len(matching((position,cast)))<len(best)}


def derive(payload, config, artifact, model=None, calibration=None):
    result = {'version': VERSION, 'generation': payload.get('generation'),
        'revision': payload.get('revision', 0), 'coordinate_space': 'plot_percent',
        'track_artifact_status': artifact.get('status', 'not_processed'), 'rows': []}
    if not config.get('minimap'):
        return result
    casts = {c['id']: c for c in payload.get('casts', [])}
    players = {p['player_id']: p for p in payload.get('players', [])}
    palette = (calibration or {}).get('team_to_colour', {}) if (calibration or {}).get('status') == 'calibrated' else {}
    points = legacy.observations(payload, config)
    records = {p['id']: p for p in payload.get('smoke_position_candidates', [])}
    inputs = []
    blocked = {p['id'] for p in records.values() if p.get('quality', {}).get('method') == 'manual'
               and p.get('quality', {}).get('status') == 'unknown'}
    for p in points:
        rec = records.get(p['id'], {})
        if not (p['body'] or p['marker'] or p['manual']):
            continue
        samples = rec.get('samples') or p['evidence']
        times = [s['video_ms'] for s in samples if s.get('video_ms') is not None]
        if not times:
            continue
        ids = set([p['id'], *p['legacy_ids']])
        if ids & blocked:
            continue
        supported = p['association'] == 'reviewed' or (p['association'] == 'inferred' and not p['manual'])
        inputs.append(dict(id=p['id'], aliases=ids, point=p['point'], native=p['native'],
            span=[min(times), max(times)], evidence=p['evidence'],
            basis='manual' if p['manual'] else 'smoke_body' if p['body'] else 'terminal_marker',
            manual=p['manual'], reviewed=p['association']=='reviewed',
            candidates=set(p['casts']), supported=set(p['casts']) if supported else set(),
            colour=None, track=False, arrival=None, score=p['quality']))
    if artifact.get('status') == 'available':
        for t in artifact.get('tracks', []):
            if not t.get('center_plot_percent') or not (t.get('stop') or t.get('body_confirmation')):
                continue
            # A plateau before a later interruption still supplies a position;
            # a branch cannot supply identity across that interruption.
            arrival = t.get('arrival_observation')
            if not arrival:
                continue
            span = list(arrival['video_window_ms'])
            if t.get('stop'):
                span[1] = t['stop'].get('support_end_ms', span[1])
            inputs.append(dict(id=t['id'], aliases={t['id']}, point=t['center_plot_percent'],
                native=list(inverse_points([t['center_plot_percent']], config['minimap'])[0]),
                span=span, evidence=t['evidence'], basis='terminal_marker', manual=False, reviewed=False,
                candidates={e['cast_id'] for e in t['edges']} or set(t.get('root_cast_ids', [])),
                supported={e['cast_id'] for e in t['edges'] if e['confidence']=='supported'} if not t.get('ambiguous') else set(),
                colour=t['samples'][-1]['colour'] if not t.get('ambiguous') else None,
                track=True, arrival=arrival, score=None))
    # Complete-link grouping avoids a persistent body joining two same-place
    # releases. No duration prior or missing-frame interpolation is used.
    groups = []
    def compatible(a, b):
        if a['aliases'] & b['aliases']:
            return True
        tolerance = 450 if a['track'] != b['track'] else 100
        return (math.dist(a['native'], b['native']) <= 3 and
                max(a['span'][0], b['span'][0]) <= min(a['span'][1], b['span'][1])+tolerance)
    for p in sorted(inputs, key=lambda p: (p['span'][0], p['id'])):
        matches = [g for g in groups if all(compatible(p, q) for q in g)]
        if len(matches) == 1:
            matches[0].append(p)
        else:
            groups.append([p])
    rows = []
    for group in groups:
        primary = min(group, key=lambda p: (not p['manual'], p['track'], p['basis']!='smoke_body', p['id']))
        reviewed = [p for p in group if p['reviewed']]
        supported_sets = [p['supported'] for p in reviewed or group if p['supported']]
        identity = set.intersection(*supported_sets) if supported_sets else set()
        conflict = bool(supported_sets and not identity)
        candidates = set.union(*(p['candidates'] for p in group)) & casts.keys()
        teams = {team for p in group if p['colour'] for team, colour in palette.items() if colour==p['colour']}
        if not reviewed and len(teams) == 1:
            team = next(iter(teams))
            coloured = {cid for cid in candidates if casts[cid]['ability_id']=='dark-cover'
                        and players.get(casts[cid]['player_id'], {}).get('team')==team}
            if identity and coloured and not identity & coloured:
                conflict = True
            identity = identity & coloured if identity and coloured else identity or coloured
        elif len(teams) > 1 and not reviewed:
            conflict = True
        identity &= casts.keys()
        omen_identity = identity and all(casts[c]['ability_id']=='dark-cover' for c in identity)
        owners = {casts[c]['player_id'] for c in identity} if omen_identity and not conflict else set()
        owner = next(iter(owners)) if len(owners)==1 else None
        team_ids = {players.get(pid, {}).get('team') for pid in owners} - {None}
        team = next(iter(team_ids)) if len(team_ids)==1 else next(iter(teams)) if len(teams)==1 and not conflict else None
        if reviewed:
            candidates = set.union(*(p['supported'] for p in reviewed)) & casts.keys()
        aliases = sorted(set.union(*(p['aliases'] for p in group)) - {primary['id']})
        evidence = {store.digest(e): e for p in group for e in p['evidence']}
        row = dict(id=primary['id'], legacy_ids=aliases, center_plot_percent=primary['point'],
            position_basis=primary['basis'], position_quality='manual' if primary['manual'] else 'observed' if primary['basis']=='smoke_body' else 'inferred',
            omen_status='supported' if omen_identity and not conflict else 'possible',
            player_id=owner, team=team, cast_id=None,
            ownership_status='reviewed' if reviewed and owner else 'player' if owner else 'team' if team else 'unknown',
            candidate_cast_ids=sorted(candidates), supported_cast_ids=sorted(identity) if owner else [],
            evidence=sorted(evidence.values(), key=lambda e:e['video_ms']),
            source_video_window_ms=[min(p['span'][0] for p in group), max(p['span'][1] for p in group)],
            arrival_observation=next((p['arrival'] for p in group if p['arrival']), None),
            conflicts=['ownership_evidence_conflict'] if conflict else [], estimate=None)
        if reviewed and any(p['supported'] and not p['supported'] & identity for p in group if not p['reviewed']):
            row['conflicts'].append('automatic_disagrees_with_review')
        if reviewed and teams and team_ids and not teams & team_ids:
            row['conflicts'].append('colour_disagrees_with_review')
        rows.append(row)
    # Only unambiguous, independently supported identities may receive a
    # concrete cast. Competing positions retain their player/team and options.
    reviewed_casts = Counter(r['supported_cast_ids'][0] for r in rows
                            if r['ownership_status']=='reviewed' and len(r['supported_cast_ids'])==1)
    assigned = forced_assignments({r['id']:[cid for cid in r['supported_cast_ids'] if not reviewed_casts[cid]]
        for r in rows if r['ownership_status']!='reviewed' and not r['conflicts']})
    for row in rows:
        supported = row['supported_cast_ids']
        reviewed = row['ownership_status']=='reviewed'
        confirmed = supported[0] if reviewed and len(supported)==1 and reviewed_casts[supported[0]]==1 else assigned.get(row['id'])
        if confirmed:
            row['cast_id']=confirmed
            row['ownership_status']='reviewed' if row['ownership_status']=='reviewed' else 'cast'
    # Timing is strictly a final, optional projection of resolved positions.
    observations = {o['cast_id']:o for o in payload.get('ability_observations', [])}
    for row in rows:
        if not row['cast_id']:
            continue
        cast = casts[row['cast_id']]
        pos = observations.get(cast['id'], {}).get('cast_pos_rib')
        origin = list(legacy.rib_to_plot(pos['x'], pos['y'], payload['geometry']['bounds'], payload['geometry']['map_name'])) if pos else None
        row['estimate'] = legacy.estimate(cast, row['center_plot_percent'], origin, config, model or {})
    result['rows'] = rows
    result['counts'] = {'positions': len(rows), 'player_resolved': sum(bool(r['player_id']) for r in rows),
        'cast_resolved': sum(bool(r['cast_id']) for r in rows), 'unknown_owner': sum(not r['team'] for r in rows)}
    return result


def for_payload(payload, root=store.ROOT):
    config = legacy.read_current(root/'configs'/f"{payload['map_id']}.json")
    if not config or payload['map_id'] not in legacy.MAPS or not payload.get('geometry') or not payload.get('alignment'):
        return derive(payload, {}, {'status':'not_processed'})
    try:
        artifact = omen_cast_tracks.current(payload, config, root)
    except FileNotFoundError:
        artifact = {'status':'source_unavailable', 'tracks':[]}
    try:
        calibration = omen_colours.current(payload,config,root)
    except FileNotFoundError:
        calibration = None
    return derive(payload, config, artifact, legacy.parameters(payload['map_id'], root), calibration)
