"""Evidence-constrained whole-round association; scores never establish identity.

All times are raw action milliseconds. RIB events are retrieval cues, not effect
boundaries. Persistent deployments remain eligible until positive contradiction.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import numpy as np

from .alignment import map_time, segments_from
from .store import digest

VERSION = 'utility-temporal-2'


@dataclass(frozen=True)
class AbilityRule:
    category: str
    agent: str
    persistent: bool = False
    repeatable: bool = False
    components: int | None = 1
    rib_semantics: str = 'cast_or_deployment_unverified'
    # These are retrieval allowances, never measured cast-to-effect delays.
    delay_min_ms: float = -2000
    delay_max_ms: float = 10000
    active_appearance_validated: bool = False


RULES = {
    'dark-cover': AbilityRule('smoke', 'omen'),
    'poison-cloud': AbilityRule('smoke', 'viper', True, True),
    'toxic-screen': AbilityRule('wall', 'viper', True, True),
    'cyber-cage': AbilityRule('smoke', 'cypher', True),
    'cove': AbilityRule('smoke', 'harbor'),
    'high-tide': AbilityRule('wall', 'harbor', components=None),
    'blaze': AbilityRule('wall', 'phoenix', components=None),
    'fast-lane': AbilityRule('wall', 'neon', components=2),
}


def rule_manifest():
    return {'version': VERSION, 'rules': {k: asdict(v) for k, v in RULES.items()},
            'charges': 'Sparse cast-linked changes only; absence is unknown, never zero',
            'duration_priors': 'Not used to create an activation interval',
            'delay_calibration': {'status': 'insufficient_qualified_references', 'samples': 0},
            'active_appearance': 'Requires independent calibration or explicit manual boundaries'}


def inverse_time(segments, at):
    for s in segments:
        if s.kind == 'live' and s.action_start_ms <= at <= s.action_end_ms:
            return s.video_start_ms + (at-s.action_start_ms)/(s.action_end_ms-s.action_start_ms)*(s.video_end_ms-s.video_start_ms)
    return None


def retrieval_windows(casts, segments):
    """Every RIB record has a request, including records outside usable footage."""
    output = []
    for c in casts:
        rule = RULES.get(c['ability_id'])
        rows = []
        if rule:
            for i, s in enumerate(segments):
                if s.kind != 'live':
                    continue
                # Persistent retrieval uses live footage, without extrapolating a
                # pre-video deployment into a fictional video timestamp.
                a, b = (s.action_start_ms, s.action_end_ms) if rule.persistent else (
                    max(s.action_start_ms, c['action_ms']+rule.delay_min_ms-s.error_ms),
                    min(s.action_end_ms, c['action_ms']+rule.delay_max_ms+s.error_ms))
                if a < b:
                    rows.append({'segment_id': i, 'start_ms': inverse_time([s], a),
                                 'end_ms': inverse_time([s], b), 'alignment_error_ms': s.error_ms})
        output.append({'cast_id': c['id'], 'ability_id': c['ability_id'],
                       'raw_action_ms': c['action_ms'], 'windows': rows,
                       'deployment_video_ms': inverse_time(segments, c['action_ms']),
                       'fallback': 'scan_all_live_segments',
                       'status': 'scheduled' if rows else 'outside_calibrated_video'})
    return output


def _center(u):
    g = u['geometry_frames'][0]['geometry']
    return np.array(g['center'] if g['kind'] == 'circle' else np.mean(g['points'], axis=0), float)


def _overlap(a, b):
    return any(max(x['start_ms'], y['start_ms']) < min(x['end_ms'], y['end_ms'])
               for x in a.get('observed_intervals', []) for y in b.get('observed_intervals', []))


def candidate_graph(items, ctx, appearances, calibration, alignment_error_ms):
    players = {p['player_id']: p for p in ctx['players']}
    colour_team = {v: k for k, v in calibration.get('team_to_colour', {}).items()}
    graph = {}; updates = {}
    for u in items:
        if not u.get('geometry_frames'):
            continue
        app = appearances.get(u['id'], {})
        team = colour_team.get(app.get('colour'))
        onset = next((e for e in u.get('lifecycle_events', []) if e['kind'] == 'first_seen'), None)
        first = min(g['action_ms'] for g in u['geometry_frames'])
        window = onset['window'] if onset else {'earliest_ms': None, 'latest_ms': first+alignment_error_ms}
        # A left-censored observation cannot establish a short cast-to-onset delay.
        lower, upper = window.get('earliest_ms'), window.get('latest_ms')
        compatible = set(u.get('compatible_ability_ids') or [k for k, r in RULES.items() if r.category == u['category']])
        candidates = []
        for c in ctx['casts']:
            if c['category'] != u['category']:
                continue
            rule = RULES.get(c['ability_id'])
            reason = 'Compatible appearance, team and uncertainty interval'
            rejection = None
            if not rule or c['ability_id'] not in compatible:
                rejection = 'Ability appearance incompatible'
            elif players[c['player_id']].get('agent') not in (None, rule.agent):
                rejection = 'RIB ability and locked agent conflict'
            elif team and players[c['player_id']]['team'] != team:
                rejection = 'Calibrated team colour conflicts'
            elif upper is not None and c['action_ms'] > upper-rule.delay_min_ms:
                rejection = 'Cast is later than the observation uncertainty permits'
            elif lower is not None and not rule.persistent and c['action_ms'] < lower-rule.delay_max_ms:
                rejection = 'Continuously observed onset lies outside broad retrieval delay'
            if rule and rule.persistent and not rejection:
                reason = 'Persistent deployment retained; age and sparse charges do not exclude it'
            candidates.append({'cast_id': c['id'], 'player_id': c['player_id'], 'ability_id': c['ability_id'],
                'retained': rejection is None, 'rejection_reason': rejection, 'reason': rejection or reason,
                'time_delta_window': {'earliest_ms': None if lower is None else lower-c['action_ms'],
                                      'latest_ms': None if upper is None else upper-c['action_ms']}})
        # Expanded round retrieval after an empty near search is explicit. Do not
        # reinstate positive team/appearance/causality contradictions.
        if not any(c['retained'] for c in candidates):
            for c in candidates:
                if c['rejection_reason'] == 'Continuously observed onset lies outside broad retrieval delay':
                    c.update(retained=True, rejection_reason=None, reason='Expanded to live round after empty initial retrieval')
        graph[u['id']] = candidates

    # Known deployment locations can exclude incompatible candidates, but only
    # locations supported by explicit reviewed deployment evidence, not caster pos.
    established = [(u, c) for u in items for c in graph.get(u['id'], [])
                   if c['retained'] and (u.get('attribution') or {}).get('status') == 'reviewed'
                   and u.get('cast_id') == c['cast_id']
                   and any(e['kind'] == 'deployed' and e['quality']['method'] == 'manual' for e in u.get('lifecycle_events', []))]
    for u in items:
        for c in graph.get(u['id'], []):
            if not c['retained'] or u['category'] != 'smoke':
                continue
            for known, kc in established:
                if known['id'] != u['id'] and c['cast_id'] == kc['cast_id'] and np.linalg.norm(_center(u)-_center(known)) > 2:
                    c.update(retained=False, rejection_reason='Reviewed deployment is at a different destination',
                             reason='Reviewed deployment is at a different destination')

    for u in items:
        if u['id'] not in graph:
            continue
        app = appearances.get(u['id'], {}); candidates = graph[u['id']]
        retained = [c for c in candidates if c['retained']]
        owners = {c['player_id'] for c in retained}; abilities = {c['ability_id'] for c in retained}
        supported = bool(app.get('accepted')) and colour_team.get(app.get('colour')) is not None
        status = 'inferred' if supported and len(owners) == 1 else 'ambiguous' if app.get('accepted') and len(owners) > 1 else 'unknown'
        pid = next(iter(owners)) if status == 'inferred' else None
        ability = next(iter(abilities)) if pid and len(abilities) == 1 else None
        cid = retained[0]['cast_id'] if pid and len(retained) == 1 else None
        # Instance grouping comes from geometry tracks; sharing an owner alone is
        # never sufficient to merge smoke destinations.
        group = u['id']
        if cid and u['category'] == 'wall':
            group = 'cast-'+cid
        reason = ('All remaining evidence-compatible casts identify one player' if pid else
                  'Several players remain compatible' if status == 'ambiguous' else 'Native appearance or calibrated colour is insufficient')
        updates[u['id']] = {'player_id': pid, 'ability_id': ability, 'cast_id': cid,
            'attribution': {'status': status, 'method': 'rule', 'group_id': group,
                'candidates': candidates, 'evidence': app.get('evidence', u['evidence']), 'reason': reason,
                'features': {**app, 'scores_are_accuracy': False, 'alignment_error_ms': alignment_error_ms,
                             'whole_round_graph': True}}}

    # Enforce mutually exclusive destinations across the complete round, not a
    # greedy nearest-event assignment. Keep the player if all casts share them,
    # but clear a conflicting exact cast. No arbitrary winner is selected.
    visual = [u for u in items if u['id'] in updates and u['category'] == 'smoke']
    for i, a in enumerate(visual):
        for b in visual[i+1:]:
            pa, pb = updates[a['id']], updates[b['id']]
            if (pa['cast_id'] and pa['cast_id'] == pb['cast_id'] and _overlap(a, b)
                    and np.linalg.norm(_center(a)-_center(b)) > 2):
                for p in (pa, pb):
                    p.update(player_id=None, ability_id=None, cast_id=None)
                    p['attribution'].update(status='ambiguous', reason='One cast has mutually exclusive simultaneous destinations')
    # One persistent straight Toxic Screen cannot explain off-line HUD strokes.
    walls={}
    for u in items:
        p=updates.get(u['id'],{})
        if p.get('cast_id') and p.get('ability_id')=='toxic-screen':walls.setdefault(p['cast_id'],[]).append(u)
    for rows in walls.values():
        lines=[]
        for u in rows:
            pts=np.array(u['geometry_frames'][0]['geometry']['points'],float);d=pts[-1]-pts[0];length=np.linalg.norm(d)
            if length>0:lines.append((u,pts,d/length,length))
        def collinear(a,b):
            _,pa,da,_=a;_,pb,db,_=b
            return abs(float(da@db))>=.985 and np.max(np.abs((pb-pa[0])@np.array([-da[1],da[0]])))<=1.5
        if not lines:continue
        best=max(lines,key=lambda a:sum(b[3] for b in lines if collinear(a,b)))
        for line in lines:
            if collinear(best,line):continue
            p=updates[line[0]['id']];p.update(player_id=None,ability_id=None,cast_id=None)
            p['attribution'].update(status='ambiguous',group_id=line[0]['id'],reason='Off-line component conflicts with persistent Toxic Screen')
    # Same confirmed cast and same smoke destination are one instance across
    # observation gaps. Geometry validity and possible-active gaps remain separate.
    grouped=[]
    for u in visual:
        p=updates[u['id']]
        if not p.get('cast_id'):continue
        near=next((g for g in grouped if g['cast_id']==p['cast_id'] and np.linalg.norm(g['center']-_center(u))<=1.3),None)
        if near is None:
            near={'cast_id':p['cast_id'],'center':_center(u),'ids':[]};grouped.append(near)
        near['ids'].append(u['id'])
    for group in grouped:
        group_id='cast-'+group['cast_id']+'-site-'+digest(sorted(group['ids']))[:12]
        for uid in group['ids']:updates[uid]['attribution']['group_id']=group_id
    return updates


def remap_ultimates(rows, old_alignment, new_alignment):
    """Re-map existing numeric observations via source PTS; never rerun OCR.

    Split at excluded segments and retain IDs on the first surviving component.
    The source first PTS and old affine map recover end PTS without inventing a
    new point observation. Manual records are applied by the store afterwards.
    """
    old = segments_from(old_alignment); new = segments_from(new_alignment); output = []
    for row in rows:
        va = inverse_time(old, row['start_ms']); vb = inverse_time(old, row['end_ms'])
        if va is None or vb is None:
            continue
        count = 0
        for s in new:
            a, b = max(va, s.video_start_ms), min(vb, s.video_end_ms)
            if s.kind != 'live' or a >= b:
                continue
            r = copy.deepcopy(row)
            scale = (s.action_end_ms-s.action_start_ms)/(s.video_end_ms-s.video_start_ms)
            r.update(start_ms=s.action_start_ms+(a-s.video_start_ms)*scale,
                     end_ms=s.action_start_ms+(b-s.video_start_ms)*scale)
            if count:
                r['id'] = row['id'][:105]+'-segment-'+digest([s.video_start_ms, s.video_end_ms])[:12]
            if r.get('use_window'):
                u = r['use_window'];ua = inverse_time(old, u['start_ms']);ub = inverse_time(old, u['end_ms'])
                ma = map_time(new, ua) if ua is not None else None
                mb = map_time(new, ub) if ub is not None else None
                r['use_window'] = {'start_ms': ma[0], 'end_ms': mb[0]} if ma and mb and mb[0] > ma[0] else None
            r['quality']['time_error_ms'] = s.error_ms+200+row['evidence'][0]['frame_ms']
            if r['quality']['status'] == 'confirmed' and r['quality']['time_error_ms'] > 100:
                r['quality']['status'] = 'candidate'
            output.append(r); count += 1
    return output
