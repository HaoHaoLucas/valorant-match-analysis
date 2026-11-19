"""Conservative, source-preserving selection of existing visual path proposals.

Consumes frozen JSON reconstructions, native-window JSON and visual JSONL patches.
No new coordinates, extrapolation, labels, identities or life states are produced.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import tempfile
from contextlib import contextmanager
from collections import Counter, defaultdict
from pathlib import Path

POLICY = dict(max_step_ms=300., detector_score=.9, detector_margin=.2,
              disagreement_scale=1.5, displacement_scale=.75,
              speed_scale=18., curvature_scale=.35, speed_weight=.05,
              curvature_weight=.35, switch_weight=.03,
              emission=dict(tracked=.9, interpolated=1.1, extrapolated=1.4, group_shared=1.8))
SOURCES = {'observed', 'tracked', 'interpolated', 'extrapolated', 'group_shared'}
VARIANTS = ('fusion', 'detector-only', 'tracker-only', 'no-temporal', 'naive-priority')


def point(p):
    return isinstance(p, (list, tuple)) and len(p) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 100 for v in p)


def key(p):
    return p['round_uid'], p['video_ms'], p['player_uid']


def valid(frame, state):
    flags = {**frame, **frame.get('validity', {})}
    return (state.get('position_source') in SOURCES and point(state.get('position'))
            and state.get('life_state') in {'alive', 'unknown'} and not flags.get('cut')
            and all(flags.get(k) is True for k in ('view_valid', 'layout_valid', 'registration_valid')))


def fixed(state):
    return (state.get('provenance', {}).get('human_confirmed') is True or
            (state.get('position_source') == 'observed' and state.get('identity_status') == 'assigned'
             and bool(state.get('observation_ids'))))


def scope(frame, state):
    return (frame['round_uid'], state['player_uid'], state.get('life_segment_id'),
            state.get('life_state'), state.get('conditional_alive'))


def inside(p, poly):
    if len(poly) < 3 or not all(isinstance(q,(list,tuple)) and len(q)==2 and all(
            isinstance(x,(int,float)) and math.isfinite(x) for x in q) for q in poly):
        return False
    hit = False
    for a, b in zip(poly, poly[1:]+poly[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        cross = dx*(p[1]-a[1])-dy*(p[0]-a[0])
        if abs(cross) <= 1e-7 and min(a[0], b[0])-1e-8 <= p[0] <= max(a[0], b[0])+1e-8 and min(a[1], b[1])-1e-8 <= p[1] <= max(a[1], b[1])+1e-8:
            return True
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < dx*(p[1]-a[1])/dy+a[0]:
            hit = not hit
    return hit


def index_proposals(rows):
    """Reject duplicate cells, and quarantine evidence IDs bound to multiple UIDs.

    Coincident positions alone are not collisions: overlapping players are valid.
    """
    lookup, evidence = {}, defaultdict(set)
    for row in rows:
        k = key(row)
        if k in lookup:
            raise ValueError(f'duplicate proposal cell: {k}')
        if not point(row.get('position')):
            raise ValueError(f'invalid proposal position: {k}')
        lookup[k] = row
        eid = row.get('provenance', {}).get('evidence_id')
        if eid:
            evidence[(k[0], k[1], eid)].add(k[2])
    conflicts = {e for e, uids in evidence.items() if len(uids) > 1}
    return {k: row for k, row in lookup.items() if
            (k[0], k[1], row.get('provenance', {}).get('evidence_id')) not in conflicts}


def accepted(row, state, arm):
    if row is None:
        return False
    p = row.get('provenance', {})
    if arm == 'detector':
        binding = p.get('identity_binding', {})
        if not (binding.get('player_uid') == state['player_uid'] == binding.get('candidate_uid')
                and binding.get('score', 0.) >= POLICY['detector_score']
                and binding.get('margin', 0.) >= POLICY['detector_margin']
                and binding.get('strong_agent') and p.get('evidence_id')):
            return False
    elif not (p.get('method') == 'cotracker_dual_anchor_consensus'
              and p.get('chunk_overlap_consensus') is True
              and p.get('anchor_source') == 'frozen_current_raw_direct'):
        return False
    if state['position_source'] == 'group_shared':
        regions = (state.get('uncertainty') or {}).get('regions', [])
        if not any(inside(row['position'], poly) for poly in regions):
            return False
    return True


def layer(frame, state, detector, tracker):
    """Retain distinct evidence candidates, including coincident proposals."""
    base = dict(position=state['position'], arm='baseline', proposal=None, emission=0.)
    result = [base]
    if not valid(frame, state) or fixed(state):
        return result
    k = (frame['round_uid'], frame['video_ms'], state['player_uid'])
    proposals = {arm: row for arm, row in [('detector', detector.get(k)), ('tracker', tracker.get(k))]
                 if accepted(row, state, arm)}
    if not proposals:
        return result
    base['emission'] = POLICY['emission'].get(state['position_source'], .5)
    for arm, row in proposals.items():
        cost = .25 if arm == 'detector' else .45
        if arm == 'detector':
            cost += .5*(1-row['provenance']['identity_binding']['score'])
        cost += .1*min((math.dist(row['position'], state['position'])/POLICY['displacement_scale'])**2, 4.)
        other = proposals.get('tracker' if arm == 'detector' else 'detector')
        if other:
            cost += .4*min((math.dist(row['position'], other['position'])/POLICY['disagreement_scale'])**2, 3.)
        result.append(dict(position=row['position'], arm=arm, proposal=row, emission=cost))
    return result


def edge(a, b, dt):
    return POLICY['speed_weight']*min((math.dist(a['position'], b['position'])/dt/POLICY['speed_scale'])**2, 4.) + (POLICY['switch_weight'] if a['arm'] != b['arm'] else 0.)


def bend(a, b, c, dt0, dt1):
    residual = math.hypot(*[((c['position'][i]-b['position'][i])/dt1-
                            (b['position'][i]-a['position'][i])/dt0)*min(dt0, dt1) for i in (0, 1)])
    return POLICY['curvature_weight']*min((residual/POLICY['curvature_scale'])**2, 2.)


def select(layers, times, variant='fusion'):
    if len(times) != len(layers) or not layers:
        raise ValueError('nonempty aligned layers required')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('strictly increasing PTS required')
    allowed = {'detector-only': {'baseline', 'detector'}, 'tracker-only': {'baseline', 'tracker'}}.get(variant)
    values = [[c for c in cs if allowed is None or c['arm'] in allowed] for cs in layers]
    if variant in {'no-temporal', 'naive-priority'}:
        if variant == 'no-temporal':
            return [min(cs, key=lambda c: c['emission']) for cs in values]
        order = dict(detector=0, tracker=1, baseline=2)
        return [min(cs, key=lambda c: order[c['arm']]) for cs in values]
    if len(values) == 1:
        return [min(values[0], key=lambda c: c['emission'])]
    dt = [(b-a)/1000 for a, b in zip(times, times[1:])]
    costs = {(a,b): ca['emission']+cb['emission']+edge(ca,cb,dt[0])
             for a,ca in enumerate(values[0]) for b,cb in enumerate(values[1])}
    history=[]
    for i in range(2,len(values)):
        new, back = {}, {}
        for b,cb in enumerate(values[i-1]):
            for c,cc in enumerate(values[i]):
                options = [(costs[a,b]+bend(ca,cb,cc,dt[i-2],dt[i-1]),a)
                           for a,ca in enumerate(values[i-2])]
                cost,a = min(options)
                new[b,c] = cost+cc['emission']+edge(cb,cc,dt[i-1]); back[b,c]=a
        costs=new; history.append(back)
    a,b = min(costs,key=costs.get); indices=[b,a]
    for back in reversed(history):
        a,b=back[a,b],a; indices.append(a)
    indices.reverse()
    return [cs[i] for cs,i in zip(values,indices)]


def optimize(doc, windows, detector, tracker):
    outputs = {v:[] for v in VARIANTS}
    audit=Counter(frames=len(doc['frames']),slots=sum(len(f['players']) for f in doc['frames']))
    frames={f['video_ms']:f for f in doc['frames']}
    all_times=sorted(frames)
    for window in windows:
        if window['round_uid'] != doc['frames'][0]['round_uid']:
            continue
        window_pts=set(window['native_pts'])
        selected=[frames[t] for t in window['native_pts']]
        left=bisect.bisect_left(all_times,selected[0]['video_ms'])
        right=bisect.bisect_left(all_times,selected[-1]['video_ms'])
        if left:
            selected.insert(0,frames[all_times[left-1]])
        if right+1<len(all_times):
            selected.append(frames[all_times[right+1]])
        for roster in doc['roster']:
            uid=roster['player_uid']; segment=[]
            def flush():
                if not segment:
                    return
                def make_layers(d,t):
                    return [layer(f,s,d,t) if f['video_ms'] in window_pts else
                            [dict(position=s['position'],arm='baseline',proposal=None,emission=0.)]
                            for f,s in segment]
                layers=make_layers(detector,tracker)
                audit['candidate_cells']+=sum(len(cs)>1 for cs in layers)
                audit['fixed_boundary_context_cells']+=sum(f['video_ms'] not in window_pts for f,s in segment)
                for f,s in segment:
                    if fixed(s):
                        audit['fixed_anchor_cells']+=1
                    if s['position_source']=='group_shared':
                        regions=(s.get('uncertainty') or {}).get('regions',[])
                        for arm,lookup in [('detector',detector),('tracker',tracker)]:
                            proposal=lookup.get((f['round_uid'],f['video_ms'],uid))
                            if proposal and not any(inside(proposal['position'],poly) for poly in regions):
                                audit['group_geometry_rejected_'+arm]+=1
                audit['segments']+=1
                for variant in VARIANTS:
                    variant_layers=layers
                    if variant in {'detector-only','tracker-only'}:
                        variant_layers=make_layers(detector if variant=='detector-only' else {},
                                                   tracker if variant=='tracker-only' else {})
                    path=select(variant_layers,[f['video_ms'] for f,s in segment],variant)
                    for (f,s),candidate,cs in zip(segment,path,variant_layers):
                        if candidate['arm']=='baseline' or math.dist(candidate['position'],s['position'])<1e-9:
                            continue
                        provenance=dict(method='frozen_visual_second_order_selection',variant=variant,
                            selected_arm=candidate['arm'],proposal=candidate['proposal']['provenance'],
                            baseline_position=s['position'],position_source_preserved=s['position_source'],
                            life_state_preserved=s['life_state'],conditional_alive_preserved=s.get('conditional_alive'),
                            window_id=window['window_id'],emission=candidate['emission'],
                            alternatives=[dict(arm=c['arm'],position=c['position'],emission=c['emission']) for c in cs],
                            geometry_policy='original_region_union' if s['position_source']=='group_shared' else 'existing_exact_pts_proposals',
                            identity_proven=False,hidden_pixel_position_recovered=False,source_identity_life_unchanged=True)
                        outputs[variant].append(dict(round_uid=f['round_uid'],video_ms=f['video_ms'],
                            player_uid=uid,position=candidate['position'],provenance=provenance))
            for frame in selected:
                state=next(s for s in frame['players'] if s['player_uid']==uid)
                if not valid(frame,state):
                    flush();segment=[];continue
                if segment and (scope(frame,state)!=scope(*segment[-1]) or
                                not 0 < frame['video_ms']-segment[-1][0]['video_ms'] <= POLICY['max_step_ms']):
                    flush();segment=[]
                segment.append((frame,state))
            flush()
    return outputs,dict(audit)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def staged_output(output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.refinement-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'result'
        stage.mkdir()
        yield stage
        stage.rename(output)


def baseline_windows(doc, windows, path):
    selected = [w for w in windows if w['baseline'] == path]
    frames = doc['frames']
    rounds = {f['round_uid'] for f in frames}
    if len(rounds) != 1 or any(w['round_uid'] not in rounds for w in selected):
        raise ValueError('Window round does not match the frozen baseline')
    times = [f['video_ms'] for f in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Baseline native PTS must be strictly increasing')
    available = set(times)
    if any(not available.issuperset(w['native_pts']) for w in selected):
        raise ValueError('Window PTS missing from the frozen baseline')
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('windows','detector','tracker','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('windows','detector','tracker'):
        parser.add_argument('--'+name+'-sha256',required=True)
    args=parser.parse_args()
    for name in ('windows','detector','tracker'):
        if digest(getattr(args,name)) != getattr(args,name+'_sha256'):
            raise ValueError('input hash mismatch: '+name)
    with staged_output(args.output) as stage:
        write_results(args, stage)


def write_results(args, stage):
    paths={name:stage/(name+'.jsonl') for name in VARIANTS}
    windows=json.loads(args.windows.read_text())['windows']
    window_cells=set()
    for w in windows:
        if not w['native_pts'] or any(b<=a for a,b in zip(w['native_pts'],w['native_pts'][1:])):
            raise ValueError('window PTS must be strictly increasing')
        for pts in w['native_pts']:
            cell=w['round_uid'],pts
            if cell in window_cells:
                raise ValueError('overlapping or duplicate native window cell')
            window_cells.add(cell)
    detector=index_proposals([json.loads(x) for x in args.detector.read_text().splitlines()])
    tracker=index_proposals([json.loads(x) for x in args.tracker.read_text().splitlines()])
    receipt=dict(policy=POLICY,module_sha256=digest(Path(__file__)),
                 input_sha256={str(p.resolve()):digest(p) for p in (args.windows,args.detector,args.tracker)},rounds=[],
                 scope='frozen windows; no prior/null edits; exposed development inputs; no reference inputs')
    (stage/'policy.json').write_text(json.dumps(POLICY,sort_keys=True,indent=2))
    receipt['policy_sha256']=digest(stage/'policy.json')
    streams={name:p.open('x',encoding='utf-8') for name,p in paths.items()}
    try:
        for path in sorted({w['baseline'] for w in windows}):
            p=Path(path);receipt['input_sha256'][str(p.resolve())]=digest(p)
            if any(w['baseline_sha256']!=receipt['input_sha256'][str(p.resolve())]
                   for w in windows if w['baseline']==path):
                raise ValueError('baseline no longer matches frozen window manifest')
            doc=json.loads(p.read_text(encoding='utf-8'))
            output,audit=optimize(doc,baseline_windows(doc, windows, path),detector,tracker)
            audit['round_uid']=doc['frames'][0]['round_uid']
            audit['changed_cells']={k:len(v) for k,v in output.items()}
            receipt['rounds'].append(audit)
            for name,rows in output.items():
                for row in rows:streams[name].write(json.dumps(row,separators=(',',':'))+'\n')
            print(json.dumps(audit),flush=True)
    finally:
        for stream in streams.values():stream.close()
    receipt['output_sha256']={name:digest(path) for name,path in paths.items()}
    for path,expected in receipt['input_sha256'].items():
        if digest(Path(path)) != expected:
            raise ValueError('input changed during run: '+path)
    if digest(Path(__file__)) != receipt['module_sha256'] or digest(stage/'policy.json') != receipt['policy_sha256']:
        raise ValueError('module or policy changed during run')
    (stage/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt['output_sha256']))


if __name__=='__main__':main()
