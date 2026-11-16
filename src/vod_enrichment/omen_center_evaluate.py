"""Reproduce the source-only center proposal diagnostic, not instance recall."""
import argparse
import json
import math
from pathlib import Path
from . import store
from .media import frames
from .replay import load_replay, REPO
from .attribution_features import overview_edges, inverse_points
from .replay import context
from .smoke_centers import detect


def evaluate(reference, root=store.ROOT):
    ref=json.loads(Path(reference).read_text(encoding='utf-8'))
    if ref['detector_digest']!=store.digest(Path(__file__).with_name('smoke_centers.py').read_text(encoding='utf-8')):
        raise ValueError('Detector changed since blind references were fixed')
    rows=[]
    for r in ref['rounds']:
        cfg=json.loads((root/'configs'/f"{r['map_id']}.json").read_text(encoding='utf-8'))
        _,replay=load_replay(r['map_id']);static=overview_edges(replay['map'],cfg['minimap'],REPO)
        pts=r['frames'][r['reference_frame_index']]['video_ms'];x,y,w,h=cfg['minimap']['rect']
        actual,frame=next(frames(store.asset_path(r['asset_id'],root),pts-.001,pts+20,None))
        if abs(actual-pts)>.01:raise ValueError('Reference source PTS unavailable')
        hits=detect(frame[y:y+h,x:x+w],static)
        rows.append({**r,'raw_detector_centers':[[a['x'],a['y']] for a in hits],
            'center_checks':[{'reference':c,
                'nearest_error_px':min([math.dist(c,[a['x'],a['y']]) for a in hits],default=None),
                'matched_within_5px':any(math.dist(c,[a['x'],a['y']])<=5 for a in hits)} for c in r['centers_native_px']]})
    checks=[c for r in rows for c in r['center_checks']]
    report={'scope':'Frozen single-frame center proposal diagnostic, NOT temporal pipeline recall or Omen instance accuracy',
        'reference_points':len(checks),'matched_within_5px':sum(c['matched_within_5px'] for c in checks),
        'unknown_rounds':sum(not r['centers_native_px'] for r in rows),'owner_accuracy':None,
        'false_positive_rate':None,'spatial_research_pass':False,
        'reason':'Reference uncertainty is 3 native pixels; agent/owner and exhaustive scene negatives not annotated.',
        'reference_digest':store.digest(ref),'rows':rows}
    store.atomic_json(root/'reports/omen-center-frame-regression.json',report)
    return report


def evaluate_launch(reference, root=store.ROOT, *, candidate=False):
    """Compare raw automation only; a manual position cannot count as a hit."""
    from .omen_positions import VERSION
    ref=json.loads(Path(reference).read_text(encoding='utf-8'))
    frozen=json.loads((root/'validation/omen-centers/frozen-algorithm.json').read_text(encoding='utf-8'))
    for field,name in [('detector_digest','smoke_centers.py'),('association_digest','omen_positions.py')]:
        if not candidate and frozen[field]!=store.digest(Path(__file__).with_name(name).read_text(encoding='utf-8')):
            raise ValueError('Algorithm changed since source references were fixed')
    rows=[]
    for r in ref['references']:
        result=dict(r)
        if r['landing_reference'] is None:
            rows.append(result|{'status':'reference_unknown','center_detected':None,'owner_result':'unknown'})
            continue
        mid,n=r['map_id'],r['round_num'];cfg=json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        overlay=json.loads((store.round_dir(mid,n,root)/'smoke-positions.json').read_text(encoding='utf-8'))
        expected_version=VERSION if candidate else frozen['position_version']
        if overlay['version']!=expected_version:raise ValueError('Round is not on requested algorithm version')
        x,y,_,_=cfg['minimap']['rect'];target=[r['landing_reference'][0]+x,r['landing_reference'][1]+y]
        matches=[];casts={c['id']:c for c in context(mid,n)['casts']}
        for p in overlay['smoke_position_candidates']:
            if p.get('landing_status')!='body_supported':continue
            if p['samples'][0]['video_ms']>r['reference_video_ms']+2000 or p['samples'][-1]['video_ms']<min(r['source_pts']):continue
            native=inverse_points([p['samples'][0]['point']],cfg['minimap'])[0]
            error=math.dist(target,native)
            if error>5:continue
            ids=p['association']['candidate_cast_ids'];owners={casts[c]['player_id'] for c in ids if c in casts}
            owner=next(iter(owners)) if len(owners)==1 and p['association']['status'] in {'inferred','reviewed'} else None
            matches.append({'position_id':p['id'],'center_error_px':error,'player_id':owner,'cast_ids':ids,
                            'association_status':p['association']['status']})
        known={m['player_id'] for m in matches if m['player_id']}
        result.update(status='evaluated',center_detected=bool(matches),matches=matches,
            owner_result='unknown' if not known else 'correct' if known=={r['owner_reference']} else 'wrong_or_conflicting',
            # Include all matched errors; do not select only the most favorable fragment.
            center_error_px_all=[m['center_error_px'] for m in matches])
        rows.append(result)
    readable=[r for r in rows if r['status']=='evaluated']
    report={'scope':ref['scope'],'source_reference_digest':store.digest(ref),'automatic_only':True,
        'sample_rounds':len(rows),'readable_reference_episodes':len(readable),'unknown_reference_episodes':len(rows)-len(readable),
        'center_detected':sum(r['center_detected'] for r in readable),
        'owner_correct':sum(r['owner_result']=='correct' for r in readable),
        'owner_wrong_or_conflicting':sum(r['owner_result']=='wrong_or_conflicting' for r in readable),
        'owner_unknown':sum(r['owner_result']=='unknown' for r in readable),
        'full_round_recall':None,'false_positive_rate':None,'research_precision_established':False,
        'matching_tolerance_px':5,'reference_uncertainty_px':[3,4],
        'note':'One source-selected episode per round, not exhaustive. Unmatched automation is not labeled false positive without source review.',
        'rows':rows}
    if candidate:
        report.update(evaluation_kind='reused_reference_regression_not_blind_acceptance',
            algorithm_version=VERSION,algorithm_digest=store.digest({name:Path(__file__).with_name(name).read_text(encoding='utf-8')
                for name in ('omen_positions.py','smoke_centers.py','smoke_tracking.py')}))
    filename='omen-center-launch-candidate.json' if candidate else 'omen-center-launch-regression.json'
    store.atomic_json(root/'reports'/filename,report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path);p.add_argument('--launch',action='store_true')
    p.add_argument('--candidate',action='store_true',help='Evaluate current version against reused references; preserve frozen baseline')
    args=p.parse_args()
    if args.candidate and not args.launch:p.error('--candidate requires --launch')
    reference=args.reference or store.ROOT/'validation/omen-centers'/('launch-reference.json' if args.launch else 'regression-reference.json')
    result=evaluate_launch(reference,candidate=args.candidate) if args.launch else evaluate(reference)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
