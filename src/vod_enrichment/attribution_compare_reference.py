"""Compare independently recorded approximate ownership references, without fitting rules."""
import json
import numpy as np
from .store import ROOT,load,round_dir,attributed_base,atomic_json,ConflictError


def distance(points,line):
    values=[]
    for point in points:
        closest=float('inf')
        for a,b in zip(line,line[1:]):
            v=b-a;den=float(v@v)
            t=0 if not den else float(np.clip((point-a)@v/den,0,1))
            closest=min(closest,float(np.linalg.norm(point-(a+t*v))))
        values.append(closest)
    return max(values,default=float('inf'))


def compare(ref,data):
    if not ref.get('reference_readable') or not ref.get('reference_geometry'):
        return {'result':'unknown','reason':'Independent evidence did not establish a unique reference instance','matched_record_ids':[]}
    shape=ref['reference_geometry'];at=ref['reference_action_ms'];matches=[]
    for row in data['utility_instances']:
        if row['category']!=ref['kind']:continue
        for frame in row['geometry_frames']:
            if not frame['action_ms']-1000<=at<frame['valid_until_ms']+1000:continue
            g=frame['geometry']
            if g['kind']!=shape['kind']:continue
            if g['kind']=='circle':
                compatible=np.linalg.norm(np.array(g['center'])-shape['center'])<=2 and .6<=g['radius']/shape['radius']<=1.6
            else:
                line=np.array(shape['points']);points=np.array(g['points'])
                compatible=distance(points,line)<=2 and np.linalg.norm(points[-1]-points[0])>=3
            if compatible:matches.append(row);break
    resolved=[r for r in matches if (r.get('attribution') or {}).get('status') in ('inferred','reviewed')]
    owners={(r['player_id'],r.get('ability_id')) for r in resolved}
    wanted=(ref['reference_player_id'],ref['ability_id'])
    result='correct' if owners=={wanted} else 'unknown'
    # Approximate geometry cannot prove an identity error when several strokes overlap.
    # Flag disagreements for actual native-frame review instead of manufacturing error labels.
    return {'result':result,'reason':'Matching observed geometry agrees with independent owner reference' if result=='correct' else 'No unique agreeing owner at the reference geometry; missing or conflicting attribution',
            'disagreement_requires_review':bool(owners and owners!={wanted}),
            'matched_record_ids':[r['id'] for r in matches],
            'resolved_owners':sorted([list(o) for o in owners],key=str)}


def main():
    path=ROOT/'validation/attribution-reference.jsonl'
    refs=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    cache={};comparisons=[]
    for ref in refs:
        key=(ref['map_id'],ref['round_num'])
        directory=round_dir(*key)
        if not (directory/'attribution.json').exists():
            comparisons.append({'reference_id':ref['reference_id'],'status':'unprocessed'});continue
        if key not in cache:
            try:
                data,_=load(*key)
            except ConflictError:
                comparisons.append({'reference_id':ref['reference_id'],'status':'being_updated_retry'})
                continue
            raw=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
            cache[key]=(attributed_base(raw,directory),data)
        auto,corrected=cache[key]
        a=compare(ref,auto);c=compare(ref,corrected)
        ref['automatic_result']=a['result'];ref['corrected_result']=c['result']
        comparisons.append({'reference_id':ref['reference_id'],'status':'compared','automatic':a,'corrected':c})
    atomic_json(ROOT/'reports/attribution-reference-comparison.json',{
        'geometry_matching_tolerance_percent':2,'time_retrieval_tolerance_ms':1000,
        'not_a_spatial_or_timing_precision_measurement':True,'rows':comparisons})
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in refs),encoding='utf-8')
    print(json.dumps({'compared':sum(r['status']=='compared' for r in comparisons),'total':len(refs)}),flush=True)


if __name__=='__main__':main()
