"""Inventory real replay identifiers, agents and candidate source maps one at a time."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import store
from .discovery import read_catalog
from .replay import REPO
from .smoke_registry import RULES


def build(repo=REPO, root=store.ROOT):
    totals=Counter();agent_maps=defaultdict(list);errors=[];names=defaultdict(Counter);warnings=[];scanned=0
    configs={p.stem for p in (root/'configs').glob('*.json')}
    for i,row in enumerate(read_catalog(repo)):
        scanned+=1
        try:
            directory=(repo/'exports/vct_2026').resolve()
            path=((directory/row['rel_path']) if row.get('rel_path') else repo/row['details_file']).resolve()
            if not path.is_relative_to(directory):raise ValueError('Catalog path outside replay directory')
            replay=json.loads(path.read_text(encoding='utf-8'))['replayData']
            counts=Counter();preparation=Counter()
            for rnd in replay['rounds']:
                freeze=rnd.get('freezetimeEndT')
                if freeze is None:warnings.append({'map_id':row['map_id'],'round_num':rnd['roundNum'],'reason':'Missing freeze timestamp; preparation classification unknown'})
                for e in rnd['events']:
                    if e['type']!='ability':continue
                    a=e.get('ability');agent=replay['agents'].get(str(e.get('actorId')))
                    if agent in {r.agent for r in RULES.values()}:names[agent][a]+=1
                    if a in RULES:
                        counts[a]+=1
                        if freeze is not None and e['t']<freeze:preparation[a]+=1
            totals.update(counts)
            for agent in sorted({RULES[a].agent for a in counts}):
                own={a:n for a,n in counts.items() if RULES[a].agent==agent}
                agent_maps[agent].append({'map_id':row['map_id'],'series_id':str(row['series_id']),
                    'map_name':replay['map'],'teams':row.get('teams'),'start_date':row.get('start_date'),
                    'configured_video':row['map_id'] in configs,'events':own,
                    'preparation_events':{a:preparation[a] for a in own},'source_url':row.get('source_url')})
        except (OSError,ValueError,KeyError) as exc:errors.append({'map_id':row['map_id'],'reason':str(exc)})
        if (i+1)%100==0:print(json.dumps({'scanned':i+1}),flush=True)
    return {'version':'smoke-inventory-1','maps_scanned':scanned,'ability_counts':dict(totals),
            'raw_agent_ability_ids':{a:dict(c) for a,c in names.items()},'agents':dict(agent_maps),'errors':errors,'warnings':warnings}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=store.ROOT/'yolo'/'inventory.json');a=p.parse_args()
    result=build();store.atomic_json(a.output,result)
    print(json.dumps({'maps_scanned':result['maps_scanned'],'ability_counts':result['ability_counts'],
                      'agent_map_counts':{a:len(rows) for a,rows in result['agents'].items()},'errors':result['errors']},ensure_ascii=False))


if __name__=='__main__':main()
