"""Frozen v2 versus v3 tracking/selection, automatic-only and no video decode."""
import importlib.util
import time
import json
from collections import Counter
from . import store,omen_instances as legacy,omen_cast_instances as current
from .omen_instance_evaluate import automatic
from .omen_cast_report import fixed_regression


def build():
    root=store.ROOT;archive=root/'validation/omen-cast-repair'
    spec=importlib.util.spec_from_file_location('src.vod_enrichment._frozen_selector',archive/'omen_cast_instances.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    outputs={name:{} for name in ('baseline_v2','tracking_only','selection_only','combined')}
    started=time.monotonic()
    track_sets={}
    for mid in legacy.MAPS:
        config=legacy.read_current(root/'configs'/f'{mid}.json');model=legacy.parameters(mid,root)
        for rnd in config['rounds']:
            n=rnd['round_num'];payload=automatic(mid,n)
            old_artifact=legacy.read_current(archive/'tracks-v2'/mid/f'r{n:03d}'/'omen-cast-tracks.json')
            new_artifact=legacy.read_current(store.round_dir(mid,n)/'omen-cast-tracks.json')
            track_sets[mid,n]={t['id']:t for t in new_artifact.get('tracks',[])}
            for name,selector,artifact in [('baseline_v2',old,old_artifact),('tracking_only',old,new_artifact),
                    ('selection_only',current,old_artifact),('combined',current,new_artifact)]:
                outputs[name][mid,n]=selector.derive(payload,config,model,artifact)
    summary={}
    for name,results in outputs.items():
        rows=[r for result in results.values() for r in result['rows']]
        summary[name]={'basis_counts':dict(Counter(r['basis'] or 'missing' for r in rows)),
            'confidence':dict(Counter(r['confidence'] for r in rows)),
            'assigned_path_casts':sum(bool(r.get('track_ids')) for r in rows),
            'regression':fixed_regression(root,results)}
        store.atomic_json(archive/f'{name}.json',{'automatic_only':True,'rounds':[
            {'map_id':mid,'round_num':n,**r} for (mid,n),r in results.items()]})
    report={'version':current.VERSION,'automatic_only':True,'rounds':96,'variants':summary,
            'elapsed_seconds':round(time.monotonic()-started,3),'video_decoded':False,
            'note':'All variants use frozen same-map parameters and identical raw visual observations; no manual truth.'}
    store.atomic_json(archive/'ablation.json',report)
    return report


if __name__=='__main__':
    r=build()
    print(json.dumps({k:{**{a:b for a,b in v.items() if a!='regression'},'regression':{a:b for a,b in v['regression'].items() if a!='rows'}} for k,v in r['variants'].items()}))
