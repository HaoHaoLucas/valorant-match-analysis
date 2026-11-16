"""RIB-selected source-only sheets, and separate prediction diagnostics."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import store
from .omen_cast_tracks import requests, search_windows
from .omen_instance_review import SAMPLE
from .skill_events import _round_events
from .replay import context
from .media import frames
from .storage import cache_root


def sheets(mid, number, source_only=True, ids=None):
    root=store.ROOT
    config=json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
    data,_=store.load(mid,number)
    ctx=context(mid,number)
    casts=[c for c in _round_events(mid,number,config,alignment=data['alignment']) if c['ability_id']=='dark-cover']
    items=requests(casts,config,data['alignment'],ctx['geometry'])
    if ids is not None:items=[r for r in items if r['cast_id'] in ids]
    output=cache_root(root)/'omen-cast-review'/('source-only' if source_only else 'diagnostics')
    output.mkdir(parents=True,exist_ok=True)
    path=store.asset_path(config['video']['asset_id'])
    x,y,w,h=config['minimap']['rect']
    samples={r['cast_id']:[] for r in items}
    targets={r['cast_id']:list(np.linspace(r['start_ms'],max(r['start_ms'],r['initial_end_ms']-30),12)) for r in items if 'start_ms' in r}
    for window in search_windows(items):
        current=[r for r in items if r['cast_id'] in window['cast_ids']]
        last=max(r['initial_end_ms'] for r in current)
        for pts,frame in frames(path,window['start_ms'],last,None):
            for r in current:
                remaining=targets[r['cast_id']]
                if not remaining or pts<remaining[0]:continue
                remaining.pop(0)
                roi=frame[y:y+h,x:x+w]
                tile=np.full((332,428,3),240,np.uint8)
                tile[32:332,:300]=cv2.resize(roi,(300,300))
                center=r['origin_px']
                if center:
                    cx,cy=map(lambda v:int(round(v)),center)
                    a,b=max(0,cx-60),max(0,cy-60);c,d=min(w,cx+61),min(h,cy+61)
                    if c>a and d>b:tile[32:153,303:424]=cv2.resize(roi[b:d,a:c],(121,121))
                cv2.putText(tile,f'{len(samples[r["cast_id"]]):02} PTS {pts/1000:.3f}',(4,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
                cv2.putText(tile,'RIB origin',(305,174),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
                samples[r['cast_id']].append((pts,tile))
    records=[]
    for r in items:
        parts=samples[r['cast_id']]
        image_path=None
        if parts:
            canvas=np.full((332*((len(parts)+3)//4),428*4,3),240,np.uint8)
            for i,(_,tile) in enumerate(parts):
                a,b=divmod(i,4);canvas[a*332:(a+1)*332,b*428:(b+1)*428]=tile
            image_path=output/f'{r["cast_id"]}.png'
            cv2.imwrite(str(image_path),canvas)
        records.append({'cast_id':r['cast_id'],'player_id':r['player_id'],'cast_action_ms':r['cast_action_ms'],
            'asset_id':config['video']['asset_id'],'map_id':mid,'round_num':number,'crop':[x,y,w,h],
            'origin_native_px':r['origin_px'],'search_video_window_ms':[r.get('start_ms'),r.get('initial_end_ms')],
            'image_path':str(image_path) if image_path else None,'source_pts':[p for p,_ in parts],
            'diagnostics':r['diagnostics'],'prediction_fields_included':False})
    return records


def source_review():
    target=store.ROOT/'validation/omen-cast-tracks/source-manifest.json'
    if target.exists():
        return json.loads(target.read_text(encoding='utf-8'))
    rows=[]
    for mid,rounds in SAMPLE.items():
        for number in rounds:
            rows+=sheets(mid,number)
            print(json.dumps({'source_only':True,'map_id':mid,'round_num':number}),flush=True)
    result={'selection':SAMPLE,'source_only':True,'selection_basis':'RIB casts in prespecified rounds, never detector output',
        'native_decode':True,'max_sheet_frames_per_cast':12,'rows':rows,
        'annotation_status':'unannotated','warning':'Contact samples are navigation aids, not exhaustive native-frame annotations'}
    store.atomic_json(target,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--diagnostics',action='store_true');args=parser.parse_args()
    if not args.diagnostics:
        print(json.dumps({'source_casts':len(source_review()['rows'])}))
    else:
        result=json.loads((store.ROOT/'reports/omen-smokes-candidate.json').read_text(encoding='utf-8'))
        rows=[]
        for rnd in result['rounds']:
            ids={r['cast_id'] for r in rnd['rows'] if r['status']=='missing_position' or
                 'ambiguous_competition' in r.get('diagnostics',{}).get('reason_codes',[])}
            if ids:
                rows+=sheets(rnd['map_id'],rnd['round_num'],False,ids)
        store.atomic_json(store.ROOT/'validation/omen-cast-tracks/diagnostic-sheets.json',{'rows':rows,'predictions_hidden':False})
        print(json.dumps({'diagnostic_casts':len(rows)}))
