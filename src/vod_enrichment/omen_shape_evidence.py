"""Nonblind source evidence for specifically named missed smoke casts."""
import json
import cv2
import numpy as np
from . import store, omen_instances as legacy, omen_cast_instances as native
from .omen_instance_evaluate import automatic
from .omen_shape_benchmark import ROOT
from .media import frames
from .storage import cache_root


def export(mid,number,cast_id):
    path=ROOT/'processed'/mid/f'r{number:03d}.json'
    if not path.exists():return None
    config=legacy.read_current(store.ROOT/'configs'/f'{mid}.json');artifact=legacy.read_current(path)
    result=native.derive(automatic(mid,number),config,legacy.parameters(mid),artifact)
    row=next(r for r in result['rows'] if r['cast_id']==cast_id)
    selected=[t for t in artifact['tracks'] if t['id'] in row.get('track_ids',[])]
    if not selected:return {'cast_id':cast_id,'selected_path':False,'row':row}
    track=selected[0];samples=track['samples'];a=samples[0]['video_ms'];b=samples[-1]['video_ms']
    decoded=list(frames(store.asset_path(config['video']['asset_id']),a-.1,b+2510,None));pts=np.array([p for p,_ in decoded])
    targets=list(np.linspace(a,b,8))+list(np.linspace(b+500,b+2500,4));indices=[int(np.argmin(abs(pts-p))) for p in targets]
    x,y,w,h=config['minimap']['rect'];canvas=np.full(((h+25)*3,w*4,3),235,np.uint8)
    for i,k in enumerate(indices):
        yy,xx=divmod(i,4);canvas[yy*(h+25)+25:(yy+1)*(h+25),xx*w:(xx+1)*w]=decoded[k][1][y:y+h,x:x+w]
        cv2.putText(canvas,f'{i} {pts[k]/1000:.3f}s',(xx*w+3,yy*(h+25)+18),0,.5,(0,0,0),1)
    out=cache_root(store.ROOT)/'omen-detector-shape-v2';out.mkdir(exist_ok=True)
    target=out/(cast_id+'-source.png');cv2.imwrite(str(target),canvas)
    return {'cast_id':cast_id,'selected_path':True,'source_sheet':str(target),'native_video_ms':[float(pts[i]) for i in indices],
            'track_center_native_px':track['center_native_px'],'samples':len(samples),'confidence':row['confidence'],'basis':row['basis'],
            'review_method':'nonblind source contact sheet; not independent continuous annotation','row':row}


if __name__=='__main__':
    rows=[export(*args) for args in [('270-m1',18,'270-m1-r18-e308'),('274-m2',7,'274-m2-r7-e521')]]
    store.atomic_json(ROOT/'named-example-evidence.json',{'rows':[r for r in rows if r]})
    print(json.dumps([{k:r[k] for k in r if k!='row'} for r in rows if r]))
