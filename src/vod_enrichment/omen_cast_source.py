"""Source-only continuous native-frame sheets selected by reviewer timestamps.

No predictions or tracker artifacts are read. Manual ROI is relative to the
native minimap; each page contains consecutive frames, never resampled frames.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from . import store
from .media import frames
from .storage import cache_root


def build(cast_id,start,end,roi):
    manifest=json.loads((store.ROOT/'validation/omen-cast-tracks/source-manifest.json').read_text(encoding='utf-8'))
    row=next(r for r in manifest['rows'] if r['cast_id']==cast_id)
    x,y,_,_=row['crop'];a,b,w,h=roi
    out=cache_root(store.ROOT)/'omen-cast-review/continuous'/cast_id
    out.mkdir(parents=True,exist_ok=True)
    tiles=[];pts_rows=[];pages=[];cols=6;size=36
    def flush():
        if not tiles:return
        canvas=np.full((((len(tiles)+cols-1)//cols)*(h+20),cols*w,3),240,np.uint8)
        for i,tile in enumerate(tiles):
            j,k=divmod(i,cols);canvas[j*(h+20):(j+1)*(h+20),k*w:(k+1)*w]=tile
        p=out/f'{len(pages):03d}.png';cv2.imwrite(str(p),canvas);pages.append(str(p));tiles.clear()
    for pts,frame in frames(store.asset_path(row['asset_id']),start,end,None):
        tile=np.full((h+20,w,3),240,np.uint8);tile[20:]=frame[y+b:y+b+h,x+a:x+a+w]
        cv2.putText(tile,f'{pts/1000:.3f}',(2,14),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),1)
        tiles.append(tile);pts_rows.append(pts)
        if len(tiles)==size:flush()
    flush()
    result={'cast_id':cast_id,'source_only':True,'source_manifest_digest':store.digest(manifest),
        'asset_id':row['asset_id'],'minimap_crop':row['crop'],'review_roi_native':roi,
        'source_pts':pts_rows,'pages':pages,'frame_count':len(pts_rows),'no_resampling':True}
    store.atomic_json(out/'manifest.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cast',required=True);p.add_argument('--start',type=float,required=True)
    p.add_argument('--end',type=float,required=True);p.add_argument('--roi',type=int,nargs=4,required=True);a=p.parse_args()
    r=build(a.cast,a.start,a.end,a.roi);print(json.dumps({'frames':r['frame_count'],'pages':r['pages']}))
