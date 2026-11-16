"""Native minimap contact sheets around a RIB cast; never retime the cast."""
import argparse
import json
import math
import cv2
import numpy as np
from .media import frames
from .replay import context
from .store import ROOT, asset_path, atomic_json


def inspect_cast(map_id, round_num, cast_id, before_ms=2000, after_ms=6000):
    config=json.loads((ROOT/'configs'/f'{map_id}.json').read_text())
    rnd=next(r for r in config['rounds'] if r['round_num']==round_num)
    cast=next(c for c in context(map_id,round_num)['casts'] if c['id']==cast_id)
    anchor=rnd['anchor_video_ms'];x,y,w,h=config['minimap']['rect']
    start=max(0,anchor+cast['action_ms']-before_ms)
    end=anchor+cast['action_ms']+after_ms
    tiles=[];observations=[]
    for pts,frame in frames(asset_path(config['video']['asset_id']),start,end,2):
        # Native pixels only: crop and annotate outside the image, no enhancement.
        tile=np.zeros((h+52,w,3),dtype=np.uint8)
        tile[52:]=frame[y:y+h,x:x+w]
        at=pts-anchor
        cv2.putText(tile,f'video {pts/1000:.3f}s / action {at/1000:.3f}s',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
        cv2.putText(tile,f'from RIB cast {(at-cast["action_ms"])/1000:+.3f}s',(5,39),cv2.FONT_HERSHEY_SIMPLEX,.45,(120,220,255),1)
        tiles.append(tile);observations.append({'video_ms':pts,'mapped_action_ms':at,'relative_to_cast_ms':at-cast['action_ms']})
    cols=4;canvas=np.zeros((math.ceil(len(tiles)/cols)*(h+52),cols*w,3),dtype=np.uint8)
    for i,tile in enumerate(tiles):
        row,col=divmod(i,cols);canvas[row*(h+52):(row+1)*(h+52),col*w:(col+1)*w]=tile
    output=ROOT/'research'/f'{cast_id}-minimap.png'
    if not cv2.imwrite(str(output),canvas):raise OSError('Cannot save contact sheet')
    atomic_json(output.with_suffix('.json'),{'cast':cast,'asset_id':config['video']['asset_id'],
        'alignment_status':rnd['alignment_status'],'observations':observations,
        'warning':'Coarse mapped times are diagnostic. Visibility and time differences do not prove activation or physical generation duration.'})
    print(str(output),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('map_id');p.add_argument('round_num',type=int);p.add_argument('cast_id');args=p.parse_args()
    inspect_cast(args.map_id,args.round_num,args.cast_id)
