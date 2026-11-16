"""Produce inspectable native evidence sheets, not reference labels from predictions."""
import argparse
import json
import math
import cv2
import numpy as np
from .alignment import map_time,segments_from
from .attribution import desired_frames
from .attribution_features import inverse_points
from .replay import context
from .store import ROOT,asset_path,atomic_json,round_dir


def export_sheet(map_id,round_num):
    config=json.loads((ROOT/'configs'/f'{map_id}.json').read_text())
    rnd=next(r for r in config['rounds'] if r['round_num']==round_num)
    directory=round_dir(map_id,round_num)
    base=json.loads((directory/'automatic.json').read_text());overlay=json.loads((directory/'attribution.json').read_text())
    originals={r['id']:r for r in base['utility_instances']}
    ctx=context(map_id,round_num);players={p['player_id']:p for p in ctx['players']}
    groups={}
    for uid,patch in overlay['updates'].items():
        attr=patch['attribution']
        if attr['status']=='inferred':
            groups.setdefault(attr['group_id'],[]).append((originals[uid],patch))
    requests=[]
    for group,items in groups.items():
        item,patch=max(items,key=lambda pair:pair[1]['attribution']['features']['supporting_frames'])
        ev=patch['attribution']['evidence'][len(patch['attribution']['evidence'])//2]
        requests.append((ev['video_ms'],group,item,patch))
    requests.sort(key=lambda x:x[0]);output=ROOT/'research/attribution';output.mkdir(parents=True,exist_ok=True)
    tiles=[];rows=[];index=0
    x,y,w,h=config['minimap']['rect'];segments=segments_from(rnd['segments'])
    for pts,frame in desired_frames(asset_path(config['video']['asset_id']),[r[0] for r in requests]):
        while index<len(requests) and requests[index][0]<=pts+.1:
            _,group,item,patch=requests[index];index+=1
            at=map_time(segments,pts)[0]
            g=next((g for g in item['geometry_frames'] if g['action_ms']-.02<=at<g['valid_until_ms']),None)
            if g is None:continue
            tile=np.zeros((h+62,w*2,3),np.uint8)
            native=frame[y:y+h,x:x+w];marked=native.copy();shape=g['geometry']
            if shape['kind']=='circle':
                center=shape['center'];r=shape['radius'];points=inverse_points([center,[center[0]+r,center[1]]],config['minimap'])
                cv2.circle(marked,tuple(np.rint(points[0]-[x,y]).astype(int)),round(np.linalg.norm(points[1]-points[0])),(0,255,255),1)
            else:
                points=inverse_points(shape['points'],config['minimap'])-[x,y]
                cv2.polylines(marked,[np.rint(points).astype(np.int32)],False,(0,255,255),1)
            tile[62:,:w]=native;tile[62:,w:]=marked
            player=players[patch['player_id']]
            cv2.putText(tile,f'{map_id} r{round_num} | {player["name"]} / {player["agent"]} / {patch["ability_id"]}',(5,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            cv2.putText(tile,f'video {pts/1000:.3f}s / action {at/1000:.3f}s | native left, outline right',(5,43),cv2.FONT_HERSHEY_SIMPLEX,.43,(160,230,255),1)
            tiles.append(tile);rows.append({'group_id':group,'record_id':item['id'],'video_ms':pts,'action_ms':at,
                'player_id':patch['player_id'],'ability_id':patch['ability_id'],'cast_id':patch['cast_id'],
                'category':item['category'],'status':'prediction_for_review_not_reference'})
    if tiles:
        canvas=np.vstack(tiles);cv2.imwrite(str(output/f'{map_id}-r{round_num:03d}.png'),canvas)
    atomic_json(output/f'{map_id}-r{round_num:03d}.json',rows)
    print(json.dumps({'map_id':map_id,'round':round_num,'evidence_groups':len(rows)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('map_id');p.add_argument('rounds',nargs='+',type=int);args=p.parse_args()
    for n in args.rounds:export_sheet(args.map_id,n)
