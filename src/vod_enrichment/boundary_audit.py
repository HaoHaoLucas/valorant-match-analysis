"""Cross-check clock fits against raw kill timestamps using visible HUD health-bar loss.

Health-bar loss is a corroborating broadcast observation, not independent ground truth:
HUD animation latency is reported, and an unreadable boundary remains missing.
"""
import argparse
import json
import statistics
import cv2
import numpy as np
from .media import frames
from .replay import load_replay
from .store import ROOT,asset_path,atomic_json


def health_ratio(frame,slot):
    side,index=divmod(slot,5);x=75 if side==0 else 1595;y=588+106*index
    hsv=cv2.cvtColor(frame[y:y+7,x:x+250],cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(hsv)
    mask=(((hue>=70)&(hue<=100))|(hue<=10)|(hue>=170))&(sat>100)&(val>140)
    return float(mask.mean())


def audit(config,rnd,clock,max_kills=4):
    mid=config['map_id'];n=rnd['round_num'];_,replay=load_replay(mid)
    raw=next(r for r in replay['rounds'] if r['roundNum']==n)
    path=asset_path(config['video']['asset_id']);slots={s['player_id']:i for i,s in enumerate(config['slots'])}
    anchor=clock.get('anchor_video_ms',rnd['anchor_video_ms']);results=[]
    for ev in [e for e in raw['events'] if e['type']=='kill'][:max_kills]:
        at=ev['t']-raw['freezetimeEndT'];pred=anchor+at;pid=str(ev['targetId']);slot=slots[pid]
        observations=[(pts,health_ratio(frame,slot)) for pts,frame in frames(path,max(0,pred-2000),pred+2000,None)]
        edges=[]
        for i in range(3,len(observations)-3):
            if min(s[1] for s in observations[i-3:i])>.05 and max(s[1] for s in observations[i:i+3])<.01:
                edges.append(observations[i][0])
        edge=min(edges,key=lambda t:abs(t-pred)) if edges else None
        results.append({'victim_player_id':pid,'raw_action_ms':at,'predicted_video_ms':pred,
                        'observed_hud_loss_video_ms':edge,'offset_ms':None if edge is None else edge-pred,
                        'status':'candidate' if edge is not None else 'unknown'})
    offsets=[r['offset_ms'] for r in results if r['offset_ms'] is not None]
    return {'map_id':mid,'round_num':n,'clock_status':clock.get('status'),'boundaries':results,
            'median_offset_ms':statistics.median(offsets) if offsets else None,
            'max_abs_offset_ms':max(map(abs,offsets)) if offsets else None,
            'reason':'HUD disappearance includes animation latency; these are diagnostics, not independent acceptance labels'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='*');p.add_argument('--rounds',nargs='*',type=int);args=p.parse_args()
    for file in sorted((ROOT/'configs').glob('*.json')):
        config=json.loads(file.read_text());mid=config['map_id']
        if args.maps and mid not in args.maps:continue
        source=ROOT/'sources'/f'{mid}-native-clock.json'
        clocks=json.loads(source.read_text()) if source.exists() else {}
        out=ROOT/'reports'/f'{mid}-boundary-audit.json';rows=json.loads(out.read_text()) if out.exists() else {}
        for rnd in config['rounds']:
            if args.rounds and rnd['round_num'] not in args.rounds:continue
            n=str(rnd['round_num']);rows[n]=audit(config,rnd,clocks.get(n,{}));atomic_json(out,rows)
            print(json.dumps(rows[n]),flush=True)


if __name__=='__main__':main()
