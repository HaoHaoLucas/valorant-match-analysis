"""Native clock-edge diagnostics. Fit precision is not independent event accuracy."""
from __future__ import annotations
import argparse
import json
import statistics
import cv2
import numpy as np
from .header import HeaderReader
from .media import frames
from .store import ROOT,asset_path,atomic_json


def clock_mask(frame):
    if frame.shape[:2] != (1080, 1920):
        frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    roi=frame[29:64,925:990]
    return ((roi.min(axis=2)>180)&((roi.max(axis=2).astype(int)-roi.min(axis=2))<65)).astype(np.uint8)


def similarity(a,b):
    return float((a&b).sum()/max(1,(a|b).sum()))


def refine(reader,path,config,rnd):
    anchor=rnd['anchor_video_ms'];templates=[]
    for offset in (1200,2200,3200,4200):
        sample=next(frames(path,anchor+offset,anchor+offset+1000,None), None)
        if sample is None:
            return {"status":"unknown","reason":"No native calibration frame in segment"}
        pts,frame=sample
        header=reader.read(frame)
        if header['round_num']!=rnd['round_num'] or header['clock_seconds'] is None:return {'status':'unknown','reason':'Round/clock unreadable at calibration frames'}
        templates.append((pts,header['clock_seconds'],clock_mask(frame)))
    edges=[]
    for before,after in zip(templates,templates[1:]):
        if before[1]-after[1]!=1 or not 85<=after[1]<=99:continue
        difference=before[2]!=after[2]
        if difference.sum()<10:continue
        samples=[]
        for pts,frame in frames(path,before[0],after[0]+100,None):
            mask=clock_mask(frame)
            old=float((mask[difference]==before[2][difference]).mean())
            new=float((mask[difference]==after[2][difference]).mean()) if similarity(mask,after[2])>.8 else 0
            samples.append((pts,old,new))
        for i,(pts,old,new) in enumerate(samples[:-2]):
            if new>.8 and new>old+.08 and all(v[2]>.8 and v[2]>v[1]+.08 for v in samples[i:i+3]):
                # Countdown display is floor-based. This convention still needs raw-event cross-checks.
                edges.append({'video_ms':pts,'clock_before':before[1],'clock_after':after[1],
                              'anchor_video_ms':pts-(100-before[1])*1000,'similarity':new})
                break
    if len(edges)<2:return {'status':'unknown','reason':'Fewer than two stable native clock transitions','edges':edges}
    values=[e['anchor_video_ms'] for e in edges];spread=max(values)-min(values)
    return {'status':'candidate' if spread<=40 and abs(statistics.median(values)-anchor)<=2000 else 'unknown','anchor_video_ms':statistics.median(values),
            'old_anchor_video_ms':anchor,'shift_ms':statistics.median(values)-anchor,
            'tick_fit_spread_ms':spread,'native_frame_ms':1000/config['video']['fps'],'edges':edges,
            'reason':'Clock tick fit only; broadcast HUD latency and raw freeze alignment need independent verification'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='*');p.add_argument('--rounds',nargs='*',type=int);args=p.parse_args()
    reader=HeaderReader();cv2.setNumThreads(4)
    for config_path in sorted((ROOT/'configs').glob('*.json')):
        config=json.loads(config_path.read_text());mid=config['map_id']
        if args.maps and mid not in args.maps:continue
        path=asset_path(config['video']['asset_id'])
        out=ROOT/'sources'/f'{mid}-native-clock.json';rows=json.loads(out.read_text()) if out.exists() else {}
        for rnd in config['rounds']:
            if args.rounds and rnd['round_num'] not in args.rounds:continue
            n=str(rnd['round_num'])
            if n in rows and rows[n]['status']=='candidate':continue
            rows[n]=refine(reader,path,config,rnd);atomic_json(out,rows)
            print(json.dumps({'map_id':mid,'round_num':int(n),'status':rows[n]['status'],'shift_ms':rows[n].get('shift_ms')}),flush=True)


if __name__=='__main__':main()
