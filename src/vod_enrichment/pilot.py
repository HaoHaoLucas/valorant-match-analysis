"""Prepare the two real, published pilot series from saved public source metadata."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .alignment import Segment
from .calibration import calibrate_overview, calibrate_slots
from .media import frames
from .replay import REPO, load_replay
from .rings import name_visible
from .store import ROOT, asset_path, atomic_json

PILOTS = [
    ("270", "1714", "calibration", ["2361","727","124290","296","31516","119279","10636","94","10612","41774"]),
    ("274", "1740", "validation", ["2361","727","124290","296","31516","2704","32337","32729","43258","13678"]),
]


def prepare(root: Path = ROOT):
    acquired={str(v['series_id']):v for v in json.loads((root/'acquisition.json').read_text())}
    for series,vods,role,ids in PILOTS:
        remote=json.loads((root/'sources'/f'{vods}.json').read_text(encoding='utf-8'))[0]
        source=acquired[series]
        path=asset_path(source['asset_id'],root)
        for index, timestamps in enumerate(remote['timestamps']):
            mid=f'{series}-m{index+1}'
            row,replay=load_replay(mid)
            anchors=json.loads((root/'sources'/f'{mid}-header-alignment.json').read_text())['anchors']
            if set(map(int,anchors))!=set(r['roundNum'] for r in replay['rounds']):
                raise ValueError(f'{mid}: missing verified header anchors')
            pts,frame=next(frames(path,timestamps[0]['start_time']*1000+2000,timestamps[0]['start_time']*1000+4000,None))
            image=root/'research'/f'{mid}-calibration.png'
            image.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(image),frame)
            ordered_ids=ids[5:]+ids[:5] if mid=='270-m2' else ids
            slots=calibrate_slots(frame,ordered_ids)
            half_time=anchors['13']['video_ms']+3000
            half_pts,half=next(frames(path,half_time,half_time+2000,None))
            half_check=[name_visible(half,s['name_template']) for s in slots]
            cv2.imwrite(str(root/'research'/f'{mid}-second-half.png'),half)
            overview=calibrate_overview(frame,REPO/'web/public/minimaps'/f"{replay['map']}.png")
            rounds=[]
            for i,rnd in enumerate(replay['rounds']):
                anchor=float(anchors[str(rnd['roundNum'])]['video_ms'])
                end=float(rnd['durationMs']-rnd['freezetimeEndT'])
                # Site durations can omit action; use RIB duration, bounded by next live round.
                limit=anchors[str(rnd['roundNum']+1)]['video_ms']-5000 if i+1<len(replay['rounds']) else source['duration_ms']
                video_start=max(0,anchor-min(30000,float(rnd['freezetimeEndT'])))
                video_end=min(anchor+end+3000,limit)
                header_pts,header_frame=next(frames(path,anchor+2000,anchor+4000,None))
                header=header_frame[10:26,910:1010]
                header_mask=(header.min(axis=2)>100)&((header.max(axis=2).astype(int)-header.min(axis=2))<55)
                rounds.append({'round_num':rnd['roundNum'],'anchor_video_ms':anchor,
                    'raw_freezetime_end_t':rnd['freezetimeEndT'],'action_end_ms':end,
                    'segments':[asdict(Segment(video_start,video_end,video_start-anchor,video_end-anchor,1500))],
                    'alignment_status':'coarse_index_only',
                    'header_template':{'white_pixels':np.flatnonzero(header_mask).tolist(),'video_ms':header_pts},
                    'alignment_reason':'Website whole-second anchor; HUD/event alignment not independently verified'})
            config={'map_id':mid,'role':role,'vods_id':vods,'video':source,'slots':slots,'minimap':overview,
                    'calibration_video_ms':pts,'second_half_video_ms':half_pts,'second_half_name_checks':half_check,
                    'slot_binding_method':'manually inspected source HUD names joined to stable RIB roster',
                    'rounds':rounds,'native_width':1920,'native_height':1080,'version':'americas-rings-1'}
            atomic_json(root/'configs'/f'{mid}.json',config)
            print(json.dumps({'map_id':mid,'costs':[s['required'] for s in slots],
                  'half_checks':half_check,'minimap':overview['rect']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    prepare()
