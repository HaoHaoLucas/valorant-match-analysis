"""Verify website anchors against visible round labels and recover missing entries."""
import json
import sys
from statistics import median

from .header import HeaderReader
from .media import frames
from .store import ROOT,asset_path,atomic_json


def main():
    reader=HeaderReader()
    sources={str(v['series_id']):v for v in json.loads((ROOT/'acquisition.json').read_text())}
    for series,vods in [('270','1714'),('274','1740')]:
        remote=json.loads((ROOT/'sources'/f'{vods}.json').read_text())[0]
        path=asset_path(sources[series]['asset_id'])
        for index,stamps in enumerate(remote['timestamps']):
            mid=f'{series}-m{index+1}'
            out=ROOT/'sources'/f'{mid}-header-alignment.json'
            if out.exists() and '--force' not in sys.argv:
                readings=json.loads(out.read_text())['readings']
            else:
                readings=[]
                times=[s['start_time']*1000+3000 for s in stamps]
                if mid=='270-m1': times.extend(range(3110000,3890000,10000))
                if mid=='270-m2': times.extend(range(4020000,4450000,10000))
                for time in sorted(set(times)):
                    pts,frame=next(frames(path,time,time+2000,None))
                    row=reader.read(frame)
                    readings.append({'video_ms':pts,**row})
            grouped={}
            for row in readings:
                if ('ROUND' in row['text'] or 'OVERTIME' in row['text']) and len(row.get('scores',{}))==2:
                    row['round_num']=sum(row['scores'].values())+1
                n,clock=row['round_num'],row['clock_seconds']
                if n is not None and clock is not None and 70<=clock<100:
                    grouped.setdefault(n,[]).append(row['video_ms']-(100-clock)*1000)
            anchors={str(n):{'video_ms':median(values),'clock_anchor_spread_ms':max(values)-min(values),
                            'error_ms':1500,'status':'candidate','observations':len(values)} for n,values in grouped.items()}
            atomic_json(out,{'map_id':mid,'anchors':anchors,'readings':readings,
                            'reason':'Round label verified by local OCR; integer clock alignment is not 0.1-second validation'})
            print(mid,'anchors',sorted(map(int,anchors)),flush=True)


if __name__=='__main__':main()
