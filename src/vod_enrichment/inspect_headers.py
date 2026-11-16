"""Diagnostic contact sheets, not ground-truth annotations."""
import json
import cv2
import numpy as np
from .media import frames
from .store import ROOT,asset_path


def main():
    sources={str(v['series_id']):v for v in json.loads((ROOT/'acquisition.json').read_text())}
    for series,vods in [('270','1714'),('274','1740')]:
        remote=json.loads((ROOT/'sources'/f'{vods}.json').read_text())[0]
        for mi,stamps in enumerate(remote['timestamps']):
            tiles=[]
            for i,s in enumerate(stamps):
                t,f=next(frames(asset_path(sources[series]['asset_id']),s['start_time']*1000+3000,s['start_time']*1000+5000,None))
                tile=np.zeros((110,380,3),np.uint8)
                tile[:75]=f[:75,770:1150]
                cv2.putText(tile,f"index {i+1} at {t/1000:.2f}s",(5,98),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                tiles.append(tile)
            canvas=np.zeros((((len(tiles)+3)//4)*110,380*4,3),np.uint8)
            for i,tile in enumerate(tiles):
                y,x=divmod(i,4);canvas[y*110:(y+1)*110,x*380:(x+1)*380]=tile
            cv2.imwrite(str(ROOT/'research'/f'{series}-m{mi+1}-headers.png'),canvas)
            print(series,mi+1,flush=True)


if __name__=='__main__':
    main()
