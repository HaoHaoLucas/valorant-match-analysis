"""Contact sheets of transition predictions for review, never reference labels."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .attribution import desired_frames
from .attribution_features import inverse_points
from .smoke_transition import requests
from .storage import cache_root
from .store import ROOT,asset_path,atomic_json


def export(maps):
    out=cache_root(ROOT).parent/'smoke-transition-evidence';out.mkdir(exist_ok=True)
    manifest=[]
    for mid in maps:
        config=json.loads((ROOT/'configs'/f'{mid}.json').read_text());x,y,w,h=config['minimap']['rect']
        for file in sorted((cache_root(ROOT)/'smoke-transition'/mid).glob('r*-result.json')):
            data=json.loads(file.read_text());overlay=data['overlay']
            n=overlay['round_num'];base=json.loads((ROOT/f'maps/{mid}/r{n:03d}/automatic.json').read_text())
            original=json.loads(file.with_name(f'r{n:03d}-input.json').read_text())
            native=cache_root(ROOT)/'attribution'/mid/f"r{n:03d}-{original['feature_fingerprint'][:20]}.json"
            native_records=json.loads(native.read_text())['records'] if native.exists() else {}
            targets={t['id']:t for t in requests(base,original,native_records)}
            for uid,found in data['diagnostics'].items():
                patch=overlay['updates'][uid]
                if found['status']!='supported' or patch['attribution']['status']!='inferred':continue
                times=[found['marker_video_ms'][0],found['marker_video_ms'][-1],found['grey_video_ms'][0],found['grey_video_ms'][-1]]
                tiles=[];crops=[];cx,cy=np.rint(inverse_points([targets[uid]['geometry']['center']],config['minimap'])[0]).astype(int)
                for pts,frame in desired_frames(asset_path(config['video']['asset_id']),times):
                    tile=np.zeros((h+45,w,3),np.uint8);tile[45:]=frame[y:y+h,x:x+w]
                    cv2.putText(tile,f"{mid} r{overlay['round_num']} {patch['player_id']} {patch['ability_id']}",(3,17),0,.4,(255,255,255),1)
                    cv2.putText(tile,f'video {pts/1000:.3f}s',(3,36),0,.4,(255,255,255),1);tiles.append(tile)
                    crops.append(cv2.resize(frame[cy-24:cy+25,cx-24:cx+25],(196,196),interpolation=cv2.INTER_NEAREST))
                dest=out/f'{mid}-{file.stem}-{uid}.png'
                if tiles and not cv2.imwrite(str(dest),np.hstack(tiles)):raise OSError(f'Could not write {dest}')
                crop_dest=dest.with_name(dest.stem+'-crop.png')
                if crops and not cv2.imwrite(str(crop_dest),np.hstack(crops)):raise OSError(f'Could not write {crop_dest}')
                manifest.append({'map_id':mid,'round_num':overlay['round_num'],'record_id':uid,'player_id':patch['player_id'],
                                 'ability_id':patch['ability_id'],'cast_id':patch['cast_id'],'evidence':patch['attribution']['evidence'],
                                 'sheet':str(dest),'crop_sheet':str(crop_dest),'plot_geometry':targets[uid]['geometry'],'predictions_shown':True})
    atomic_json(out/('manifest-'+','.join(maps)+'.json'),manifest)
    print(json.dumps({'instances':len(manifest),'directory':str(out)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('maps',nargs='+');a=p.parse_args();export(a.maps)
