"""Native held-out evidence without displaying automatic ownership predictions."""
import json
import argparse
import cv2
import numpy as np
from .alignment import map_time, segments_from
from .attribution import desired_frames
from .store import ROOT, asset_path, atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--calibration-smokes',action='store_true');args=parser.parse_args()
    if args.calibration_smokes:
        from .replay import context
        config=json.loads((ROOT/'configs/270-m2.json').read_text());refs=[]
        for rnd in config['rounds'][:10]:
            casts=[c for c in context('270-m2',rnd['round_num'])['casts'] if c['ability_id']=='cove' and c['action_ms']>=0]
            if not casts:continue
            c=casts[0];at=c['action_ms']
            segment=next((s for s in rnd['segments'] if s['kind']=='live' and s['action_start_ms']<=at<s['action_end_ms']),None)
            if not segment:continue
            pts=segment['video_start_ms']+(at-segment['action_start_ms'])/(segment['action_end_ms']-segment['action_start_ms'])*(segment['video_end_ms']-segment['video_start_ms'])
            refs.append({'reference_id':f"calibration-smoke-{rnd['round_num']:02d}",'map_id':'270-m2','round_num':rnd['round_num'],'kind':'smoke','prompt_cast_id':c['id'],'ability_id':c['ability_id'],'source_video_ms':pts,'asset_id':config['video']['asset_id']})
        output=ROOT/'validation/calibration-smoke-evidence';output.mkdir(exist_ok=True)
        atomic_json(output/'manifest.json',refs)
    else:
        refs=[json.loads(line) for line in (ROOT/'validation/attribution-reference.jsonl').read_text().splitlines()]
        output=ROOT/'validation/attribution-evidence';output.mkdir(exist_ok=True)
    for ref in refs:
        path=output/f"{ref['reference_id']}.json"
        if path.exists():continue
        config=json.loads((ROOT/'configs'/f"{ref['map_id']}.json").read_text())
        rnd=next(r for r in config['rounds'] if r['round_num']==ref['round_num'])
        source=ref['source_video_ms']
        # Pre-video deployments retain unknown deployment evidence. Look at later live
        # frames for the visible instance, without extrapolating the deployment PTS.
        times=[rnd['anchor_video_ms']+t for t in (1000,5000,15000)] if source is None else [source+t for t in (-500,2500,6500)]
        segments=segments_from(rnd['segments'])
        times=[t for t in times if map_time(segments,t) is not None]
        tiles=[];evidence=[]
        x,y,w,h=config['minimap']['rect']
        for pts,frame in desired_frames(asset_path(ref['asset_id']),times):
            at=map_time(segments,pts)[0]
            tile=np.zeros((h+52,w,3),np.uint8);tile[52:]=frame[y:y+h,x:x+w]
            cv2.putText(tile,f"{ref['map_id']} r{ref['round_num']} / {ref['reference_id']}",(3,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            cv2.putText(tile,f"video {pts/1000:.3f}s action {at/1000:.3f}s",(3,37),cv2.FONT_HERSHEY_SIMPLEX,.4,(220,220,220),1)
            tiles.append(tile);evidence.append({'asset_id':ref['asset_id'],'video_ms':pts,'action_ms':at,'crop':[x,y,w,h]})
        if tiles:cv2.imwrite(str(output/f"{ref['reference_id']}.png"),np.hstack(tiles))
        atomic_json(path,{'reference_id':ref['reference_id'],'evidence':evidence,'predictions_shown':False,
                          'deployment_outside_video':source is None})
        print(ref['reference_id'],flush=True)


if __name__=='__main__':main()
