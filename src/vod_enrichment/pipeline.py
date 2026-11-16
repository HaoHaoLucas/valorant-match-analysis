"""Serial, resumable native-PTS scan -> refinement -> reviewable sidecar publication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from . import PIPELINE_VERSION
from .alignment import map_time,refinement_windows,segments_from
from .media import frames
from .replay import context
from .rings import read_ring
from .store import ROOT,asset_path,atomic_json,digest,round_dir,write_automatic
from .utilities import proposals,track_shapes
from .storage import cache_root


def _code_digest():
    names={'pipeline.py','rings.py','utilities.py','vision.py','alignment.py','schema.py','media.py','replay.py'}
    return digest({p.name:p.read_text(encoding='utf-8') for p in Path(__file__).parent.glob('*.py') if p.name in names})


def round_header_visible(frame,rnd):
    roi=frame[10:26,910:1010]
    mask=(roi.min(axis=2)>100)&((roi.max(axis=2).astype(int)-roi.min(axis=2))<55)
    ref=np.zeros((16,100),bool);ref.flat[rnd['header_template']['white_pixels']]=True
    intersection=int((mask&ref).sum())
    return intersection/max(1,int(ref.sum()))>.8 and intersection/max(1,int(mask.sum()))>.8


def fingerprint(config,path):
    st=path.stat()
    return digest({'config':config,'source_size':st.st_size,'source_mtime_ns':st.st_mtime_ns,
                   'pipeline':PIPELINE_VERSION,'code':_code_digest()})


def ultimate_records(samples,slots,asset_id,frame_ms,error_ms):
    records=[]
    for index,slot in enumerate(slots):
        previous=None
        for sample in samples:
            state=sample['ultimate'][index]
            at=sample['action_ms']
            key=None if state is None else (state['points'],state['required'],state['ready'])
            evidence={'asset_id':asset_id,'video_ms':sample['video_ms'],'frame_ms':frame_ms,
                      'crop':[int(slot['cx'])-25,int(slot['cy'])-25,51,51]}
            if previous and at<previous['end_ms']:
                previous['end_ms']=at
            # Merge equal consecutive observations, but never bridge missing frames or unknown states.
            if previous and previous['_key']==key and at-previous['end_ms']<=20:
                previous['end_ms']=at+200
                continue
            record={'id':f"ult-{slot['player_id']}-{int(sample['video_ms'])}",'player_id':slot['player_id'],
                    'start_ms':at,'end_ms':at+200,'points':None if state is None else state['points'],
                    'required':slot['required'],'ready':None if state is None else state['ready'],'active':None,
                    'use_window':None,'evidence':[evidence],
                    'quality':{'status':'unknown' if state is None else 'candidate','method':'observed',
                               'score':0 if state is None else state['score'],'time_error_ms':error_ms+200+frame_ms,
                               'spatial_error_percent':None,
                               'reason':'HUD hidden, slot changed or ambiguous ring' if state is None else 'Unvalidated ring decoder and coarse video alignment'},'_key':key}
            if previous and previous['ready'] is True and state and state['points']==0 and at-previous['end_ms']<=20:
                record['use_window']={'start_ms':previous['end_ms']-200,'end_ms':at+frame_ms}
                record['quality']['reason']='Candidate reset after ready; ult use vs special state requires review'
            records.append(record);previous=record
    for record in records:record.pop('_key')
    return records


def process_round(config,rnd,root=ROOT,refine=True):
    path=asset_path(config['video']['asset_id'],root)
    generation=fingerprint(config,path)
    directory=round_dir(config['map_id'],rnd['round_num'],root)
    published=directory/'automatic.json'
    if published.exists() and json.loads(published.read_text(encoding='utf-8'))['generation']==generation:
        return {'round':rnd['round_num'],'status':'cached'}
    cache=cache_root(root)/config['map_id']/f"r{rnd['round_num']:03d}-{generation[:16]}.json"
    segments=segments_from(rnd['segments'])
    frame_ms=1000/config['video']['fps']
    if cache.exists():
        scan=json.loads(cache.read_text(encoding='utf-8'))
    else:
        scan=[]
        for seg in segments:
            if seg.kind!='live':continue
            for pts,frame in frames(path,seg.video_start_ms,seg.video_end_ms,5):
                if frame.shape[:2]!=(config['native_height'],config['native_width']):
                    raise ValueError('Video dimensions differ from calibrated layout')
                mapped=map_time(segments,pts)
                state=[read_ring(frame,s) for s in config['slots']] if round_header_visible(frame,rnd) else [None]*10
                # Require the live HUD layout; replay cutaways remain unknown instead of becoming live observations.
                present=sum(v is not None for v in state)
                shapes=proposals(frame,config['minimap']) if present>=2 else []
                scan.append({'video_ms':pts,'action_ms':mapped[0],'ultimate':state,'shapes':shapes})
        atomic_json(cache,scan)
    ctx=context(config['map_id'],rnd['round_num'])
    changes=[]
    for i,(before,after) in enumerate(zip(scan,scan[1:])):
        if any(a is not None and b is not None and a['points']!=b['points'] for a,b in zip(before['ultimate'],after['ultimate'])):
            changes.append(after['video_ms'])
        if len(before['shapes'])!=len(after['shapes']) and i+3<len(scan) and all(len(s['shapes'])==len(after['shapes']) for s in scan[i+2:i+4]):
            changes.append(after['video_ms'])
    changes.extend(rnd['anchor_video_ms']+cast['action_ms'] for cast in ctx['casts'])
    refined=[]
    native_cache=cache.with_name(cache.stem+'-native.json')
    if refine and native_cache.exists():
        refined=json.loads(native_cache.read_text())
    elif refine and segments:
        for start,end in refinement_windows(changes,segments[0].video_start_ms,segments[-1].video_end_ms):
            for pts,frame in frames(path,start,end,None):
                mapped=map_time(segments,pts)
                if mapped is not None:
                    state=[read_ring(frame,s) for s in config['slots']] if round_header_visible(frame,rnd) else [None]*10
                    refined.append({'video_ms':pts,'action_ms':mapped[0],
                                    'ultimate':state,'shapes':proposals(frame,config['minimap']) if sum(v is not None for v in state)>=2 else []})
        atomic_json(native_cache,refined)
    # Actual native PTS replace duplicate sampled frames.
    combined={round(s['video_ms'],4):s for s in scan}
    combined.update({round(s['video_ms'],4):s for s in refined})
    all_samples=sorted(combined.values(),key=lambda s:s['video_ms'])
    error=max((s.error_ms for s in segments),default=0)
    ult=ultimate_records(all_samples,config['slots'],config['video']['asset_id'],frame_ms,error)
    utilities=track_shapes(all_samples,asset_id=config['video']['asset_id'],frame_ms=frame_ms,error_ms=error)
    for cast in ctx['casts']:
        # A cast is a review cue, never geometry or proof of activation at the caster's position.
        ev={'asset_id':config['video']['asset_id'],'video_ms':max(0,rnd['anchor_video_ms']+cast['action_ms']),'frame_ms':frame_ms}
        utilities.append({'id':cast['id'],'category':cast['category'],'ability_id':cast['ability_id'],
            'player_id':cast['player_id'],'cast_id':cast['id'],'evidence':[ev],'quality':{
                'status':'unknown','method':'inferred','score':0,'reason':'Existing cast cue; destination, deployment and activation not yet associated'},
            'active_intervals':[],'observed_intervals':[],'geometry_frames':[]})
    total=max(1,ctx['action_end_ms']*10)
    readable=sum(max(0,min(ctx['action_end_ms'],r['end_ms'])-max(0,r['start_ms'])) for r in ult if r['points'] is not None)
    data={'map_id':config['map_id'],'round_num':rnd['round_num'],'generation':generation,
          'source':{'asset_id':config['video']['asset_id'],'video_url':config['video']['source_url'],
                    'vods_id':config['vods_id'],'role':config['role'],'calibration_file':f"configs/{config['map_id']}.json",
                    'minimap_registration':config['minimap']},'alignment':rnd['segments'],
          'ultimate_timeline':ult,'utility_instances':utilities,'coverage':{
              'status':'candidate_only','scan_frames':len(scan),'refined_frames':len(refined),
              'readable_player_time_fraction':min(1,readable/total),'confirmed_player_time_fraction':0,
              'expected_players':10,'action_duration_ms':ctx['action_end_ms'],
              'utility_activation':'unverified','independent_validation':'pending',
              'time_error_interpretation':'nominal coarse alignment allowance, not independently measured accuracy',
              'replay_exclusion':'round header and HUD template gates; indistinguishable same-layout replay still requires review',
              'alignment_status':rnd['alignment_status'],'review_required':True}}
    write_automatic(data,root)
    return {'round':rnd['round_num'],'status':'processed','scan_frames':len(scan),'ult_records':len(ult),'utility_candidates':len(utilities)}


def main():
    import cv2
    cv2.setNumThreads(4)
    parser=argparse.ArgumentParser()
    parser.add_argument('--maps',nargs='*')
    parser.add_argument('--rounds',nargs='*',type=int)
    parser.add_argument('--no-refine',action='store_true',help='Diagnostic scan only; different cache generation')
    args=parser.parse_args()
    for config_path in sorted((ROOT/'configs').glob('*.json')):
        config=json.loads(config_path.read_text(encoding='utf-8'))
        if args.maps and config['map_id'] not in args.maps:continue
        config['refinement_enabled']=not args.no_refine
        for rnd in config['rounds']:
            if args.rounds and rnd['round_num'] not in args.rounds:continue
            print(json.dumps({'map_id':config['map_id'],**process_round(config,rnd,refine=not args.no_refine)}),flush=True)


if __name__=='__main__':main()
