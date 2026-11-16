"""Recover smoke footprints at observed Omen animation endpoints.

The arrival marker is a search seed only. A separately fitted, sustained grey
disc supplies the footprint. Map lines may cross a smoke, so local temporal
ring-to-disc evidence replaces a blanket static-line veto. Bright portraits,
colourful markers, overlapping arrivals and unreadable spans still abstain.
No duration prior or disappearance creates an active interval.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .alignment import map_time, segments_from
from .attribution_features import colour_masks
from .media import frames
from .omen_flight import read_overlay, DEVELOPMENT_MAPS
from .pipeline import round_header_visible
from .schema import RoundData, Utility
from .storage import cache_root
from .store import (ROOT, ConflictError, _visual_overlay, asset_path, atomic_json,
                    digest, locked, round_dir, visual_base, write_visual_attribution)
from .vision import project

VERSION = 'omen-endpoint-smoke-1'
PUBLICATION_VERSION = 'omen-smoke-publication-2'


def publication_fingerprint(endpoints, flight):
    return digest({'version': PUBLICATION_VERSION, 'endpoints': endpoints['fingerprint'],
                   'flight': flight['fingerprint']})


def fit_disc(roi, seed):
    """Fit a native edge around the endpoint; the icon radius is never copied."""
    cx, cy = seed
    x0, y0 = int(round(cx))-22, int(round(cy))-22
    if min(x0,y0) < 0 or x0+45 > roi.shape[1] or y0+45 > roi.shape[0]:
        return None
    patch=roi[y0:y0+45,x0:x0+45]
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(float)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    masks=colour_masks(patch);colour=masks['red']|masks['teal']
    yy,xx=np.ogrid[:45,:45];disk=(xx-22)**2+(yy-22)**2<81
    # Actual disc observations must follow loss of the coloured arrival glyph.
    if float(colour[disk].mean())>.18 or float((hsv[:,:,2][disk]>160).mean())>.15:
        return None
    if float(np.median(hsv[:,:,1][disk]))>65:
        return None
    angles=np.arange(72)*np.pi/36
    candidates=[]
    for dx in (-2,-1,0,1,2):
        for dy in (-2,-1,0,1,2):
            for radius in np.arange(10,16.1,.5):
                candidates.append((22+dx,22+dy,radius))
    params=np.asarray(candidates)
    radii=params[:,2,None,None]+np.array([-2,2])[None,:,None]
    px=np.rint(params[:,0,None,None]+radii*np.cos(angles)).astype(int)
    py=np.rint(params[:,1,None,None]+radii*np.sin(angles)).astype(int)
    values=gray[py,px]
    valid=~colour[py,px].any(axis=1)
    differences=values[:,1]-values[:,0]
    support=((differences>9)&valid).mean(axis=1)
    contrast=np.median(differences,axis=1)
    scores=support+np.clip(contrast,0,30)/100
    best=int(np.argmax(scores))
    if support[best]<.72 or contrast[best]<10:
        return None
    px,py,radius=params[best]
    # Require distributed edge support, not a single map line/half-circle.
    covered=((differences[best]>9)&valid[best]).reshape(8,9).mean(axis=1)
    if int((covered>=.45).sum())<7:
        return None
    return {'center_px':[float(x0+px),float(y0+py)],'radius_px':float(radius),
            'radial_support':float(support[best]),'radial_contrast':float(contrast[best]),
            'fit_method':'native circular edge fit seeded by observed arrival',
            'radius_is_inferred':True}


def observed_runs(samples):
    runs=[];current=[]
    for s in samples:
        good=s.get('live') and s.get('disc') is not None
        if not good or (current and (s['video_ms']-current[-1]['video_ms']>220
                                   or s['segment_id']!=current[-1]['segment_id'])):
            if current:runs.append(current)
            current=[]
        if good:current.append(s)
    if current:runs.append(current)
    return [r for r in runs if len(r)>=3 and r[-1]['video_ms']-r[0]['video_ms']>=200]


def input_fingerprint(flight, config):
    return digest({'version':VERSION,'flight_fingerprint':flight['fingerprint'],
                   'flight_result':digest(flight['records']),'minimap':config['minimap'],
                   'code':Path(__file__).read_text(encoding='utf-8')})


def scan_endpoints(flight, config, base, root=ROOT):
    segments=segments_from(base['alignment']);mid=flight['map_id'];number=flight['round_num']
    rnd=next(r for r in config['rounds'] if r['round_num']==number)
    source=asset_path(config['video']['asset_id'],root);x,y,w,h=config['minimap']['rect']
    frame_ms=1000/config['video']['fps'];records=[]
    by_id={r['id']:r for r in flight['records']}
    for detail in flight['diagnostics']:
        path=by_id[detail['id']];arrival=detail['motion']['arrival']
        if arrival is None:
            continue
        # Known same-colour destination overlaps are retained for review.
        overlaps=[d['id'] for d in flight['diagnostics'] if d['id']!=detail['id']
                  and d['motion']['arrival'] is not None
                  and abs(d['motion']['arrival']['video_window_ms'][1]-arrival['video_window_ms'][1])<2000
                  and math.dist(d['motion']['arrival']['point_px'],arrival['point_px'])<24]
        if overlaps:
            records.append({'path_id':path['id'],'status':'ambiguous_overlapping_arrivals','overlaps':overlaps})
            continue
        start=arrival['video_window_ms'][1];end=min(start+24000,path['samples'][-1]['video_ms']+20000)
        samples=[]
        for sid,segment in enumerate(segments):
            if segment.kind!='live' or segment.video_end_ms<=start or segment.video_start_ms>=end:
                continue
            for pts,frame in frames(source,max(start,segment.video_start_ms),min(end,segment.video_end_ms),5):
                mapped=map_time(segments,pts);live=mapped is not None and round_header_visible(frame,rnd)
                disc=fit_disc(frame[y:y+h,x:x+w],arrival['point_px']) if live else None
                samples.append({'video_ms':pts,'live':live,'segment_id':sid,
                                'action_ms':mapped[0] if mapped else None,'error_ms':mapped[1] if mapped else None,'disc':disc})
        runs=observed_runs(samples)
        # Native recheck brackets only the first ring -> readable disc change.
        # This is an appearance transition, never start-of-obstruction proof.
        native=[]
        if runs:
            earliest=runs[0][0]['video_ms']
            if 0<=earliest-path['samples'][-1]['video_ms']<=600:
                sid=runs[0][0]['segment_id'];segment=segments[sid]
                for pts,frame in frames(source,max(segment.video_start_ms,earliest-250),min(segment.video_end_ms,earliest+50),None):
                    mapped=map_time(segments,pts);live=mapped is not None and round_header_visible(frame,rnd)
                    native.append({'video_ms':pts,'live':live,'segment_id':sid,
                                   'action_ms':mapped[0] if mapped else None,'error_ms':mapped[1] if mapped else None,
                                   'disc':fit_disc(frame[y:y+h,x:x+w],arrival['point_px']) if live else None})
        indexed={round(s['video_ms'],5):s for s in [*samples,*native]}
        samples=sorted(indexed.values(),key=lambda s:s['video_ms']);runs=observed_runs(samples)
        # A late unrelated disc cannot inherit an earlier glyph's identity.
        linked=bool(runs and runs[0][0]['video_ms']-path['samples'][-1]['video_ms']<=600)
        if not linked:
            records.append({'path_id':path['id'],'status':'unknown','reason':'No contiguous ring-to-disc appearance after arrival',
                            'samples':samples})
            continue
        geometry=[];evidence=[];intervals=[]
        for run in runs:
            intervals.append({'start_ms':run[0]['action_ms'],'end_ms':run[-1]['action_ms']+frame_ms})
            for i,s in enumerate(run):
                disc=s['disc'];px,py=disc['center_px'];radius=disc['radius_px']
                points=project([[px+x,py+y],[px+x+radius,py+y]],config['minimap']['homography'])
                if points is None:continue
                ev={'asset_id':config['video']['asset_id'],'video_ms':s['video_ms'],'frame_ms':frame_ms,'crop':config['minimap']['rect']}
                quality={'status':'candidate','method':'inferred','score':min(.8,disc['radial_support']),
                         'time_error_ms':s['error_ms']+200+frame_ms,'spatial_error_percent':None,
                         'reason':'动画到达后在原视频重新拟合烟体边缘；圆形轮廓为推算，非动画图标半径，精度待独立验收。'}
                geometry.append({'action_ms':s['action_ms'],
                                 'valid_until_ms':run[i+1]['action_ms'] if i+1<len(run) else s['action_ms']+frame_ms,
                                 'geometry':{'kind':'circle','center':points[0],
                                             'radius':float(np.linalg.norm(np.asarray(points[1])-points[0]))},
                                 'evidence':ev,'quality':quality})
            evidence.extend(g['evidence'] for g in geometry[-len(run)::max(1,len(run)//3)])
        first=runs[0][0];previous=[s for s in samples if s['video_ms']<first['video_ms']]
        prior=previous[-1] if previous else None
        boundary={'earliest_ms':prior['video_ms'] if prior and prior['live'] else None,'latest_ms':first['video_ms']}
        records.append({'path_id':path['id'],'status':'observed','geometry_frames':geometry,'observed_intervals':intervals,
                        'evidence':evidence[:18],'appearance_video_window_ms':boundary,
                        'arrival':arrival,'association':path['association'],'identity':{'player_id':detail['player_id'],'cast_id':detail['cast_id']},
                        'samples':samples,'active_intervals':[]})
    return {'version':VERSION,'fingerprint':input_fingerprint(flight,config),'map_id':mid,'round_num':number,
            'flight_fingerprint':flight['fingerprint'],'records':records,'alignment_version':digest(base['alignment']),
            'coverage':{'arrivals_checked':len(records),'observed_footprints':sum(r['status']=='observed' for r in records),
                        'active_intervals_created':0,'research_confirmed':0}}


def matching_smokes(record, items):
    """Existing stable IDs at the same source-video arrival; never caster pos."""
    center=record['geometry_frames'][0]['geometry']['center']
    start=record['arrival']['video_window_ms'][0]
    end=max(f['evidence']['video_ms'] for f in record['geometry_frames'])
    matches=[]
    for item in items:
        frames_=item.get('geometry_frames',[])
        if item.get('category')!='smoke' or not frames_:
            continue
        temporal=[f for f in frames_ if start-300<=f['evidence']['video_ms']<=end]
        if not temporal:continue
        # Overlapping, mobile or multi-centre geometry stays separate.
        if all(f['geometry']['kind']=='circle' and math.dist(f['geometry']['center'],center)<=1.0 for f in frames_):
            matches.append(item['id'])
    return matches


def prepare(automatic, visual, attribution, flight, endpoints):
    if endpoints['flight_fingerprint']!=flight['fingerprint']:
        raise ConflictError('Endpoint evidence belongs to an older flight scan')
    current=_visual_overlay(automatic,visual)
    if attribution.get('base_digest')!=digest(current):
        raise ConflictError('Refresh stale attribution before smoke publication')
    if endpoints['alignment_version']!=digest(current['alignment']):
        raise ConflictError('Endpoint clock no longer matches visual observations')
    refined=copy.deepcopy(visual);owners=copy.deepcopy(attribution)
    indexed={u['id']:u for u in refined['utility_instances']};paths={r['id']:r for r in flight['records']}
    detail={r['id']:r for r in flight['diagnostics']};groups=[];conflicts=[]
    eligible=[r for r in endpoints['records'] if r['status']=='observed']
    matches={r['path_id']:matching_smokes(r,list(indexed.values())) for r in eligible}
    for r in eligible:
        path=paths[r['path_id']];identity=r['identity'];ids=matches[r['path_id']]
        if not identity['player_id'] or path['association']['status'] not in {'inferred','ambiguous'}:
            continue
        if any(set(ids)&set(matches[o['path_id']]) for o in eligible if o['path_id']!=r['path_id']):
            conflicts.append({'path_id':path['id'],'reason':'Competing arrivals overlap an existing visual record'});continue
        group='omen-smoke-'+path['id'].removeprefix('omen-flight-')
        if not ids:ids=[group]
        if any(owners['updates'].get(uid,{}).get('attribution',{}).get('status')=='reviewed' for uid in ids):
            conflicts.append({'path_id':path['id'],'reason':'Existing reviewed attribution and geometry retained'})
            continue
        if len(ids)>1 and any(indexed[uid].get('active_intervals') or indexed[uid]['quality']['status']=='confirmed' for uid in ids):
            conflicts.append({'path_id':path['id'],'reason':'Distinct lifecycle records require review before merging'})
            continue
        # Prefer a prior geometry with the closest independently fitted centre.
        center=r['geometry_frames'][0]['geometry']['center']
        previous=next((g for g in visual.get('coverage',{}).get('omen_smoke_recovery',{}).get('groups',[])
                       if g['path_id']==path['id'] and g['primary_id'] in ids),None)
        primary=previous['primary_id'] if previous else min(ids,key=lambda uid:
                    math.dist(indexed[uid]['geometry_frames'][0]['geometry']['center'],center) if uid in indexed else 0)
        legacy=sorted(set(uid for uid in ids if uid!=primary)
                      | {old_id for uid in ids for old_id in indexed.get(uid,{}).get('legacy_ids',[])})
        old=indexed.get(primary,{})
        item={**copy.deepcopy(old),'id':primary,'category':'smoke','player_id':None,'ability_id':None,'cast_id':None,
              'attribution':None,'geometry_frames':copy.deepcopy(r['geometry_frames']),
              'observed_intervals':copy.deepcopy(r['observed_intervals']),'evidence':copy.deepcopy(r['evidence']),
              'quality':copy.deepcopy(r['geometry_frames'][0]['quality']),'visual_status':'observed',
              'alignment_version':endpoints['alignment_version'],'compatible_ability_ids':['dark-cover'],
              'legacy_ids':legacy}
        item.setdefault('active_intervals',[]);item.setdefault('activation_state','unknown')
        item.setdefault('possible_active_intervals',[])
        item.setdefault('lifecycle_quality',{'status':'unknown','method':'observed','score':0,
                                            'reason':'烟体外观已观测；遮挡开始与结束尚未标定。'})
        Utility.model_validate(item);indexed[primary]=item
        ev=path['evidence']+r['evidence'][:3]
        candidates_=[{'cast_id':d['cast_id'],'player_id':d['player_id'],'ability_id':'dark-cover',
                      'retained':d['retained'],'reason':'; '.join(d['reasons']),
                      'rejection_reason':None if d['retained'] else '; '.join(d['reasons'])}
                     for d in detail[path['id']]['candidates']]
        patch={'player_id':identity['player_id'],'ability_id':'dark-cover','cast_id':identity['cast_id'],
               'attribution':{'status':'inferred','method':'rule','group_id':group,'candidates':candidates_,
                 'evidence':ev,'reason':'原视频移动烟标记与施放源点、队伍颜色相容；到达后同位置出现可读烟体。生效时间独立确认。',
                 'features':{'omen_flight':{'path_id':path['id'],'fingerprint':flight['fingerprint'],
                             'observed_samples':len(path['samples']),'arrival_video_window_ms':r['arrival']['video_window_ms'],
                             'appearance_video_window_ms':r['appearance_video_window_ms'],
                             'linked_visual_ids':[primary,*legacy],'source_is_directly_observed':False},'accepted':True}}}
        # Collapse duplicate detections into one stable visual instance. Historical
        # corrections and deep links continue to resolve through the alias map.
        for uid in ids:
            if uid!=primary:
                indexed.pop(uid,None)
                owners['updates'].pop(uid,None)
                refined.setdefault('id_aliases',{})[uid]=primary
        owners['updates'][primary]=patch
        groups.append({'group_id':group,'primary_id':primary,'visual_ids':[primary,*legacy],'path_id':path['id'],
                       'player_id':identity['player_id'],'cast_id':identity['cast_id']})
    refined['utility_instances']=list(indexed.values())
    publication=publication_fingerprint(endpoints,flight)
    refined.setdefault('coverage',{})['omen_smoke_recovery']={'fingerprint':publication,'groups':groups,'conflicts':conflicts,
                                                             'observed_groups':len(groups),'active_intervals_created':0}
    refined.setdefault('source',{})['omen_smoke_version']=PUBLICATION_VERSION
    owners['base_digest']=digest(_visual_overlay(automatic,refined))
    owners['omen_smoke_fingerprint']=publication
    # Other ability families and existing manual journals remain untouched.
    proposed=_visual_overlay(automatic,refined)
    for u in proposed['utility_instances']:
        if u['id'] in owners['updates']:u.update(copy.deepcopy(owners['updates'][u['id']]))
    RoundData.model_validate(proposed)
    return refined,owners


def process_round(map_id,round_num,root=ROOT,*,force=False):
    if map_id not in DEVELOPMENT_MAPS:raise ValueError('Unfrozen endpoint scanner cannot process holdout')
    directory=round_dir(map_id,round_num,root)
    read=lambda name:json.loads((directory/name).read_text(encoding='utf-8'))
    config=json.loads((root/'configs'/f'{map_id}.json').read_text(encoding='utf-8'))
    automatic,visual,attribution=[read(n) for n in ('automatic.json','visual.json','attribution.json')]
    base=visual_base(automatic,directory);flight=read_overlay(map_id,round_num,config,base,root)
    if flight['status']!='processed':raise ValueError('Current native Omen flight scan required')
    path=directory/'omen-endpoints.json';expected=input_fingerprint(flight,config)
    endpoints=read('omen-endpoints.json') if path.exists() else {}
    if force or endpoints.get('fingerprint')!=expected:
        endpoints=scan_endpoints(flight,config,base,root)
        with locked(directory):
            now=read_overlay(map_id,round_num,config,visual_base(read('automatic.json'),directory),root)
            if now.get('fingerprint')!=flight['fingerprint']:raise ConflictError('Flight changed during endpoint scan')
            atomic_json(directory/'omen-endpoint-generations'/f'{digest(endpoints)}.json',endpoints)
            atomic_json(path,endpoints)
        atomic_json(cache_root(root)/'omen-endpoints'/map_id/f'r{round_num:03d}-{expected[:16]}.json',endpoints)
    publication=publication_fingerprint(endpoints,flight)
    prior=visual.get('coverage',{}).get('omen_smoke_recovery',{})
    if (prior.get('fingerprint')==publication and attribution.get('omen_smoke_fingerprint')==publication
            and attribution.get('base_digest')==digest(base)):
        from .skill_events import process_round as skills
        skills(map_id,round_num,root)
        return {'map_id':map_id,'round_num':round_num,'status':'cached',**endpoints['coverage'],'groups':prior['observed_groups']}
    new_visual,new_owners=prepare(automatic,visual,attribution,flight,endpoints)
    write_visual_attribution(map_id,round_num,new_visual,new_owners,digest(visual),digest(attribution),root)
    from .skill_events import process_round as skills
    skills(map_id,round_num,root)
    return {'map_id':map_id,'round_num':round_num,'status':'processed',**endpoints['coverage'],
            'groups':new_visual['coverage']['omen_smoke_recovery']['observed_groups']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--map',required=True)
    parser.add_argument('--rounds',nargs='+',type=int,required=True);parser.add_argument('--force',action='store_true')
    args=parser.parse_args();cv2.setNumThreads(4)
    for n in args.rounds:print(json.dumps(process_round(args.map,n,force=args.force)),flush=True)


if __name__=='__main__':main()
