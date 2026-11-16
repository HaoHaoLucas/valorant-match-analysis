"""Offline YOLO + ByteTrack. No model imports occur in API code paths."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from . import store, smoke_artifacts
from .smoke_dataset import ROOT, read, sha256
from .smoke_registry import CLASSES, RULES, compatible

VERSION='smoke-yolo-3'


class ObservedTimeTracker:
    """ByteTrack association with expiration measured in actual video PTS.

    Native refinement and coarse retrieval have different update rates. The
    library's frame-count timeout must not decide identity across those rates.
    Only actual detections refresh last_seen; Kalman predictions never do.
    """
    def __init__(self, args, max_gap_ms=500):
        from ultralytics.trackers.byte_tracker import BYTETracker
        self.tracker=BYTETracker(args,frame_rate=30)
        self.tracker.max_time_lost=10**9
        self.max_gap_ms=max_gap_ms
        self.last_seen={}

    def update(self, boxes, pts):
        tracker=self.tracker
        expired=[]
        for collection in ('tracked_stracks','lost_stracks'):
            keep=[]
            for track in getattr(tracker,collection):
                last=self.last_seen.get(track.track_id)
                if last is not None and pts-last>self.max_gap_ms:
                    track.mark_removed();expired.append(track)
                    self.last_seen.pop(track.track_id,None)
                else:keep.append(track)
            setattr(tracker,collection,keep)
        tracker.removed_stracks.extend(expired)
        result=tracker.update(boxes)
        for track in tracker.tracked_stracks:
            if track.frame_id==tracker.frame_id:
                self.last_seen[track.track_id]=pts
        active={t.track_id for t in tracker.tracked_stracks+tracker.lost_stracks}
        self.last_seen={key:value for key,value in self.last_seen.items() if key in active}
        return result


def model_metadata(path, *, role='smoke'):
    value=read(path)
    classes=(value or {}).get('classes',[])
    if role == 'omen_context':
        if value is None or value.get('role') != role or len(classes) != 2 or set(classes) != {'moving_marker', 'player_icon'}:
            raise ValueError('A trained Omen context model with marker and player classes is required')
    elif role != 'smoke':
        raise ValueError('Unknown model role')
    elif (classes!=['smoke_body'] and (len(classes)!=len(CLASSES) or set(classes)!=set(CLASSES))):
        raise ValueError('A trained single-body or five-class smoke model is required; generic COCO weights are not smoke evidence')
    weights=Path(value['weights'])
    if not weights.is_file() or sha256(weights)!=value['model_sha256']:
        raise ValueError('Model weight hash mismatch')
    return value


def merge_windows(windows):
    out=[]
    for a,b in sorted(windows):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out


def trace(samples, classes=CLASSES):
    """Return observed boxes only; tracker extrapolations never become samples."""
    import numpy as np
    from ultralytics.engine.results import Boxes
    args=SimpleNamespace(track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25,
                         track_buffer=5,match_thresh=.8,fuse_score=True)
    tracks={}; trackers={}; epoch=0; last=None; last_segment=None
    for frame in sorted(samples,key=lambda f:f['video_ms']):
        pts=frame['video_ms']
        if (last is None or pts-last>500 or not frame['valid'] or frame['segment']!=last_segment):
            trackers={i:ObservedTimeTracker(args) for i in range(len(classes))};epoch+=1
        last=pts;last_segment=frame['segment']
        if not frame['valid']:continue
        for cls,tracker in trackers.items():
            hits=[h for h in frame['hits'] if h['class_id']==cls]
            values=np.asarray([[*h['box'],h['confidence'],cls] for h in hits],dtype=np.float32).reshape(-1,6)
            output=tracker.update(Boxes(values,frame['shape']),pts)
            for item in output:
                index=int(item[-1])
                if index<0 or index>=len(hits):continue
                hit=hits[index]
                key=f'{epoch}-{cls}-{int(item[4])}'
                t=tracks.setdefault(key,{'id':key,'epoch':epoch,'class_name':classes[cls],'samples':[]})
                t['samples'].append({**hit,'video_ms':pts,'action_ms':frame['action_ms'],
                                     'alignment_error_ms':frame['alignment_error_ms'], 'segment':frame['segment']})
    return list(tracks.values())


def stationary(samples, tolerance=4):
    """Split moving or reappearing bodies; do not merge episodes by proximity."""
    out=[];current=[]
    for s in samples:
        center=[median(p['center_native'][k] for p in current) for k in (0,1)] if current else s['center_native']
        if current and (s['video_ms']-current[-1]['video_ms']>500 or math.dist(center,s['center_native'])>tolerance):
            if len(current)>=3 and current[-1]['video_ms']-current[0]['video_ms']>=150:out.append(current)
            current=[]
        current.append(s)
    if len(current)>=3 and current[-1]['video_ms']-current[0]['video_ms']>=150:out.append(current)
    return out


def existing_markers(mid, number, cfg, payload, samples, root):
    """Reuse only current Omen paths; reject paths crossing invalid video/gaps."""
    from . import omen_flight
    from .attribution_features import inverse_points
    overlay=omen_flight.read_overlay(mid,number,cfg,payload,root)
    if overlay.get('status')!='processed':return [],overlay.get('status','not_processed')
    epochs=[];epoch=0;last=None;segment=None
    for f in sorted(samples,key=lambda s:s['video_ms']):
        if last is None or f['video_ms']-last>500 or not f['valid'] or f['segment']!=segment:epoch+=1
        last=f['video_ms'];segment=f['segment'];epochs.append((f,epoch))
    tracks=[]
    for path in overlay.get('records',[]):
        observations=path.get('samples',[])
        if len(observations)<3:continue
        a,b=observations[0]['video_ms'],observations[-1]['video_ms']
        frames=[(f,e) for f,e in epochs if a-100<=f['video_ms']<=b+100]
        if not frames or any(not f['valid'] for f,e in frames) or len({e for f,e in frames})!=1:continue
        if frames[0][0]['video_ms']>a+100 or frames[-1][0]['video_ms']<b-100:continue
        if any(y['video_ms']-x['video_ms']>500 for x,y in zip(observations,observations[1:])):continue
        points=inverse_points([s['point'] for s in observations],cfg['minimap'])
        tracks.append({'id':path['id'],'epoch':frames[0][1],'class_name':'moving_marker',
                       'source_association':path.get('association'),
                       'samples':[dict(s,center_native=[float(v) for v in p],segment=frames[0][0]['segment']) for s,p in zip(observations,points)]})
    return tracks,'processed'


def candidates_for(samples, class_name, ctx, team=None):
    start=samples[0]['action_ms'];end=samples[-1]['action_ms']
    if start is None or end is None:return []
    actors={p['player_id']:p for p in ctx['players']}
    result=[]
    for c in ctx['casts']:
        if c['ability_id'] not in compatible(class_name):continue
        rule=RULES[c['ability_id']];player=actors.get(c['player_id'],{})
        if player.get('agent')!=rule.agent or (team and player.get('team')!=team):continue
        # Wide retrieval window only. Neither duration nor time-nearest resolves identity.
        if c['action_ms']>end+2000:continue
        if not rule.persistent and c['action_ms']<start-30000:continue
        result.append(c['id'])
    return result


def path_roots(marker, ctx, config):
    """Keep competing non-smoke releases: a generic marker has no ability ID."""
    # A current Omen overlay can already establish an occluded origin from its
    # observed path corridor. Preserve that evidence instead of requiring the
    # first visible point to be the caster's exact position a second time.
    inherited=marker.get('source_association') or {}
    ids=inherited.get('candidate_cast_ids',[])
    if inherited.get('status') in {'inferred','reviewed'} and len(ids)==1:
        roots=[c for c in ctx.get('ability_casts',ctx['casts'])
               if c['id'] in ids and c['ability_id']=='dark-cover']
        if len(roots)==1:return roots
    from .attribution_features import inverse_points
    from src.team_analysis.minimap import rib_to_plot
    a=marker['samples'][0]
    if a['action_ms'] is None:return []
    result=[]
    for c in ctx.get('ability_casts',ctx['casts']):
        pos=c.get('cast_pos_rib')
        if not pos or abs(a['action_ms']-c['action_ms'])>2000:continue
        plot=rib_to_plot(pos['x'],pos['y'],ctx['geometry']['bounds'],ctx['map_name'])
        origin=inverse_points([plot],config['minimap'])[0]
        if math.dist(origin,a['center_native'])<=6:result.append(c)
    return result


def positions(tracks, ctx, config, alignment, palette=None):
    from .vision import project
    casts={c['id']:c for c in ctx['casts']};players={p['player_id']:p for p in ctx['players']}
    palette=palette or {};rows=[]
    frame_ms=1000/config['video']['fps']
    markers=[t for t in tracks if t['class_name']=='moving_marker']
    devices=[t for t in tracks if t['class_name'] in {'deployed_device','astra_star'}]
    for t in tracks:
        if t['class_name'] not in {'smoke_body','cage_body'}:continue
        for run in stationary(t['samples']):
            first,last=run[0],run[-1]
            native=[median(s['center_native'][k] for s in run) for k in (0,1)]
            point=project([native],config['minimap']['homography'])
            if point is None:continue
            colours=Counter(s.get('colour') for s in run if s.get('colour') and s.get('team_colour_verified'))
            colour=colours.most_common(1)[0][0] if colours and colours.most_common(1)[0][1]>=.8*len(run) else None
            team=next((team for team,c in palette.items() if c==colour),None) if colour else None
            ids=candidates_for(run,t['class_name'],ctx,team);supported=set();paths=[]
            for marker in markers:
                a,b=marker['samples'][0],marker['samples'][-1]
                if marker.get('epoch')!=t.get('epoch') or b['segment']!=first['segment'] or not -100<=first['video_ms']-b['video_ms']<=2000 or math.dist(native,b['center_native'])>5:
                    continue
                roots=path_roots(marker,ctx,config)
                compatible_roots=[c['id'] for c in roots if c['id'] in ids and c['ability_id'] in compatible('moving_marker')]
                if len(compatible_roots)!=len(roots):continue
                if compatible_roots:
                    supported.update(compatible_roots);paths.append(marker['id'])
            for device in devices:
                before=[s for s in device['samples'] if s['video_ms']<=first['video_ms']]
                if not before or device.get('epoch')!=t.get('epoch'):continue
                d=before[-1]
                if d['segment']!=first['segment'] or first['video_ms']-d['video_ms']>500 or math.dist(d['center_native'],native)>5:continue
                paths.append('deployment-'+device['id'])
                # Delayed triggers are linked through an observed deployment,
                # not by extending the body-to-cast time window indefinitely.
                for marker in markers:
                    b=marker['samples'][-1];initial=device['samples'][0]
                    if marker.get('epoch')!=device.get('epoch') or not -100<=initial['video_ms']-b['video_ms']<=2000 or math.dist(initial['center_native'],b['center_native'])>5:continue
                    roots=path_roots(marker,ctx,config)
                    compatible_roots=[c['id'] for c in roots if c['id'] in ids and c['ability_id'] in compatible(device['class_name'])]
                    if roots and len(compatible_roots)==len(roots):supported.update(compatible_roots)
            if supported:ids=sorted(supported)
            identities={(casts[c]['player_id'],casts[c]['ability_id']) for c in ids}
            # Compare against the WHOLE locked roster, not just the time-window
            # candidates. A second smoker cannot disappear because its event
            # fell outside a retrieval window. This also allows posthumous Clove.
            possible_players={p['player_id'] for p in ctx['players'] if p['team']==team
                and any(RULES[a].agent==p['agent'] for a in compatible(t['class_name']))} if team else set()
            specific=len(possible_players)==1 and bool(ids) and {casts[c]['player_id'] for c in ids}==possible_players
            resolved=(bool(supported) or specific) and len(identities)==1
            precise=all(s.get('alignment_error_ms') is not None and s['alignment_error_ms']<=250 for s in run)
            link_status=('supported' if supported and precise and all(not RULES[casts[c]['ability_id']].persistent for c in ids)
                         else 'needs_semantic_review' if resolved else 'unresolved')
            status='inferred' if resolved else 'ambiguous' if len(ids)>1 else 'unknown'
            selected=[run[0],run[len(run)//2],run[-1]]
            evidence=[{'asset_id':config['video']['asset_id'],'video_ms':s['video_ms'],'frame_ms':frame_ms,'crop':config['minimap']['rect']} for s in selected]
            pid=f"yolo-{ctx['map_id']}-r{ctx['round_num']}-{t['class_name']}-{int(first['video_ms'])}-{round(native[0])}-{round(native[1])}"
            # Distinct overlapping tracks can share rounded time and center.
            # Preserve existing IDs, but never silently merge their observations.
            if any(row['id']==pid for row in rows):
                pid += '-'+store.digest([t['id'], first['video_ms'], last['video_ms'], native])[:16]
            rows.append({'id':pid,'kind':'point','coordinate_space':'plot_percent',
                'map_asset_version':store.digest(config['minimap']),'alignment_version':store.digest(alignment),
                'samples':[{'video_ms':s['video_ms'],'action_ms':s['action_ms'],
                            'alignment_error_ms':s['alignment_error_ms'],'observation_error_ms':frame_ms,
                            'point':point[0]} for s in selected],
                'evidence':evidence,
                'detection_confidence':median(s['confidence'] for s in run),
                'center_native':native,
                'association_confidence':None,
                'cast_link_status':link_status,
                'center_dispersion_native_px':max(math.dist(native,s['center_native']) for s in run),
                'quality':{'status':'candidate','method':'observed',
                    'score':0,'time_error_ms':None,'spatial_error_percent':None,
                    'reason':'YOLO observation; center and attribution require independent validation'},
                'association':{'status':status,'candidate_cast_ids':ids,
                    'reason':'source path supports identity' if supported else 'calibrated team and unique compatible locked-roster player' if specific else 'retrieval candidates only; identity unresolved'},
                'compatible_ability_ids':compatible(t['class_name']),'position_basis':'smoke_body',
                'landing_status':'body_supported','center_basis':'native_edge_refined' if all(s['center_basis']=='native_edge_refined' for s in run) else 'box_center_estimate',
                'supporting_path_ids':paths,'first_observation':'left_censored','legacy_ids':[]})
    return rows


def process(mid, number, model_path=ROOT/'active-model.json', root=store.ROOT, *, publish=True, model=None, output=None):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from .replay import context
    from .alignment import segments_from,map_time
    from .media import frames
    from .pipeline import round_header_visible
    from .utility_temporal import inverse_time
    from .attribution_features import colour_masks
    from .smoke_centers import detect
    from . import omen_colours
    from .smoke_layout import template,check as check_layout
    meta=model_metadata(model_path)
    classes=meta['classes']
    cv2.setNumThreads(4)
    cfg=read(root/'configs'/f'{mid}.json')
    if not cfg or not cfg.get('minimap'):raise ValueError('Calibrated source config required')
    if cfg.get('role')=='holdout':
        frozen=read(root/'yolo'/'test-reference-freeze.json')
        if not frozen or not any(w['map_id']==mid and w['round_num']==number for w in frozen['reference']['windows']):
            raise ValueError('Freeze complete source-only reference windows before exposing held-out predictions')
    rnd=next(r for r in cfg['rounds'] if r['round_num']==number)
    payload,_=store.load(mid,number,root);ctx=context(mid,number)
    layout_template=template(ctx['map_name'],cfg['minimap'])
    if payload is None:
        store.write_automatic({'map_id':mid,'round_num':number,'generation':store.digest([mid,number,cfg['video']]),
            'source':{'asset_id':cfg['video']['asset_id']},'alignment':rnd['segments'],
            'ultimate_timeline':[],'utility_instances':[],'coverage':{'status':'smoke_only'}},root)
        payload,_=store.load(mid,number,root)
    alignment=payload['alignment'];segments=segments_from(alignment)
    signature=smoke_artifacts.signature(payload,cfg,root)
    code=store.digest({p:Path(__file__).with_name(p).read_text(encoding='utf-8') for p in ('smoke_yolo.py','smoke_registry.py','smoke_centers.py')})
    fingerprint=store.digest([signature,meta['model_sha256'],classes,VERSION,code])
    cache=root/'yolo'/'cache'/f'{mid}-r{number}-{fingerprint}.json'
    destination=output or store.round_dir(mid,number,root)/'yolo-smoke.json'
    existing=read(destination)
    if existing and existing.get('fingerprint')==fingerprint:
        if existing.get('acceptance')!=meta.get('acceptance','not_evaluated'):
            existing['acceptance']=meta.get('acceptance','not_evaluated')
            if publish:smoke_artifacts.write(mid,number,existing,root)
        return {'status':'cached','positions':len(existing['positions'])}
    samples=read(cache)
    if samples is None:
        model=model or YOLO(meta['weights'])
        if [model.names[i] for i in range(len(model.names))]!=classes:raise ValueError('Weight class names disagree with metadata')
        asset=store.asset_path(cfg['video']['asset_id'],root);x,y,w,h=cfg['minimap']['rect']
        sampled={};dense=[]
        def extract(start,end,fps,segment):
            pending=[];pass_records=[]
            def flush():
                if not pending:return
                predictions=model.predict([roi for record,roi in pending],imgsz=640,conf=.1,iou=.7,
                                          verbose=False,device=0,half=False,batch=16)
                for (record,roi),pred in zip(pending,predictions):
                    centers=detect(roi) if len(pred.boxes) else []
                    for box in pred.boxes:
                        xy=box.xyxy[0].cpu().tolist();cls=int(box.cls[0]);cx=(xy[0]+xy[2])/2;cy=(xy[1]+xy[3])/2
                        near=[c for c in centers if math.dist([cx,cy],[c['x'],c['y']])<=4]
                        refined=min(near,key=lambda c:math.dist([cx,cy],[c['x'],c['y']])) if near and classes[cls]=='smoke_body' else None
                        if refined:cx,cy=refined['x'],refined['y']
                        patch=roi[max(0,int(xy[1])):min(h,math.ceil(xy[3])),max(0,int(xy[0])):min(w,math.ceil(xy[2]))]
                        masks=colour_masks(patch) if patch.size else {}
                        votes=sorted([(int(m.sum()),c) for c,m in masks.items()],reverse=True)
                        colour=votes[0][1] if votes and votes[0][0]>=12 and votes[0][0]>3*max(1,votes[1][0]) else None
                        if not all(math.isfinite(v) for v in xy+[float(box.conf[0])]):raise ValueError('Nonfinite detection')
                        record['hits'].append({'box':xy,'class_id':cls,'confidence':float(box.conf[0]),
                            'center_native':[cx+x,cy+y],'center_basis':'native_edge_refined' if refined else 'box_center_estimate',
                            'colour':colour,'team_colour_verified':False})
                pending.clear()
            for pts,frame in frames(asset,start,end,fps=fps):
                if frame.shape[:2]!=(cfg['video']['height'],cfg['video']['width']):
                    raise ValueError('Video dimensions differ from calibrated source')
                key=round(pts,4)
                if key in sampled:continue
                mapped=map_time(segments,pts)
                layout=check_layout(frame[y:y+h,x:x+w],layout_template)
                header=round_header_visible(frame,rnd)
                valid=mapped is not None and header and layout['coordinate_transform_valid']
                reason=('unaligned' if mapped is None else 'round_header_mismatch_or_transition' if not header else
                        'minimap_unavailable_or_changed' if not layout['coordinate_transform_valid'] else 'valid')
                record={'video_ms':pts,'segment':segment,'shape':[h,w],'valid':valid,'layout_check':layout,'hits':[],
                        'sampling_pass':'coarse' if fps else 'native',
                        'invalid_reason':None if valid else reason,
                        'action_ms':mapped[0] if mapped else None,'alignment_error_ms':mapped[1] if mapped else None}
                sampled[key]=record;pass_records.append(record)
                if valid:pending.append((record,frame[y:y+h,x:x+w].copy()))
                if len(pending)>=16:flush()
            flush()
            if fps is not None:
                previous_hits=None
                for record in pass_records:
                    if not record['valid']:previous_hits=None;continue
                    hits=record['hits'];pts=record['video_ms']
                    changed=previous_hits is not None and (len(hits)!=len(previous_hits) or
                        any(not any(math.dist(h['center_native'],p['center_native'])<=4 for p in previous_hits) for h in hits))
                    if changed or (previous_hits is None and hits):dense.append([max(start,pts-500),min(end,pts+1500)])
                    previous_hits=hits
            print(json.dumps({'progress':f'{mid}-r{number}','pass':'coarse' if fps else 'native',
                              'start_ms':start,'end_ms':end,'sampled':len(pass_records)}),flush=True)
        live=[(i,s) for i,s in enumerate(segments) if s.kind=='live']
        for i,s in live:
            extract(s.video_start_ms,s.video_end_ms,10,i)
        for c in ctx['casts']:
            if c['ability_id'] in RULES:
                pts=inverse_time(segments,c['action_ms'])
                if pts is not None:dense.append([pts-500,pts+3000])
        for i,s in live:
            for a,b in merge_windows([[max(a,s.video_start_ms),min(b,s.video_end_ms)] for a,b in dense]):extract(a,b,None,i)
        samples=sorted(sampled.values(),key=lambda r:r['video_ms']);store.atomic_json(cache,samples)
    tracks=trace(samples,classes)
    reused,marker_status=existing_markers(mid,number,cfg,payload,samples,root)
    tracks.extend(reused)
    calibration=omen_colours.current(payload|ctx,cfg,root)
    palette=calibration.get('team_to_colour',{}) if calibration.get('status')=='calibrated' else {}
    rows=positions(tracks,ctx,cfg,alignment,palette)
    invalid=Counter(s.get('invalid_reason','unknown') for s in samples if not s['valid'])
    live_duration=sum(s.video_end_ms-s.video_start_ms for s in segments if s.kind=='live')
    coverage={'status':'partial' if invalid or not samples else 'processed',
              'sampled_frames':len(samples),'valid_frames':sum(s['valid'] for s in samples),
              'invalid_frames':dict(invalid),'configured_live_duration_ms':live_duration,
              'alignment_status':rnd.get('alignment_status','unknown'),
              'max_alignment_error_ms':max((s.error_ms for s in segments if s.kind=='live'),default=None),
              'excluded_segments':[vars(s) for s in segments if s.kind!='live']}
    missing=[]
    for i,s in enumerate(segments):
        if s.kind!='live':continue
        timestamps=[f['video_ms'] for f in samples if f['segment']==i and f.get('sampling_pass')=='coarse']
        boundaries=[s.video_start_ms,*timestamps,s.video_end_ms]
        missing.extend([[a,b] for a,b in zip(boundaries,boundaries[1:]) if b-a>250])
    coverage['undecoded_windows_ms']=missing
    if missing:coverage['status']='partial'
    if not samples:coverage['status']='no_decoded_video'
    elif not coverage['valid_frames']:coverage['status']='no_valid_minimap'
    artifact={'version':smoke_artifacts.VERSION,'map_id':mid,'round_num':number,'input_digest':signature,
              'fingerprint':fingerprint,'model_sha256':meta['model_sha256'],'acceptance':meta.get('acceptance','not_evaluated'),
              'detections':sum(len(s['hits']) for s in samples),'positions':rows,
              'tracks':tracks,'sampling':{'coarse_fps':10,'refinement':'native_pts'},
              'model_classes':classes,'pipeline_version':VERSION,'processing_coverage':coverage,
              'existing_omen_paths':{'status':marker_status,'reused':len(reused)},
              'preparation_casts_outside_video':[c['id'] for c in ctx['casts'] if c['action_ms']<0 and inverse_time(segments,c['action_ms']) is None]}
    if publish:smoke_artifacts.write(mid,number,artifact,root)
    if output:store.atomic_json(output,artifact)
    return {'status':coverage['status'],'positions':len(rows),'tracks':len(tracks),'coverage':coverage}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--maps',nargs='+',required=True)
    p.add_argument('--rounds',nargs='+',type=int);p.add_argument('--model',type=Path,default=ROOT/'active-model.json')
    a=p.parse_args();model_metadata(a.model)
    for mid in a.maps:
        cfg=read(store.ROOT/'configs'/f'{mid}.json')
        for rnd in cfg['rounds']:
            if a.rounds and rnd['round_num'] not in a.rounds:continue
            result=process(mid,rnd['round_num'],a.model)
            print(json.dumps({'map_id':mid,'round_num':rnd['round_num'],**result}),flush=True)


if __name__=='__main__':main()
