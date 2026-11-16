"""Native colour/contour discovery and visibility tracking, independent of OCR."""
from __future__ import annotations

import copy
import math
import cv2
import numpy as np

from .alignment import map_time, segments_from, refinement_windows
from .attribution import evidence, shape_center, summarize_appearance
from .attribution_features import colour_masks, colour_votes, player_pixels, overview_edges, shape_features, resolve_colours, prepare_features
from .media import frames
from .pipeline import round_header_visible
from .replay import REPO
from .smoke_transition import marker_features, transition, lifecycle_events
from .store import asset_path, digest
from .utilities import proposals
from .utility_temporal import RULES, retrieval_windows
from .vision import project

VERSION = 'utility-recovery-2'


def line_overlap(a,b):
    pa,pb=np.asarray(a['geometry']['points'],float),np.asarray(b['geometry']['points'],float)
    da,db=pa[-1]-pa[0],pb[-1]-pb[0];la,lb=np.linalg.norm(da),np.linalg.norm(db)
    if min(la,lb)<=0:return False
    unit=da/la
    if abs(float(unit@db/lb))<.985:return False
    if np.max(np.abs((pb-pa[0])@np.array([-unit[1],unit[0]])))>.5:return False
    projection=(pb-pa[0])@unit
    overlap=max(0,min(la,float(projection.max()))-max(0,float(projection.min())))
    gap=max(0,max(-float(projection.min()),float(projection.max())-la))
    return overlap>=.35*min(la,lb) or gap<=12


def deduplicate_strokes(shapes):
    ordered=sorted(shapes,key=lambda p:0 if p['category']=='smoke' else -np.linalg.norm(np.diff(p['geometry']['points'],axis=0)))
    output=[]
    for p in ordered:
        if p['category']=='wall':
            colour=max(p['features'].get('colours',{'unknown':0}),key=p['features'].get('colours',{'unknown':0}).get)
            if any(o['category']=='wall' and line_overlap(o,p)
                   and max(o['features'].get('colours',{'unknown':0}),key=o['features'].get('colours',{'unknown':0}).get)==colour for o in output):continue
        output.append(p)
    return output


def contour_proposals(frame, config):
    """Additional full-map entry: closed coloured contours missed by Hough.

    Every proposal still passes native appearance/portrait/static checks. Shape
    roundness supplies a candidate, never ownership or an active interval.
    """
    x,y,w,h = config['rect'];roi = frame[y:y+h,x:x+w]
    masks = colour_masks(roi); output = []
    for mask in masks.values():
        closed = cv2.morphologyEx(mask.astype(np.uint8)*255, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour); perimeter = cv2.arcLength(contour, True)
            if not 150 <= area <= 2800 or perimeter <= 0 or 4*math.pi*area/perimeter**2 < .50:
                continue
            (cx,cy),r = cv2.minEnclosingCircle(contour)
            if not 10 <= r <= 28:
                continue
            points = project([[cx+x,cy+y],[cx+r+x,cy+y]], config['homography'])
            if points is None:
                continue
            radius = float(np.linalg.norm(np.array(points[1])-points[0]))
            output.append({'category': 'smoke', 'geometry': {'kind': 'circle', 'center': points[0], 'radius': radius},
                           'center': points[0], 'method': 'inferred', 'score': .3, 'entry': 'colour_contour'})
    return output


def scan(config, rnd, alignment, ctx, root):
    segments = segments_from(alignment['segments'])
    requests = retrieval_windows(ctx['casts'], segments)
    static = overview_edges(ctx['map_name'], config['minimap'], REPO)
    path = asset_path(config['video']['asset_id'], root)
    rows = []; votes = []
    for sid,s in enumerate(segments):
        if s.kind != 'live':
            continue
        for pts,frame in frames(path, s.video_start_ms, s.video_end_ms, 5):
            at,error = map_time(segments, pts)
            live = round_header_visible(frame, rnd)
            row = {'video_ms': pts, 'action_ms': at, 'alignment_error_ms': error,
                   'source_segment': sid, 'live': live, 'shapes': []}
            rows.append(row)
            if not live:
                continue
            players = player_pixels(ctx, at, config['minimap'])
            prepared = prepare_features(frame,config['minimap'],players)
            if len(rows)%5 == 0:
                votes.append({'video_ms': pts, 'votes': colour_votes(frame, config, ctx, at)})
            found = proposals(frame, config['minimap'])
            for prop in contour_proposals(frame, config['minimap']):
                if not any(p['category'] == 'smoke' and np.linalg.norm(np.array(p['center'])-prop['center']) < 1.5 for p in found):
                    found.append(prop)
            for prop in found:
                if prop['category'] == 'smoke':
                    f = marker_features(frame, prop['geometry'], config['minimap'], players, static, prepared)
                    # General circles plus strong markers enter tracking; acceptance
                    # still requires several consistent native observations.
                    keep = bool(f.get('marker_colour') or f.get('dark_disc'))
                else:
                    f = shape_features(frame, prop['geometry'], config['minimap'], players, static, prepared)
                    keep = bool(f.get('accepted') and f.get('length_px',0) >= 90)
                if keep:
                    row['shapes'].append({**prop, 'features': f})
            row['shapes']=deduplicate_strokes(row['shapes'])
    for request in requests:
        # The full scan is the expansion path even when a cast's initial window
        # contains no shape. Empty retrieval remains a reportable missing result.
        initial = [r for r in rows if r['live'] and any(w['start_ms'] <= r['video_ms'] < w['end_ms'] for w in request['windows'])]
        request['initial_frames'] = len(initial)
        request['initial_proposals'] = sum(len(r['shapes']) for r in initial)
        request['expanded_to_live_round'] = not request['initial_proposals']
        request['searched_live_frames'] = sum(r['live'] for r in rows) if not request['initial_proposals'] else len(initial)
    return {'version': VERSION, 'samples': rows, 'colour_samples': votes,
            'calibration': resolve_colours(votes), 'retrieval_requests': requests}


def _compatible(a, b):
    if a['category'] != b['category']:
        return False
    ga,gb = a['geometry'],b['geometry']
    if ga['kind'] == 'circle':
        return (np.linalg.norm(np.array(a['center'])-b['center']) <= 1.3
                and abs(ga['radius']-gb['radius']) <= .9)
    return line_overlap(a,b)


def track(scanned):
    tracks = []
    for index,row in enumerate(scanned['samples']):
        used = set()
        for prop in row['shapes']:
            available = [(np.linalg.norm(np.array(t['last_shape']['center'])-prop['center']), i) for i,t in enumerate(tracks)
                         if i not in used and row['source_segment'] == t['segment']
                         and row['video_ms']-t['samples'][-1]['video_ms'] <= 450
                         and _compatible(t['last_shape'],prop)]
            _,tid = min(available, default=(0, None))
            if tid is None:
                tid = len(tracks)
                tracks.append({'category': prop['category'], 'samples': [], 'segment': row['source_segment'], 'last_shape': prop})
            used.add(tid)
            tracks[tid]['samples'].append({'video_ms': row['video_ms'], 'action_ms': row['action_ms'],
                                          'sample_index': index, 'live_segment': row['source_segment'], **prop['features'], 'shape': prop})
            tracks[tid]['last_shape'] = prop
    tracks=[t for t in tracks if len(t['samples']) >= 3 and t['samples'][-1]['video_ms']-t['samples'][0]['video_ms'] >= 400]
    # Hough/contour jitter can split one stationary effect into many tracks.
    # Merge only when category, live segment, destination and temporal gap agree;
    # separate Neon components and distinct smoke destinations stay separate.
    changed=True
    while changed:
        changed=False
        for i,a in enumerate(tracks):
            for j in range(i+1,len(tracks)):
                b=tracks[j]
                if a['category']!=b['category'] or a['segment']!=b['segment']:continue
                if min(abs(b['samples'][0]['video_ms']-a['samples'][-1]['video_ms']),abs(a['samples'][0]['video_ms']-b['samples'][-1]['video_ms']))>1500:continue
                if not _compatible(a['last_shape'],b['samples'][0]['shape']):continue
                a['samples']=sorted(a['samples']+b['samples'],key=lambda s:s['video_ms']);a['last_shape']=a['samples'][-1]['shape']
                tracks.pop(j);changed=True;break
            if changed:break
    return tracks


def native_boundaries(tracks, config, rnd, ctx, alignment, root):
    """Refine appearance boundaries at source FPS, keeping visibility distinct from effect."""
    segments = segments_from(alignment['segments']); targets=[]
    for i,t in enumerate(tracks):
        for edge,sample in [('first',t['samples'][0]),('last',t['samples'][-1])]:
            targets.append((i,edge,sample['video_ms'],sample['shape']['geometry']))
    result = {str(i): {'first': [], 'last': []} for i in range(len(tracks))}
    if not targets or not segments:
        return result
    static = overview_edges(ctx['map_name'],config['minimap'],REPO)
    windows = refinement_windows([t[2] for t in targets],segments[0].video_start_ms,segments[-1].video_end_ms,260)
    for a,b in windows:
        for pts,frame in frames(asset_path(config['video']['asset_id'],root), a, b, None):
            mapped = map_time(segments,pts)
            live = mapped is not None and round_header_visible(frame,rnd)
            players = player_pixels(ctx,mapped[0],config['minimap']) if live else []
            prepared = prepare_features(frame,config['minimap'],players) if live else None
            for i,edge,center,shape in targets:
                if abs(pts-center) > 261:
                    continue
                f = (marker_features(frame,shape,config['minimap'],players,static,prepared) if shape['kind']=='circle'
                     else shape_features(frame,shape,config['minimap'],players,static,prepared)) if live else {}
                result[str(i)][edge].append({'video_ms':pts,'action_ms':mapped[0] if mapped else None,
                                            'live':live, **f})
    return result


def build_instances(tracks, scanned, refined, base, config, alignment):
    originals = [u for u in base['utility_instances'] if u.get('geometry_frames')]
    by_id = {u['id']:copy.deepcopy(u) for u in originals}; aliases={}; appearances={}; seen=set()
    error = max((s['error_ms'] for s in alignment['segments']), default=1500)
    all_samples = scanned['samples']
    for i,t in enumerate(tracks):
        samples=[]
        for sample in sorted(t['samples'],key=lambda s:s['video_ms']):
            if samples and sample['action_ms'] <= samples[-1]['action_ms'] + .01:
                # Keep the strongest native observation at one action timestamp.
                if sample.get('accepted') and not samples[-1].get('accepted'):samples[-1]=sample
                continue
            samples.append(sample)
        if len(samples)<3:continue
        first,last=samples[0],samples[-1]
        shape=first['shape']; center=np.array(shape['center'])
        # Retain an old ID only when source PTS, category and destination overlap.
        compatible=[]
        for old in originals:
            if old['category'] != t['category']:
                continue
            geoms=old['geometry_frames']
            if not (geoms[0]['evidence']['video_ms'] <= last['video_ms']+200 and geoms[-1]['evidence']['video_ms']+1200 >= first['video_ms']):
                continue
            if np.linalg.norm(shape_center(old)-center) < 1 and old['id'] not in seen:
                compatible.append(old)
        uid = min(compatible,key=lambda u:abs(u['geometry_frames'][0]['evidence']['video_ms']-first['video_ms']))['id'] if compatible else (
            f"utility-{config['map_id']}-r{base['round_num']}-"+digest([t['category'],round(first['video_ms'],3),[round(float(v),2) for v in center]])[:20])
        seen.add(uid)
        q={'status':'candidate','method':'observed' if t['category']=='wall' else 'inferred','score':.5,
           'time_error_ms':error+200+1000/config['video']['fps'],'spatial_error_percent':None,
           'reason':'Native visibility; geometry accuracy and effect boundaries are unvalidated'}
        geoms=[]; intervals=[]
        for j,s in enumerate(samples):
            until=min(s['action_ms']+200,samples[j+1]['action_ms']) if j+1<len(samples) else s['action_ms']+200
            if until <= s['action_ms']:until=s['action_ms']+50
            geoms.append({'action_ms':s['action_ms'],'valid_until_ms':until,'geometry':s['shape']['geometry'],
                          'evidence':evidence(s['video_ms'],config),'quality':q.copy()})
            if intervals and s['action_ms']-intervals[-1]['end_ms'] <= 20:
                intervals[-1]['end_ms']=until
            else:intervals.append({'start_ms':s['action_ms'],'end_ms':until})
        app=summarize_appearance(samples)
        trans=transition(samples) if t['category']=='smoke' else {'status':'unknown'}
        if trans['status']=='supported':
            app.update(accepted=True,colour=trans['colour'],smoke_transition=trans)
        app['evidence']=[evidence(s['video_ms'],config) for s in [first,samples[len(samples)//2],last]]
        # Only native frames actually showing absence at a readable unobscured
        # destination can bound appearance; a portrait overlap is censoring.
        fine=refined.get(str(i),{})
        pre=[s for s in fine.get('first',[]) if s.get('live') and s['video_ms']<first['video_ms']
             and not s.get('accepted') and not s.get('marker_colour') and s.get('portrait_overlap',0)<.15]
        post=[s for s in fine.get('last',[]) if s.get('live') and s['video_ms']>last['video_ms']
              and not s.get('accepted') and not s.get('marker_colour') and s.get('portrait_overlap',0)<.15]
        # Three readable absent frames are required; detection failure alone is
        # still only an appearance boundary, never an effect end.
        lower=pre[-1]['action_ms'] if len(pre)>=3 else None
        upper=post[0]['action_ms'] if len(post)>=3 else None
        first_native=[s for s in fine.get('first',[]) if s.get('live') and (s.get('accepted') or s.get('marker_colour'))]
        last_native=[s for s in fine.get('last',[]) if s.get('live') and (s.get('accepted') or s.get('marker_colour'))]
        start=first_native[0] if first_native else first;end=last_native[-1] if last_native else last
        # An absent sample after an earlier positive edge must not invert bounds.
        if lower is not None and lower >= start['action_ms']:lower=None
        if upper is not None and upper <= end['action_ms']:upper=None
        evs=[]
        for kind,a,b,va,vb,observed in [
            ('first_seen',lower,start['action_ms'],pre[-1]['video_ms'] if lower is not None else None,start['video_ms'],start),
            ('last_seen',end['action_ms'],upper,end['video_ms'],post[0]['video_ms'] if upper is not None else None,end)]:
            evs.append({'id':uid+'-'+kind,'kind':kind,
                'window':{'earliest_ms':None if a is None else a-error,'latest_ms':None if b is None else b+error},
                'video_window_ms':{'earliest_ms':va,'latest_ms':vb},'alignment_error_ms':error,
                'observation_error_ms':None if a is None or b is None else b-a,
                'evidence':[evidence(observed['video_ms'],config)],'quality':q.copy()})
        if upper is None:
            evs.append({'id':uid+'-occluded','kind':'occluded','window':{'earliest_ms':end['action_ms']-error,'latest_ms':None},
                         'evidence':[evidence(end['video_ms'],config)],'quality':q.copy(),'alignment_error_ms':error})
        # Deployment markers are independent from obstruction.  Record them
        # when the native colour-to-grey transition is supported, but keep the
        # resulting span in possible_active_intervals until calibrated rules or
        # a reviewer confirms actual blocking.
        extra_events, possible_transition = lifecycle_events(uid, samples, trans, config, error, q)
        evs.extend(extra_events)
        supported=bool(app['accepted'])
        possible_intervals = possible_transition or (intervals if supported else [])
        item={'id':uid,'category':t['category'],'player_id':None,'ability_id':None,'cast_id':None,
              'activation_state':'unknown','active_intervals':[],
              'visual_status':'observed','observed_intervals':intervals,
              'possible_active_intervals':possible_intervals,'geometry_frames':geoms,
              'evidence':app['evidence'],'quality':q,'lifecycle_events':evs,'lifecycle_quality':{**q,'reason':'Visible minimap appearance does not independently establish obstruction start/end'},
              'alignment_version':alignment['alignment_version'], 'component_ids':[], 'legacy_ids':[],
              'compatible_ability_ids':[k for k,r in RULES.items() if r.category==t['category']]}
        # Alias only fragments continuously covered by the new track, with the
        # same observed destination. Unresolvable overlaps remain separate.
        for old in compatible:
            if old['id'] != uid and first['video_ms'] <= old['geometry_frames'][0]['evidence']['video_ms'] and old['geometry_frames'][-1]['evidence']['video_ms'] <= last['video_ms']:
                aliases[old['id']]=uid;by_id.pop(old['id'],None);seen.add(old['id']);item['legacy_ids'].append(old['id'])
        by_id[uid]=item;appearances[uid]=app
    # Unrecovered proposals are retained and remapped from original source PTS;
    # they are explicitly unsupported, not counted as recovered visual instances.
    new_segments=segments_from(alignment['segments'])
    for uid,item in list(by_id.items()):
        if uid in appearances:
            continue
        geoms=[]
        for g in item['geometry_frames']:
            mapped=map_time(new_segments,g['evidence']['video_ms'])
            if not mapped:continue
            g=copy.deepcopy(g);length=min(200,g['valid_until_ms']-g['action_ms'])
            g.update(action_ms=mapped[0],valid_until_ms=mapped[0]+length);geoms.append(g)
        if not geoms:
            by_id.pop(uid);continue
        for a,b in zip(geoms,geoms[1:]):a['valid_until_ms']=min(a['valid_until_ms'],b['action_ms'])
        item.update(geometry_frames=geoms,observed_intervals=[{'start_ms':g['action_ms'],'end_ms':g['valid_until_ms']} for g in geoms],
                    alignment_version=alignment['alignment_version'])
        item.pop('attribution',None);item.update(player_id=None,ability_id=None,cast_id=None)
    cues=[copy.deepcopy(u) for u in base['utility_instances'] if not u.get('geometry_frames')]
    return list(by_id.values())+cues,appearances,aliases
