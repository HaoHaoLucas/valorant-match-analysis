"""Recover team evidence before a verified grey smoke loses its deployment colour.

This supplements ownership-1, never creates geometry or effect intervals. Colour
is connected to a stationary grey disc at the same native-pixel location; a lone
coloured endpoint, portrait or cast-time neighbour cannot establish ownership.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from .alignment import map_time, segments_from
from .attribution import desired_frames, evidence, plausible_casts, shape_center
from .attribution_features import colour_masks, inverse_points, player_pixels, overview_edges, shape_features
from .pipeline import round_header_visible
from .replay import REPO, context
from .storage import cache_root
from .store import ROOT, asset_path, atomic_json, digest, round_dir, write_attribution

VERSION = 'smoke-transition-1'


def marker_features(frame, shape, config, players, static, prepared=None):
    value=shape_features(frame,shape,config,players,static,prepared)
    x,y,w,h=config['rect'];roi=frame[y:y+h,x:x+w]
    centre=shape['center'];radius=shape['radius']
    points=inverse_points([centre,[centre[0]+radius,centre[1]]],config)-[x,y]
    cx,cy=points[0];r=float(np.linalg.norm(points[1]-points[0]))
    if not 10<=r<=28 or min(cx,cy)<1.2*r or cx+1.2*r>=w or cy+1.2*r>=h:
        return {**value,'marker_colour':None}
    yy,xx=np.ogrid[:h,:w];dist=np.sqrt((xx-cx)**2+(yy-cy)**2)
    annulus=(dist>=.35*r)&(dist<=1.05*r)
    masks=prepared['masks'] if prepared is not None else colour_masks(roi)
    colours={k:float(m[annulus].mean()) for k,m in masks.items()}
    # A line crossing a disc supplies colour at only a few angles; an actual ring
    # covers most sectors. Use observed pixels only, without enhancing the image.
    angles=np.arange(24)*2*np.pi/24;scales=np.linspace(.35,1.05,14)
    px=np.rint(cx+r*scales[:,None]*np.cos(angles)).astype(int)
    py=np.rint(cy+r*scales[:,None]*np.sin(angles)).astype(int)
    support={k:float(m[py,px].any(axis=0).mean()) for k,m in masks.items()}
    best=max(colours,key=colours.get);other='red' if best=='teal' else 'teal'
    colour=best if (colours[best]>=.20 and support[best]>=.75
                    and colours[best]>=4*max(.01,colours[other])
                    and value.get('portrait_overlap',1)<.15) else None
    return {**value,'marker_colour':colour,'marker_colours':colours,'marker_angular_support':support}


def transition(samples):
    grey=[s for s in samples if not s.get('marker_colour') and s.get('accepted') and s.get('dark_disc')
          and s.get('core_std',100)<=6 and s.get('radial_support',0)>=.75]
    runs=[]
    for s in grey:
        if (not runs or s['video_ms']-runs[-1][-1]['video_ms']>300
                or s.get('live_segment')!=runs[-1][-1].get('live_segment')):runs.append([])
        runs[-1].append(s)
    runs=[run for run in runs if len(run)>=3 and run[-1]['video_ms']-run[0]['video_ms']>=200]
    if not runs:return {'status':'unknown','reason':'No sustained contiguous native grey disc after colour disappears'}
    # Grey evidence must follow colour, at the same stationary geometry. Gaps up
    # to 1 s allow unfolding; longer or competing-colour sequences abstain.
    pairs=[]
    for run in runs:
        g=run[0]
        before=[s for s in samples if s.get('marker_colour') and 0<g['video_ms']-s['video_ms']<=1800
                and s.get('live_segment')==g.get('live_segment')]
        colours={s['marker_colour'] for s in before}
        if len(colours)!=1:continue
        colour=next(iter(colours));first=before[0];last=before[-1]
        if (len(before)<3 or last['video_ms']-first['video_ms']<200 or g['video_ms']-last['video_ms']>1000
                or any(b['video_ms']-a['video_ms']>300 for a,b in zip(before,before[1:]))):continue
        pairs.append((run,before))
    colours={b[0]['marker_colour'] for _,b in pairs}
    if len(colours)!=1:
        return {'status':'unknown','reason':'No unique coloured ring to grey-disc transition'}
    run,before=pairs[0]
    return {'status':'supported','colour':before[0]['marker_colour'],
            'marker_action_ms':before[0]['action_ms'],
            'marker_video_ms':[s['video_ms'] for s in before],
            'grey_action_ms':[run[0]['action_ms'],run[-1]['action_ms']],
            'grey_video_ms':[run[0]['video_ms'],run[-1]['video_ms']],
            'reason':'Native circular marker followed by a sustained grey disc at the same location'}


def lifecycle_events(uid, samples, transition_result, config, error_ms, quality):
    """Return appearance observations without inventing deployment semantics.

    Ring-to-disc is an observed appearance change. It is not a calibrated
    deployment/obstruction rule; retain a marker event and a possible visible
    span only. Do not extend that span beyond its last native observation.
    """
    if transition_result.get('status') != 'supported':
        return [], []
    marker = transition_result.get('marker_action_ms')
    grey = transition_result.get('grey_action_ms') or []
    grey_start, grey_end = (grey + [None, None])[:2] if grey else (None, None)
    marker_video = transition_result.get('marker_video_ms') or []
    grey_video = transition_result.get('grey_video_ms') or []

    def evidence_at(video_ms):
        row = min(samples, key=lambda r: abs(float(r['video_ms']) - float(video_ms)))
        return evidence(float(row['video_ms']), config)

    def event(kind, at, video_ms, reason):
        if at is None or video_ms is None:
            return None
        return {
            'id': f'{uid}-{kind}', 'kind': kind,
            'window': {'earliest_ms': at - error_ms, 'latest_ms': at + error_ms},
            'video_window_ms': {'earliest_ms': video_ms, 'latest_ms': video_ms},
            'alignment_error_ms': error_ms, 'observation_error_ms': 0.0,
            'evidence': [evidence_at(video_ms)],
            'quality': {**quality, 'reason': reason},
        }

    rows = []
    marker_row = event('marker', marker, marker_video[0] if marker_video else None,
                       'Team-coloured deployment marker observed before the grey disc')
    if marker_row:
        rows.append(marker_row)
    # Keep this as a possible range only. The caller may promote it after a
    # versioned appearance calibration or manual review supplies obstruction
    # evidence.
    possible = []
    if grey_start is not None and grey_end is not None and grey_end > grey_start:
        possible.append({'start_ms': grey_start, 'end_ms': grey_end})
    return rows, possible


def requests(base,overlay,native_records=None):
    result=[]
    for item in base['utility_instances']:
        patch=overlay['updates'].get(item['id']);attr=patch.get('attribution') if patch else None
        if item['category']!='smoke' or not item.get('geometry_frames') or not attr:continue
        if attr['status']=='inferred':continue
        samples=(native_records or {}).get(item['id'],[])
        good=[s for s in samples if s.get('accepted') and s.get('dark_disc')
              and s.get('core_std',100)<=6 and s.get('radial_support',0)>=.75]
        if not good and not attr['features'].get('accepted'):continue
        frame=item['geometry_frames'][0];pts=frame['evidence']['video_ms']
        if good:
            at=good[0]['action_ms']
            frame=next((g for g in item['geometry_frames'] if g['action_ms']-.02<=at<g['valid_until_ms']),frame)
            pts=good[0]['video_ms']
        if frame['geometry']['kind']=='circle':
            result.append({'id':item['id'],'geometry':frame['geometry'],'video_ms':pts})
    return result


def extract(base,overlay,config,rnd):
    old=cache_root(ROOT)/'attribution'/config['map_id']/f"r{rnd['round_num']:03d}-{overlay['feature_fingerprint'][:20]}.json"
    native_records=json.loads(old.read_text(encoding='utf-8'))['records'] if old.exists() else {}
    targets=requests(base,overlay,native_records);segments=segments_from(rnd['segments'])
    ctx=context(config['map_id'],rnd['round_num']);static=overview_edges(ctx['map_name'],config['minimap'],REPO)
    rows={t['id']:[] for t in targets};times=[]
    for t in targets:
        times.extend(p for p in np.arange(max(0,t['video_ms']-8000),t['video_ms']+1501,100).tolist() if map_time(segments,p))
    times=sorted(set(times));chunks=[]
    for t in times:
        if not chunks or t-chunks[-1][-1]>2000:chunks.append([])
        chunks[-1].append(t)
    for chunk in chunks:
        for pts,frame in desired_frames(asset_path(config['video']['asset_id']),chunk):
            mapped=map_time(segments,pts)
            if mapped is None or not round_header_visible(frame,rnd):continue
            at=mapped[0];players=player_pixels(ctx,at,config['minimap'])
            segment_id=next(i for i,s in enumerate(segments) if s.action_time(pts) is not None)
            for target in targets:
                if not -8000<=pts-target['video_ms']<=1518:continue
                f=marker_features(frame,target['geometry'],config['minimap'],players,static)
                rows[target['id']].append({'video_ms':pts,'action_ms':at,'live_segment':segment_id,**f})
    return rows


def augment(base,overlay,config,ctx,features):
    output=copy.deepcopy(overlay);players={p['player_id']:p for p in ctx['players']}
    colour_team={colour:team for team,colour in overlay['calibration']['team_to_colour'].items()}
    diagnostics={};items={u['id']:u for u in base['utility_instances']}
    for uid,samples in features.items():
        found=transition(samples);diagnostics[uid]=found
        if found['status']!='supported':continue
        patch=output['updates'][uid];attr=patch['attribution'];team=colour_team.get(found['colour'])
        if team is None:continue
        casts,window=plausible_casts(items[uid],ctx['casts'],players,team,found['marker_action_ms'])
        attr['candidates']=[{'cast_id':c['id'],'player_id':c['player_id'],'ability_id':c['ability_id'],'reason':window} for c in casts]
        attr['features'].update(smoke_transition=found,observed_colour=found['colour'],calibrated_team=team)
        attr['evidence']=[evidence(p,config) for p in found['marker_video_ms'][:2]+found['grey_video_ms']]
        owners={c['player_id'] for c in casts}
        if len(owners)!=1:
            attr.update(status='ambiguous' if owners else 'unknown',reason='Ring to grey-disc transition establishes team, but no unique compatible player')
            continue
        pid=next(iter(owners));abilities={c['ability_id'] for c in casts};ability=next(iter(abilities)) if len(abilities)==1 else None
        cid=casts[0]['id'] if len(casts)==1 else None
        patch.update(player_id=pid,ability_id=ability,cast_id=cid)
        group=f'cast-{cid}' if cid else 'owner-'+digest([base['map_id'],base['round_num'],pid,ability,[round(float(v)/2) for v in shape_center(items[uid])],[c['id'] for c in casts]])[:24]
        attr.update(status='inferred',group_id=group,reason='Native ring to grey-disc sequence establishes calibrated team; compatible casts share one player')
    # Two simultaneous distant discs cannot both be the destination of one cast.
    resolved=[(items[uid],p) for uid,p in output['updates'].items()
              if p.get('cast_id') and items[uid]['category']=='smoke' and p['attribution']['status']=='inferred']
    for i,(a,pa) in enumerate(resolved):
        for b,pb in resolved[i+1:]:
            if pa['cast_id']!=pb['cast_id']:continue
            ga=a['geometry_frames'][0]['geometry'];gb=b['geometry_frames'][0]['geometry']
            overlap=any(max(x['start_ms'],y['start_ms'])<min(x['end_ms'],y['end_ms']) for x in a.get('observed_intervals',[]) for y in b.get('observed_intervals',[]))
            if overlap and np.linalg.norm(shape_center(a)-shape_center(b))>ga['radius']+gb['radius']+1:
                for item,p in ((a,pa),(b,pb)):
                    p.update(player_id=None,ability_id=None,cast_id=None)
                    p['attribution'].update(status='ambiguous',group_id=item['id'],reason='Conflicting simultaneous grey-disc destinations for one cast')
    return output,diagnostics


def process(config,rnd,publish=False):
    mid=config['map_id'];n=rnd['round_num'];directory=round_dir(mid,n)
    base=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
    current=json.loads((directory/'attribution.json').read_text(encoding='utf-8'))
    # Keep the initial input stable for idempotence and preserve the existing v1 archive.
    origin=cache_root(ROOT)/'smoke-transition'/mid/f'r{n:03d}-input.json'
    if current['version']==VERSION:
        source_hash=current['transition_origin']
        source=directory/'attribution-generations'/f'{source_hash}.json'
        if origin.exists():overlay=json.loads(origin.read_text(encoding='utf-8'))
        elif source.exists():overlay=json.loads(source.read_text(encoding='utf-8'))
        else:raise ValueError('Original ownership overlay missing; do not layer transitions recursively')
        if digest(overlay)!=source_hash:raise ValueError('Transition origin mismatch')
    else:
        overlay=current
    if not origin.exists() or json.loads(origin.read_text(encoding='utf-8'))!=overlay:atomic_json(origin,overlay)
    if overlay['base_digest']!=digest(base):raise ValueError('Base changed; refresh v1 and invalidate transition input')
    material=asset_path(config['video']['asset_id']).stat()
    key=digest({'base':digest(base),'overlay':digest(overlay),'config':config,'video':[material.st_size,material.st_mtime_ns],
                'code':Path(__file__).read_text(encoding='utf-8'),'features':Path(__file__).with_name('attribution_features.py').read_text(encoding='utf-8')})
    cache=origin.with_name(f'r{n:03d}-{key[:20]}.json')
    if cache.exists():features=json.loads(cache.read_text(encoding='utf-8'))
    else:features=extract(base,overlay,config,rnd);atomic_json(cache,features)
    output,diagnostics=augment(base,overlay,config,context(mid,n),features)
    output.update(version=VERSION,fingerprint=key,transition_origin=digest(overlay))
    output['summary']={s:sum(p['attribution']['status']==s for p in output['updates'].values()) for s in ('inferred','ambiguous','unknown')}
    atomic_json(origin.with_name(f'r{n:03d}-result.json'),{'overlay':output,'diagnostics':diagnostics})
    if publish:write_attribution(mid,n,output)
    inferred=[uid for uid in features if output['updates'][uid]['attribution']['status']=='inferred']
    result={'map_id':mid,'round':n,'targets':len(features),'transitions':sum(d['status']=='supported' for d in diagnostics.values()),'new_inferred':len(inferred),'published':publish}
    print(json.dumps(result),flush=True);return result


if __name__=='__main__':
    cv2.setNumThreads(4)
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='+',required=True);p.add_argument('--rounds',nargs='*',type=int);p.add_argument('--publish',action='store_true');a=p.parse_args()
    for mid in a.maps:
        config=json.loads((ROOT/'configs'/f'{mid}.json').read_text())
        for rnd in config['rounds']:
            if a.rounds is None or rnd['round_num'] in a.rounds:process(config,rnd,a.publish)
