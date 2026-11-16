"""Independent, resumable visual-utility ownership stage. Never infers activation."""
from __future__ import annotations

import argparse
import bisect
import copy
import json
from pathlib import Path
import cv2
import numpy as np

from .alignment import map_time, segments_from
from .attribution_features import (colour_votes, inverse_points, overview_edges, player_pixels,
                                  resolve_colours, shape_features)
from .media import frames
from .pipeline import round_header_visible
from .replay import context, REPO
from .store import ROOT, asset_path, atomic_json, digest, round_dir, write_attribution
from .storage import cache_root

VERSION = 'ownership-1'
PERSISTENT = {'toxic-screen', 'poison-cloud', 'cyber-cage', 'nebula'}


def evidence(pts, config):
    return {'asset_id': config['video']['asset_id'], 'video_ms': pts,
            'frame_ms': 1000/config['video']['fps'], 'crop': config['minimap']['rect']}


def desired_frames(path, times):
    """Decode sequentially, materializing only requested native frames."""
    import av
    if not times:
        return
    times = sorted(set(times)); i = 0
    with av.open(str(path)) as container:
        stream=container.streams.video[0]; stream.thread_type='AUTO'
        container.seek(max(0,int(times[0]/1000/float(stream.time_base))),stream=stream,backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts=float(frame.pts*stream.time_base)*1000
            if pts+.001 < times[i]:
                continue
            yield pts,frame.to_ndarray(format='bgr24')
            while i<len(times) and times[i]<=pts+.001:
                i+=1
            if i==len(times):
                break


def feature_schedule(base, rnd, maximum=180):
    times=[]
    for item in base['utility_instances']:
        geoms=item.get('geometry_frames', [])
        for index in sorted({0,len(geoms)//2,len(geoms)-1}):
            if geoms:
                times.append(geoms[index]['evidence']['video_ms'])
    times=sorted(set(times))
    if len(times)>maximum:
        times=[times[i] for i in np.linspace(0,len(times)-1,maximum).astype(int)]
    for offset in (500,1500,2500,3500,5000):
        pts=rnd['anchor_video_ms']+offset
        if any(s['kind']=='live' and s['video_start_ms']<=pts<s['video_end_ms'] for s in rnd['segments']):
            times.append(pts)
    return sorted(set(times))


def extract_features(base, config, rnd):
    ctx=context(config['map_id'],rnd['round_num'])
    segments=segments_from(rnd['segments']); static=overview_edges(ctx['map_name'],config['minimap'],REPO)
    visual=[u for u in base['utility_instances'] if u.get('geometry_frames')]
    frame_index={u['id']: sorted(u['geometry_frames'],key=lambda f:f['action_ms']) for u in visual}
    starts={uid:[g['action_ms'] for g in geoms] for uid,geoms in frame_index.items()}
    result={'records':{u['id']:[] for u in visual},'colour_samples':[], 'sampled_frames':0}
    for pts,frame in desired_frames(asset_path(config['video']['asset_id']),feature_schedule(base,rnd)):
        mapped=map_time(segments,pts)
        if mapped is None or not round_header_visible(frame,rnd):
            continue
        at=mapped[0]; players=player_pixels(ctx,at,config['minimap'])
        result['sampled_frames']+=1
        result['colour_samples'].append({'video_ms':pts,'votes':colour_votes(frame,config,ctx,at)})
        for item in visual:
            uid=item['id']; index=bisect.bisect_right(starts[uid],at+.02)-1
            if index<0:
                continue
            geom=frame_index[uid][index]
            if at>=geom['valid_until_ms']:
                continue
            value=shape_features(frame,geom['geometry'],config['minimap'],players,static)
            result['records'][uid].append({'video_ms':pts,'action_ms':at,**value})
    return result


def shape_center(item):
    g=item['geometry_frames'][0]['geometry']
    return np.asarray(g['center'] if g['kind']=='circle' else np.mean(g['points'],axis=0),float)


def summarize_appearance(samples):
    # First-series evidence review found wall end markers passing a circular-edge test.
    # A smoke must also have a uniform dark interior; coloured rims alone are not enough.
    accepted=[r for r in samples if r.get('accepted') and (r.get('kind')!='circle'
              or (r.get('dark_disc') and r.get('core_std',100)<=6 and r.get('radial_support',0)>=.75))]
    totals={c:sum(r.get('colours',{}).get(c,0) for r in accepted) for c in ('red','teal')}
    best=max(totals,key=totals.get)
    total=sum(totals.values())
    colour_frames=sum(r.get('colours',{}).get(best,0)>=.20 for r in accepted)
    colour=best if colour_frames>=2 and totals[best]>=4*max(.01,total-totals[best]) else None
    duration=accepted[-1]['video_ms']-accepted[0]['video_ms'] if accepted else 0
    return {'accepted':len(accepted)>=2 and duration>=200, 'colour':colour,
            'supporting_frames':len(accepted),'sampled_frames':len(samples),
            'appearance_span_ms':duration,'colour_support':totals,
            'dark_disc_frames':sum(bool(r.get('dark_disc')) for r in accepted)}


def plausible_casts(item, casts, players, team, start_ms):
    eligible=[c for c in casts if c['category']==item['category']
              and (team is None or players[c['player_id']]['team']==team)
              and c['action_ms']<=start_ms+2000]
    near=[c for c in eligible if c['action_ms']>=start_ms-10000 or c['ability_id'] in PERSISTENT]
    # Retrieval expansion is explicit; absence in a narrow window never proves absence of a skill.
    chosen=near if near else eligible
    return sorted(chosen,key=lambda c:abs(start_ms-c['action_ms'])), 'near_cast_or_persistent' if near else 'expanded_live_round'


def match_records(base, ctx, extracted, config):
    calibration=resolve_colours(extracted['colour_samples'])
    colour_team={v:k for k,v in calibration['team_to_colour'].items()}
    players={p['player_id']:p for p in ctx['players']}
    visual=[u for u in base['utility_instances'] if u.get('geometry_frames')]
    appearances={u['id']:summarize_appearance(extracted['records'].get(u['id'],[])) for u in visual}
    updates={}
    for item in visual:
        uid=item['id']; app=appearances[uid]; samples=extracted['records'].get(uid,[])
        good=[s for s in samples if s.get('accepted') and (s.get('kind')!='circle'
              or (s.get('dark_disc') and s.get('core_std',100)<=6 and s.get('radial_support',0)>=.75))]
        colour=app['colour']; borrowed=[]
        if app['accepted'] and colour is None and item['category']=='smoke':
            # A coloured travelling marker may become a dark stationary disc in the next fragment.
            first=item['geometry_frames'][0]['action_ms']
            for other in visual:
                other_app=appearances[other['id']]
                if other['id']==uid or other['category']!='smoke' or not other_app['accepted'] or not other_app['colour']:
                    continue
                last=other['geometry_frames'][-1]
                if not -200<=first-last['valid_until_ms']<=1500:
                    continue
                other_center=last['geometry'].get('center')
                if other_center is not None and np.linalg.norm(shape_center(item)-other_center)<=2:
                    borrowed.append(other['id'])
            colours={appearances[x]['colour'] for x in borrowed}
            if len(colours)==1:
                colour=next(iter(colours))
        team=colour_team.get(colour)
        first=min(g['action_ms'] for g in item['geometry_frames'])
        casts,window=plausible_casts(item,ctx['casts'],players,team,first)
        candidate_rows=[{k:c[k] for k in ('player_id','ability_id')}|{'cast_id':c['id'],'reason':window} for c in casts]
        status='unknown'; pid=ability=cast_id=None
        reason='Insufficient native appearance samples; shape is not established as a utility'
        if app['accepted']:
            if team is None:
                reason='Team colour not established; no ownership assigned'
                status='ambiguous' if len({c['player_id'] for c in casts})>1 else 'unknown'
            elif not casts:
                reason='No compatible RIB cast; no player invented'
            elif len({c['player_id'] for c in casts})>1:
                status='ambiguous'; reason='Several players remain compatible with visual and temporal evidence'
            else:
                status='inferred'; pid=casts[0]['player_id']
                abilities={c['ability_id'] for c in casts}
                ability=next(iter(abilities)) if len(abilities)==1 else None
                cast_id=casts[0]['id'] if len(casts)==1 else None
                reason='Native utility appearance and calibrated team colour agree; compatible casts share one player'
        group=f"{base['map_id']}-r{base['round_num']}-{uid}"
        if status=='inferred':
            if cast_id:
                group=f'cast-{cast_id}'
            else:
                cell=[round(float(v)/2) for v in shape_center(item)]
                group='owner-'+digest([base['map_id'],base['round_num'],pid,ability,cell,[c['id'] for c in casts]])[:24]
        feature_summary={**app,'observed_colour':colour,'calibrated_team':team,'borrowed_colour_tracks':borrowed,
                         'retrieval':window,'first_observed_action_ms':first,
                         'scores_are_accuracy':False}
        evs=[evidence(s['video_ms'],config) for s in (good[:2]+good[-1:])]
        if borrowed:
            for bid in borrowed:
                support=next((s for s in extracted['records'][bid] if s.get('accepted')),None)
                if support:evs.append(evidence(support['video_ms'],config))
        updates[uid]={'player_id':pid,'ability_id':ability,'cast_id':cast_id,
                      'attribution':{'status':status,'method':'rule','group_id':group,
                         'candidates':candidate_rows,'evidence':evs,'reason':reason,'features':feature_summary}}
    # Incompatible simultaneous smoke destinations cannot both be attributed to one cast.
    grouped={}
    for item in visual:
        patch=updates[item['id']]
        if item['category']=='smoke' and patch['cast_id']:
            grouped.setdefault(patch['cast_id'],[]).append(item)
    for items in grouped.values():
        for index,a in enumerate(items):
            for b in items[index+1:]:
                ga=a['geometry_frames'][0]['geometry'];gb=b['geometry_frames'][0]['geometry']
                if ga['kind']!='circle' or gb['kind']!='circle':continue
                overlap=any(max(x['start_ms'],y['start_ms'])<min(x['end_ms'],y['end_ms'])
                            for x in a.get('observed_intervals',[]) for y in b.get('observed_intervals',[]))
                if overlap and np.linalg.norm(shape_center(a)-shape_center(b))>ga['radius']+gb['radius']+1:
                    for row in (a,b):
                        patch=updates[row['id']];patch.update(player_id=None,ability_id=None,cast_id=None)
                        patch['attribution'].update(status='ambiguous',group_id=row['id'],
                            reason='Conflicting simultaneous visual destinations for the same cast')
    # First-match calibration: Toxic Screen is a persistent straight minimap stroke.
    # Reject off-line fragments instead of assigning every long coloured graphic to Viper.
    walls={}
    for item in visual:
        patch=updates[item['id']]
        if patch['cast_id'] and patch['ability_id']=='toxic-screen':
            walls.setdefault(patch['cast_id'],[]).append(item)
    for items in walls.values():
        lines=[]
        for item in items:
            points=np.asarray(item['geometry_frames'][0]['geometry']['points'],float)
            direction=points[-1]-points[0]; length=float(np.linalg.norm(direction))
            if length:
                lines.append((item,points,direction/length,length))
        def compatible(a,b):
            _,pa,da,_=a;_,pb,db,_=b
            normal=np.array([-da[1],da[0]])
            return abs(float(np.dot(da,db)))>=.985 and float(np.max(np.abs((pb-pa[0])@normal)))<=1.5
        if not lines:continue
        best=max(lines,key=lambda a:sum(b[3]*min(5,appearances[b[0]['id']]['supporting_frames']) for b in lines if compatible(a,b)))
        for line in lines:
            if not compatible(best,line):
                patch=updates[line[0]['id']];patch.update(player_id=None,ability_id=None,cast_id=None)
                patch['attribution'].update(status='ambiguous',group_id=line[0]['id'],
                    reason='Off-line fragment conflicts with the persistent Toxic Screen geometry')
    return updates,calibration


def process_round(config,rnd,root=ROOT,force=False):
    mid=config['map_id'];n=rnd['round_num'];directory=round_dir(mid,n,root)
    base=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
    path=asset_path(config['video']['asset_id'],root);st=path.stat()
    feature_code=(Path(__file__).with_name('attribution_features.py')).read_text(encoding='utf-8')
    feature_key=digest({'base':digest(base),'video':[st.st_size,st.st_mtime_ns],
                        'config':config,'features':feature_code,'schedule': 'representative-180-v1'})
    key=digest({'features':feature_key,'matcher':Path(__file__).read_text(encoding='utf-8'),'version':VERSION})
    out=directory/'attribution.json'
    if out.exists() and not force:
        previous=json.loads(out.read_text(encoding='utf-8'))
        if previous.get('fingerprint')==key and previous.get('base_digest')==digest(base):
            return {'map_id':mid,'round':n,'status':'cached'}
    cache=cache_root(root)/'attribution'/mid/f'r{n:03d}-{feature_key[:20]}.json'
    if cache.exists():
        extracted=json.loads(cache.read_text(encoding='utf-8'))
    else:
        extracted=extract_features(base,config,rnd);atomic_json(cache,extracted)
    ctx=context(mid,n);updates,calibration=match_records(base,ctx,extracted,config)
    counts={s:sum(p['attribution']['status']==s for p in updates.values()) for s in ('inferred','ambiguous','unknown')}
    overlay={'version':VERSION,'map_id':mid,'round_num':n,'base_digest':digest(base),
             'fingerprint':key,'feature_fingerprint':feature_key,'calibration':calibration,
             'updates':updates,'summary':counts,'sampled_frames':extracted['sampled_frames']}
    write_attribution(mid,n,overlay,root)
    return {'map_id':mid,'round':n,'status':'processed','palette':calibration['status'],**counts}


def main():
    cv2.setNumThreads(4)
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='*');p.add_argument('--rounds',type=int,nargs='*');p.add_argument('--force',action='store_true')
    args=p.parse_args()
    for file in sorted((ROOT/'configs').glob('*.json')):
        config=json.loads(file.read_text(encoding='utf-8'))
        if args.maps and config['map_id'] not in args.maps:continue
        for rnd in config['rounds']:
            if args.rounds and rnd['round_num'] not in args.rounds:continue
            print(json.dumps(process_round(config,rnd,force=args.force)),flush=True)


if __name__=='__main__':main()
