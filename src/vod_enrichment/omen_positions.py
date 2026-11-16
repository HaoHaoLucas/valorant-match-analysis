"""Cast-window and live-segment position discovery, without flight prerequisites.

Stationary native glyphs remain candidates: no ownership or obstruction claim.
"""
from __future__ import annotations
import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from . import store
from .alignment import segments_from, map_time
from .media import frames
from .omen_flight import load_template, DEVELOPMENT_MAPS, _signature
from .omen_detector import candidates, fingerprint as detector_fingerprint
from .pipeline import round_header_visible
from .replay import context, load_replay, REPO
from .attribution_features import overview_edges
from .smoke_centers import detect as body_candidates, measure as measure_body
from .smoke_tracking import BodyTracker, retain_aliases
from .omen_flight import read_overlay
from . import omen_colours
import numpy as np
from .schema import SmokePositionCandidate
from .storage import cache_root
from .vision import project

VERSION = 'omen-position-discovery-5'


def search_windows(casts, segments):
    windows = []
    for sid, seg in enumerate(segments):
        if seg.kind != 'live':
            continue
        for cast in casts:
            if not seg.action_start_ms <= cast['action_ms'] < seg.action_end_ms:
                continue
            ratio = (cast['action_ms']-seg.action_start_ms)/(seg.action_end_ms-seg.action_start_ms)
            pts = seg.video_start_ms+ratio*(seg.video_end_ms-seg.video_start_ms)
            windows.append((sid, max(seg.video_start_ms, pts-2000-seg.error_ms),
                            min(seg.video_end_ms, pts+10000+seg.error_ms)))
    merged = []
    for sid, a, b in sorted(windows):
        if merged and merged[-1][0] == sid and a <= merged[-1][2]:
            merged[-1] = (sid, merged[-1][1], max(b, merged[-1][2]))
        else:
            merged.append((sid,a,b))
    return merged


def stationary_runs(observations):
    """Short local stability only; never bridge missing frames or crossed glyphs."""
    active=[]; done=[]
    for frame in observations:
        pts=frame['video_ms']; hits=frame['hits'] if frame['live'] else []
        edges={i:[j for j,h in enumerate(hits) if h['colour']==r[-1]['colour']
                  and math.dist((h['x'],h['y']),(r[0]['x'],r[0]['y']))<=3
                  and pts-r[-1]['video_ms']<=250] for i,r in enumerate(active)}
        used=set(); next_active=[]
        for i,r in enumerate(active):
            js=edges[i]
            if len(js)==1 and sum(js[0] in v for v in edges.values())==1:
                j=js[0];used.add(j);next_active.append(r+[hits[j]|{'video_ms':pts}])
            else:
                done.append(r)
        next_active += [[h|{'video_ms':pts}] for j,h in enumerate(hits) if j not in used]
        active=next_active
    done+=active
    return [r for r in done if len(r)>=3 and r[-1]['video_ms']-r[0]['video_ms']>=350]


def associate_marker(row, colour, calibration, casts, players):
    """Omen glyph appearance plus independently calibrated team colour.

    A wide time window may resolve a player while preserving several casts.
    The position remains marker-inferred, never a settled body observation.
    """
    if calibration.get('status')!='calibrated':return row
    palette=calibration.get('team_to_colour',{})
    teams={p['player_id']:p['team'] for p in players}
    candidates=set(row['association']['candidate_cast_ids'])
    kept=[c for c in casts if c['id'] in candidates and c['ability_id']=='dark-cover'
          and palette.get(teams.get(c['player_id']))==colour]
    if not kept:return row
    owners={c['player_id'] for c in kept}
    row['association']={'status':'inferred' if len(owners)==1 else 'ambiguous',
        'candidate_cast_ids':[c['id'] for c in kept],
        'reason':'第一场固定的 Omen 彩色环模板、短时稳定位置、当回合独立标定队伍颜色及 RIB 施放检索区间共同支持。'
                 '多次施放均保留；不选最近时间，不把标记点当作最终烟体中心。'}
    return row


def associate_body(row, flight, casts, markers):
    """Identity needs a spatially continuous, current native Omen path.

    Temporal compatibility alone leaves ALL smoke types in the candidate set.
    Multiple retained casts of the same player are allowed without exact cast.
    """
    first=row['samples'][0]; point=first['point']; pts=first['video_ms']
    linked=[]
    for path in flight.get('records', []) if flight.get('status')=='processed' else []:
        samples=path.get('samples',[])
        if not samples or path.get('alignment_version')!=row['alignment_version']:
            continue
        end=samples[-1]; gap=pts-end['video_ms']
        if not -200<=gap<=2000 or math.dist(end['point'],point)>1.2:
            continue
        bridge=gap<=450 or any(
            math.dist(m['samples'][0]['point'],point)<=1.2
            and m['samples'][0]['video_ms']<=end['video_ms']+250
            and m['samples'][-1]['video_ms']>=pts-450 for m in markers)
        if bridge:
            linked.append(path)
    if not linked:
        return row
    by_id={c['id']:c for c in casts}
    ids=sorted({cid for p in linked for cid in p['association']['candidate_cast_ids']})
    identities={(by_id[c]['player_id'],by_id[c]['ability_id']) for c in ids if c in by_id}
    diagnostics={d['id']:d for d in flight.get('diagnostics',[])}
    supported=all(p['association']['status'] in {'inferred','reviewed'}
                  or diagnostics.get(p['id'],{}).get('player_id') is not None for p in linked)
    resolved=bool(ids and len(identities)==1 and supported and all(c in by_id for c in ids))
    row['supporting_path_ids']=[p['id'] for p in linked]
    row['compatible_ability_ids']=['dark-cover']
    row['association']={'status':'inferred' if resolved else 'ambiguous' if ids else 'unknown',
        'candidate_cast_ids':ids,
        'reason':'烟体中心与近邻原生 Omen 动画末段连续；复用当前版本的颜色、起点走廊及施放区间约束。'
                 + ('保留施放一致指向同一选手；多次施放时不指定 cast_id。' if resolved else '路径身份仍有歧义，不按最近时间分配。')}
    return row


def merge_markers(markers, bodies):
    """Only one-to-one observed marker-to-body transitions create aliases."""
    edges={b['id']:[m for m in markers
        if 0<=b['samples'][0]['video_ms']-m['samples'][-1]['video_ms']<=450
        and math.dist(b['samples'][0]['point'],m['samples'][-1]['point'])<=1.2] for b in bodies}
    consumed=set()
    for b in bodies:
        matches=edges[b['id']]
        if len(matches)!=1:
            continue
        m=matches[0]
        if sum(any(a['id']==m['id'] for a in options) for options in edges.values())!=1:
            continue
        # Preserve old deep links while the center now comes from the body.
        if m['association']['status'] in {'inferred','reviewed'}:
            previous=set(b['association']['candidate_cast_ids'])
            incoming=set(m['association']['candidate_cast_ids'])
            if b['supporting_path_ids'] and previous and not previous.intersection(incoming):
                b['association']={'status':'ambiguous','candidate_cast_ids':sorted(previous|incoming),
                                  'reason':'烟体近邻路径和标记颜色身份冲突，保留两者。'}
            else:
                # An unassigned path supplies no opposing identity. A
                # calibrated one-to-one marker transition can also resolve a
                # path's retained ambiguity via their shared candidates.
                b['association']=dict(m['association'])
                if b['supporting_path_ids'] and previous:
                    b['association']['candidate_cast_ids']=sorted(previous&incoming)
                b['association']['reason']='唯一标记到烟体的时空连续转换；'+m['association']['reason']
                b['compatible_ability_ids']=['dark-cover']
        b['legacy_ids']=sorted(set(b.get('legacy_ids',[])+[b['id']]+m.get('legacy_ids',[])))
        b['id']=m['id'];consumed.add(m['id'])
    return [m for m in markers if m['id'] not in consumed]+bodies


def appearance_from_transition(transition, native, seg, asset_id, crop, frame_ms):
    """Bound the minimap transition with source PTS and the actual clock rate."""
    a,b=transition['last_marker_video_ms'],transition['first_body_video_ms']
    relevant=[f for f in native if a-.01<=f['video_ms']<=b+.01]
    if any(not f['live'] for f in relevant):
        return None
    markers=[f['video_ms'] for f in relevant if f.get('marker_present')]
    if markers:a=max(markers)
    bodies=[f['video_ms'] for f in relevant if f['video_ms']>a and f['centers'] and not f.get('marker_present')]
    if bodies:b=min(bodies)
    ma,mb=seg.action_time(a),seg.action_time(b)
    if ma is None or mb is None or b<=a:return None
    rate=(seg.action_end_ms-seg.action_start_ms)/(seg.video_end_ms-seg.video_start_ms)
    return {'semantics':'minimap_body_appearance_proxy',
        'video_window_ms':{'earliest_ms':a,'latest_ms':b},
        'action_window_ms':{'earliest_ms':ma-seg.error_ms-frame_ms*rate,
                            'latest_ms':mb+seg.error_ms+frame_ms*rate},
        'evidence':[{'asset_id':asset_id,'video_ms':t,'frame_ms':frame_ms,'crop':crop} for t in (a,b)]}


def build_body_rows(observations, markers, flight, casts, mid, number, config, base,
                    segs, seg, source, rnd, static, template=None):
    body_frames=[o|{'hits':o['bodies']} for o in observations]
    rows=[];checks=[];x,y,w,h=config['minimap']['rect'];frame_ms=1000/config['video']['fps']
    for run in stationary_runs(body_frames):
        pts=run[0]['video_ms'];end=run[-1]['video_ms']
        center=np.median([[a['x'],a['y']] for a in run],axis=0)
        xy=project([[center[0]+x,center[1]+y]],config['minimap']['homography'])
        if xy is None:continue
        mapped=map_time(segs,pts)
        if mapped is None:continue
        # Grey alone cannot distinguish Omen from Viper/Cypher/Harbor.
        compatible=[c['id'] for c in casts if
            (c['ability_id'] in {'poison-cloud','cyber-cage'} and c['action_ms']<=mapped[0]+seg.error_ms)
            or c['action_ms']-2000-seg.error_ms<=mapped[0]<=c['action_ms']+10000+seg.error_ms]
        native=[]
        # A censored fragment has no claimed onset to refine. Seeking the
        # full video again for every such fragment dominated processing time
        # while contributing nothing to its position or time contract.
        onset_frames=frames(source,max(seg.video_start_ms,pts-210),min(seg.video_end_ms,pts+40),None) if run[0].get('marker_transition') else []
        for t,f in onset_frames:
            live=round_header_visible(f,rnd)
            roi=f[y:y+h,x:x+w]
            near=measure_body(roi,[(center[0],center[1],r) for r in range(9,18)],static) if live else []
            marker_present=bool(live and run[0].get('marker_transition') and template is not None
                and any(math.dist((a['x'],a['y']),center)<=3 for a in candidates(roi,template,detector=config.get('smoke_detector'))))
            native.append({'video_ms':t,'live':live,'centers':[[a['x'],a['y']] for a in near],
                           'marker_present':marker_present})
        rid='smoke-body-'+store.digest([mid,number,config['video']['asset_id'],round(pts,3),list(center)])[:24]
        evidence=[{'asset_id':config['video']['asset_id'],'video_ms':t,'frame_ms':frame_ms,'crop':[x,y,w,h]}
                  for t in (pts,run[len(run)//2]['video_ms'],end)]
        row={'id':rid,'kind':'point','map_asset_version':base['coordinate_version'],
            'samples':[{'video_ms':t,'action_ms':map_time(segs,t)[0],'alignment_error_ms':seg.error_ms,
                'observation_error_ms':frame_ms,'point':list(xy[0])} for t in (pts,end)],
            'alignment_version':store.digest(base['alignment']),'evidence':evidence,
            'position_basis':'smoke_body','landing_status':'body_supported',
            'center_basis':'原生灰色填充、分布圆弧与连续帧稳定中心；半径仅为内部拟合参数，空间精度未验收。',
            'compatible_ability_ids':['dark-cover','poison-cloud','cyber-cage','cove'],
            'first_observation':'left_censored',
            'quality':{'status':'candidate','method':'inferred','score':min(a['score'] for a in run),
                'time_error_ms':seg.error_ms+200+frame_ms,'spatial_error_percent':None,
                'reason':'独立烟体形状与短时稳定性支持中心；不证明技能类型、归属或开始遮挡时间。'},
            'association':{'status':'ambiguous' if compatible else 'unknown','candidate_cast_ids':compatible,
                'reason':'灰色烟体不独自证明 Omen；时间仅检索，保留其他烟类型和旧部署。'}}
        row=associate_body(row,flight,casts,markers)
        transition=run[0].get('marker_transition')
        if transition:
            row['appearance']=appearance_from_transition(transition,native,seg,config['video']['asset_id'],
                                                         [x,y,w,h],frame_ms)
            if row['appearance']:
                row['first_observation']='appearance_candidate'
        rows.append(SmokePositionCandidate.model_validate(row).model_dump(mode='json'))
        checks.append({'candidate_id':rid,'native_center_checks':native,'scan_frames':len(run),
                       'center_spread_px':max(math.dist((a['x'],a['y']),center) for a in run)})
    return rows,checks


def process_round(mid, number, root=store.ROOT):
    if mid not in DEVELOPMENT_MAPS:
        raise ValueError('Holdout is excluded from position discovery')
    config=json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
    rnd=next(r for r in config['rounds'] if r['round_num']==number)
    directory=store.round_dir(mid,number,root)
    automatic=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
    base=store.skill_base(store.attributed_base(store.visual_base(automatic,directory),directory),directory)
    ctx=context(mid,number)
    calibration=omen_colours.process({**ctx,**base},config,root)
    casts=[c for c in ctx['casts'] if c['ability_id']=='dark-cover']
    smoke_casts=[c for c in ctx['casts'] if c['ability_id'] in {'dark-cover','poison-cloud','cyber-cage','cove'}]
    flight=read_overlay(mid,number,config,base,root)
    segs=segments_from(base['alignment']); source=store.asset_path(config['video']['asset_id'],root)
    fingerprint=store.digest({'version':VERSION,'source':_signature(source),'config':config,
        'detector':detector_fingerprint(config.get('smoke_detector')),
        'flight':flight.get('fingerprint'),'calibration':calibration,'base':store.digest(base),'code':Path(__file__).read_text(encoding='utf-8'),
        'dependencies':{n:Path(__file__).with_name(n).read_text(encoding='utf-8') for n in
                        ('omen_flight.py','alignment.py','pipeline.py','vision.py','schema.py','smoke_centers.py','smoke_tracking.py','attribution_features.py')}})
    cache=cache_root(root)/'omen-positions'/f'{mid}-r{number:03d}-{fingerprint}.json'
    if cache.exists():
        result=json.loads(cache.read_text(encoding='utf-8'))
    else:
        template=load_template(root);x,y,w,h=config['minimap']['rect'];frame_ms=1000/config['video']['fps']
        rows=[]; scans=[]; windows=search_windows(casts,segs)
        _, replay=load_replay(mid)
        static=overview_edges(replay['map'],config['minimap'],REPO)
        # Scan each containing live segment once: union of cast searches and fallback.
        # Segments without casts are also scanned to retain unassociated observations.
        for sid,seg in enumerate(segs):
            if seg.kind!='live' or not casts:
                continue
            scan_key=store.digest({'source':_signature(source),'minimap':config['minimap'],'round':rnd,
                'start':seg.video_start_ms,'end':seg.video_end_ms,
                'detector':Path(__file__).with_name('smoke_centers.py').read_text(encoding='utf-8'),
                'marker_detector':detector_fingerprint(config.get('smoke_detector')),
                'tracker':Path(__file__).with_name('smoke_tracking.py').read_text(encoding='utf-8'),
                'marker':Path(__file__).with_name('omen_flight.py').read_text(encoding='utf-8'),
                'static':config['minimap'].get('overview_sha256')})
            scan_cache=cache_root(root)/'omen-center-frames'/f'{mid}-r{number:03d}-{scan_key}.json'
            if scan_cache.exists():
                observations=json.loads(scan_cache.read_text(encoding='utf-8'))
            else:
                observations=[]
                tracker=BodyTracker()
                for pts,frame in frames(source,seg.video_start_ms,seg.video_end_ms,5):
                    live=round_header_visible(frame,rnd);roi=frame[y:y+h,x:x+w]
                    hits=candidates(roi,template,detector=config.get('smoke_detector')) if live else []
                    bodies=body_candidates(roi,static) if live else []
                    bodies=tracker.update(roi,pts,live,bodies,hits,static)
                    observations.append({'video_ms':pts,'live':live,'hits':hits,'bodies':bodies})
                store.atomic_json(scan_cache,observations)
            scans.append({'segment_id':sid,'start_ms':seg.video_start_ms,'end_ms':seg.video_end_ms,
                          'frames':len(observations),'readable_header_frames':sum(o['live'] for o in observations),
                          'scope':'cast_windows_and_full_live_segment_fallback'})
            segment_rows=[]
            for run in stationary_runs(observations):
                first,last=run[0],run[-1];pts=first['video_ms'];mapped=map_time(segs,pts)
                xy=project([[first['x']+x,first['y']+y]],config['minimap']['homography'])
                if xy is None:continue
                compatible=[c['id'] for c in casts if c['action_ms']-2000-seg.error_ms<=mapped[0]<=c['action_ms']+10000+seg.error_ms]
                # Native recheck near onset, storing numerical evidence only.
                native=[]
                for t,f in frames(source,max(seg.video_start_ms,pts-210),min(seg.video_end_ms,pts+40),None):
                    if not round_header_visible(f,rnd):continue
                    near=[a for a in candidates(f[y:y+h,x:x+w],template,detector=config.get('smoke_detector')) if a['colour']==first['colour']
                          and math.dist((a['x'],a['y']),(first['x'],first['y']))<=3]
                    native.append({'video_ms':t,'present':bool(near)})
                ev=[{'asset_id':config['video']['asset_id'],'video_ms':t,'frame_ms':frame_ms,'crop':[x,y,w,h]}
                    for t in (pts,last['video_ms'])]
                preceding=next((o for o in reversed(observations) if o['video_ms']<pts),None)
                appeared=bool(preceding and preceding['live'] and not any(
                    math.dist((a['x'],a['y']),(first['x'],first['y']))<=3 for a in preceding['hits']))
                rid='smoke-position-'+store.digest([mid,number,config['video']['asset_id'],round(pts,3),first['colour'],round(first['x']),round(first['y'])])[:24]
                row={'id':rid,'kind':'point','map_asset_version':base['coordinate_version'],
                     'samples':[{'video_ms':t,'action_ms':map_time(segs,t)[0],'alignment_error_ms':seg.error_ms,
                                 'observation_error_ms':frame_ms,'point':list(xy[0])} for t in (pts,last['video_ms'])],
                     'alignment_version':store.digest(base['alignment']),'evidence':ev,
                     'position_basis':'terminal_marker','first_observation':'appearance_candidate' if appeared else 'left_censored',
                     'quality':{'status':'candidate','method':'observed','score':min(a['score'] for a in run),
                                'time_error_ms':seg.error_ms+200+frame_ms,'spatial_error_percent':None,
                                'reason':'局部稳定的原生烟标记候选；尚未确认烟体、最终落点、归属或生效。'},
                     'association':{'status':'ambiguous' if len(compatible)>1 else 'unknown','candidate_cast_ids':compatible,
                                    'reason':'时间窗口仅用于检索；即使只剩一条施放也不据此自动归属。'}}
                row['landing_status']='marker_inferred'
                row=associate_marker(row,first['colour'],calibration,casts,ctx['players'])
                segment_rows.append(SmokePositionCandidate.model_validate(row).model_dump(mode='json'))
                scans.append({'candidate_id':rid,'native_onset_checks':native})
            body_rows,body_checks=build_body_rows(observations,segment_rows,flight,smoke_casts,
                                                mid,number,config,base,segs,seg,source,rnd,static,template)
            rows.extend(merge_markers(segment_rows,body_rows))
            scans.extend(body_checks)
        previous_path=directory/'smoke-positions.json'
        if previous_path.exists():
            previous=json.loads(previous_path.read_text(encoding='utf-8'))
            if previous.get('base_digest')==store.digest(base):
                rows=retain_aliases(rows,previous.get('smoke_position_candidates',[]))
        result={'map_id':mid,'round_num':number,'base_digest':store.digest(base),'version':VERSION,
                'fingerprint':fingerprint,'smoke_position_candidates':rows,'search_windows':windows,'scan_evidence':scans}
        store.atomic_json(cache,result)
    overlay={k:result[k] for k in ('map_id','round_num','base_digest','version','fingerprint','smoke_position_candidates')}
    store.write_positions(mid,number,overlay,root)
    return {'map_id':mid,'round_num':number,'candidates':len(result['smoke_position_candidates']),'cache':str(cache)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='+',default=sorted(DEVELOPMENT_MAPS));p.add_argument('--rounds',type=int,nargs='+')
    p.add_argument('--workers',type=int,choices=[1,2],default=1)
    args=p.parse_args()
    if set(args.maps)-DEVELOPMENT_MAPS:p.error('Holdout excluded')
    cv2.setNumThreads(2)
    for mid in args.maps:
        cfg=json.loads((store.ROOT/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        rounds=[r['round_num'] for r in cfg['rounds'] if not args.rounds or r['round_num'] in args.rounds]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(lambda n:process_round(mid,n),rounds):
                print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
