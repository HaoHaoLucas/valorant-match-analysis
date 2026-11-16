"""Read-only Omen distance/timing diagnostics; never calibrate from selected matches.

Existing associations already use measured speed and source distance. Agreement
in this report is therefore selection-biased, not independent accuracy evidence.
Native pixel distance is a 2D projection, not metres or a physical 3D path.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from src.team_analysis.minimap import rib_to_plot
from . import omen_flight, omen_smoke
from .attribution_features import inverse_points
from .replay import load_replay
from .skill_events import _round_events
from .store import ROOT, atomic_json, digest, visual_base


def difference_window(later, earlier):
    """Subtract uncertain timestamps, preserving open/censored bounds."""
    return {'earliest_ms':None if later[0] is None or earlier[1] is None else later[0]-earlier[1],
            'latest_ms':None if later[1] is None or earlier[0] is None else later[1]-earlier[0]}


def measure(detail, path, cast, origin, endpoint=None):
    motion=detail['motion'];arrival=motion.get('arrival')
    result={'path_id':path['id'],'cast_id':detail.get('cast_id'),'player_id':detail.get('player_id'),
            'status':'unknown','reason':None,'evidence':path['evidence'][:2],
            'source_is_directly_observed':False,'units':'native_minimap_pixels',
            'observed_speed_px_s':motion.get('observed_speed_px_s')}
    if not arrival:
        result['reason']='Arrival not continuously observed';return result
    result['arrival_video_window_ms']=arrival['video_window_ms']
    result['visible_travel_ms']=difference_window(arrival['video_window_ms'],[detail['first_video_ms']]*2)
    if endpoint and endpoint.get('status')=='observed':
        appearance=endpoint['appearance_video_window_ms']
        result['arrival_to_body_ms']=difference_window([appearance['earliest_ms'],appearance['latest_ms']],arrival['video_window_ms'])
    if not cast or origin is None:
        result['reason']='No unique cast or projected RIB source';return result
    if cast.get('cast_video_window_ms') is None:
        result['reason']='RIB cast is outside mapped live video';return result
    window=cast['cast_video_window_ms']
    result['cast_action_ms']=cast['cast_action_ms']
    result['alignment_error_ms']=cast['alignment_error_ms']
    result['cast_to_arrival_ms']=difference_window(arrival['video_window_ms'],[window['earliest_ms'],window['latest_ms']])
    result['source_to_arrival_px']=math.dist(origin,arrival['point_px'])
    speed=motion.get('observed_speed_px_s')
    if speed is None or not math.isfinite(speed) or speed<=0:
        result['reason']='No usable measured animation speed';return result
    # This estimate is never written to the source cast or activation timeline.
    result['distance_over_speed_ms']=1000*result['source_to_arrival_px']/speed
    result['cast_to_arrival_mid_ms']=sum(arrival['video_window_ms'])/2-cast['cast_video_ms']
    result['residual_mid_ms']=result['cast_to_arrival_mid_ms']-result['distance_over_speed_ms']
    result.update(status='exploratory',reason='Source is inferred; selected attribution already used distance and speed')
    return result


def summarize(rows):
    counts=Counter(r['status'] for r in rows)
    usable=[r for r in rows if r['status']=='exploratory']
    casts=Counter(r['cast_id'] for r in usable)
    # Different fragments of one cast must not inflate the descriptive sample.
    unique=[r for r in usable if casts[r['cast_id']]==1]
    summary={'path_rows':len(rows),'status_counts':dict(counts),'unique_cast_rows':len(unique),
             'duplicate_cast_rows_excluded':len(usable)-len(unique),
             'independent_accuracy':None}
    for key in ['source_to_arrival_px','observed_speed_px_s','cast_to_arrival_mid_ms','distance_over_speed_ms','alignment_error_ms']:
        values=[r[key] for r in unique if r.get(key) is not None]
        summary[key]={'min':min(values),'median':median(values),'max':max(values)} if values else None
    body=[r['arrival_to_body_ms'] for r in unique if r.get('arrival_to_body_ms')]
    finite=[(w['earliest_ms']+w['latest_ms'])/2 for w in body if None not in w.values()]
    summary['arrival_to_body_mid_ms']={'n':len(finite),'median':median(finite) if finite else None}
    ordered=sorted(unique,key=lambda r:r['source_to_arrival_px']);split=len(ordered)//2
    summary['distance_halves']={name:{'n':len(values),
        'distance_median_px':median(r['source_to_arrival_px'] for r in values) if values else None,
        'cast_to_arrival_median_ms':median(r['cast_to_arrival_mid_ms'] for r in values) if values else None}
        for name,values in [('near',ordered[:split]),('far',ordered[split:])]}
    return summary


def build(root=ROOT):
    report={'version':'omen-distance-audit-1','maps':{},'rounds':[], 'instances':[], 'errors':[],
            'source_times_modified':False,'predictions_modified':False,'holdout_processed':False,
            'interpretation':'Exploratory only: attribution already uses distance/speed; no independent validation or speed calibration',
            'timing_model':'cast_to_body = release_offset + travel_distance / animation_speed + appearance_delay + alignment_offset',
            'limitations':['2D native pixel projection is not physical 3D distance or metres',
                           'Map scales differ: distances and speeds are summarized per map only',
                           'First visible marker may follow an occluded origin',
                           'Appearance is not confirmed obstruction; no fixed delay is applied']}
    for mid in sorted(omen_flight.DEVELOPMENT_MAPS):
        config=json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        _,replay=load_replay(mid);map_rows=[]
        for rnd in config['rounds']:
            n=rnd['round_num'];directory=root/'maps'/mid/f'r{n:03d}'
            round_row={'map_id':mid,'round_num':n,'status':'not_processed'}
            try:
                automatic=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
                base=visual_base(automatic,directory)
                flight=omen_flight.read_overlay(mid,n,config,base,root)
                round_row['status']=flight['status']
                if flight['status']!='processed':
                    report['rounds'].append(round_row);continue
                casts={c['cast_id']:c for c in _round_events(mid,n,config,alignment=base['alignment'])}
                path=directory/'omen-endpoints.json'
                endpoints=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
                current=(endpoints.get('fingerprint')==omen_smoke.input_fingerprint(flight,config)
                         and endpoints.get('alignment_version')==digest(base['alignment']))
                endpoint_by={r['path_id']:r for r in endpoints.get('records',[])} if current else {}
                round_row['endpoint_status']='processed' if current else 'stale_or_missing'
                paths={p['id']:p for p in flight['records']}
                for detail in flight['diagnostics']:
                    cast=casts.get(detail.get('cast_id'));origin=None
                    if cast and cast.get('cast_pos_rib'):
                        pos=cast['cast_pos_rib'];plot=rib_to_plot(pos['x'],pos['y'],replay['bounds'],replay['map'])
                        pixel=inverse_points([plot],config['minimap'])[0];x,y,_,_=config['minimap']['rect']
                        origin=[float(pixel[0]-x),float(pixel[1]-y)]
                    row=measure(detail,paths[detail['id']],cast,origin,endpoint_by.get(detail['id']))
                    row.update(map_id=mid,round_num=n,flight_fingerprint=flight['fingerprint'])
                    map_rows.append(row)
            except (ValueError,OSError,KeyError,TypeError) as exc:
                round_row.update(status='error',reason=str(exc));report['errors'].append(round_row.copy())
            report['rounds'].append(round_row)
        report['maps'][mid]=summarize(map_rows);report['instances'].extend(map_rows)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/omen-distance.json')
    args=parser.parse_args();report=build();atomic_json(args.output,report)
    lines=['# Omen 距离与延迟诊断','',
           '只读探索性诊断。原有匹配已经使用距离和速度，本报告存在选择偏差，不能作为独立准确率或技能速度标定。','',
           '| 地图 | 去重后施放样本 | 较近组：距离 / 到达延迟中位数 | 较远组：距离 / 到达延迟中位数 | 到达后烟体出现中位数 | 对齐误差上限 |',
           '|---|---:|---|---|---|---|']
    for mid,r in report['maps'].items():
        text=[]
        for name in ['near','far']:
            g=r['distance_halves'][name]
            text.append(f"{g['distance_median_px']:.1f} px / {g['cast_to_arrival_median_ms']/1000:.3f} s (n={g['n']})" if g['n'] else '无样本')
        b=r['arrival_to_body_mid_ms'];body=f"{b['median']/1000:.3f} s (n={b['n']})" if b['n'] else '未知'
        error=r['alignment_error_ms']
        error_text=f"±{error['max']:.0f} ms" if error else '未知'
        lines.append(f"| {mid} | {r['unique_cast_rows']} | {text[0]} | {text[1]} | {body} | {error_text} |")
    lines+=['','px 是该地图原视频小地图中的像素，不是米；跨地图不可直接比较。',
            '上述施放到到达延迟为映射时间窗的中点统计；须结合对齐误差解读，不能把组间差异当作已证实的距离效应。',
            'RIB 原始施放时间保持不变。施放到到达的范围包含视频对齐误差，可能出现负下界；到达到烟体出现使用同一视频 PTS 差。',
            '距离/速度仅为飞行候选时长，不代替展开或生效时间；缺失边界不填补，272-m1 未处理。']
    args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'maps':report['maps'],'rounds':len(report['rounds']),'errors':report['errors']},ensure_ascii=False))


if __name__=='__main__':main()
