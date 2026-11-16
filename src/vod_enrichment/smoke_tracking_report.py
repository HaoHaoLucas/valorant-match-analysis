"""Before/after audit with source-backed position and appearance exports."""
from collections import Counter
import hashlib
import json

from . import store
from .omen_positions import VERSION
from .replay import context


def build(root=store.ROOT):
    baseline=json.loads((root/'validation/omen-tracking-fix/baseline-20261008.json').read_text(encoding='utf-8'))
    rounds=[];records=[];omen=[];before=Counter();after=Counter();aliases=0
    for key,old in baseline['rounds'].items():
        path=root/'maps'/key/'smoke-positions.json'
        new=json.loads(path.read_text(encoding='utf-8'))
        current=new.get('version')==VERSION
        rows=new['smoke_position_candidates'] if current else []
        counts={}
        for label,items,total in [('before',old['smoke_position_candidates'],before),('after',rows,after)]:
            c=Counter({'observations':len(items),
                'body_observations':sum(p['position_basis']=='smoke_body' for p in items),
                'owned_body_observations':sum(p['position_basis']=='smoke_body' and p['association']['status'] in {'inferred','reviewed'} for p in items),
                'appearance_candidates':sum(bool(p.get('appearance')) for p in items)})
            counts[label]=dict(c);total.update(c)
        rounds.append({'map_id':new['map_id'],'round_num':new['round_num'],'current':current,**counts})
        ctx=context(new['map_id'],new['round_num']) if rows else {'casts':[],'players':[]}
        casts={c['id']:c for c in ctx['casts']}
        players={p['player_id']:p for p in ctx['players']}
        for p in rows:
            aliases+=len(p.get('legacy_ids',[]))
            if p['position_basis']!='smoke_body':continue
            records.append({'map_id':new['map_id'],'round_num':new['round_num'],'position_id':p['id'],
                'center_plot_percent':p['samples'][0]['point'],
                'association':p['association'],'compatible_ability_ids':p['compatible_ability_ids'],
                'observed_source_span_ms':[p['samples'][0]['video_ms'],p['samples'][-1]['video_ms']],
                'appearance':p.get('appearance'),'activation_end':None,
                'quality':p['quality'],'evidence':p['evidence'],'legacy_ids':p.get('legacy_ids',[])})
            ids=p['association']['candidate_cast_ids']
            identities={(casts[c]['player_id'],casts[c]['ability_id']) for c in ids if c in casts}
            if (p['association']['status'] in {'inferred','reviewed'} and ids
                    and all(c in casts for c in ids) and len(identities)==1):
                player_id,ability_id=next(iter(identities))
                if ability_id=='dark-cover':
                    appearance=p.get('appearance')
                    omen.append({**records[-1], 'player_id':player_id,
                        'player_name':players[player_id]['name'],'team_name':players[player_id]['team_name'],
                        'ability_id':ability_id,'candidate_cast_ids':ids,
                        'effect_start_candidate_window_ms':appearance['action_window_ms'] if appearance else None,
                        'effect_start_status':'minimap_appearance_proxy' if appearance else 'unknown',
                        'effect_start_confirmed':False,'effect_end_ms':None})
    journals_unchanged=all((root/p).exists() and hashlib.sha256((root/p).read_bytes()).hexdigest()==h
                           for p,h in baseline['journals'].items())
    report={'version':VERSION,'automatic_only':True,'processed_rounds':sum(r['current'] for r in rounds),
        'total_rounds':len(rounds),'before':dict(before),'after':dict(after),
        'preserved_aliases':aliases,'correction_journals_unchanged':journals_unchanged,
        'correction_journals_checked':len(baseline['journals']),'rounds':rounds,'positions':records,
        'limitations':['Counts are observation runs, not independent unique Omen instances.',
            'Grey discs with unresolved ownership can be other smoke abilities.',
            'Minimap appearance is a timing proxy, not independently confirmed world obstruction.',
            'Observation endpoints are censored; activation_end remains unknown.',
            'Action windows include alignment uncertainty; native PTS width is not overall accuracy.']}
    report['omen_export']={'file':'omen-position-time-candidates.json','records':len(omen),
        'appearance_candidates':sum(p['appearance'] is not None for p in omen)}
    store.atomic_json(root/'reports/omen-position-time-candidates.json',{
        'version':VERSION,'automatic_only':True,'coordinate_space':'plot_percent',
        'records_are_observations_not_unique_instances':True,
        'time_unit':'ms','time_origin':'RIB round action phase for effect_start_candidate_window_ms; source PTS for observed_source_span_ms',
        'limitations':report['limitations'],'positions':omen})
    eval_path=root/'reports/omen-center-launch-candidate.json'
    if eval_path.exists():
        report['selected_episode_regression']={k:v for k,v in json.loads(eval_path.read_text(encoding='utf-8')).items() if k!='rows'}
    store.atomic_json(root/'reports/omen-tracking-fix.json',report)
    lines=['# Omen 连续烟体与出现时间修复','',
        f"当前版本处理 {report['processed_rounds']}/{report['total_rounds']} 回合；{len(baseline['journals'])} 份人工日志内容保持不变：{journals_unchanged}。",'',
        '| 指标 | 修复前 | 修复后 |','|---|---:|---:|',
        *[f"| {label} | {before[k]} | {after[k]} |" for k,label in [
            ('observations','观测记录（不是烟实例数）'),('body_observations','烟体观测片段'),
            ('owned_body_observations','有归属的烟体片段'),('appearance_candidates','小地图出现时间候选')]],'',
        '补查前一帧烟位的填充与圆弧像素，恢复 Hough 漏提案。当前帧没有证据则断开，切镜头、头像遮挡及同位置的新施放标记均不强连。',
        '小地图标记转为灰色烟体时，保存原生相邻帧及行动时钟误差范围。片段末端不当作消散，未填充已确认生效区间。',
        '自动坐标、候选施放、原视频片段、出现窗口和旧 ID 见同名 JSON 的 positions。灰色形状归属未定时不能当作 Omen。','',
        f"Omen 专用导出：`omen-position-time-candidates.json`，{len(omen)} 条有归属依据的烟体观测，其中 {report['omen_export']['appearance_candidates']} 条有出现时间候选。记录可能仍有碎片，不是独立烟实例数。",'',
        '复现：`py -m src.vod_enrichment.omen_positions --workers 2`，随后 `py -m src.vod_enrichment.smoke_tracking_report`。']
    (root/'reports/omen-tracking-fix.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    report=build();print(json.dumps({k:report[k] for k in ('processed_rounds','before','after','correction_journals_unchanged')}))
