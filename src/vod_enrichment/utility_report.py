"""Reproducible coverage report for the visual/lifecycle stage.

Counts are instances after component/group deduplication. They are not recall or
accuracy; independent truth comes only from submitted hidden reference packets.
"""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
from .store import ROOT,atomic_json,digest,load,visual_base,attributed_base

MAPS=['270-m1','270-m2','274-m1','274-m2']


def identity_counts(data):
    groups={}
    for u in data.get('utility_instances',[]):
        if u.get('geometry_frames'):
            a=u.get('attribution') or {};groups.setdefault(a.get('group_id') or u['id'],[]).append(u)
    result=Counter();by_ability={};reasons=Counter()
    for members in groups.values():
        statuses={(u.get('attribution') or {}).get('status','unknown') for u in members}
        identities={(u.get('player_id'),u.get('ability_id')) for u in members}
        resolved=statuses<={'inferred','reviewed'} and len(identities)==1 and all(u.get('player_id') for u in members)
        state=('reviewed' if statuses=={'reviewed'} else 'inferred') if resolved else ('ambiguous' if 'ambiguous' in statuses or len(identities)>1 else 'unknown')
        result[state]+=1;result['resolved_groups']+=bool(resolved)
        complete=resolved and all(u.get('ability_id') for u in members)
        result['identity_complete_groups']+=bool(complete)
        cast_ids={u.get('cast_id') for u in members}
        result['exact_cast_groups']+=bool(complete and len(cast_ids)==1 and None not in cast_ids)
        result['complete_skill_groups']+=bool(complete and all(u.get('quality',{}).get('status')=='confirmed' and u.get('active_intervals') and all(g.get('quality',{}).get('status')=='confirmed' for g in u['geometry_frames']) for u in members))
        abilities={u['ability_id'] for u in members} if complete else {c['ability_id'] for u in members for c in (u.get('attribution') or {}).get('candidates',[]) if c.get('retained',True)}
        for ability in abilities or {'unknown'}:
            by_ability.setdefault(ability,Counter())[state]+=1
        for reason in {(u.get('attribution') or {}).get('reason') for u in members} - {None}:
            reasons[reason]+=1
    return {**dict(result),'groups':len(groups),'by_ability':{k:dict(v) for k,v in by_ability.items()},'reasons':dict(reasons)}

def build(root=ROOT,maps=MAPS):
    summary={'version':'utility-report-5','maps':{},'rounds':[],'errors':[],'totals':Counter(),'automatic_totals':Counter(),'independent':{'submitted':0,'identified':0,'unknown':0},
             'definitions':{'identity_complete_groups':'Player/ability resolved only; geometry and activity may remain unconfirmed',
                            'complete_skill_groups':'Research-confirmed identity, geometry and active intervals',
                            'groups':'Deduplicated visual candidates, not a ground-truth recall denominator'},
             'acceptance':{'status':'NOT_ACCEPTED','reason':'Independent references are not yet sufficient to estimate coverage/precision'}}
    for mid in maps:
        row={'rounds_expected':0,'rounds_processed':0,'visual_tracks':0,'instances':0,'groups':0,
             # Keep attributed_groups for backwards compatibility.  It means
             # that an attribution record exists, including ambiguous records;
             # resolved_groups is the actionable identity count.
             'attributed_groups':0,'resolved_groups':0,'identity_complete_groups':0,'complete_skill_groups':0,'rounds_current_cache_contract':0,
             'exact_cast_groups':0,'geometry':0,'inferred':0,'reviewed':0,
             'ambiguous':0,'unknown':0,'possible_active':0,'active_confirmed':0,
             'cast_cues':0,'deployment_boundaries':0,'possible_activation_spans':0,
             'alignment_error_ms':[],'clock_fit_error_ms':[],'latency_uncertainty_ms':[],
             'alignment_sources':Counter(),'by_ability':{}}
        cfg=root/'configs'/f'{mid}.json'
        if cfg.exists(): row['rounds_expected']=len(json.loads(cfg.read_text(encoding='utf-8')).get('rounds',[]))
        for path in sorted((root/'maps'/mid).glob('r*/published.json')):
            n=int(path.parent.name[1:])
            try:
                data,changes=load(mid,n,root)
                base=json.loads((path.parent/'automatic.json').read_text(encoding='utf-8'))
                automatic=attributed_base(visual_base(base,path.parent),path.parent)
            except (ValueError,OSError,KeyError,TypeError) as exc:
                summary['errors'].append({'map_id':mid,'round_num':n,'reason':str(exc)})
                continue
            if data is None or not data.get('source',{}).get('utility_algorithm'):
                continue
            row['rounds_processed']+=1
            row['rounds_current_cache_contract']+=data['source']['utility_algorithm']=='utility-pipeline-3'
            auto_counts=identity_counts(automatic);corrected_counts=identity_counts(data)
            summary['rounds'].append({'map_id':mid,'round_num':n,'automatic':auto_counts,'corrected':corrected_counts,
                                     'pipeline_version':data['source']['utility_algorithm'],'revision':len(changes),
                                     'review_conflicts':len(data.get('coverage',{}).get('review_conflicts',[]))})
            for key,value in auto_counts.items():
                if isinstance(value,int):summary['automatic_totals'][key]+=value
            items=data.get('utility_instances',[]);visual=[u for u in items if u.get('geometry_frames')]
            row['visual_tracks']+=len(visual);row['geometry']+=sum(bool(u.get('geometry_frames')) for u in visual)
            groups={}
            for u in visual:
                a=u.get('attribution') or {};groups.setdefault(a.get('group_id',u['id']),[]).append(u)
            row['instances']+=len(groups);row['groups']+=len(groups)
            for members in groups.values():
                statuses={(u.get('attribution') or {}).get('status','unknown') for u in members}
                resolved=bool(statuses & {'inferred','reviewed'})
                row['attributed_groups'] += bool(statuses & {'inferred','reviewed','ambiguous'})
                row['resolved_groups'] += resolved
                row['inferred'] += 'inferred' in statuses
                row['reviewed'] += 'reviewed' in statuses
                row['ambiguous'] += 'ambiguous' in statuses
                row['unknown'] += statuses <= {'unknown'}
                complete=resolved and all(u.get('player_id') and u.get('ability_id') for u in members)
                row['identity_complete_groups'] += complete
                row['complete_skill_groups'] += complete and all(u.get('quality',{}).get('status')=='confirmed' and u.get('active_intervals') and all(g['quality']['status']=='confirmed' for g in u['geometry_frames']) for u in members)
                row['exact_cast_groups'] += complete and all(u.get('cast_id') for u in members)
                # Lifecycle counts are reported at deduplicated instance-group
                # level, so repeated geometry tracks cannot inflate coverage.
                row['possible_active'] += any(bool(u.get('possible_active_intervals')) for u in members)
                row['possible_activation_spans'] += sum(len(u.get('possible_active_intervals', [])) for u in members)
                row['deployment_boundaries'] += sum(e.get('kind') == 'deployed' for u in members for e in u.get('lifecycle_events', []))
                row['active_confirmed'] += any(bool(u.get('active_intervals')) and (u.get('lifecycle_quality') or {}).get('status')=='confirmed' for u in members)
            row['cast_cues']+=sum(not u.get('geometry_frames') for u in items)
            for s in data.get('alignment',[]):
                if s.get('kind','live')=='live':
                    row['alignment_error_ms'].append(s.get('error_ms'))
                    if s.get('clock_fit_error_ms') is not None: row['clock_fit_error_ms'].append(s['clock_fit_error_ms'])
                    if s.get('latency_uncertainty_ms') is not None: row['latency_uncertainty_ms'].append(s['latency_uncertainty_ms'])
                    if s.get('alignment_source'): row['alignment_sources'][s['alignment_source']] += 1
            for ability,counts in corrected_counts['by_ability'].items():
                row['by_ability'].setdefault(ability,Counter()).update(counts)
        row['by_ability']={a:dict(c) for a,c in row['by_ability'].items()};row['alignment_sources']=dict(row['alignment_sources'])
        for key in ('resolved_groups','identity_complete_groups','complete_skill_groups','exact_cast_groups','inferred','reviewed','ambiguous','unknown'):
            row[key]=sum(r['corrected'].get(key,0) for r in summary['rounds'] if r['map_id']==mid)
        row['alignment_error_ms']={'max':max(row['alignment_error_ms'],default=None),'median':sorted(row['alignment_error_ms'])[len(row['alignment_error_ms'])//2] if row['alignment_error_ms'] else None}
        row['clock_fit_error_ms']={'max':max(row['clock_fit_error_ms'],default=None),'median':sorted(row['clock_fit_error_ms'])[len(row['clock_fit_error_ms'])//2] if row['clock_fit_error_ms'] else None}
        row['latency_uncertainty_ms']={'max':max(row['latency_uncertainty_ms'],default=None),'median':sorted(row['latency_uncertainty_ms'])[len(row['latency_uncertainty_ms'])//2] if row['latency_uncertainty_ms'] else None}
        summary['maps'][mid]=row
        for key in ('rounds_processed','rounds_current_cache_contract','visual_tracks','instances','groups','attributed_groups','resolved_groups','identity_complete_groups','complete_skill_groups','exact_cast_groups','geometry','inferred','reviewed','ambiguous','unknown','possible_active','active_confirmed','cast_cues','deployment_boundaries','possible_activation_spans'):summary['totals'][key]+=row[key]
    # Independent labels live beside their frozen source packets and are
    # append-only.  Count the latest revision per packet so a save/undo cycle
    # cannot inflate the reference denominator.
    independent = []
    for path in sorted((root/'maps').glob('*/r*/references/*.annotations.jsonl')):
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if rows:
            independent.append(rows[-1])
    summary['independent'] = {
        'submitted': len(independent),
        'identified': sum(row.get('record', {}).get('outcome') == 'identified' for row in independent),
        'unknown': sum(row.get('record', {}).get('outcome') == 'unknown' for row in independent),
        'human': sum(row.get('record', {}).get('reviewer_type') == 'human' for row in independent),
        'review_elapsed_ms': sum(row.get('record',{}).get('elapsed_ms',0) for row in independent),
        'coverage':None,'attribution_accuracy':None,'research_accuracy':None,
        'reference_ids': sorted(row.get('reference_id') for row in independent),
    }
    summary['totals']=dict(summary['totals']);summary['automatic_totals']=dict(summary['automatic_totals']);summary['generated_digest']=digest(summary)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='*',default=MAPS);p.add_argument('--output',type=Path,default=ROOT/'reports/utility-lifecycle-quality.json');args=p.parse_args();out=build(maps=args.maps);atomic_json(args.output,out)
    md=args.output.with_suffix('.md');lines=['# 烟墙视觉时序质量报告','',f"版本：`{out['version']}`",'', '| 地图 | 回合 | 视觉轨迹 | 去重实例组 | 已解析归属 | 完整技能 | 精确施放 | 歧义组 | 未归属组 | 部署边界 | 可能生效 | 确认生效 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mid,row in out['maps'].items():lines.append(f"| {mid} | {row['rounds_processed']}/{row['rounds_expected']} | {row['visual_tracks']} | {row['instances']} | {row['resolved_groups']} | {row['complete_skill_groups']} | {row['exact_cast_groups']} | {row['ambiguous']} | {row['unknown']} | {row['deployment_boundaries']} | {row['possible_active']} | {row['active_confirmed']} |")
    lines += ['',f"总计：处理 {out['totals']['rounds_processed']} 回合，其中新缓存契约已重跑 {out['totals']['rounds_current_cache_contract']} 回合。自动归属 {out['automatic_totals'].get('resolved_groups',0)}，修正后归属 {out['totals']['resolved_groups']}；身份字段完整 {out['totals']['identity_complete_groups']}，研究确认完整技能 {out['totals']['complete_skill_groups']}。",'',
              '候选组不是已知真实技能数，不能用于计算召回率。逐回合、逐技能类型、歧义原因与自动/修正后差异详见同名 JSON。','',
              '对齐：保留端到端不确定性，RIB 原始时间未修改，也没有统一扣除 1 秒。原生时钟拟合误差不是独立测得的事件误差。','',
              '生效：圆环到灰盘是外观变化；未经技能规则标定不能确定部署、生效或结束。检测缺失不会写成结束，可能范围不延长到最后观测之后。','',
              f"独立参考提交 {out['independent']['submitted']} 项，其中人工 {out['independent']['human']} 项。新图验收仍为 NOT_ACCEPTED；自动归属覆盖率、准确率与研究误差尚无足够参考可计算。"]
    md.write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(out,ensure_ascii=False))

if __name__=='__main__':main()
