"""Audit centers independently of exact-cast timing eligibility."""
from collections import Counter
import json
from . import store
from .replay import context
from .omen_flight import DEVELOPMENT_MAPS
from .omen_positions import VERSION


def category(p):
    if p['quality']['status']=='unknown':
        return 'unjudgable'
    if p.get('landing_status')=='body_supported':
        return 'located_owned' if p['association']['status'] in {'inferred','reviewed'} else 'located_unassigned'
    return 'candidate_only'


def build(root=store.ROOT):
    rounds=[];ledger=[];automatic_counts=Counter();effective_counts=Counter()
    for mid in sorted(DEVELOPMENT_MAPS):
        cfg=json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        for rnd in cfg['rounds']:
            n=rnd['round_num'];data,history=store.load(mid,n,root)
            path=store.round_dir(mid,n,root)/'smoke-positions.json'
            overlay=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            current=overlay.get('version')==VERSION and data['coverage'].get('positions_stage')=='processed'
            auto=overlay.get('smoke_position_candidates',[]) if current else []
            effective=data.get('smoke_position_candidates',[])
            automatic_counts.update(category(p) for p in auto)
            effective_counts.update(category(p) for p in effective)
            ctx=context(mid,n);cast_index={c['id']:c for c in ctx['casts']}
            obs={o['cast_id']:o for o in data.get('ability_observations',[])}
            rounds.append({'map_id':mid,'round_num':n,'current_algorithm':current,
                'automatic_observation_records':len(auto),'effective_observation_records':len(effective),
                'manual_records':sum(p['quality']['method']=='manual' for p in effective),
                'automatic_center_owner_casts':sorted({c for p in auto if category(p)=='located_owned'
                    for c in p['association']['candidate_cast_ids']}),
                'review_conflicts':data['coverage'].get('review_conflicts',[])})
            for cast in ctx['casts']:
                if cast['ability_id']!='dark-cover':continue
                cid=cast['id']
                matches=[p for p in effective if cid in p['association']['candidate_cast_ids'] and p['quality']['status']!='unknown']
                auto_matches=[p for p in auto if cid in p['association']['candidate_cast_ids']]
                classes={category(p) for p in matches}
                status=next((k for k in ('located_owned','located_unassigned','candidate_only') if k in classes),
                            'mapping_gap' if obs.get(cid,{}).get('cast_video_ms') is None else 'not_detected')
                # A known player with several possible casts is delivered as
                # identity coverage, never as multiple located smoke instances.
                ledger.append({'map_id':mid,'round_num':n,'cast_id':cid,'player_id':cast['player_id'],
                    'status':status,'current_algorithm':current,
                    'position_ids':[p['id'] for p in matches],
                    'automatic_position_ids':[p['id'] for p in auto_matches],
                    'exact_cast_position_ids':[p['id'] for p in matches if category(p)=='located_owned'
                                               and p['association']['candidate_cast_ids']==[cid]],
                    'evidence':[e for p in matches for e in p['evidence'][:1]],
                    'reason':'候选属于检索集合；多条施放引用同一位置不代表多颗烟。' if matches else
                             '尚未发现可关联中心；这不是素材不可读结论。'})
    report={'version':VERSION,'rib_cues':len(ledger),'rounds':rounds,'rows':ledger,
        'current_rounds':sum(r['current_algorithm'] for r in rounds),
        'cue_status_counts':dict(Counter(r['status'] for r in ledger)),
        'automatic_observation_counts':dict(automatic_counts),'effective_observation_counts':dict(effective_counts),
        'distinct_automatic_owned_casts':len({c for r in rounds for c in r['automatic_center_owner_casts']}),
        'limitations':['Observation records include unresolved fragments; not unique smoke counts.',
                      'Grey-body morphology alone cannot establish Omen identity or obstruction state.',
                      'Full-round blinded instance recall, identity accuracy and 0.5% precision are not established.'],
        'holdout_processed':False,'empirical_timing_parameters_changed':False}
    candidate_path=root/'reports/omen-center-launch-candidate.json'
    evaluation_path=candidate_path if candidate_path.exists() else root/'reports/omen-center-launch-regression.json'
    if evaluation_path.exists():
        evaluation=json.loads(evaluation_path.read_text(encoding='utf-8'))
        report['selected_episode_evaluation']={k:v for k,v in evaluation.items() if k!='rows'}
        report['selected_episode_evaluation']['source_report']=evaluation_path.name
    store.atomic_json(root/'reports/omen-centers.json',report)
    lines=['# Omen 烟体中心与归属','',f"当前算法处理 {report['current_rounds']}/96 回合；登记 {len(ledger)} 条线索。",'',
           '## 自动与修正后观测记录（不是去重烟实例数）','',
           f"自动：{dict(automatic_counts)}",f"含人工修正：{dict(effective_counts)}",'',
           f"自动烟体中心与归属涉及 {report['distinct_automatic_owned_casts']} 个不同施放 ID；多施放歧义不算具体施放完成。",'',
           f"逐线索状态：{report['cue_status_counts']}",'',
           '未知归属灰色烟体包含其他特工的烟，不能算作已恢复的 Omen 烟。碎片没有充分连续证据时保留独立观测。',
           '20 回合原帧抽样诊断不等于整回合实例验收；完整检出率、归属准确率与 0.5% 空间精度仍缺参考。','',
           '复现：`.venv-vod/Scripts/python -m src.vod_enrichment.omen_center_report`。']
    if 'selected_episode_evaluation' in report:
        e=report['selected_episode_evaluation']
        lines += ['', '## 第二场选定片段回归核对', '',
                  f"固定 {e['sample_rounds']} 回合，助手先看隐藏预测的原视频释放片段：可读参考 {e['readable_reference_episodes']} 个，无法判断 {e['unknown_reference_episodes']} 个（保留编号）。",
                  f"仅评价自动结果：中心命中 {e['center_detected']} 个；归属正确 {e['owner_correct']} 个，错误或冲突 {e['owner_wrong_or_conflicting']} 个，未知 {e['owner_unknown']} 个。",
                  '每回合只选一个释放片段，不是全回合穷尽标注；不能据此计算整体漏检或误检率。中心匹配容差为原生小地图 5 像素，参考自身不确定性约 3–4 像素，尚未证明底图宽度 0.5% 精度。',
                  f"逐项来源与自动匹配见 `{e['source_report']}`。新算法复用既有参考作回归检查，不构成新的盲测验收。"]
    (root/'reports/omen-centers.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    report=build();print(json.dumps({k:report[k] for k in ('current_rounds','rib_cues','cue_status_counts','automatic_observation_counts')}))
