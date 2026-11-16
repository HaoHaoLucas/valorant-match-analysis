"""Inventory resource evidence and explicit missing gates without promoting readers."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from .recognition_review import read, sha
from .hud_resource_run import FIELDS
from .hud_field_evaluation import evaluate_resources
from . import store

AGENTS=('omen','sova','cypher','fade','neon','phoenix','skye','viper','chamber')


def run(run_dir, reference=None):
    root=Path(run_dir);receipt=read(root/'observations.json')
    rows=[];rounds=defaultdict(set);states=Counter();availability=Counter();unknown=Counter()
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Observation drift')
        for row in read(pin['path'])['observations']:
            rows.append(row)
            for slot in row['slots']:
                agent=slot.get('agent') or 'unknown'
                rounds[(agent,row['layout']['value'],slot['screen_side'])].add((row['asset_id'],row['round_uid']))
                for name in FIELDS:
                    field=slot['fields'][name]
                    if field['value'] is not None:availability[name]+=1
                    else:unknown[name+':'+str(field['unknown_reason'])]+=1
                value=slot['fields']['ultimate_ready']['value']
                states[str(value)]+=1
    predictions={(r['asset_id'],r['video_ms'],s['slot_index']):s for r in rows for s in r['slots']}
    eligible=[];unmatched=0
    if reference:
        for ref in read(reference)['references']:
            slot=predictions.get((ref['asset_id'],ref['video_ms'],ref['slot_index']))
            if slot is None:unmatched+=1;continue
            eligible.append(ref)
    evaluation=evaluate_resources(rows,eligible)
    n=len(predictions)
    profiles=read(Path(__file__).with_name('hud_resource_profiles.json'))
    inventory=[]
    for agent in AGENTS:
        contexts=[]
        for phase in ('active','preround'):
            for side in ('left','right'):
                p=[p for p in profiles['profiles'] if (p['agent'],p['phase'],p['side'])==(agent,phase,side)]
                contexts.append(dict(phase=phase,side=side,observed_rounds=len(rounds[(agent,phase,side)]),
                    verified_semantic_profiles=sum(all(a.get('verified') is True and a.get('sources')
                        for a in x['abilities'].values()) and x['game_version'] not in ('unknown','unverified') for x in p)))
        inventory.append(dict(agent=agent,contexts=contexts))
    fields={}
    for name in FIELDS:
        metric=evaluation['fields'].get(name,{}).get('all')
        fields[name]=dict(outputs=availability[name],slot_observations=n,
            availability=availability[name]/n if n else None,metrics=metric,
            acceptance_status='insufficient_independent_evidence',default_changed=False)
    result=dict(purpose='HUD_resource_evidence_inventory',fields=fields,agents=inventory,
        ready_candidate_states=dict(states),unknown_reasons=dict(unknown),evaluation=evaluation,
        reference_sha256=sha(reference) if reference else None,unmatched_reference_cards=unmatched,
        observation_receipt_sha256=sha(root/'observations.json'),
        limitations=['Candidate availability is not human-readable coverage',
            'Observed rounds are not human-verified semantic mappings',
            'Prediction-exposed references cannot establish independent acceptance',
            'Unknown historical match version prevents semantic resource/cost activation'],
        independent_acceptance=False)
    store.atomic_json(root/'resource-audit.json',result)
    lines=['# HUD 资源证据盘点','',
        '本报告不更新默认策略。候选可用率不等于人工可读覆盖率；观察到的回合不等于映射核验。','',
        '| 字段 | 输出 / 槽位观察 | 候选可用率 | 匹配人工可读点 | 独立验收 |',
        '|---|---:|---:|---:|---|']
    for name,f in fields.items():
        readable=f['metrics']['counts'].get('readable',0) if f['metrics'] else 0
        lines.append(f"| {name} | {f['outputs']} / {n} | {f['availability']:.1%} | {readable} | 证据不足 |")
    lines+=['','[十槽位预览与原图](review.html)','','## 特工覆盖','',
        '| 特工 | 回合内左 / 右回合数 | 购买阶段左 / 右回合数 | 已核验语义配置 |','|---|---:|---:|---:|']
    for item in inventory:
        c=item['contexts'];lines.append(f"| {item['agent']} | {c[0]['observed_rounds']} / {c[1]['observed_rounds']} | "
            f"{c[2]['observed_rounds']} / {c[3]['observed_rounds']} | {sum(x['verified_semantic_profiles'] for x in c)} |")
    lines+=['','每字段需 ≥100 个独立来源人工可读参考点；大招就绪与未就绪各需 ≥30 个。',
        '校准和保护测试仍需盲标与冻结候选。现有预测展示过的开发卡片不能替代。',
        f'本次未匹配到采样时刻的既有参考卡片：{unmatched}。详细置信区间与分组见 resource-audit.json。']
    (root/'RESOURCE_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return dict(slots=n,matched_reference_cards=len(eligible),audit=str((root/'RESOURCE_AUDIT.md').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--reference',type=Path)
    print(run(**vars(p.parse_args())))
