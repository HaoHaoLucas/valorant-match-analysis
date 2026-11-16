"""Ownership coverage and independent review accounting, separate from effect precision."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from .store import ROOT,atomic_json,digest,load,round_dir,attributed_base
from .replay import load_replay,SMOKES,WALLS


def group_records(data):
    groups={}
    rank={'unknown':0,'ambiguous':1,'inferred':2,'reviewed':3}
    for item in data['utility_instances']:
        if not item.get('geometry_frames'):continue
        attr=item.get('attribution') or {}
        group=attr.get('group_id',item['id'])
        if group not in groups or rank[attr.get('status','unknown')]>rank[(groups[group].get('attribution') or {}).get('status','unknown')]:
            groups[group]=item
    return list(groups.values())


def prepare_reference(root=ROOT):
    path=root/'validation/attribution-reference.jsonl'
    if path.exists():return path
    candidates={'smoke':[], 'wall':[]}
    for mid in ('274-m1','274-m2'):
        config=json.loads((root/'configs'/f'{mid}.json').read_text())
        _,replay=load_replay(mid)
        for rnd in replay['rounds']:
            n=rnd['roundNum'];alignment=next(r for r in config['rounds'] if r['round_num']==n)
            for i,event in enumerate(rnd['events']):
                if event['type']!='ability' or event.get('ability') not in SMOKES|WALLS:continue
                at=event['t']-rnd['freezetimeEndT'];kind='smoke' if event['ability'] in SMOKES else 'wall'
                segments=[s for s in alignment['segments'] if s['kind']=='live' and s['action_start_ms']<=at<s['action_end_ms']]
                # Keep missing-video examples in the manifest rather than manufacturing a PTS.
                pts=None
                if segments:
                    s=segments[0];pts=s['video_start_ms']+(at-s['action_start_ms'])/(s['action_end_ms']-s['action_start_ms'])*(s['video_end_ms']-s['video_start_ms'])
                candidates[kind].append({'map_id':mid,'round_num':n,'kind':kind,'prompt_cast_id':f'{mid}-r{n}-e{i}',
                    'ability_id':event['ability'],'cast_action_ms':at,'source_video_ms':pts,
                    'asset_id':config['video']['asset_id'],'attacker_team':rnd['attackerTeam']})
    selected=[]
    # Stratify round/map/side and cycle ability types. No automatic predictions are used.
    for kind,rows in candidates.items():
        rows.sort(key=lambda r:(r['round_num'] not in (1,2,12,13,14,20),r['round_num'],r['map_id'],r['cast_action_ms']))
        used=set();ability_counts=Counter();map_counts=Counter()
        while len(used)<min(10,len(rows)):
            possible=[(i,row) for i,row in enumerate(rows) if i not in used]
            i,row=min(possible,key=lambda pair:(ability_counts[pair[1]['ability_id']],map_counts[pair[1]['map_id']],
                                               sum(s['map_id']==pair[1]['map_id'] and s['round_num']==pair[1]['round_num'] for s in selected),pair[0]))
            used.add(i);ability_counts[row['ability_id']]+=1;map_counts[row['map_id']]+=1
            selected.append({**row,'reference_id':f'ownership-{kind}-{len(used):02d}','status':'pending',
                'reviewer':None,'reviewer_type':None,'evidence':[],'reference_player_id':None,
                'reference_geometry':None,'reference_reason':None,'automatic_result':None,'corrected_result':None})
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    atomic_json(root/'validation/attribution-reference-manifest.json',{
        'selection':'raw RIB cue strata only; predictions were not used to select or label references',
        'ids':[r['reference_id'] for r in selected],'selection_sha256':digest(selected),
        'reference_is_not_annotated':True})
    return path


def report(root=ROOT):
    rows=[];by_ability={};totals=Counter();resolved_kinds=Counter();teams=set()
    expected=0;processed=0;automatic_counts=Counter();fully_confirmed=0
    for file in sorted((root/'configs').glob('*.json')):
        config=json.loads(file.read_text());mid=config['map_id'];_,replay=load_replay(mid)
        for rnd in config['rounds']:
            expected+=1;n=rnd['round_num'];directory=round_dir(mid,n,root)
            raw_round=next(r for r in replay['rounds'] if r['roundNum']==n)
            round_types={}
            for event in raw_round['events']:
                if event['type']=='ability' and event.get('ability') in SMOKES|WALLS:
                    ability=event['ability']
                    round_types.setdefault(ability,{'rib_cast_cues':0,'resolved_groups':0,'ambiguous_groups':0,'unknown_candidate_groups':0})['rib_cast_cues']+=1
                    by_ability.setdefault(ability,{'rib_cast_cues':0,'resolved_groups':0,'ambiguous_groups':0,'unknown_candidate_groups':0})['rib_cast_cues']+=1
            if not (directory/'attribution.json').exists():
                rows.append({'map_id':mid,'round_num':n,'status':'unprocessed','by_ability':round_types});continue
            try:
                data,_=load(mid,n,root)
                if data['coverage'].get('attribution_stage')!='processed':
                    rows.append({'map_id':mid,'round_num':n,'status':'stale'});continue
                processed+=1;counts=Counter()
                original=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
                for item in group_records(attributed_base(original,directory)):
                    automatic_counts[(item.get('attribution') or {}).get('status','unknown')]+=1
                for item in group_records(data):
                    attr=item.get('attribution') or {};state=attr.get('status','unknown')
                    counts[state]+=1;totals[state]+=1
                    fully_confirmed+=int(item['quality']['status']=='confirmed')
                    if state in ('inferred','reviewed'):
                        resolved_kinds[item['category']]+=1
                        teams.add(replay['roster'][item['player_id']]['team'])
                        ability=item.get('ability_id') or 'ability_unresolved'
                        bucket=by_ability.setdefault(ability,{'rib_cast_cues':0,'resolved_groups':0,'ambiguous_groups':0,'unknown_candidate_groups':0})
                        bucket['resolved_groups']+=1
                        round_types.setdefault(ability,{'rib_cast_cues':0,'resolved_groups':0,'ambiguous_groups':0,'unknown_candidate_groups':0})['resolved_groups']+=1
                    elif state in ('ambiguous','unknown'):
                        for ability in {c['ability_id'] for c in attr.get('candidates',[])}:
                            bucket=by_ability.setdefault(ability,{'rib_cast_cues':0,'resolved_groups':0,'ambiguous_groups':0,'unknown_candidate_groups':0})
                            column='ambiguous_groups' if state=='ambiguous' else 'unknown_candidate_groups'
                            bucket[column]+=1
                            round_types.setdefault(ability,{'rib_cast_cues':0,'resolved_groups':0,'ambiguous_groups':0,'unknown_candidate_groups':0})[column]+=1
                rows.append({'map_id':mid,'round_num':n,'status':'processed','by_ability':round_types,**counts})
            except (ValueError,KeyError,OSError) as exc:
                rows.append({'map_id':mid,'round_num':n,'status':'error','reason':str(exc)})
    refs=[json.loads(line) for line in prepare_reference(root).read_text(encoding='utf-8').splitlines()]
    reviews=Counter(r['status'] for r in refs)
    outcomes=Counter(r.get('automatic_result') or 'pending' for r in refs)
    minimum=resolved_kinds['smoke']>=10 and resolved_kinds['wall']>=10 and len(teams)==2
    reviewed=all(r['status']=='reviewed' and r.get('reviewer') and r.get('evidence')
                 and r.get('automatic_result') in ('correct','incorrect','unknown')
                 and r.get('visual_instance_id') and r.get('reference_geometry') for r in refs)
    identified_refs={r.get('visual_instance_id') for r in refs if r.get('visual_instance_id') and r.get('reference_geometry')}
    blockers=[]
    if processed<expected:blockers.append(f'{expected-processed} rounds not successfully processed')
    if resolved_kinds['smoke']<10:blockers.append(f"Only {resolved_kinds['smoke']} resolved smoke instances; at least 10 required")
    if resolved_kinds['wall']<10:blockers.append(f"Only {resolved_kinds['wall']} resolved wall instances; at least 10 required")
    if len(identified_refs)<20:blockers.append(f'Only {len(identified_refs)} independently identifiable reference instances; at least 20 required')
    if not reviewed:blockers.append('Independent reference identification/comparison incomplete')
    if outcomes['incorrect']:blockers.append('Known incorrect attribution requires correction or abstention')
    accepted=processed==expected and minimum and reviewed and len({r.get('visual_instance_id') for r in refs})>=20 and outcomes['correct']>0 and not outcomes['incorrect']
    result={'status':'ATTRIBUTION_PILOT_ACCEPTED' if accepted else 'NOT_ACCEPTED',
        'expected_rounds':expected,'processed_rounds':processed,'visual_groups':dict(totals),
        'blocking_conditions':blockers,'reference_identified_visual_instances':len(identified_refs),
        'reference_reviewer_types':dict(Counter(r.get('reviewer_type') or 'unreviewed' for r in refs)),
        'resolved_groups_by_category':dict(resolved_kinds),'minimum_examples_met':minimum,
        'automatic_visual_groups':dict(automatic_counts),'corrected_visual_groups':dict(totals),
        'fully_confirmed_utility_groups':fully_confirmed,
        'by_ability':by_ability,'rounds':rows,'reference_count':len(refs),'reference_status':dict(reviews),
        'independent_review_outcomes':dict(outcomes),
        'independent_review_corrected_outcomes':dict(Counter(r.get('corrected_result') or 'pending' for r in refs)),
        'reference_sha256':digest(refs),
        'notes':['Automatic ownership is inference, not measured accuracy.',
                 'No activation boundaries are inferred by this stage.',
                 'Cast-only cues are excluded from visual ownership counts.',
                 'Unresolved visual shape proposals are not an independent count of real utilities.',
                 'Ambiguous groups can appear under multiple candidate ability types; do not sum that column.',
                 'Independent reviews must record the actual reviewer type; assistant review is not human annotation.']}
    atomic_json(root/'reports/attribution-quality.json',result)
    (root/'reports/attribution-quality.md').write_text(render_markdown(result),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','processed_rounds','resolved_groups_by_category','reference_status')}),flush=True)
    return result


def render_markdown(result):
    totals=result['corrected_visual_groups'];kinds=result['resolved_groups_by_category']
    text=f"# 烟墙归属质量报告\n\n状态：{result['status']}。已处理 {result['processed_rounds']}/{result['expected_rounds']} 回合。\n\n"
    text+=f"修正后分组去重：自动推断归属 {totals.get('inferred',0)} 个，已复核归属 {totals.get('reviewed',0)} 个；歧义候选组 {totals.get('ambiguous',0)} 个，未知形状组 {totals.get('unknown',0)} 个。候选组不等于真实技能总数，不能用作召回率分母。\n\n"
    text+=f"有归属的烟 {kinds.get('smoke',0)} 个、墙 {kinds.get('wall',0)} 个；完整技能已确认 {result['fully_confirmed_utility_groups']} 个。施放线索不计入视觉实例，自动推断尚未逐一验收。\n\n"
    text+=f"固定参考项 {result['reference_count']} 个，状态为 {result['reference_status']}；其中仅 {result['reference_identified_visual_instances']} 个落实到独立可辨认视觉实例。参考审阅者类型：{result['reference_reviewer_types']}。助手阅图不等同于人工验收。\n\n"
    text+=f"自动结果与参考对照：{result['independent_review_outcomes']}；修正后：{result['independent_review_corrected_outcomes']}。修正使用了这些参考，修正后的一致数仅检查修正是否落地，不是独立准确率。\n\n"
    text+='| 技能 | RIB 线索 | 已归属实例 | 歧义候选组 |\n|---|---:|---:|---:|\n'
    for ability,bucket in sorted(result['by_ability'].items()):
        text+=f"| {ability} | {bucket['rib_cast_cues']} | {bucket['resolved_groups']} | {bucket['ambiguous_groups']} |\n"
    text+='\n未满足项：'+ '; '.join(result['blocking_conditions'])+'。\n'
    text+='\n自动归属不代表生效或独立测得的准确率。歧义组可涉及多种候选技能，其分项不能直接求和。\n'
    return text


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','report']);args=p.parse_args()
    if args.command=='prepare':print(prepare_reference())
    else:report()
