"""Post-freeze minimal engineering acceptance, distinct from accuracy acceptance."""
import argparse
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

from . import store
from .trajectory_stage1 import read, pin, validate_frozen
from .trajectory_stage1_outputs import check


def audit_sampling(bundles):
    rows = []
    for key, bundle in bundles.items():
        ctx = next(iter(bundle['rounds'].values()))
        obs = bundle['observations']
        pts = [o['video_ms'] for o in obs]
        live = lambda t: any(s['kind']=='live' and s['video_start_ms']<=t<s['video_end_ms'] for s in ctx['spans'])
        expected = [t for t in pts if live(t)]
        actual = [s['video_ms'] for s in bundle['states']]
        errors = []
        if pts != sorted(set(pts)):
            errors.append('non_increasing_observation_pts')
        if actual != expected:
            errors.append('live_observation_state_mismatch')
        # Sampling is native-PTS based: missing decode intervals must be explicit.
        gaps = [(a+250,b) for a,b in zip(pts,pts[1:]) if b-a>250]
        if pts:
            if pts[0]-ctx['video_start_ms']>50:
                gaps.append((ctx['video_start_ms'],pts[0]))
            if ctx['video_end_ms']-pts[-1]>250:
                gaps.append((pts[-1]+250,ctx['video_end_ms']))
        for lo,hi in gaps:
            if not any(r['start_video_ms']<=lo+.001 and r['end_video_ms']>=hi-.001 for r in bundle['ledger']):
                errors.append('unrecorded_decode_gap')
        rows.append(dict(source=key, observations=len(pts), states=len(actual),
                         explicit_decode_gaps=len(gaps), errors=errors))
    return rows


def life_occupancy(bundles):
    rows=[]
    for key,b in bundles.items():
        counts=Counter(); ctx=next(iter(b['rounds'].values()))
        for i,s in enumerate(b['states']):
            end=min(s['video_ms']+200,ctx['video_end_ms'],
                    b['states'][i+1]['video_ms'] if i+1<len(b['states']) else ctx['video_end_ms'])
            for p in s['players']:
                counts[p['life_state']]+=max(0,end-s['video_ms'])
        rows.append(dict(source=key,player_ms=dict(counts),
            scope='sample-cell output occupancy, capped at 200ms; not validated life coverage'))
    return rows


def stage2_impact(bundles, evaluation):
    counts=Counter(dict.fromkeys(('identity_coverage','life_unknown','detection_errors','registration'),0))
    for b in bundles.values():
        if b['mode']!='video_only':continue
        for state in b['states']:
            for p in state['players']:
                if p['life_state']=='dead' or p['position'] is not None:continue
                # Independent observable losses may overlap; never claim causality.
                if not state['view_valid']:counts['registration']+=1
                if p['life_state']=='unknown':counts['life_unknown']+=1
                if p['identity_status']!='assigned':counts['identity_coverage']+=1
    video=next(r for r in evaluation['rows'] if r['mode']=='video_only')
    counts['detection_errors']=video.get('detector_fp',0)+video.get('detector_fn',0)
    actions=dict(identity_coverage='Expand compatible training-only agent evidence and verify team conflicts.',
        life_unknown='Review unknown/cold-start/conflict intervals before calibration; retain online/offline distinction.',
        detection_errors='Review false icons and misses; do not turn unmatched predictions into negatives.',
        registration='Review hidden/rotated minimaps and landmarks; preserve invalid coordinates as null.')
    # Full-round sample losses and sparse-reference errors have distinct units.
    return [dict(area=k,count=n,unit='diagnostic_fp_plus_fn' if k=='detection_errors' else 'full_round_player_samples',
        scope='development; counts overlap and have different reference density',action=actions[k])
        for k,n in sorted(counts.items(),key=lambda x:x[1],reverse=True)]


def finalize(root, *, tests, browser, baseline):
    root, baseline = Path(root), Path(baseline)
    delivery=read(root/'delivery.json')
    manual_count=delivery['manual_review']['current_run_new_reviews']
    frozen, identity, completeness, bundles = validate_frozen(root)
    evaluation=read(root/'evaluation.json')
    if evaluation['prediction_sha256'] != frozen['diagnostics']['sha256']:
        raise ValueError('Evaluation prediction digest mismatch')
    sampling=audit_sampling(bundles)
    suite=ET.parse(tests).getroot()
    suites=[suite] if suite.tag=='testsuite' else list(suite.iter('testsuite'))
    test_counts={k:sum(int(s.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    browser_result=read(browser)
    expected=set(identity['expected_pairs'])
    browser_ok=(browser_result.get('prediction_sha256')==frozen['predictions']['sha256'] and
        browser_result.get('review_sha256')==pin(root/'review.html')['sha256'] and
        set(browser_result.get('selections',[]))==expected and
        browser_result.get('all_jumps_passed') is True and
        browser_result.get('jump_count',0)>0 and not browser_result.get('errors'))
    references=read(identity['preflight']['path'])['selection_metadata']
    challenge_count=len(references['challenges'])
    audits=[read(p).get('independent_input_audit',{}) for p in root.glob('*/*/video-evidence.json')]
    gates=dict(contracts=not check(bundles)['errors'],
        all_pairs=len(bundles)==12 and len(expected)==12,
        sampling=all(not r['errors'] for r in sampling),
        exact_references=evaluation['reference_frames']==100 and completeness['missing_diagnostics']==0,
        source_isolation=len(audits)==6 and all(a.get('python_file_guard_passed') for a in audits),
        challenge_evidence=challenge_count==20 and browser_result.get('challenge_count')==challenge_count,
        tests=test_counts['tests']>0 and not(test_counts['failures']+test_counts['errors']),
        browser=browser_ok)
    old=read(baseline/'evaluation.json')
    old_identity=read(baseline/'identity.json')
    if old_identity['preflight']!=identity['preflight']:
        raise ValueError('Baseline and current reference/preflight differ')
    # Old artifacts are historical; validate their frozen bytes, never reinterpret old code.
    old_frozen=read(baseline/'frozen-predictions.json')
    if pin(baseline/'diagnostic-predictions.json')!=old_frozen['diagnostics']:
        raise ValueError('Baseline diagnostics changed')
    if old['prediction_sha256']!=old_frozen['diagnostics']['sha256']:
        raise ValueError('Baseline evaluation mismatch')
    comparison=[]
    for row in evaluation['rows']:
        previous=next(r for r in old['rows'] if r['mode']==row['mode'])
        metrics={k:dict(old=previous.get(k),current=row.get(k),
            delta=row[k]-previous[k] if type(row.get(k)) in (int,float) and type(previous.get(k)) in (int,float) else None)
            for k in ('detector_recall','detector_precision','detector_fp','detector_fn',
                      'identity_accuracy','identity_coverage','life_accuracy','life_unknown_fraction',
                      'native_center_mean_error_px')}
        lower_is_better={'detector_fp','detector_fn','life_unknown_fraction','native_center_mean_error_px'}
        for name,values in metrics.items():
            delta=values['delta']
            values['assessment']=('unassessed' if delta is None else 'unchanged' if abs(delta)<1e-10
                else 'improved' if (delta<0 if name in lower_is_better else delta>0) else 'regressed')
        comparison.append(dict(mode=row['mode'],metrics=metrics))
    result=dict(version='stage1-minimal-acceptance-1',producer=pin(__file__),minimal_end_to_end_complete=all(gates.values()),
        stage1_complete=False,independent_accuracy_accepted=False,gates=gates,
        prediction_sha256=frozen['predictions']['sha256'],sampling=sampling,
        life_output_occupancy=life_occupancy(bundles),test_results=test_counts,
        test_receipt=pin(tests),browser_receipt=pin(browser),reference_frames=evaluation['reference_frames'],
        challenge_windows=challenge_count,new_manual_verifications=manual_count,
        baseline=pin(baseline/'evaluation.json'),comparison=comparison,
        source_snapshot=pin(root/'source-snapshot.json') if (root/'source-snapshot.json').exists() else None,
        stage2_impact=stage2_impact(bundles,evaluation),
        resurrection=dict(real_video='unassessed: no verified continuous resurrection reference',
                          contract='test_video_independent_death_resurrection_and_stable_roster'),
        limitations=['All references are exposed development diagnostics.',
            'Python file audit is not an OS/native-library sandbox.',
            'Uncalibrated v1 offline is experimental; original online observations retained.',
            'Continuous trajectory and death/resurrection timing accuracy remain unassessed.'])
    store.atomic_json(root/'acceptance.json',result)
    delivery=read(root/'delivery.json')
    delivery.update(minimal_end_to_end_complete=result['minimal_end_to_end_complete'],
        independent_accuracy_accepted=False,engineering_acceptance=pin(root/'acceptance.json'))
    delivery['status']=('minimal_end_to_end_complete_independent_accuracy_unaccepted'
        if result['minimal_end_to_end_complete'] else 'minimal_end_to_end_checks_incomplete')
    delivery['baseline_processing']=read(baseline/'delivery.json')['processing']
    delivery['current_processing_cost']=dict(
        inference_seconds=sum((c.get('runtime') or {}).get('seconds',0) for c in delivery['processing']),
        orchestration_wall_seconds=(root/'frozen-predictions.json').stat().st_mtime-(root/'identity.json').stat().st_mtime,
        wall_clock_source='filesystem receipt timestamps; includes setup, inference, adaptation and serialization; excludes scoring/browser',
        postprocessing=read(root/'postprocessing-cost.json') if (root/'postprocessing-cost.json').exists() else None,
        new_manual_verifications=manual_count,manual_time='not measured; historical manual_video preparation excluded')
    interrupted=root.parents[1]/'interrupted-attempts.json'
    delivery['interrupted_attempts']=read(interrupted) if interrupted.exists() else None
    invocation=root.parents[1]/'invocation.json'
    delivery['execution_invocation']=read(invocation) if invocation.exists() else None
    delivery['comparison']=comparison
    delivery['stage2_priority_evidence']=result['stage2_impact']
    store.atomic_json(root/'delivery.json',delivery)
    if result['minimal_end_to_end_complete']:
        quality=root/'quality.md'
        quality.write_text(quality.read_text(encoding='utf-8').replace(
            '状态：可回看候选闭环；不作生产验收或独立轨迹能力达标声明。',
            '状态：最小工程闭环检查通过；独立准确率与生产能力未验收。'),encoding='utf-8')
    with (root/'quality.md').open('a',encoding='utf-8') as stream:
        stream.write('\n## 最小闭环验收（独立准确率未通过）\n\n')
        stream.write(f"minimal_end_to_end_complete: {result['minimal_end_to_end_complete']}; stage1_complete: false; independent_accuracy_accepted: false.\n\n")
        stream.write(f"本轮测试 {test_counts['tests']} 项，失败 {test_counts['failures']+test_counts['errors']}；浏览器组合 {len(browser_result['selections'])}，跳转 {browser_result['jump_count']}；困难窗口 {challenge_count}；新增人工核验 {manual_count}。\n\n")
        stream.write('生命输出未知时长、新旧开发诊断差异和逐项门槛见 acceptance.json；旧成本单列 delivery.json.baseline_processing。真实复活视频参考未覆盖，契约测试不能称为真实视频实测。\n')
        stream.write('\nStage 2 实测影响排序（完整回合输出损失与稀疏参考错误单位不同，计数可重叠）：\n\n')
        for row in result['stage2_impact']:
            stream.write(f"- {row['area']}: {row['count']} {row['unit']}; {row['action']}\n")
        stream.write('\n## 同一开发参考集的新旧比较\n\n| 模式 | 指标 | 旧 | 本轮 | 变化 |\n|---|---|---:|---:|---|\n')
        for row in comparison:
            for metric,values in row['metrics'].items():
                fmt=lambda x:'未评估' if x is None else f'{x:.6g}'
                label={'improved':'改善','regressed':'退化','unchanged':'不变','unassessed':'未评估'}[values['assessment']]
                stream.write(f"| {row['mode']} | {metric} | {fmt(values['old'])} | {fmt(values['current'])} | {label} |\n")
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('run','tests','browser','baseline'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    result=finalize(a.run,tests=a.tests,browser=a.browser,baseline=a.baseline)
    print({k:result[k] for k in ('minimal_end_to_end_complete','gates')})
