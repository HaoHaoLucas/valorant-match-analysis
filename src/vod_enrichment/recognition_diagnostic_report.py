"""Combine frozen diagnostic evidence without inventing continuous ground truth."""
import argparse
import json
from collections import Counter
from pathlib import Path
from .recognition_review import read,sha
from . import store


def run(root):
    root=Path(root);out=root/'fullscreen-001';report=read(out/'report.json')
    receipt=read(out/'predictions.json');jobs={r['clip_id']:r for r in read(out/'jobs.json')}
    avatars=read(root/'avatar-diagnostics-001/report.json');inventory=read(root/'inventory-002/report.json')
    index=read(out/'input-current.json')
    refs={r['sample_id']:r for folder in index['authoritative_imports'].values() for r in read(root/folder/'human-manifest.json')['samples']}
    refinement=[]
    errors=list(avatars['findings'])+report['errors'];durations=Counter();unknown=Counter();proxy=Counter();gaps=[];view=[]
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Prediction drift')
        clip=read(pin['path']);rows=clip['observations'];light=[]
        if clip['fps']==15:
            ref=refs[clip['source_sample_id']];side,n=ref['slot_id'].split('-');target=int(n)-1+(5 if side=='right' else 0)
            after=[r for r in rows if r['video_ms']>=ref['first_dead_ms']]
            refinement.append(dict(clip_id=clip['clip_id'],target_slot=ref['slot_id'],frames_after_existing_5fps_first_dead=len(after),
                raw_proxy_detected=sum(r['slots'][target]['raw'].get('death_card') is True for r in after),
                raw_proxy_missing=sum(r['slots'][target]['raw'].get('death_card') is not True for r in after),
                candidate_reason_counts=dict(Counter(r['slots'][target]['candidate_slot']['reason'] for r in after)),
                candidate_dead_output_frames=sum(r['slots'][target]['candidate_slot']['value']=='dead' for r in after),
                diagnosis='Proxy misses reset support; no new 15fps human life reference exists'))
        for i,row in enumerate(rows):
            dt=rows[i+1]['video_ms']-row['video_ms'] if i+1<len(rows) else 0
            duration_key=f'{clip["fps"]}fps';durations[duration_key]+=dt*len(row['slots'])
            slots=[]
            for s in row['slots']:
                raw=s['raw'];hp=raw.get('health',{}).get('value');bar=raw.get('health_bar_evidence',{}).get('active_candidate')
                if raw.get('death_card') is True and ((hp is not None and hp>0) or bar is True):proxy['economic_proxy_with_alive_evidence_frames']+=1
                for policy in ('legacy_slot','candidate_slot','legacy_named','candidate_named'):
                    if s[policy]['value']=='unknown':unknown[f'{duration_key}:{policy}']+=dt
                a=s['legacy_named']['value'];b=s['candidate_named']['value']
                if a!=b:gaps.append(dict(clip_id=clip['clip_id'],slot=s['slot_index'],pts=row['video_ms'],
                    old=a,candidate=b,reason='policy disagreement; continuous human reference absent'))
                slots.append(dict(index=s['slot_index'],raw_name=raw.get('name',{}).get('value'),agent=raw.get('agent',{}).get('value'),hp=hp,
                    legacy_name=s['legacy_binding']['name'] if s['legacy_binding'] else None,
                    candidate_name=s['candidate_binding']['name'] if s['candidate_binding'] else None,
                    legacy=a,candidate=b,reason=s['candidate_named'].get('reason'),death_proxy=raw.get('death_card')))
            light.append(dict(pts=row['video_ms'],layout=row['layout'],slots=slots,image=Path(jobs[clip['clip_id']]['frames'][i]['path']).as_uri()))
        view.append(dict(id=clip['clip_id'],fps=clip['fps'],rows=light))
    summary=dict(purpose='train_development_error_ledger',independent_acceptance=False,
        current_three_batch_crops=99,unified_unique_crops=inventory['unique_crops'],
        error_counts_by_stage=dict(Counter(e['stage'] for e in errors)),
        error_count_unit='Policy/endpoint findings; not independent events or unique failed crops',
        descriptive_output_duration_slot_ms=dict(durations),descriptive_unknown_slot_ms=dict(unknown),
        descriptive_unknown_fraction={k:v/durations[k.split(':')[0]] if durations[k.split(':')[0]] else None for k,v in unknown.items()},
        raw_proxy_conflicts=dict(proxy),policy_disagreement_slot_frames=len(gaps),
        full_clip_false_deaths=None,full_clip_death_precision=None,full_clip_death_recall=None,
        calibration_and_test_labels_collected=False,
        reason='Sparse target-slot references cannot label all ten slots through time',
        death_event_window_confirmation={mode:dict(events=len(report['events']),without_confirmation=sum(r[mode] is None for r in report['events'])) for mode in ('legacy_slot','candidate_slot','legacy_named','candidate_named')},
        source_reports={str(p.relative_to(root)):sha(p) for p in [out/'report.json',root/'inventory-002/report.json',root/'avatar-diagnostics-001/report.json',root/'source-discovery-001/report.json']})
    store.atomic_json(out/'unified-errors.json',dict(summary=summary,errors=errors))
    store.atomic_json(out/'reference-gaps.json',dict(ground_truth_missing=True,items=gaps))
    store.atomic_json(out/'diagnostic-summary.json',summary)
    store.atomic_json(out/'refinement-diagnosis.json',dict(findings=refinement,independent_acceptance=False))
    lines=['# Short-window module diagnostics','','Development evidence only. No independent acceptance and no runtime policy switch.','',
        f'Current three batches: 99 crops. With 34 historical reviewed crops: {inventory["unique_crops"]} unique crops.',
        f'Full-screen inference: {report["clips"]} clips, including two 15fps refinements.','',
        '## Sparse target-slot reference results','',
        'Named endpoint outcomes: `'+json.dumps(report['named_endpoint_binding'])+'`.','',
        'Duplicate identity output frames: `'+json.dumps(report['duplicate_identity_output_frames'])+'`.','',
        'These endpoint labels do not establish accuracy on other slots or throughout a clip.','',
        '## Output unknown duration (descriptive, not error rate)','','|Mode|Unknown fraction|','|---|---:|']
    for k,v in summary['descriptive_unknown_fraction'].items():lines.append(f'|{k}|{v:.1%}|')
    lines += ['','## Reference gaps','',
        'Whole-clip death precision, recall, false events and whole-screen identity accuracy are unassessed.',
        'reference-gaps.json lists policy disagreements for future targeted independent review; it does not call them errors.',
        '15fps frames have original PTS but no new human life labels. Their timelines separate candidate confirmation from the existing 5fps human boundary.',
        'The economic-icon proxy remains experimental. Unknown duration reductions cannot prove correctness.',
        'In 14 labeled death-change windows, legacy/candidate have 3/1 without slot-only confirmation and 4/1 with name binding. This is not whole-clip recall.',
        '15fps refinement 24-270-m2-r07 exposes economic-proxy intermittency; no confirmation occurs in the 3-second window. See refinement-diagnosis.json.',
        'Error counts are policy/endpoint findings, not independent missed death events.',
        '','## Avatar failures','',
        'Grouped template diagnostic: '+json.dumps(avatars['supported_class_raw_confusion'])+'.',
        'Seven historical classes lose all same-class support when their sole event block is excluded.',
        'Ring colour diagnostic: '+json.dumps(avatars['ring_colour_reference_confusion'])+'.',
        'Human-center crops and partly assisted labels make these development diagnostics. Colour-to-team reference intervals are absent.',
        '','## New source allocations','',
        'Train: 910 / vods 1857 (Chamber). Calibration: vods 1866. Independent test: 912 / vods 1858.',
        'All three have manually inspected compatible 1080p action-frame layouts; no calibration/test inference ran.',
        'Test RIB/vods round counts disagree; blind video PTS/reference must own labels. No test dataset is ready yet.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    payload=json.dumps(view,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><meta charset="utf-8"><title>整屏短片段诊断</title><style>body{background:#131a24;color:#eee;font:15px system-ui;max-width:1400px;margin:20px auto}button,select,input{padding:8px}#slots{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.slot{background:#253247;padding:12px}img{max-width:100%;max-height:530px}p{color:#bac8db}</style>
<h1>整屏十槽位 · 开发诊断</h1><p>参考只覆盖指定槽位的少数端点。其余槽位、连续状态及15fps帧都不是人工真值。页面只读，不要求重新标注。</p><select id="clip"></select><button id="play">播放/暂停</button><input id="frame" type="range" min="0" value="0"><span id="pts"></span><div id="slots"></div><details><summary>完整源帧</summary><img id="image"></details><script>
const clips=PAYLOAD;let timer=null;const select=document.querySelector('#clip'),slider=document.querySelector('#frame');clips.forEach((c,i)=>select.add(new Option(c.id+' / '+c.fps+'fps',i)));function render(){const c=clips[+select.value],r=c.rows[+slider.value];document.querySelector('#pts').textContent=r.pts.toFixed(3)+' ms / '+r.layout;document.querySelector('#image').src=r.image;const main=document.querySelector('#slots');main.replaceChildren();for(const s of r.slots){const e=document.createElement('div');e.className='slot';for(const text of [(s.index<5?'左':'右')+(s.index%5+1)+' · HP '+s.hp,'OCR '+(s.raw_name||'未知')+' / '+(s.agent||'未知'),'旧绑定 '+(s.legacy_name||'未知'),'候选绑定 '+(s.candidate_name||'未知'),'生命 '+s.legacy+' → '+s.candidate,s.reason||'', '经济代理 '+s.death_proxy]){const p=document.createElement('div');p.textContent=text;e.append(p)}main.append(e)}}select.onchange=()=>{clearInterval(timer);timer=null;slider.max=clips[+select.value].rows.length-1;slider.value=0;render()};slider.oninput=render;document.querySelector('#play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{slider.value=(+slider.value+1)%clips[+select.value].rows.length;render()},1000/clips[+select.value].fps)};select.onchange();</script>'''.replace('PAYLOAD',payload)
    (out/'review.html').write_text(html,encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    print(run(p.parse_args().root))
