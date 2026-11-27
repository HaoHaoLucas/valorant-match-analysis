"""Post-freeze Stage 1 delivery summary; no model execution or label inference."""
import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from .trajectory_stage1 import validate_frozen, read
from . import store


def extras(root, identity, bundles, findings=()):
    import math
    from .player_icon_circle_v2 import _match_center, POLICY
    from .replay import context
    from .alignment import segments_from, map_time
    from src.team_analysis.minimap import rib_to_broadcast_plot
    pre=read(identity["preflight"]["path"])
    ref=read(pre["provenance"]["snapshot"]["path"])
    selected=read(pre["provenance"]["selection"]["path"])["rows"]
    diagnostics=read(root/"diagnostic-predictions.json")
    indexed={(o["asset_id"],o["video_ms"],b["mode"]):o for b in diagnostics.values() for o in b["observations"]}
    center={}
    for r in selected:
        if r["kind"]!="frame":continue
        labels=[a for a in ref["reviews"]["rows"][r["id"]]["annotations"] if a.get("center_readable")]
        box=lambda c:{"box":[c[0]-.5,c[1]-.5,c[0]+.5,c[1]+.5]}
        for mode in ("video_only","rib_assisted"):
            obs=indexed.get((r["asset_id"],r["video_ms"],mode))
            if obs is None:continue
            m=_match_center([box(d["center_px"]) for d in obs["detections"]],[box(a["center_px"]) for a in labels],limit=POLICY["match_center_px"])
            center.setdefault((r["map_id"],r["review_group"],mode),[]).extend(x["distance_px"] for x in m["matches"])
    center=[dict(map_id=k[0],review_group=k[1],mode=k[2],pairs=len(v),median_px=statistics.median(v) if v else None,p95_px=sorted(v)[max(0,math.ceil(.95*len(v))-1)] if v else None) for k,v in center.items()]
    consistency=[]
    for key,b in bundles.items():
        binding=identity["expected_pairs"][key];mid=binding["source"];rn=binding["round_num"]
        ctx=context(mid,rn);cfg=read(store.ROOT/"configs"/(mid+".json"));seg=segments_from(next(x for x in cfg["rounds"] if x["round_num"]==rn)["segments"])
        roster=pre["inference_inputs"][mid]["roster"];uids={p["player_uid"]:next((q["player_id"] for q in ctx["players"] if q["name"].casefold()==p["name"].casefold() and q["agent"]==p["agent"]),None) for p in roster};pairs={}
        for state in b["states"]:
            mapped=map_time(seg,state["video_ms"])
            if mapped is None:continue
            for player in state["players"]:
                if player["obs_status"]!="observed":continue
                positions=[q for q in ctx["positions"] if q["player_id"]==uids[player["player_uid"]] ]
                q=min(positions,key=lambda q:abs(q["action_ms"]-mapped[0]),default=None)
                if q is None or abs(q["action_ms"]-mapped[0])>600:continue
                delta=abs(q["action_ms"]-mapped[0]);pk=(player["player_uid"],q["action_ms"])
                distance=math.dist(player["position"],rib_to_broadcast_plot(q["x"],q["y"],ctx["geometry"]["bounds"],ctx["map_name"]))
                if pk not in pairs or delta<pairs[pk][0]:pairs[pk]=(delta,distance)
        vals=[v[1] for v in pairs.values()]
        consistency.append(dict(source=key,mode=b["mode"],pairs=len(vals),median_plot_percent=statistics.median(vals) if vals else None,max_snapshot_delta_ms=600,scope="low_frequency_consistency_not_independent_accuracy",alignment_used_only_after_freeze=True))
    store.atomic_json(root/"center-error-independent-identity.json",center)
    store.atomic_json(root/"rib-low-frequency-consistency.json",consistency)
    html=root/"review.html";text=html.read_text(encoding="utf-8");marker='<script id="data" type="application/json">';start=text.index(marker)+len(marker);end=text.index('</script>',start);data=json.loads(text[start:end]);windows=[]
    for r in selected:
        if r["kind"]!="clip":continue
        rid=next(v["round_uid"] for v in identity["expected_pairs"].values() if v["source"]==r["map_id"] and v["round_num"]==r["round_num"])
        windows.append(dict(asset_id=r["asset_id"],round_uid=rid,start_ms=r["start_ms"],end_ms=r["end_ms"],label=r["id"]))
    candidates = []
    for finding in findings:
        for key, bundle in bundles.items():
            if bundle['mode'] != finding['mode']:
                continue
            for rid, ctx in bundle['rounds'].items():
                pts = finding['video_ms']
                if ctx['asset_id'] != finding['asset_id'] or not ctx['video_start_ms'] <= pts < ctx['video_end_ms']:
                    continue
                candidates.append(dict(finding, source=key, round_uid=rid,
                    start_ms=max(ctx['video_start_ms'], pts-2000),
                    end_ms=min(ctx['video_end_ms'], pts+2000),
                    label=f"{finding['reference_id']}: "+', '.join(finding['issues'])))
    store.atomic_json(root/'diagnostic-review-candidates.json', candidates)
    data['challenge_windows']=windows+candidates
    data['module_evidence']={}
    data['evidence_links']={}
    for evidence_file in root.glob('*/*/video-evidence.json'):
        raw=read(evidence_file);key=raw['asset_id']+'/'+raw['round_uid']
        data['module_evidence'][key]=[dict(video_ms=row['video_ms'],
            detections=[dict(detection_id=d['detection_id'],box=d.get('box'),
                player_uid=d.get('identity',{}).get('player_uid'),
                reason=d.get('identity',{}).get('reason'),
                agent_candidates=d.get('identity',{}).get('agent_candidates',[])[:2],
                team_colour=d.get('identity',{}).get('team_colour',{}).get('label'),
                team_bindings=d.get('identity',{}).get('team_bindings')) for d in row.get('detections',[])],
            hud=[{k:s.get(k) for k in ('player_uid','identity_status','life_state','life_candidate','reason','temporal_evidence',
                'life_source','legacy_online','v1_visual','v1_online','v1_offline','raw')}
                 for s in row.get('hud_life',{}).get('slots',[])]) for row in raw.get('evidence',[])]
        prefix=evidence_file.parent.relative_to(root).as_posix()+'/'
        data['evidence_links'][key]={label:prefix+name for label,name in
            (('头像候选','crop-classification.v1.json'),('短轨迹','tracklets.v1.json'),('HUD','hud-evidence.v1.json'))}
    data["player_labels"]={p["player_uid"]:p.get("name",p["player_uid"].split("-")[-1]) for v in pre["inference_inputs"].values() for p in v["roster"]}
    text=text[:start]+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+text[end:]
    if 'f.video_ms<=now+.001' not in text:
        text=text.replace('f.video_ms<=now','f.video_ms<=now+.001')
    # Browser mediaTime may differ from the same native PTS by a few ULPs.
    # This only fixes display equality; inference/evaluation still use exact PTS.
    text=text.replace('candidate.video_ms>now)', 'candidate.video_ms>now+.001)')
    text=text.replace('const age=now-frame.video_ms,', 'const age=Math.max(0,now-frame.video_ms),')
    text=text.replace('blocked(ctx,frame.video_ms,now)', 'blocked(ctx,frame.video_ms,Math.max(now,frame.video_ms))')
    text=text.replace("G.fillText(p.player_uid,", "G.fillText(D.player_labels[p.player_uid]||p.player_uid.split('-').pop(),")
    text=text.replace("d.detection_id+' / '+(owner?.player_uid||'unassigned')", "(D.player_labels[owner?.player_uid]||'?')+' '+(owner?.life_state||'unknown')")
    if 'id="module-evidence"' not in text:
        text=text.replace('<pre id="fields"></pre>',
            '<pre id="fields"></pre><details open><summary>当前样本的检测、身份与 HUD 证据</summary><p id="evidence-links"></p><pre id="module-evidence"></pre></details>')
        text=text.replace(' if(!f)return;', '''
 const evidenceKey=ctx.asset_id+'/'+R.value;
 const moduleEvidence=f?(D.module_evidence[evidenceKey]||[]).find(e=>Math.abs(e.video_ms-f.video_ms)<.001):null;
 document.getElementById('module-evidence').textContent=moduleEvidence?JSON.stringify(moduleEvidence,null,2):'此时段无对应样本，不借用邻帧证据';
 const links=document.getElementById('evidence-links');links.replaceChildren();
 for(const [label,url] of Object.entries(D.evidence_links[evidenceKey]||{})){const a=document.createElement('a');a.href=url;a.textContent=label+' ';a.target='_blank';a.style.color='#70efb2';links.append(a);}
 if(!f)return;''')
    if 'id="evidence-jump"' not in text:
        text=text.replace('<p id="pts"></p>', '<p id="pts"></p><p><a id="evidence-jump" href="#module-evidence" style="color:#70efb2">查看当前样本的检测、身份与 HUD 证据</a></p>')
        text=text.replace('<p id="evidence-links"></p>', '<p><a href="#videoBox" style="color:#70efb2">回到视频</a></p><p id="evidence-links"></p>')
    html.write_text(text,encoding="utf-8")
    return dict(independent_center_errors=center,rib_consistency=consistency,challenge_windows=len(windows), diagnostic_review_windows=len(candidates))


def build(root):
    root = Path(root)
    frozen, identity, completeness, bundles = validate_frozen(root)
    pre=read(identity['preflight']['path'])
    evaluation = read(root / "evaluation.json")
    if evaluation["prediction_sha256"] != frozen["diagnostics"]["sha256"]:
        raise ValueError("Evaluation belongs to different frozen diagnostics")
    extra=extras(root,identity,bundles,evaluation.get("diagnostic_findings", []))
    costs, candidates, counts, module_coverage, sidecars = [], [], {}, [], []
    for key, bundle in bundles.items():
        c = Counter(p["obs_status"] or "dead" for s in bundle["states"] for p in s["players"])
        counts[key] = dict(c)
        for event in bundle.get("events", [])[:3]:
            ctx = next(iter(bundle["rounds"].values()))
            candidates.append({"source":key,"kind":event["kind"],"start_ms":max(ctx["video_start_ms"],event["video_start_ms"]-2000),"end_ms":min(ctx["video_end_ms"],event["video_end_ms"]+2000)})
    for p in root.glob("*/*/video-evidence.json"):
        e = read(p)
        from .trajectory_stage1_adapter import independent_identity_segments
        from .trajectory_schema import VideoInput
        inp=next(value for value in pre['inference_inputs'].values() if value['asset_id']==e['asset_id'])
        identity_segments=(independent_identity_segments(VideoInput.model_validate(inp),e)
                           if e.get('agent_identity') else e.get('tracklets',[]))
        from .trajectory_stage1 import pin
        origin=pin(p)
        common=dict(asset_id=e['asset_id'],round_uid=e['round_uid'],source_evidence=origin)
        for name,version,payload in (
                ('crop-classification.v1.json','stage1-crop-classification-1',
                 dict(method=e.get('agent_identity'),frames=[dict(video_ms=r['video_ms'],detections=r.get('detections',[])) for r in e.get('evidence',[])])),
                ('tracklets.v1.json','stage1-tracklet-candidates-1',
                 dict(policy=e.get('track_policy'),tracklets=e.get('tracklets',[]),
                      identity_segments=identity_segments,identity_policy='split at abstention/conflict/death; minimum two consecutive observations')),
                ('hud-evidence.v1.json','stage1-hud-evidence-1',
                 dict(frames=[dict(video_ms=r['video_ms'],reading=r.get('hud_reading'),life=r.get('hud_life')) for r in e.get('evidence',[])]))):
            destination=p.parent/name
            store.atomic_json(destination,dict(common,version=version,**payload))
            sidecars.append(pin(destination))
        costs.append({"asset_id":e["asset_id"],"round_uid":e["round_uid"],"runtime":e.get("runtime"),"summary":e.get("summary"),"cache_hit":True if identity.get("reuse_evidence") else False})
        raw_detections=[d for row in e.get('evidence',[]) for d in row.get('detections',[])]
        hud=[s for row in e.get('evidence',[]) for s in row.get('hud_life',{}).get('slots',[])]
        module_coverage.append(dict(asset_id=e['asset_id'],round_uid=e['round_uid'],
            frames=len(e.get('observations',[])),detections=len(raw_detections),
            identity_reasons=dict(Counter(d.get('identity',{}).get('reason','unknown') for d in raw_detections)),
            per_frame_identity_assigned=sum(d.get('identity',{}).get('player_uid') is not None for d in raw_detections),
            tracklets=len(e.get('tracklets',[])),assigned_tracklets=len(identity_segments),
            assigned_tracklet_samples=sum(len(t['samples']) for t in identity_segments if t.get('identity_status')=='assigned'),
            hud_slots=len(hud),hud_life=dict(Counter(s.get('life_state','unknown') for s in hud)),
            invalid_view_frames=sum(not o['view_valid'] for o in e.get('observations',[])),
            registration_reasons=dict(Counter(r.get('reason','valid') for r in e.get('registration_checks',[])))))
    priorities = []
    video = next(r for r in evaluation["rows"] if r["mode"] == "video_only")
    if (video.get("identity_coverage") or 0) < .5:
        priorities.append("身份：先验证 HUD 头像与小地图纹理的兼容性及外观表征；保留低覆盖弃权，不靠降低门槛强分。")
    if not priorities:
        priorities.append("身份：补齐训练未覆盖特工的独立 HUD 模板，按共同错误率评估覆盖损失。")
    priorities.extend(["生命：核验未知区间、死亡及返回存活的证据窗口。", "检测：复核技能、死亡标记和爆能器误检，不把未匹配检测自动当负例。", "配准：复核无效区间及地标误差，当前布局不代表跨布局能力。"])
    data={"version":"trajectory-stage1-delivery-1","run":str(root.resolve()),"stage1_complete":False,"status":"reviewable_candidate_not_production_acceptance","expected_pairs":len(identity["expected_pairs"]),"completeness":completeness,"evaluation":evaluation,"player_sample_counts":counts,"processing":costs,"stage2_priority":priorities,"review_candidates":candidates,"generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"limitations":["历史材料含训练与辅助标注接触，全部结果按开发诊断报告。","辅助模式使用过的 RIB 身份、生命和位置候选不构成独立准确率证据。","连续 ID 切换与复活游戏事件时刻误差缺少充分参考，保持未评估。","视频独立身份覆盖不足不能称为轨迹能力达标；不自动训练或扩大标注。"]}
    candidates.extend(read(root/"diagnostic-review-candidates.json"))
    data["additional_diagnostics"]=extra
    data['module_coverage']=module_coverage
    data['versioned_sidecars']=sidecars
    data['experiment_reports']=identity['config'].get('experiment_reports',{})
    manual_records=list(root.glob('manual-review-*.json'))
    data['manual_review']=dict(current_run_new_reviews=sum(len(read(p)['records']) for p in manual_records),
        current_review_sources=[pin(p) for p in manual_records],
        historical_sources=data['experiment_reports'],
        scope='Historical training reviews; counts must be read from their pinned reports')
    data['minimal_end_to_end_complete']=False
    data['independent_accuracy_accepted']=False
    data['module_decisions']=identity['config'].get('module_decisions',{})
    data['independent_input_audits']=[read(p).get('independent_input_audit') for p in root.glob('*/*/video-evidence.json')]
    store.atomic_json(root/"delivery.json",data)
    store.atomic_json(root/"review-candidates.json",candidates)
    round_count=len({(b['source'],b['round_uid']) for b in identity['expected_pairs'].values()})
    lines=["# Stage 1 实测交付", "", "状态：可回看候选闭环；不作生产验收或独立轨迹能力达标声明。", "",f"完整回合：{round_count}；双模式产物：{len(identity['expected_pairs'])} 份；诊断缺失：{completeness['missing_diagnostics']}；参考帧：{evaluation['reference_frames']}。", "", "## 精确 PTS 人工帧诊断", "", "| 来源 | 标注组 | 模式 | 检出率 | 精度 | 身份准确率 | 身份覆盖率 | 生命准确率 |", "|---|---|---|---:|---:|---:|---:|---:|"]
    fmt=lambda v: "未评估" if v is None else f"{100*v:.1f}%"
    for r in evaluation["stratified_rows"]:
        lines.append("|"+"|".join([r["map_id"],r["review_group"],r["mode"]]+[fmt(r.get(k)) for k in ["detector_recall","detector_precision","identity_accuracy","identity_coverage","life_accuracy"]])+"|")
    lines += ["", "未知生命不计正确；检出与误检按一对一圆心匹配计算。完整分母、原始混淆矩阵和不可评分遮挡数见 evaluation.json。", "", "## 处理成本与覆盖", "",f"原始 {round_count} 回合处理耗时合计：{sum((c['runtime'] or {}).get('seconds',0) for c in costs):.2f} 秒；本次状态重算复用已校验的视频证据。", "", "每回合设备、解码与诊断耗时、缓存和失败原因见 delivery.json；原始试跑成本不与最终预测精度混用。", "", "## Stage 2 排序", ""]+[str(i+1)+". "+x for i,x in enumerate(priorities)]+["", "## 限制与待复核", ""]+["- "+x for x in data["limitations"]]+["", "具体待复核窗口见 review-candidates.json；回看入口为 review.html。本次没有训练新模型。"]
    lines[-1]=lines[-1].replace('本次没有训练新模型。','模型实验及候选取舍以固定摘要的独立实验报告为准。')
    if data['experiment_reports']:
        lines += ['', '## 本轮模型实验与人工核验', '',
            f"本轮新增人工核验 {data['manual_review']['current_run_new_reviews']} 项；历史训练核验记录见下列固定摘要来源。",
            '独立检测、模板与 ResNet-18 比较、拒绝消融及候选选择见以下固定摘要文件：', '']
        lines += [f"- {name}: {record['path']} (SHA256 {record['sha256']})" for name,record in data['experiment_reports'].items()]
    if not identity.get('reuse_evidence'):
        lines=[line.replace('本次状态重算复用已校验的视频证据。','本次为重新解码和推理；双模式共用同一份视频观测。') for line in lines]
    lines += ['', '## 模块覆盖损失', '',
        '| 回合 | 帧 | 检测 | 逐帧身份确定 | 轨迹段身份确定样本 | HUD 未知 / 总槽位 | 配准或视图无效帧 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in module_coverage:
        lines.append(f"| {m['round_uid']} | {m['frames']} | {m['detections']} | {m['per_frame_identity_assigned']} | {m['assigned_tracklet_samples']} | {m['hud_life'].get('unknown',0)} / {m['hud_slots']} | {m['invalid_view_frames']} |")
    lines += ['', '逐帧候选并不自动成为稳定选手轨迹；阵营冲突、纹理弃权、短轨迹不一致、HUD 未知和配准失败的独立计数见 delivery.json 的 module_coverage。']
    (root/"quality.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"quality":str(root/"quality.md"),"pairs":data["expected_pairs"],"metrics":evaluation["rows"]}

if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--run",required=True);a=parser.parse_args();print(json.dumps(build(a.run),ensure_ascii=False))
