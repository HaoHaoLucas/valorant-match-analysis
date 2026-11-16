import {useEffect, useState} from 'react';
import {EvidencePlayer} from './EnrichmentReviewQueue';
import {omenSmokeExport, omenSmokesAt, type EnrichmentPayload, type OmenSmoke} from '../lib/enrichment';

const confidenceText={reviewed:'归属已复核',supported:'归属有标记或路径支持',low:'低置信归属 ?',unknown:'未找到烟位'};
const basisText={manual:'人工位置',flight_path:'完整原生路径',flight_partial:'部分原生路径',body_fallback:'新出现烟体回退',legacy_fallback:'旧算法回退（低置信）'};
const diagnosticText:Record<string,string>={outside_video:'施放在视频覆盖之外',missing_alignment:'缺少视频对齐',missing_origin:'缺少施放起点',not_live:'没有可用直播画面',no_departure_seen:'未见兼容的出发标记',no_stop_seen:'未见可确认的停点',window_truncated:'追踪窗口被截断',ambiguous_competition:'存在竞争关联',ambiguous_branch:'轨迹发生分叉',incompatible_departure:'出发证据不兼容',evidence_occupied:'证据已被其他施放占用',tracks_stale:'对齐或坐标已变化，追踪待重算',tracks_not_processed:'原生追踪尚未处理'};
const sec=(ms:number)=>(ms/1000).toFixed(2)+' s';
Object.assign(diagnosticText,{origin_occluded:'起始段被遮挡，身份依据后续路径推断',short_detection_gap:'短检出缺口，连接已检查',long_detection_gap:'缺口超过高置信标准',recovered_connection:'轨迹中断后恢复（低置信）',stationary_candidate:'起点附近存在静止候选',other_ability_competition:'新烟体存在其他技能竞争，仅保留备选',unknown_colour:'队伍颜色未知',weak_only:'路径全程只有弱匹配'});

export function OmenSmokeLayer({data,time,showLow,onSelect}:{data:EnrichmentPayload;time:number;showLow:boolean;onSelect:(id:string)=>void}) {
 return <svg className="ve-overlay ve-omen-estimates" viewBox="0 0 100 100" aria-label="估算 Omen 烟位">
  {omenSmokesAt(data,time*1000,showLow).map(row=><g key={row.id} data-cast-id={row.cast_id} role="button" tabIndex={0}
   aria-label={`估算烟位 ${data.players.find(p=>p.player_id===row.player_id)?.name} ${row.cast_id}`}
   className={`ve-omen-center ${row.confidence==='low'?'is-low':''}`} transform={`translate(${row.center_plot_percent!.join(' ')})`}
   onClick={()=>onSelect(row.cast_id)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();onSelect(row.cast_id);}}}>
   <title>{confidenceText[row.confidence]} · 生效估算 {sec(row.estimate!.start_ms)}–{sec(row.estimate!.end_ms)} · 中心标记</title>
   <circle r="1.5"/><path d="M-2.3 0H-1.6M1.6 0H2.3M0-2.3V-1.6M0 1.6V2.3"/>
   {row.confidence==='low'&&<text x="2" y="-1.5">?</text>}
  </g>)}
 </svg>;
}

export function OmenSmokes({data,time,onTime,selected,onSelect,show,showLow,onShow,onShowLow}:{
 data:EnrichmentPayload;time:number;onTime:(s:number)=>void;selected:string|null;onSelect:(id:string)=>void;
 show:boolean;showLow:boolean;onShow:(v:boolean)=>void;onShowLow:(v:boolean)=>void;
}) {
 const [evidenceIndex,setEvidenceIndex]=useState(0);
 useEffect(()=>setEvidenceIndex(0),[selected,data.revision]);
 const result=data.omen_smokes;
 if(!result?.rows.length)return null;
 const row=result.rows.find(r=>r.cast_id===selected);
 const active=new Set(omenSmokesAt(data,time*1000,showLow).map(r=>r.cast_id));
 const name=(r:OmenSmoke)=>data.players.find(p=>p.player_id===r.player_id)?.name||r.player_id;
 const observationLink=(id:string)=>{
  const base=`?view=replay&map=${data.map_id}&round=${data.round_num}&omen_smoke=${row?.cast_id}`;
  if(data.smoke_position_candidates?.some(p=>p.id===id||p.legacy_ids?.includes(id)))return `${base}&smoke_position=${id}`;
  if(data.utility_instances.some(p=>p.id===id||p.legacy_ids?.includes(id)))return `${base}&utility=${id}`;
  return null;
 };
 const download=()=>{
  const url=URL.createObjectURL(new Blob([JSON.stringify(omenSmokeExport(data),null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download=`omen-${data.map_id}-r${data.round_num}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
 return <section className="ve-omen-smokes" aria-label="Omen 施放与烟位">
  <h3>Omen 烟位 · 按施放汇总</h3>
  <p>{result.rows.filter(r=>r.center_plot_percent).length}/{result.rows.length} 次施放有候选落点；时间由距离和历史参数估算。</p>
  {result.selection_mode==='legacy_until_acceptance'&&<p>默认仍使用原有流程；新追踪结果单独对照，尚未替换默认。</p>}
  <div className="ve-actions"><label><input type="checkbox" checked={show} onChange={e=>onShow(e.target.checked)}/>估算 Omen 烟位</label>
   <label><input type="checkbox" checked={showLow} onChange={e=>onShowLow(e.target.checked)}/>显示低置信归属</label>
   <button onClick={download}>导出本回合 Omen JSON</button></div>
  <p className="ve-legend">十字圆点表示中心，不表示烟雾半径；问号点线表示低置信归属。</p>
  <div className="ve-omen-casts">{result.rows.map(r=><button key={r.id} aria-pressed={selected===r.cast_id}
   className={active.has(r.cast_id)?'is-current':''} onClick={()=>{onSelect(r.cast_id);onTime((r.estimate?.start_ms??r.cast_action_ms)/1000);}}>
   <strong>{name(r)} · 施放 {sec(r.cast_action_ms)}</strong><span>{confidenceText[r.confidence]}</span>
   {r.basis&&<span>{basisText[r.basis]}</span>}
   <span>{r.estimate?`估算 ${sec(r.estimate.start_ms)}–${sec(r.estimate.end_ms)}`:r.center_plot_percent?'已有位置，时间参数缺失':'缺少兼容的视觉位置'}</span>
  </button>)}</div>
  {row&&<div className="ve-omen-detail" data-cast-id={row.cast_id}>
   <h4>{name(row)} · {confidenceText[row.confidence]}</h4>
   {row.basis&&<p>位置来源：{basisText[row.basis]} · 原生轨迹 {row.track_ids?.length||0} 条</p>}
   {row.arrival_observation&&<p>标记到达观测：视频 {row.arrival_observation.video_window_ms.map(sec).join('–')}；行动时间范围 {row.arrival_observation.action_window_ms.map(sec).join('–')}。此观测不是生效时间。</p>}
   {!!row.diagnostics?.reason_codes.length&&<p>诊断：{[...new Set(row.diagnostics.reason_codes)].map(code=>diagnosticText[code]||code).join('；')}</p>}
   <p>{row.center_plot_percent?`烟位 (${row.center_plot_percent.map(v=>v.toFixed(2)).join(', ')}) %`:'烟位未知'} · {row.observation_ids.length} 个证据片段</p>
   {row.estimate&&<p>飞行估算 {sec(row.estimate.travel_ms)} · 生效估算 {sec(row.estimate.start_ms)} · 消散估算 {sec(row.estimate.end_ms)}。总误差尚未测定。</p>}
   <p>采用同图历史速度和展开延迟；发射偏移暂设 0，持续时间暂设 15 秒，比赛版本与高度影响尚未验证。</p>
   {!!row.association_alternatives?.length&&<details><summary>其他施放候选（{row.association_alternatives.length}）</summary>
    {row.association_alternatives.map(a=><p key={a.cast_id}>{data.players.find(p=>p.player_id===a.player_id)?.name} · {sec(data.casts?.find(c=>c.id===a.cast_id)?.action_ms??0)}</p>)}</details>}
   {!!row.alternatives.length&&<details><summary>其他位置候选（{row.alternatives.length}）</summary>{row.alternatives.map((a,i)=><p key={i}>({a.center_plot_percent.map(v=>v.toFixed(2)).join(', ')}) %{a.reserved_by_other_cast?' · 已优先匹配另一施放':''}</p>)}</details>}
   <details><summary>观测片段与编辑入口</summary>{row.observation_ids.map(id=><p key={id}>{observationLink(id)?<a href={observationLink(id)!}>{id}</a>:<span>{id} · 下方视频证据</span>}</p>)}</details>
   <div className="ve-actions">{row.evidence.map((e,i)=><button key={`${e.asset_id}-${e.video_ms}-${i}`} onClick={()=>setEvidenceIndex(i)}>烟位证据 {i+1} · {sec(e.video_ms)}</button>)}</div>
   {row.evidence.length>0&&<EvidencePlayer evidence={row.evidence[evidenceIndex]||row.evidence[0]}/>}
  </div>}
 </section>;
}
