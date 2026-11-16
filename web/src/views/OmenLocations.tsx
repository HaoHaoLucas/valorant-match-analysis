import {useState} from 'react';
import {TacticalMap} from '../components/TacticalMap';
import {EvidencePlayer} from './EnrichmentReviewQueue';
import {omenLocationsAt,omenLocationExport,type EnrichmentPayload,type OmenLocation} from '../lib/enrichment';

const basis:Record<string,string>={manual:'人工位置',smoke_body:'烟体中心',terminal_marker:'停稳标记中心'};
export function OmenLocations({data,time,onTime,onSelect}:{data:EnrichmentPayload;time:number;onTime:(s:number)=>void;onSelect:(id:string)=>void}) {
 const [mode,setMode]=useState<'overview'|'timed'>('overview');
 const [filter,setFilter]=useState('all');
 const [selected,setSelected]=useState<string|null>(()=>new URLSearchParams(location.search).get('omen_location'));
 const [evidenceIndex,setEvidenceIndex]=useState(0);
 const result=data.omen_locations;
 if(!result)return null;
 const rows=omenLocationsAt(data,'overview',time*1000,filter);
 const visible=omenLocationsAt(data,mode,time*1000,filter);
 const number=(r:OmenLocation)=>result.rows.findIndex(p=>p.id===r.id)+1;
 const row=result.rows.find(r=>r.id===selected||r.legacy_ids.includes(selected||''));
 const editable=row&&data.smoke_position_candidates?.find(p=>p.id===row.id||row.legacy_ids.includes(p.id));
 const owner=(r:OmenLocation)=>data.players.find(p=>p.player_id===r.player_id)?.name
   ||(r.team?`${data.players.find(p=>p.team===r.team)?.team_name||r.team} · 选手待定`:'归属待定');
 const select=(r:OmenLocation)=>{
  setSelected(r.id);setEvidenceIndex(0);
  onSelect(r.id);
  const t=r.evidence[0]?.video_ms;
  const s=data.alignment?.find(a=>a.kind==='live'&&a.video_start_ms<=t&&t<a.video_end_ms);
  if(s)onTime((s.action_start_ms+(t-s.video_start_ms)/(s.video_end_ms-s.video_start_ms)*(s.action_end_ms-s.action_start_ms))/1000);
 };
 const download=()=>{
  const blob=new Blob([JSON.stringify(omenLocationExport(data),null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`${data.map_id}-r${data.round_num}-omen-locations.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
 return <section className="ve-omen-locations" aria-label="Omen 回合落点总览">
  <header><div><h3>Omen · 回合落点</h3><p>{result.rows.length} 个位置记录 · {result.rows.filter(r=>r.player_id).length} 个已有选手归属</p></div><button onClick={download}>导出本回合落点 JSON</button></header>
  <p>总览包含本回合各时刻的落点，不表示烟雾同时生效。待归属位置保留候选。</p>
  {result.track_artifact_status!=='available'&&<p role="status">原生追踪{result.track_artifact_status==='stale'?'待重算':'尚未处理'}，当前仅展示已有位置观测。</p>}
  <div className="ve-actions"><label>显示方式<select aria-label="烟位显示方式" value={mode} onChange={e=>setMode(e.target.value as typeof mode)}><option value="overview">回合落点总览</option><option value="timed">计时播放（估算）</option></select></label>
   <label>归属筛选<select aria-label="烟位归属筛选" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">全部位置</option><option value="resolved">已有选手归属</option><option value="unknown">待归属位置</option></select></label></div>
  {mode==='timed'&&<p>仅显示具有唯一施放及时间估算的落点；其他位置仍在下方列表。</p>}
  <div className="ve-location-layout"><div className="ve-location-map"><TacticalMap geometry={data.geometry} points={[]} mode="dots" compact/>
   <svg className="ve-overlay" viewBox="0 0 100 100" aria-label="回合烟位地图">
    {visible.map(r=><g key={r.id} role="button" tabIndex={0} aria-label={`落点 ${number(r)} · ${owner(r)}`} data-location-id={r.id}
      onClick={()=>select(r)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(r);}}}
      transform={`translate(${r.center_plot_percent.join(' ')})`} className={`ve-location-dot ${row?.id===r.id?'is-selected':''}`}
      style={{color:r.team?(r.team===data.attacker_team?'var(--atk, #d39155)':'var(--def, #65b7b0)'):'#87929f'}}>
      <circle r="1.1"/><text y="-1.6">{number(r)}</text><title>{owner(r)} · {basis[r.position_basis]}</title></g>)}
   </svg></div>
   <div className="ve-location-list" aria-label="本回合落点列表">{rows.map(r=><button key={r.id} aria-pressed={row?.id===r.id} onClick={()=>select(r)}>
    <strong>{number(r)} · {owner(r)}</strong><span>{basis[r.position_basis]}{r.omen_status==='possible'?' · 可能为 Omen':''}</span>
    <small>{r.estimate?'有时间估算':'位置已保留 · 无唯一时间估算'}</small></button>)}{!rows.length&&<p>没有符合筛选的位置记录。</p>}</div></div>
  {row&&<div className="ve-location-detail" data-location-id={row.id}><h4>{owner(row)} · {basis[row.position_basis]}</h4>
   <p>中心 ({row.center_plot_percent.map(v=>v.toFixed(2)).join(', ')}) % · {row.ownership_status==='reviewed'?'归属已复核':row.player_id?'归属有视觉支持':'归属待定'}{row.conflicts.length?' · 证据冲突待复核':''}</p>
   <p>施放候选：{row.candidate_cast_ids.length?row.candidate_cast_ids.map(id=>{const c=data.casts?.find(c=>c.id===id);return c?`${data.players.find(p=>p.player_id===c.player_id)?.name||c.player_id} / ${c.ability_id} / ${(c.action_ms/1000).toFixed(2)} s`:id;}).join('；'):'暂无可匹配施放'}</p>
   {!!row.evidence.length&&<div className="ve-actions"><label>原视频证据<select aria-label="落点原视频证据" value={evidenceIndex} onChange={e=>setEvidenceIndex(Number(e.target.value))}>{row.evidence.map((e,i)=><option key={`${e.video_ms}-${i}`} value={i}>证据 {i+1} · {(e.video_ms/1000).toFixed(3)} s</option>)}</select></label></div>}
   {!!row.evidence.length&&<EvidencePlayer evidence={row.evidence[evidenceIndex]||row.evidence[0]}/>}
   <details><summary>观测与计时详情</summary><p>位置依据：{basis[row.position_basis]}；来源视频 {(row.source_video_window_ms[0]/1000).toFixed(3)}–{(row.source_video_window_ms[1]/1000).toFixed(3)} s。</p>
    <p>{row.estimate?`估算生效 ${(row.estimate.start_ms/1000).toFixed(2)} s，消散 ${(row.estimate.end_ms/1000).toFixed(2)} s。`:'没有唯一计时估算，位置仍可使用。'}观测停点不等于开始遮挡。</p>
    {editable&&<a href={`?view=replay&map=${encodeURIComponent(data.map_id)}&round=${data.round_num}&smoke_position=${encodeURIComponent(editable.id)}`}>查看原位置记录与修正入口</a>}
   </details></div>}
 </section>;
}
