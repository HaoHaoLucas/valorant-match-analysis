import {useEffect,useState} from 'react';
import {TacticalMap} from '../components/TacticalMap';
import {EvidencePlayer} from './EnrichmentReviewQueue';
import {SmokePositions} from './SmokePositions';
import type {EnrichmentPayload,SmokeLocation} from '../lib/enrichment';

const statusText:Record<string,string>={matched:'已关联落点',ambiguous:'存在候选，条目未确定',not_processed:'尚未识别',positions_stale:'来源变化，待重算',no_visual_match:'未找到视觉落点',video_coverage_incomplete:'视频覆盖不完整，未确认落点',event_video_uncovered:'本次施放无有效视频覆盖，不能判为漏检'};
export function SmokeLocations({data,onData,onTime,onSelect}:{data:EnrichmentPayload;onData:(d:EnrichmentPayload)=>void;onTime:(s:number)=>void;onSelect:(id:string|null,cast:string|null)=>void}) {
 const [agent,setAgent]=useState('');const [player,setPlayer]=useState('');const [status,setStatus]=useState('all');
 const [selected,setSelected]=useState<string|null>(()=>new URLSearchParams(location.search).get('smoke_location'));
 const [castSelected,setCastSelected]=useState<string|null>(()=>new URLSearchParams(location.search).get('smoke_cast'));
 const [evidenceIndex,setEvidenceIndex]=useState(0);
 const [editMember,setEditMember]=useState<string|null>(null);
 useEffect(()=>{setSelected(new URLSearchParams(location.search).get('smoke_location'));setCastSelected(new URLSearchParams(location.search).get('smoke_cast'));setEvidenceIndex(0);setEditMember(null);},[data.map_id,data.round_num]);
 const result=data.smoke_locations;if(!result)return null;
 const casts=(data.smoke_casts||[]).filter(c=>(!agent||c.agent===agent)&&(!player||c.player_id===player));
 const visible=result.rows.filter(r=>(!agent||(r.agent===agent)||r.candidate_cast_ids.some(id=>casts.some(c=>c.id===id)))&&(!player||r.player_id===player||r.candidate_cast_ids.some(id=>casts.some(c=>c.id===id)))&&(status==='all'||(status==='resolved'?!!r.cast_id:!r.cast_id)));
 const row=result.rows.find(r=>r.id===selected||r.legacy_ids.includes(selected||''));
 const cast=data.smoke_casts?.find(c=>c.id===(row?.cast_id||castSelected));
 const origin=row?.cast_pos_plot_percent||cast?.cast_pos_plot_percent;
 const name=(id:string|null)=>data.players.find(p=>p.player_id===id)?.name||'归属待定';
 const select=(r:SmokeLocation)=>{setSelected(r.id);setCastSelected(r.cast_id);setEvidenceIndex(0);setEditMember(null);onSelect(r.id,null);
  const e=r.evidence[0],s=data.alignment?.find(s=>s.kind==='live'&&e&&s.video_start_ms<=e.video_ms&&e.video_ms<s.video_end_ms);
  if(s)onTime((s.action_start_ms+(e.video_ms-s.video_start_ms)/(s.video_end_ms-s.video_start_ms)*(s.action_end_ms-s.action_start_ms))/1000);
 };
 const exportData=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify({map_id:data.map_id,round_num:data.round_num,smoke_locations:result,smoke_casts:data.smoke_casts,smoke_positions:data.smoke_positions},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`${data.map_id}-r${data.round_num}-smokes.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
 return <section className="ve-omen-locations" aria-label="全特工烟雾落点与施放">
  <header><div><h3>全特工烟雾 · 落点与施放</h3><p>{result.rows.length} 个{result.instance_grouping?.status==='available'?'烟实例候选':'位置／实例候选'} · {result.raw_position_count??result.rows.length} 条原始观测记录 · {data.smoke_casts?.length||0} 条 RIB 技能记录</p></div><button onClick={exportData}>导出烟雾 JSON</button></header>
  <p>回合总览包含不同时刻的观测，不表示同时生效。施放起点来自 RIB，烟雾落点来自视频。</p>
  {result.status!=='available'&&<p role="status">{result.status==='stale'?'视频或对齐已变化，烟雾观测待重新处理。':'本回合尚无 YOLO 烟雾观测，仍可查看完整 RIB 施放记录。'}</p>}
  {result.status==='available'&&result.acceptance!=='accepted'&&<p role="status">当前为待验收候选结果，旧 Omen 结果保留供对照。</p>}
  {result.instance_grouping?.status==='stale'&&<p role="status">烟实例整理来源已变化，当前显示原始观测，等待离线重算。</p>}
  {result.instance_grouping?.status==='partial_review_conflict'&&<p role="status">部分观测已修改，相关合并暂停使用；人工修正已保留。</p>}
  <div className="ve-actions"><label>烟雾特工<select aria-label="烟雾特工" value={agent} onChange={e=>setAgent(e.target.value)}><option value="">全部特工</option>{[...new Set(data.smoke_casts?.map(c=>c.agent))].sort().map(a=><option key={a}>{a}</option>)}</select></label>
   <label>烟雾选手<select aria-label="烟雾选手" value={player} onChange={e=>setPlayer(e.target.value)}><option value="">全部选手</option>{data.players.filter(p=>data.smoke_casts?.some(c=>c.player_id===p.player_id)).map(p=><option key={p.player_id} value={p.player_id}>{p.name}</option>)}</select></label>
   <label>烟雾归属<select aria-label="烟雾归属" value={status} onChange={e=>setStatus(e.target.value)}><option value="all">全部位置</option><option value="resolved">已关联具体条目</option><option value="unknown">待归属／有候选</option></select></label></div>
  <div className="ve-location-layout"><div className="ve-location-map"><TacticalMap geometry={data.geometry} points={[]} mode="dots" compact/>
   <svg className="ve-overlay" viewBox="0 0 100 100" aria-label="全特工烟雾地图">
    {origin&&<g aria-label="RIB 施放起点">{row&&<line x1={origin[0]} y1={origin[1]} x2={row.center_plot_percent[0]} y2={row.center_plot_percent[1]} stroke="currentColor" strokeDasharray="1 1" strokeWidth=".3"/>}<rect x={origin[0]-1} y={origin[1]-1} width="2" height="2" fill="none" stroke="currentColor" strokeWidth=".3"/><title>起点至落点示意连线，不代表飞行轨迹</title></g>}
    {visible.map((r,i)=><g key={r.id} role="button" tabIndex={0} aria-label={`烟雾落点 ${i+1} ${name(r.player_id)}`} className={`ve-location-dot ${row?.id===r.id?'is-selected':''}`} transform={`translate(${r.center_plot_percent.join(' ')})`} onClick={()=>select(r)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(r);}}}><circle r="1.1"/><text y="-1.6">{i+1}</text></g>)}
   </svg></div><div className="ve-location-list">{visible.map((r,i)=><button key={r.id} onClick={()=>select(r)} aria-pressed={row?.id===r.id}><strong>{i+1} · {name(r.player_id)} · {r.agent||'类型待定'}</strong><small>{r.cast_id?'已关联具体条目':`${r.candidate_cast_ids.length} 个候选`}</small></button>)}{!visible.length&&<p>暂无符合筛选的视觉落点。</p>}</div></div>
  {row&&<div className="ve-location-detail"><h4>{name(row.player_id)} · {row.ability_id||'技能待定'}</h4><p>视频落点 ({row.center_plot_percent.map(v=>v.toFixed(2)).join(', ')}) %；{row.cast_pos_rib?`RIB 起点 (${row.cast_pos_rib.x.toFixed(1)}, ${row.cast_pos_rib.y.toFixed(1)})`:'具体施放起点未确定'}。</p><p>{row.reason}</p>{!!row.conflicts.length&&<p role="alert">{row.conflicts.join('；')}</p>}
   <p>检测置信度 {row.detection_confidence==null?'未知':`${(row.detection_confidence*100).toFixed(1)}%`}；位置精度 {row.position_quality.spatial_error_percent==null?'尚未实测':`${row.position_quality.spatial_error_percent}%`}；归属置信度 {row.association_confidence==null?'尚未标定':`${(row.association_confidence*100).toFixed(1)}%`}。</p>
   {row.association_basis&&<p>归属依据：{row.association_basis==='time_unique'?'时间唯一':row.association_basis==='path'?'可见路径':'人工核验'}。</p>}
   {!!row.member_position_ids?.length&&<p>本实例包含 {row.member_position_ids.length} 条观测片段；可见区间 {(row.source_video_window_ms[0]/1000).toFixed(3)}–{(row.source_video_window_ms[1]/1000).toFixed(3)} 秒。原始片段及视频证据均保留。</p>}
   {(row.member_position_ids?.length||0)>1&&<label>编辑原始观测片段<select aria-label="编辑原始观测片段" value={editMember||(row.member_position_ids?.includes(selected||'')?selected:row.id)||row.id} onChange={e=>setEditMember(e.target.value)}>{row.member_position_ids!.map((id,i)=><option key={id} value={id}>片段 {i+1} · {id}</option>)}</select></label>}
   {!!row.possible_same_instance_ids?.length&&<p>可能属于同一颗烟，尚未合并：{row.possible_same_instance_ids.map(id=><button key={id} onClick={()=>{const other=result.rows.find(r=>r.id===id);if(other)select(other);}}>查看相关实例</button>)}</p>}
   {row.center_native&&<p>原生视频中心 ({row.center_native.map(v=>v.toFixed(2)).join(', ')}) px。</p>}
   <p>{row.center_basis==='box_center_estimate'?'当前位置仅为检测框中心估计。':row.center_basis==='native_edge_refined'?'中心已结合原生像素边缘精修，误差仍待独立验证。':''}</p>
   <p>候选：{row.candidate_cast_ids.map(id=>{const c=data.smoke_casts?.find(c=>c.id===id);return c?`${name(c.player_id)} / ${c.ability_id} / ${(c.action_ms/1000).toFixed(2)} s`:id;}).join('；')||'暂无候选'}</p>
   {!!row.evidence.length&&<><label>烟雾视频证据<select aria-label="烟雾视频证据" value={evidenceIndex} onChange={e=>setEvidenceIndex(Number(e.target.value))}>{row.evidence.map((e,i)=><option key={i} value={i}>{(e.video_ms/1000).toFixed(3)} s</option>)}</select></label><EvidencePlayer evidence={row.evidence[evidenceIndex]||row.evidence[0]}/></>}
  </div>}
  <details open={!result.rows.length}><summary>RIB 烟雾施放记录（{casts.length}）</summary><div className="ve-location-list">{casts.map(c=><button key={c.id} aria-pressed={cast?.id===c.id} onClick={()=>{setCastSelected(c.id);setSelected(c.position_ids[0]||null);setEvidenceIndex(0);onTime(c.action_ms/1000);onSelect(null,c.id);}}><strong>{name(c.player_id)} · {c.ability_id} · {(c.action_ms/1000).toFixed(2)} s</strong><span>{statusText[c.status]||c.status}</span><small>{c.cast_pos_rib?`RIB 起点 ${c.cast_pos_rib.x.toFixed(1)}, ${c.cast_pos_rib.y.toFixed(1)}`:'RIB 未提供有效起点'}</small></button>)}</div></details>
  {!!data.smoke_positions?.length&&<SmokePositions key={`${data.map_id}-${data.round_num}-${selected}-${editMember}` } data={data} onData={onData} onTime={onTime} collection="smoke_positions" selectedId={editMember||(row?.member_position_ids?.includes(selected||'')?selected:row?.id)||selected} onSelectPoint={id=>{const r=result.rows.find(r=>r.id===id||r.member_position_ids?.includes(id));if(r){select(r);setEditMember(id);}}}/>}
 </section>;
}
