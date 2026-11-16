import {useState} from 'react';
import {TacticalMap} from '../components/TacticalMap';
import {EvidencePlayer} from './EnrichmentReviewQueue';
import type {EnrichmentPayload} from '../lib/enrichment';
import {boundaryText,lastPositionRevision} from '../lib/enrichment';
type Candidate=NonNullable<EnrichmentPayload['smoke_position_candidates']>[number];
export function SmokePositions({data,onData,onTime,collection='smoke_position_candidates',selectedId,onSelectPoint}:{data:EnrichmentPayload;onData:(d:EnrichmentPayload)=>void;onTime:(s:number)=>void;collection?:'smoke_position_candidates'|'smoke_positions';selectedId?:string|null;onSelectPoint?:(id:string)=>void}) {
 const rows=data[collection]||[];
 const queryKey=collection==='smoke_positions'?'smoke_location':'smoke_position';
 const owner=(p:Candidate)=>{
  if(!['inferred','reviewed'].includes(p.association.status))return null;
  const casts=p.association.candidate_cast_ids.map(id=>data.casts?.find(c=>c.id===id));
  if(!casts.length||casts.some(c=>!c)||new Set(casts.map(c=>c!.player_id)).size!==1)return null;
  return data.players.find(a=>a.player_id===casts[0]!.player_id)||null;
 };
 const positionLabel=(p:Candidate)=>p.quality.status==='unknown'?'无法判断':p.landing_status==='body_supported'?'烟体支持的落点':p.position_basis==='terminal_marker'?'标记推断位置':'待核验候选';
 const label=(p:Candidate)=>{const a=owner(p);return a?`${a.name} · ${a.agent} · ${a.team_name} · ${positionLabel(p)}`:`归属待定 · ${positionLabel(p)}`;};
 const located=rows.filter(p=>p.landing_status==='body_supported'&&p.quality.status!=='unknown');
 const initial=selectedId??new URLSearchParams(location.search).get(queryKey);
 const [draft,setDraft]=useState<Candidate|null>(()=>structuredClone(rows.find(r=>r.id===initial||r.legacy_ids.includes(initial||''))||null));
 const [note,setNote]=useState('');const [message,setMessage]=useState('');const [busy,setBusy]=useState(false);
 const [revision,setRevision]=useState<number|null>(()=>lastPositionRevision(data,collection,initial));const [cast,setCast]=useState(()=>{
  const p=rows.find(r=>r.id===initial||r.legacy_ids.includes(initial||''));return p?.association.candidate_cast_ids.length===1?p.association.candidate_cast_ids[0]:'';
 });
 const [ownerId,setOwnerId]=useState(()=>{const p=rows.find(r=>r.id===initial||r.legacy_ids.includes(initial||''));return p?owner(p)?.player_id||'':'';});
 const [evidenceIndex,setEvidenceIndex]=useState(0);
 const select=(p:Candidate)=>{setDraft(structuredClone(p));setCast(p.association.candidate_cast_ids.length===1?p.association.candidate_cast_ids[0]:'');setOwnerId(owner(p)?.player_id||'');setNote('');setEvidenceIndex(0);
  setRevision(lastPositionRevision(data,collection,p.id));onSelectPoint?.(p.id);
  const url=new URL(location.href);url.searchParams.set(queryKey,p.id);history.replaceState(null,'',url);
  if(p.samples[0].action_ms!=null)onTime(p.samples[0].action_ms/1000);
 };
 const save=async(unknown=false,undo=false)=>{
  if(!draft||(!undo&&!note.trim()))return;
  setBusy(true);setMessage('');
  try {
   const record=structuredClone(draft);record.quality={...record.quality,method:'manual',status:unknown?'unknown':'candidate',reason:note};
   if(unknown)record.appearance=null;
   record.association=unknown?{...record.association,status:'unknown',reason:note}:cast?{status:'reviewed',candidate_cast_ids:[cast],reason:note}:ownerId?{status:'reviewed',candidate_cast_ids:(data.casts||[]).filter(c=>c.player_id===ownerId&&record.compatible_ability_ids.includes(c.ability_id)).map(c=>c.id),reason:note}: {...record.association,status:record.association.candidate_cast_ids.length>1?'ambiguous':'unknown',reason:note};
   const change=undo?{operation:'revert',revert_revision:revision,note:'撤销烟位修正'}:{operation:'upsert',collection,record_id:record.id,record,note};
   const res=await fetch(`/api/maps/${data.map_id}/rounds/${data.round_num}/enrichment/corrections`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...change,expected_revision:data.revision,generation:data.generation})});
   const next=await res.json();if(!res.ok)throw new Error(typeof next.detail==='string'?next.detail:'保存失败');
   onData(next);setRevision(undo?null:next.revision);setDraft(structuredClone(next[collection].find((p:Candidate)=>p.id===draft.id)||null));setMessage(undo?'已撤销烟位修正':'已保存烟位与归属修正');
  }catch(e){setMessage(String(e));}finally{setBusy(false);}
 };
 if(!rows.length)return null;
 const saved=rows.find(r=>r.id===draft?.id);
 const evidence=draft?[...new Map([...draft.evidence,...(draft.appearance?.evidence||[])].map(e=>[`${e.asset_id}:${e.video_ms}`,e])).values()]:[];
 const estimate=JSON.stringify(saved?.samples)===JSON.stringify(draft?.samples)
  ?data.provisional_omen_timing?.rows.filter(r=>r.cast_id===cast).flatMap(r=>r.predictions).find(p=>p.position_id===draft?.id):undefined;
 const changePoint=(axis:0|1,value:number)=>{if(!draft||!Number.isFinite(value))return;setDraft({...draft,appearance:null,samples:draft.samples.map(s=>({...s,point:s.point.map((v,i)=>i===axis?Math.max(0,Math.min(100,value)):v) as [number,number]}))});};
 return <details className="ve-smoke-positions" open={!!initial}><summary>烟落点与归属 · {rows.length} 条观测记录</summary>
 <p>烟体支持且已归属 {located.filter(p=>owner(p)).length} 条；烟体支持待归属 {located.filter(p=>!owner(p)).length} 条；其他候选 {rows.length-located.length} 条。碎片记录不等于烟实例数，空间精度尚未验收。</p>
 <div className="ve-actions">{rows.map((p,i)=><button key={p.id} onClick={()=>select(p)}>{i+1} · {label(p)} · {p.quality.method==='manual'?'人工修正':'自动结果'}</button>)}</div>
 {draft&&<div><p>{label(draft)} · {draft.association.candidate_cast_ids.length===1?'具体施放候选':'具体施放未确定'}</p><p>{draft.center_basis}</p><p>{draft.quality.reason} · {draft.first_observation==='left_censored'?'仅首次观测，未确认出现边界':'出现候选，非生效边界'}</p>
 {draft.appearance&&<p>小地图烟体出现：原视频 {boundaryText(draft.appearance.video_window_ms)}；回合行动时间 {boundaryText(draft.appearance.action_window_ms)}（含对齐误差）。这是画面出现的时间候选，尚未确认世界画面开始遮挡。</p>}
 {draft.appearance&&<div className="ve-actions">{draft.appearance.evidence.map((e,i)=><button key={i} onClick={()=>setEvidenceIndex(evidence.findIndex(a=>a.asset_id===e.asset_id&&a.video_ms===e.video_ms))}>{i===0?'出现前标记帧':'出现后烟体帧'}</button>)}</div>}
 {draft.position_basis==='smoke_body'&&<p>烟体观测片段：原视频 {(draft.samples[0].video_ms/1000).toFixed(3)}–{(draft.samples.at(-1)!.video_ms/1000).toFixed(3)} s。片段结束不代表烟雾消散；消散时间仍待核验。</p>}
 <p>{estimate?`旧规律候选时间：到达 ${(estimate.estimated_arrival_action_ms/1000).toFixed(3)} s，生效 ${(estimate.candidate_activation_action_ms/1000).toFixed(3)} s；总误差未验证，不是已确认区间。`:'暂无当前版本的时间推算；位置可单独查看。'}</p>
 <div className="ve-map"><TacticalMap geometry={data.geometry} points={[]} compact showSites={false}/>
 <svg viewBox="0 0 100 100" className="ve-overlay" aria-label="独立烟位位置"><circle className="ve-shape ve-smoke" cx={draft.samples[0].point[0]} cy={draft.samples[0].point[1]} r={1}/></svg></div>
 <div className="ve-actions"><label>X %<input aria-label="烟位 X" type="number" min="0" max="100" step="0.1" value={draft.samples[0].point[0]} onChange={e=>changePoint(0,Number(e.target.value))}/></label>
 <label>Y %<input aria-label="烟位 Y" type="number" min="0" max="100" step="0.1" value={draft.samples[0].point[1]} onChange={e=>changePoint(1,Number(e.target.value))}/></label></div>
 <label>选手归属（可不确定具体施放）<select aria-label="烟位选手归属" value={ownerId} onChange={e=>{setOwnerId(e.target.value);setCast('');}}><option value="">归属待定</option>{data.players.filter(p=>(data.casts||[]).some(c=>c.player_id===p.player_id&&draft.compatible_ability_ids.includes(c.ability_id))).map(p=><option key={p.player_id} value={p.player_id}>{p.name} · {p.agent} · {p.team_name}</option>)}</select></label>
 <label>关联施放<select aria-label="烟位关联施放" value={cast} onChange={e=>{setCast(e.target.value);if(e.target.value)setOwnerId(data.casts?.find(c=>c.id===e.target.value)?.player_id||'');}}><option value="">具体施放未确定</option>{(data.casts||[]).filter(c=>draft.compatible_ability_ids.includes(c.ability_id)&&(!ownerId||c.player_id===ownerId)).map(c=><option value={c.id} key={c.id}>{data.players.find(p=>p.player_id===c.player_id)?.name} · {c.ability_id} · {(c.action_ms/1000).toFixed(3)} s</option>)}</select></label>
 <label>复核依据<input aria-label="烟位复核依据" value={note} onChange={e=>setNote(e.target.value)}/></label>
 <p>修改后：({draft.samples[0].point.map(v=>v.toFixed(2)).join(', ')})；原记录：({rows.find(p=>p.id===draft.id)?.samples[0].point.map(v=>v.toFixed(2)).join(', ')})。空间误差未测定。</p>
 <div className="ve-actions"><button disabled={busy||!note.trim()} onClick={()=>save()}>保存烟位修正</button><button disabled={busy||!note.trim()} onClick={()=>save(true)}>标记无法判断</button><button disabled={busy||revision===null} onClick={()=>save(false,true)}>撤销烟位修正</button></div>
 <div className="ve-actions">{evidence.map((e,i)=><button key={i} onClick={()=>setEvidenceIndex(i)}>证据 {i+1} · {(e.video_ms/1000).toFixed(3)} s</button>)}</div>
 <EvidencePlayer evidence={evidence[evidenceIndex]||evidence[0]} onFrame={e=>{
  const segment=data.alignment?.find(s=>s.kind==='live'&&s.video_start_ms<=e.video_ms&&e.video_ms<s.video_end_ms);
  if(segment)onTime((segment.action_start_ms+(e.video_ms-segment.video_start_ms)/(segment.video_end_ms-segment.video_start_ms)*(segment.action_end_ms-segment.action_start_ms))/1000);
 }}/></div>}
 <p role="status">{message}</p></details>;
}
