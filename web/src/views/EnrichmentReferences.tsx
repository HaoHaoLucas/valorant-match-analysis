import {useEffect,useRef,useState} from 'react';
import {TacticalMap} from '../components/TacticalMap';
import type {MapGeometry} from '../api';
import {EvidencePlayer} from './EnrichmentReviewQueue';
import {assignReferenceSource,boundaryText,getReferences,lifecycleText,submitReference,type Evidence,type GeometryFrame,type LifecycleEvent,type Quality,type ReferenceAnnotation,type ReferencePacket,type ReferencePage,type Shape} from '../lib/enrichment';

const manualQuality=():Quality=>({status:'candidate',method:'manual',score:0,time_error_ms:null,spatial_error_percent:null,reason:'独立参考标注；误差待验收'});
const num=(s:string)=>s.trim()===''?null:Number(s)*1000;
export function EnrichmentReferences({mapId,roundNum,geometry,onExit}:{mapId:string;roundNum:number;geometry?:MapGeometry;onExit:()=>void}) {
  const [page,setPage]=useState<ReferencePage|null>(null),[packet,setPacket]=useState<ReferencePacket|null>(null),[error,setError]=useState(''),[message,setMessage]=useState('');
  const [annotation,setAnnotation]=useState<ReferenceAnnotation|null>(null),[evidence,setEvidence]=useState<Evidence|null>(null),[shape,setShape]=useState<Shape|null>(null);
  const [actionAt,setActionAt]=useState(''),[actionUntil,setActionUntil]=useState(''),[busy,setBusy]=useState(false),[predictions,setPredictions]=useState<ReferencePage|null>(null);
  const [slotId,setSlotId]=useState('');
  const started=useRef(performance.now());
  useEffect(()=>{
    const controller=new AbortController();setPage(null);setPacket(null);setError('');
    getReferences(mapId,roundNum,controller.signal).then(setPage).catch(err=>{if(!controller.signal.aborted)setError(err.message);});
    return()=>controller.abort();
  },[mapId,roundNum]);
  const choose=(p:ReferencePacket)=>{
    setPacket(p);setEvidence(p.source.evidence[0]);setPredictions(null);setShape(null);setActionAt('');setActionUntil('');setMessage('');started.current=performance.now();
    setAnnotation(p.annotation?structuredClone(p.annotation):{outcome:'unknown',player_id:null,ability_id:null,cast_id:null,geometry_frames:[],lifecycle_events:[],evidence:p.source.evidence,note:'',reviewer:'本地人工复核',reviewer_type:'human',elapsed_ms:0});
  };
  const update=(patch:Partial<ReferenceAnnotation>)=>setAnnotation(old=>old?{...old,...patch}:old);
  const addEvent=()=>{if(!annotation || !evidence)return;update({lifecycle_events:[...annotation.lifecycle_events,{id:`reference-event-${crypto.randomUUID()}`,kind:'first_seen',window:{earliest_ms:null,latest_ms:null},video_window_ms:{earliest_ms:evidence.video_ms,latest_ms:evidence.video_ms},evidence:[evidence],quality:manualQuality()}]});};
  const save=async()=>{
    if(!packet || !annotation)return;
    setBusy(true);setMessage('');
    try{
      const record={...annotation,elapsed_ms:annotation.elapsed_ms+performance.now()-started.current,evidence:evidence?[...annotation.evidence.filter(e=>e.video_ms!==evidence.video_ms),evidence]:annotation.evidence};
      const result=await submitReference(packet,record);const next={...packet,...result};setPacket(next);setAnnotation(result.annotation);const refreshed=await getReferences(mapId,roundNum);setPage(refreshed);started.current=performance.now();setMessage(refreshed.submission_progress?.predictions_allowed===false?'独立参考已保存；本回合仍有固定样本或未分配槽待完成，预测保持隐藏。':'独立参考已保存，现在可以选择查看自动结果。');
    }catch(err){setMessage((err as Error).message);}finally{setBusy(false);}
  };
  const sourceTask=page?.source_tasks?.[0];
  const unassigned=page?.detail_reference_slots?.filter(slot=>slot.round_num==null || !slot.round_task_id) || [];
  const mapGeometry=geometry || page?.context.geometry;
  const assign=async()=>{
    const slot=unassigned.find(row=>row.reference_id===slotId);if(!page || !slot || !sourceTask)return;
    setBusy(true);setMessage('');try{const result=await assignReferenceSource(mapId,roundNum,page,slot,sourceTask);setPage(await getReferences(mapId,roundNum));choose(result.packet);setSlotId('');setMessage('固定样本已分配到本回合，尚未提交参考。');}catch(err){setMessage((err as Error).message);}finally{setBusy(false);}
  };
  const addGeometry=()=>{
    if(!shape || !evidence || !annotation)return;
    const a=num(actionAt),b=num(actionUntil);
    if(a==null || b==null || b<=a || (shape.kind==='polyline' && shape.points.length<2)){setMessage('请填写几何有效起止时间；墙线至少需要两个点。');return;}
    const frame:GeometryFrame={action_ms:a,valid_until_ms:b,geometry:structuredClone(shape),evidence,quality:manualQuality()};
    update({geometry_frames:[...annotation.geometry_frames,frame]});setShape(null);setMessage('几何已加入本次参考，提交后保存。');
  };
  return <section className="ve-panel ve-blind" aria-label="独立参考隐藏预测标注">
    <header><div><span className="eyebrow">Independent reference</span><h2>独立参考 · 隐藏预测</h2><p>先观看原视频并提交参考，再查看自动结果。无法判断项保留编号。</p></div><button onClick={onExit}>返回回放结果</button></header>
    {error && <p role="alert">{error}</p>}
    {!page && !error && <p>正在读取独立样本…</p>}
    {page && sourceTask && <div className="ve-source-task" aria-label="固定源视频任务"><h3>第 {sourceTask.round_num} 回合 · 原视频盲标</h3><p>先从源视频识别实例，再把固定样本槽分配到本回合。无法判断也要提交原因，保留原编号。</p>{!packet && <EvidencePlayer evidence={{asset_id:sourceTask.asset_id,video_ms:sourceTask.video_start_ms,frame_ms:1000/60}} window={{earliest_ms:sourceTask.video_start_ms,latest_ms:sourceTask.video_end_ms}}/>}<p>固定样本：本回合 {page.submission_progress?.submitted_slot_count ?? 0} / {page.submission_progress?.required_slot_count ?? 0} 已提交；尚有 {unassigned.length} 个未分配槽。</p>{!!unassigned.length && <div className="ve-actions"><label>待分配样本槽<select aria-label="待分配样本槽" value={slotId} onChange={e=>setSlotId(e.target.value)}><option value="">选择固定烟或墙样本</option>{unassigned.map(slot=><option key={slot.reference_id} value={slot.reference_id}>{slot.reference_id} · {slot.category==='smoke'?'烟':'墙'}</option>)}</select></label><button disabled={busy || !slotId} onClick={assign}>分配到当前回合</button></div>}</div>}
    {page && <div className="ve-actions">{page.items.map(p=><button key={p.source.reference_id} aria-pressed={packet?.source.reference_id===p.source.reference_id} onClick={()=>choose(p)}>{p.source.reference_id} · {p.source.category==='smoke'?'烟':'墙'}{p.submitted?' · 已提交':''}</button>)}{!page.items.length && <p>本回合尚未固定独立样本。请在验收地图的采样回合进行标注。</p>}</div>}
    {packet && annotation && page && <>
      <p>{packet.source.instruction || '标注画面中可辨认的技能、归属、几何和边界。不要根据预期持续时间补齐不可见画面。'}</p>
      {evidence && <EvidencePlayer evidence={packet.source.evidence[0]} window={packet.source.video_window_ms} onFrame={setEvidence}/>}
      <div className="ve-editor"><label>可辨认性<select value={annotation.outcome} onChange={e=>update(e.target.value==='unknown'?{outcome:'unknown',player_id:null,ability_id:null,cast_id:null}:{outcome:'identified'})}><option value="unknown">无法判断归属</option><option value="identified">能够辨认归属</option></select></label>
        <label>选手<select disabled={annotation.outcome==='unknown'} value={annotation.player_id || ''} onChange={e=>update({player_id:e.target.value||null,cast_id:null})}><option value="">请选择</option>{page.context.players.map(p=><option key={p.player_id} value={p.player_id}>{p.name} · {p.agent}</option>)}</select></label>
        <label>技能<input disabled={annotation.outcome==='unknown'} value={annotation.ability_id || ''} placeholder="例如 dark-cover" onChange={e=>update({ability_id:e.target.value||null,cast_id:null})}/></label>
        <label className="ve-wide">RIB 施放（可保持未确定）<select disabled={annotation.outcome==='unknown'} value={annotation.cast_id || ''} onChange={e=>{const cast=page.context.casts.find(c=>c.id===e.target.value);update(cast?{cast_id:cast.id,player_id:cast.player_id,ability_id:cast.ability_id}:{cast_id:null});}}><option value="">未确定具体施放</option>{page.context.casts.filter(c=>c.category===packet.source.category).map(c=><option key={c.id} value={c.id}>{(c.action_ms/1000).toFixed(3)} s · {page.context.players.find(p=>p.player_id===c.player_id)?.name || c.player_id} · {c.ability_id}</option>)}</select></label>
      </div>
      <div className="ve-reference-geometry"><div className="ve-map">{mapGeometry && <TacticalMap geometry={mapGeometry} points={[]} compact showSites={false}/>}<svg className="ve-overlay ve-reference-draw" viewBox="0 0 100 100" aria-label="独立参考几何标注" onPointerDown={e=>{
        if(!shape)return;const box=e.currentTarget.getBoundingClientRect();const point:[number,number]=[Math.max(0,Math.min(100,(e.clientX-box.left)/box.width*100)),Math.max(0,Math.min(100,(e.clientY-box.top)/box.height*100))];setShape(shape.kind==='circle'?{...shape,center:point}:{...shape,points:[...shape.points,point]});
      }}>
        {annotation.geometry_frames.map((f,i)=><g key={i} className={`ve-shape ve-${packet.source.category}`}>{f.geometry.kind==='circle'?<circle cx={f.geometry.center![0]} cy={f.geometry.center![1]} r={f.geometry.radius!}/>:<polyline points={f.geometry.points.map(p=>p.join(',')).join(' ')}/>}</g>)}
        {shape && <g className={`ve-shape ve-${packet.source.category} is-selected`}>{shape.kind==='circle'?<circle cx={shape.center![0]} cy={shape.center![1]} r={shape.radius!}/>:<polyline points={shape.points.map(p=>p.join(',')).join(' ')}/>}</g>}
      </svg></div><div><h3>独立几何标注</h3><p>底图中仅显示你手动添加的形状。点击放置烟中心；墙线按顺序点击添加顶点。</p><button onClick={()=>setShape(packet.source.category==='smoke'?{kind:'circle',center:[50,50],radius:3,points:[]}:{kind:'polyline',center:null,radius:null,points:[]})}>手动新建{packet.source.category==='smoke'?'烟':'墙线'}</button>
        {shape?.kind==='circle' && <label>半径（底图宽度 %）<input type="number" min=".01" step=".01" value={shape.radius!} onChange={e=>setShape({...shape,radius:Number(e.target.value)})}/></label>}
        <label>几何起点（行动秒）<input type="number" step=".001" value={actionAt} onChange={e=>setActionAt(e.target.value)}/></label><label>几何有效至（行动秒）<input type="number" step=".001" value={actionUntil} onChange={e=>setActionUntil(e.target.value)}/></label>
        <button disabled={!shape} onClick={addGeometry}>加入参考几何</button><button disabled={!shape} onClick={()=>setShape(null)}>撤销未加入形状</button>
        {annotation.geometry_frames.map((f,i)=><p key={i}>{(f.action_ms/1000).toFixed(3)}–{(f.valid_until_ms/1000).toFixed(3)} s <button onClick={()=>update({geometry_frames:annotation.geometry_frames.filter((_,j)=>i!==j)})}>移除</button></p>)}
      </div></div>
      <h3>生命周期边界</h3><p>时间输入为行动秒。边界不可见的一端保持空白，源视频 PTS 随证据保存。</p>
      <div className="ve-lifecycle-editor">{annotation.lifecycle_events.map((event,i)=><fieldset key={event.id}><legend>参考边界 {i+1}</legend><select aria-label={`参考边界 ${i+1} 类型`} value={event.kind} onChange={e=>update({lifecycle_events:annotation.lifecycle_events.map((v,j)=>i===j?{...v,kind:e.target.value as LifecycleEvent['kind']}:v)})}>{Object.entries(lifecycleText).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select>{(['earliest_ms','latest_ms'] as const).map(key=><label key={key}>{key==='earliest_ms'?'最早':'最晚'}（行动秒）<input type="number" step=".001" value={event.window[key]==null?'':event.window[key]!/1000} onChange={e=>update({lifecycle_events:annotation.lifecycle_events.map((v,j)=>i===j?{...v,window:{...v.window,[key]:num(e.target.value)}}:v)})}/></label>)}<small>源 PTS {event.video_window_ms && boundaryText(event.video_window_ms)}</small><button onClick={()=>update({lifecycle_events:annotation.lifecycle_events.filter((_,j)=>i!==j)})}>移除边界</button></fieldset>)}</div>
      <button onClick={addEvent}>按当前视频帧添加边界</button>
      <div className="ve-editor"><label>复核者<input value={annotation.reviewer} onChange={e=>update({reviewer:e.target.value})}/></label><label className="ve-wide">独立参考依据<textarea value={annotation.note} onChange={e=>update({note:e.target.value})} placeholder="记录可见证据或无法判断原因"/></label></div>
      <div className="ve-actions"><button disabled={busy || !annotation.note.trim() || (annotation.outcome==='identified' && (!annotation.player_id || !annotation.ability_id))} onClick={save}>{packet.submitted?'追加参考修订':'提交独立参考'}</button><button onClick={()=>choose(packet)}>撤销未提交修改</button><button disabled={!packet.submitted || busy || page.submission_progress?.predictions_allowed===false} onClick={async()=>{try{setPredictions(await getReferences(mapId,roundNum,undefined,packet.source.reference_id,true));}catch(err){setMessage((err as Error).message);}}}>提交后查看自动结果</button></div>
      {predictions && <details open className="ve-reference-comparison"><summary>自动结果与已提交参考对照</summary><div className="ve-diff"><pre>{JSON.stringify(packet.annotation,null,2)}</pre><pre>{JSON.stringify(predictions.predictions,null,2)}</pre></div><p>查看后追加的修订不会重新成为首次盲标参考。</p></details>}
    </>}
    {message && <p className="ve-message" role="status">{message}</p>}
  </section>;
}
