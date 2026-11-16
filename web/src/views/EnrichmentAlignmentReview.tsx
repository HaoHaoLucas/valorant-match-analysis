import {useEffect,useState} from 'react';
import type {EnrichmentPayload,Evidence} from '../lib/enrichment';
import {EvidencePlayer} from './EnrichmentReviewQueue';

export function EnrichmentAlignmentReview({data,onData}:{data:EnrichmentPayload;onData:(data:EnrichmentPayload)=>void}) {
  const [segments,setSegments]=useState(()=>structuredClone(data.alignment || []));
  const [index,setIndex]=useState(0),[note,setNote]=useState(''),[message,setMessage]=useState(''),[busy,setBusy]=useState(false);
  const first=data.utility_instances.flatMap(u=>u.evidence)[0];
  const [evidence,setEvidence]=useState<Evidence|null>(first || null);
  useEffect(()=>{setSegments(structuredClone(data.alignment || []));setIndex(0);setNote('');},[data.generation]);
  const selected=segments[index];
  const change=(key:string,value:number|string)=>setSegments(rows=>rows.map((s,i)=>i===index?{...s,[key]:value}:s));
  const save=async()=>{
    if(!evidence)return;setBusy(true);setMessage('');
    try {
      const res=await fetch(`/api/maps/${data.map_id}/rounds/${data.round_num}/enrichment/corrections`,{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({operation:'review_alignment',generation:data.generation,
          expected_revision:data.revision,alignment:segments,evidence:[evidence],note})});
      const payload=await res.json();if(!res.ok)throw Error(typeof payload.detail==='string'?payload.detail:'时间映射校验失败');
      onData(payload);setMessage('对齐修正已记录。重新处理本回合后，自动观测将按源 PTS 更新；人工修正保留并提示复核。');
    }catch(err){setMessage((err as Error).message);}finally{setBusy(false);}
  };
  return <details className="ve-alignment-review"><summary>核对分段时间映射</summary>
    <p>使用行动开始、计时器变化及独立事件核对源视频时间。击杀 HUD 含显示延迟。这里保存映射修正，不自动声称已达到 0.1 秒精度。</p>
    {evidence && <EvidencePlayer evidence={evidence} onFrame={ev=>setEvidence(old=>old && old.video_ms===ev.video_ms?old:ev)}/>}
    <div className="ve-editor"><label>视频片段<select aria-label="时间映射片段" value={index} onChange={e=>{const i=Number(e.target.value);setIndex(i);if(first)setEvidence({...first,video_ms:segments[i].video_start_ms});}}>{segments.map((s,i)=><option key={i} value={i}>{i+1} · {(s.video_start_ms/1000).toFixed(3)}–{(s.video_end_ms/1000).toFixed(3)} s</option>)}</select></label>
      {selected && <><label>片段类型<select value={selected.kind} onChange={e=>change('kind',e.target.value)}><option value="live">直播</option><option value="pause">暂停</option><option value="replay">插播／重播</option><option value="missing">不可读</option></select></label>
        {([['video_start_ms','视频起点'],['video_end_ms','视频终点'],['action_start_ms','行动起点'],['action_end_ms','行动终点']] as const).map(([key,label])=><label key={key}>{label}（秒）<input type="number" step=".001" value={selected[key]/1000} onChange={e=>change(key,Number(e.target.value)*1000)}/></label>)}
        <label>对齐误差上限（ms）<input type="number" min="0" value={selected.error_ms} onChange={e=>change('error_ms',Number(e.target.value))}/></label></>}
      <label className="ve-wide">独立锚点与误差依据<textarea value={note} onChange={e=>setNote(e.target.value)} placeholder="记录实际核对的事件、视频帧和 RIB 行动时间"/></label>
    </div><div className="ve-actions"><button disabled={!evidence || !note.trim() || busy} onClick={save}>保存分段对齐修正</button><button onClick={()=>{setSegments(structuredClone(data.alignment || []));setNote('');}}>撤销未保存映射</button></div>
    {message && <p role="status">{message}</p>}
  </details>;
}
