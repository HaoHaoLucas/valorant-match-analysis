import {useEffect,useRef,useState} from 'react';
import {boundaryText,getReviewQueue,reviewHref,type BoundaryWindow,type Evidence,type ReviewQueueItem,type ReviewQueuePage} from '../lib/enrichment';

export function EvidencePlayer({evidence,window,onFrame}:{evidence:Evidence;window?:BoundaryWindow;onFrame?:(evidence:Evidence)=>void}) {
  const video=useRef<HTMLVideoElement>(null);
  const [at,setAt]=useState(evidence.video_ms);
  const seek=(ms:number)=>{
    const el=video.current;if(!el)return;
    el.pause();el.currentTime=Math.max(0,ms/1000);setAt(ms);onFrame?.({...evidence,video_ms:ms});
  };
  useEffect(()=>{seek(evidence.video_ms);},[evidence.asset_id,evidence.video_ms]);
  return <div className="ve-video-player">
    <video ref={video} controls preload="metadata" src={`/api/enrichment/assets/${evidence.asset_id}`}
      onLoadedMetadata={()=>seek(evidence.video_ms)} onTimeUpdate={()=>{
        const el=video.current;if(!el)return;setAt(el.currentTime*1000);
        if(window?.latest_ms!=null && el.currentTime*1000>window.latest_ms) el.pause();
      }} onSeeked={()=>{if(video.current){const ms=video.current.currentTime*1000;setAt(ms);onFrame?.({...evidence,video_ms:ms});}}}/>
    <div className="ve-actions"><button aria-label="上一原生帧" onClick={()=>seek(at-Math.max(.001,evidence.frame_ms))}>← 上一帧</button><button aria-label="下一原生帧" onClick={()=>seek(at+Math.max(.001,evidence.frame_ms))}>下一帧 →</button>
      <button onClick={()=>seek(window?.earliest_ms ?? evidence.video_ms)}>片段起点</button><output>源 PTS {(at/1000).toFixed(3)} s</output></div>
    <small>按素材帧间隔 {evidence.frame_ms.toFixed(3)} ms 步进。{window && `片段 ${boundaryText(window)}`}</small>
  </div>;
}

const kindText:Record<string,string>={alignment:'时间对齐',alignment_conflict:'对齐变更影响修正',stale_result:'上游结果已变化',attribution:'归属冲突',lifecycle:'生效边界',smoke_retrieval:'烟位补查'};
export function EnrichmentReviewQueue({mapId,roundNum,revision,onSelect}:{mapId:string;roundNum:number;revision:number;onSelect:(item:ReviewQueueItem)=>void}) {
  const [scope,setScope]=useState<'map'|'all'>('map');
  const [offset,setOffset]=useState(0),[page,setPage]=useState<ReviewQueuePage|null>(null),[error,setError]=useState('');
  const [selected,setSelected]=useState<ReviewQueueItem|null>(null),[reload,setReload]=useState(0);
  useEffect(()=>{setOffset(0);setSelected(null);},[mapId,scope]);
  useEffect(()=>{
    const controller=new AbortController();setError('');setPage(null);
    getReviewQueue(scope==='map'?mapId:'',offset,controller.signal).then(setPage).catch(err=>{if(!controller.signal.aborted)setError(err.message);});
    return()=>controller.abort();
  },[mapId,scope,offset,revision,reload]);
  return <section className="ve-queue" aria-label="烟墙疑难复核队列">
    <header><div><h3>疑难复核队列</h3><p>每批 10 项，先处理时间对齐，再处理归属与生效边界。</p></div><div className="ve-actions"><select aria-label="复核队列范围" value={scope} onChange={e=>setScope(e.target.value as 'map'|'all')}><option value="map">当前地图</option><option value="all">全部地图</option></select><button onClick={()=>setReload(v=>v+1)}>刷新队列</button></div></header>
    {error && <p role="alert">{error}；仍可在回放中直接复核。</p>}
    {!error && !page && <p>正在读取轻量索引…</p>}
    {page && <>
      <p>已索引 {page.indexed_rounds} 回合 · 待处理 {page.total} 项{page.index_status==='not_built'?' · 索引尚未生成':''}{page.errors?.length ? ' · 部分索引不可用' : ''}</p>
      <ol className="ve-queue-list">{page.items.map(item=><li key={item.id} className={selected?.id===item.id?'is-selected':''}><button onClick={()=>{setSelected(item);if(item.map_id===mapId && item.round_num===roundNum)onSelect(item);}}><strong>{kindText[item.kind] || item.kind}</strong><span>{item.map_id} · 第 {item.round_num} 回合{item.action_ms!=null ? ` · ${(item.action_ms/1000).toFixed(3)} s` : ''}</span><small>{item.reason}</small></button>{(item.map_id!==mapId || item.round_num!==roundNum) && <a href={reviewHref(item)}>进入此回合 ↗</a>}</li>)}</ol>
      {!page.items.length && <p>{page.indexed_rounds ? '当前没有待处理项。' : '等待处理管线生成复核索引。'}</p>}
      <div className="ve-actions"><button disabled={!offset} onClick={()=>setOffset(Math.max(0,offset-10))}>上一批</button><span>{page.total?offset+1:0}–{Math.min(offset+10,page.total)} / {page.total}</span><button disabled={offset+10>=page.total} onClick={()=>setOffset(offset+10)}>下一批</button></div>
    </>}
    {selected && <div className="ve-queue-detail"><h3>{kindText[selected.kind] || selected.kind} · 第 {selected.round_num} 回合</h3><p>{selected.reason}</p>
      {selected.evidence[0] ? <EvidencePlayer evidence={selected.evidence[0]} window={{earliest_ms:Math.max(0,selected.evidence[0].video_ms-3000),latest_ms:selected.evidence[0].video_ms+5000}}/> : <p>该问题尚无独立视频锚点，需在原回合核对；不自动确认。</p>}
      {!!selected.candidates.length && <ul>{selected.candidates.map(c=><li key={c.cast_id}>{c.player_id} · {c.ability_id} · {c.retained===false?'已排除':'保留候选'}<small>{c.rejection_reason || c.reason}</small></li>)}</ul>}
      {selected.position_id && <a href={reviewHref(selected)}>打开独立烟位复核</a>}
      {selected.utility_id && selected.map_id===mapId && selected.round_num===roundNum && <button onClick={()=>onSelect(selected)}>打开几何、候选和边界编辑</button>}
    </div>}
  </section>;
}
