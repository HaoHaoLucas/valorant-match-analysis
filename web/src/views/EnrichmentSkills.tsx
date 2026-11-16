import {useEffect, useRef, useState} from 'react';
import {TacticalMap, ribToPlot} from '../components/TacticalMap';
import {
  abilityEvidence, abilityHref, abilitySpatialState, abilitySpatialText, actionAtEvidence, attributionText, boundaryText,
  evidenceAtAction, filterAbilityObservations, visualSpatialSamples, visiblePositions,
  type AbilityObservation, type AbilityVisualSpatial, type EnrichmentPayload, type Evidence,
} from '../lib/enrichment';
import {agentName} from '../lib/display';

const familyText: Record<AbilityObservation['family'], string> = {point:'点位技能', projectile:'投射技能', directional:'方向技能', movement:'移动技能', self:'自身技能', trap:'陷阱', ultimate:'大招', unknown:'类型未知'};
const kindText: Record<AbilityVisualSpatial['kind'], string> = {point:'视觉位置', path:'视觉路径采样', direction:'视觉方向'};
const pageSize = 12;
const seconds = (ms: number | null | undefined) => ms == null ? '未知' : `${(ms / 1000).toFixed(3)} s`;
const percentPoint = ([x,y]: [number,number]) => `(${x.toFixed(2)}%, ${y.toFixed(2)}%)`;

/** An arrow of fixed display length communicates direction, never travel distance. */
function directionTip(point: [number,number], vector: {dx:number;dy:number}, length=10): [number,number] {
  const norm=Math.hypot(vector.dx,vector.dy);
  if(!Number.isFinite(norm) || norm===0)return point;
  const dx=vector.dx/norm,dy=vector.dy/norm;
  const edge=[length];
  if(dx>0)edge.push((100-point[0])/dx);else if(dx<0)edge.push(-point[0]/dx);
  if(dy>0)edge.push((100-point[1])/dy);else if(dy<0)edge.push(-point[1]/dy);
  const distance=Math.max(0,Math.min(...edge));
  return [point[0]+dx*distance,point[1]+dy*distance];
}

export function EnrichmentSkills({data,time,onTime}:{data:EnrichmentPayload;time:number;onTime:(seconds:number)=>void}) {
  const [player,setPlayer]=useState(''),[family,setFamily]=useState(''),[spatialFilter,setSpatialFilter]=useState('');
  const [unique,setUnique]=useState(true),[page,setPage]=useState(0);
  const [selectedId,setSelectedId]=useState<string|null>(()=>new URLSearchParams(location.search).get('skill'));
  const [spatialId,setSpatialId]=useState<string|null>(null),[evidence,setEvidence]=useState<Evidence|null>(null);
  const [videoAt,setVideoAt]=useState<number|null>(null),[videoError,setVideoError]=useState('');
  const video=useRef<HTMLVideoElement>(null);
  const observations=data.ability_observations || [];
  const selected=observations.find(o=>o.id===selectedId || o.cast_id===selectedId);
  const spatial=selected?.visual_spatial?.find(s=>s.id===spatialId) || selected?.visual_spatial?.[0];
  const samples=spatial ? visualSpatialSamples(spatial) : [];
  const filtered=filterAbilityObservations(observations,{player,family,spatial:spatialFilter,unique});
  const pageCount=Math.max(1,Math.ceil(filtered.length/pageSize));
  const currentPage=Math.min(page,pageCount-1);
  const rows=filtered.slice(currentPage*pageSize,(currentPage+1)*pageSize);

  useEffect(()=>{setPage(0);},[player,family,spatialFilter,unique]);
  useEffect(()=>{
    if(selected){setEvidence(abilityEvidence(selected) || null);setVideoError('');}
  },[selected?.id,data.generation]);
  useEffect(()=>{
    if(evidence && video.current){video.current.pause();video.current.currentTime=evidence.video_ms/1000;setVideoAt(evidence.video_ms);}
  },[evidence]);
  useEffect(()=>{
    const el=video.current;
    if(!el || !el.paused || !evidence)return;
    const next=evidenceAtAction(data,time*1000,evidence);
    if(next && Math.abs(el.currentTime*1000-next.video_ms)>50){el.currentTime=next.video_ms/1000;setVideoAt(next.video_ms);}
  },[time,data.alignment,data.source.asset_id]);

  function seek(next:Evidence) {
    setEvidence(next);setVideoAt(next.video_ms);setVideoError('');
    const action=actionAtEvidence(data,next);
    if(action!=null)onTime(action/1000);
  }
  function open(observation:AbilityObservation) {
    setSelectedId(observation.id);setSpatialId(null);setVideoError('');
    const next=abilityEvidence(observation);
    if(next){seek(next);if(actionAtEvidence(data,next)==null)onTime(observation.cast_action_ms/1000);}
    else{setEvidence(null);onTime(observation.cast_action_ms/1000);}
  }
  function step(direction:number) {
    if(evidence && video.current)seek({...evidence,video_ms:Math.max(0,video.current.currentTime*1000+direction*Math.max(.001,evidence.frame_ms))});
  }
  const owner=selected && data.players.find(p=>p.player_id===selected.player_id);
  const point=selected?.cast_pos_rib;
  const origin=point ? ribToPlot(point.x,point.y,data.geometry.bounds.min,data.geometry.bounds.max,data.geometry.map_name) : null;
  const vector=selected?.direction_rib;
  const ribFacing=origin && vector && point ? ribToPlot(point.x+vector.dx*100,point.y+vector.dy*100,data.geometry.bounds.min,data.geometry.bounds.max,data.geometry.map_name) : null;
  const facingTip=origin && ribFacing ? directionTip(origin,{dx:ribFacing[0]-origin[0],dy:ribFacing[1]-origin[1]}) : null;
  const dots=visiblePositions(data,time*1000).map(p=>({x:p.x,y:p.y,name:data.players.find(x=>x.player_id===p.player_id)?.name}));
  const linked=spatial && ['inferred','reviewed'].includes(spatial.association.status);
  const evidenceRows=selected ? [...(spatial?.evidence || []),...selected.evidence].filter((ev,index,all)=>all.findIndex(v=>v.asset_id===ev.asset_id && v.video_ms===ev.video_ms)===index) : [];
  const markerId=`skill-direction-${data.map_id}-${data.round_num}`;

  return <section className="ve-ability-observations" aria-label="其他技能释放对齐">
    <header><div><h3>其他技能释放对齐</h3><p>{observations.length} 条 RIB 技能记录。视觉位置与路径单独显示，施放源点和快照方向保留各自来源。</p></div></header>
    <div className="ve-ability-filters">
      <label>选手<select aria-label="技能选手筛选" value={player} onChange={e=>setPlayer(e.target.value)}><option value="">全部选手</option>{data.players.map(p=><option key={p.player_id} value={p.player_id}>{p.name} · {agentName(p.agent)}</option>)}</select></label>
      <label>技能类型<select aria-label="技能类型筛选" value={family} onChange={e=>setFamily(e.target.value)}><option value="">全部类型</option>{Object.entries(familyText).map(([key,label])=><option value={key} key={key}>{label}</option>)}</select></label>
      <label>空间结果<select aria-label="技能空间结果筛选" value={spatialFilter} onChange={e=>setSpatialFilter(e.target.value)}><option value="">全部结果</option>{Object.entries(abilitySpatialText).map(([key,label])=><option value={key} key={key}>{label}</option>)}</select></label>
      <label className="ve-ability-group"><input type="checkbox" checked={unique} onChange={e=>setUnique(e.target.checked)}/> 按重复事件组折叠</label>
    </div>
    <div className="ve-ability-list" aria-label="技能事件列表">{rows.map(obs=>{
      const player=data.players.find(p=>p.player_id===obs.player_id),state=abilitySpatialState(obs);
      return <button className={`ve-ability-item${Math.abs(obs.cast_action_ms-time*1000)<700?' is-current':''}`} key={obs.id} aria-pressed={selected?.id===obs.id} onClick={()=>open(obs)}>
        <span><strong>{player?.name || obs.player_id} · {agentName(obs.agent || player?.agent || '')}</strong><span>{obs.ability_id}</span></span>
        <span className="ve-ability-result"><span>{seconds(obs.cast_action_ms)}</span><span>{abilitySpatialText[state]}</span><small>{obs.event_role==='movement_sample'?'持续状态记录':obs.event_role==='repeat_observation'?'重复事件':'施放事件'}{unique && obs.source_event_ids.length>1?` · ${obs.source_event_ids.length} 条原始记录`:''}</small></span>
      </button>;
    })}</div>
    {!rows.length && <p role="status">没有符合筛选条件的技能记录。</p>}
    <div className="ve-actions ve-ability-pages"><button disabled={!currentPage} onClick={()=>setPage(currentPage-1)}>上一页技能</button><span>{filtered.length?currentPage*pageSize+1:0}–{Math.min((currentPage+1)*pageSize,filtered.length)} / {filtered.length}{unique?' 组':' 条'}</span><button disabled={currentPage+1>=pageCount} onClick={()=>setPage(currentPage+1)}>下一页技能</button></div>
    {selected && <div className="ve-detail ve-ability-detail" aria-label="技能空间证据详情">
      <header><div><h3>{owner?.name || selected.player_id} · {agentName(selected.agent || owner?.agent || '')} · {selected.ability_id}</h3><p>{familyText[selected.family]} · {abilitySpatialText[abilitySpatialState(selected)]}</p></div><button onClick={()=>{setSelectedId(null);setEvidence(null);}}>关闭技能详情</button></header>
      <div className="ve-ability-facts"><p>RIB 施放时间<strong>{seconds(selected.cast_action_ms)}</strong></p><p>原视频时间窗<strong>{selected.cast_video_window_ms?boundaryText(selected.cast_video_window_ms):seconds(selected.cast_video_ms)}</strong></p><p>视频对齐误差<strong>{selected.alignment_error_ms==null?'未知':`± ${selected.alignment_error_ms.toFixed(1)} ms`}</strong></p></div>
      <div className="ve-actions ve-spatial-tabs">{(selected.visual_spatial || []).map((row,i)=><button key={row.id} aria-pressed={row.id===spatial?.id} onClick={()=>{setSpatialId(row.id);const ev=abilityEvidence(selected,row);if(ev)seek(ev);}}>{kindText[row.kind]} {i+1} · {attributionText[row.association.status]}</button>)}</div>
      <div className="ve-ability-spatial">
        <div><div className="ve-map">
          <TacticalMap geometry={data.geometry} points={dots} compact showSites={false}/>
          <svg className="ve-overlay ve-ability-overlay" viewBox="0 0 100 100" aria-label="技能空间证据地图">
            <defs><marker id={markerId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke"/></marker></defs>
            {origin && <g className="ve-ability-source"><title>RIB 施放源点</title><path d={`M ${origin[0]-1.2} ${origin[1]} h 2.4 M ${origin[0]} ${origin[1]-1.2} v 2.4`}/></g>}
            {origin && facingTip && <line className="ve-ability-facing" x1={origin[0]} y1={origin[1]} x2={facingTip[0]} y2={facingTip[1]} markerEnd={`url(#${markerId})`}><title>附近快照推断方向，箭头长度无距离含义</title></line>}
            {spatial && <g className={`ve-ability-visual${linked?'':' is-ambiguous'}${spatial.quality.status==='confirmed'?' is-confirmed':''}`}>
              {spatial.kind==='path' && samples.length>1 && <polyline points={samples.map(s=>s.point.join(',')).join(' ')}><title>连接视频中的采样位置；采样间的连续路径未确认</title></polyline>}
              {spatial.kind==='direction' && spatial.direction && samples[0] && <line x1={samples[0].point[0]} y1={samples[0].point[1]} x2={directionTip(samples[0].point,spatial.direction)[0]} y2={directionTip(samples[0].point,spatial.direction)[1]} markerEnd={`url(#${markerId})`}/>}
              {samples.map((sample,i)=><circle key={`${sample.video_ms}-${i}`} cx={sample.point[0]} cy={sample.point[1]} r={Math.abs(sample.video_ms-(videoAt ?? -Infinity))<100?1.1:.7} role="button" tabIndex={0} aria-label={`空间采样 ${i+1}，视频 ${seconds(sample.video_ms)}`} onClick={()=>spatial.evidence[0] && seek({...spatial.evidence[0],video_ms:sample.video_ms})} onKeyDown={e=>{if((e.key==='Enter' || e.key===' ') && spatial.evidence[0]){e.preventDefault();seek({...spatial.evidence[0],video_ms:sample.video_ms});}}}><title>{percentPoint(sample.point)} · 源 PTS {seconds(sample.video_ms)}</title></circle>)}
            </g>}
          </svg>
        </div><p className="ve-legend"><span>十字：RIB 施放源点</span><span>虚线箭头：快照推断方向</span><span>圆点：画面采样</span></p><small>本图展示所选记录的观测点，玩家站位随回合游标同步。路径连线仅连接采样点；不延续未知缺口、不代表当前生效。</small></div>
        <div className="ve-spatial-description">
          {spatial ? <><h4>{kindText[spatial.kind]} · {linked?'已有施放关联':'视觉候选，尚未确定属于此技能'}</h4><p>{attributionText[spatial.association.status]}：{spatial.association.reason}</p><p>位置来源：{spatial.quality.method==='manual'?'人工视频标注':spatial.quality.method==='observed'?'视频观测':'推算候选'} · {spatial.quality.status==='confirmed'?'研究精度达标':spatial.quality.status==='unknown'?'无法判断':'精度待验收'}</p><p>空间误差：{spatial.quality.spatial_error_percent==null?'未测定':`${spatial.quality.spatial_error_percent}% 底图宽度`}<br/>坐标：plot_percent · {spatial.map_asset_version}</p><small>位置观测本身不自动表示落点或命中点。{spatial.kind==='path'?'路径采样也不等于完整投射过程。':''}</small>
            <details><summary>{samples.length} 个空间采样与时间误差</summary><ol className="ve-spatial-samples">{samples.map((sample,i)=><li key={i}><button onClick={()=>spatial.evidence[0] && seek({...spatial.evidence[0],video_ms:sample.video_ms})}>{percentPoint(sample.point)} · 视频 {seconds(sample.video_ms)}</button><small>回合 {seconds(sample.action_ms)} · 对齐误差 {sample.alignment_error_ms==null?'未知':`${sample.alignment_error_ms} ms`} · 观测误差 {sample.observation_error_ms==null?'未知':`${sample.observation_error_ms} ms`}</small></li>)}</ol></details>
          </> : <><h4>真实位置与路径尚无视觉证据</h4><p>当前可用的是 RIB 施放源点{vector?'及附近快照的朝向':''}。落点、命中位置和实际路径保持未知。</p></>}
          {point && <p>施放源点（RIB）：({point.x.toFixed(1)}, {point.y.toFixed(1)})</p>}
          {vector && <p>推断方向（RIB）：({vector.dx.toFixed(3)}, {vector.dy.toFixed(3)})<small>{vector.snapshot_dt_ms==null?'快照与施放的时间差未知':`快照相对施放 ${vector.snapshot_dt_ms>=0?'+':''}${vector.snapshot_dt_ms.toFixed(1)} ms`}；箭头只表示方向。</small></p>}
          <details><summary>数据来源与关联理由</summary><p>{selected.reason}</p>{spatial && <p>保留候选施放：{spatial.association.candidate_cast_ids.join('、') || '无'}</p>}<small>施放记录 {selected.cast_id} · 对齐版本 {selected.alignment_version || '未知'}</small></details>
        </div>
      </div>
      <div className="ve-ability-evidence" aria-label="技能视频证据">
        {evidence ? <><video ref={video} controls preload="metadata" src={`/api/enrichment/assets/${encodeURIComponent(evidence.asset_id)}`} onLoadedMetadata={()=>{if(video.current){video.current.currentTime=evidence.video_ms/1000;setVideoAt(evidence.video_ms);}}} onTimeUpdate={()=>{
          const el=video.current;if(!el)return;setVideoAt(el.currentTime*1000);
          if(!el.paused){const action=actionAtEvidence(data,{...evidence,video_ms:el.currentTime*1000});if(action!=null)onTime(action/1000);}
        }} onSeeked={()=>{
          const el=video.current;if(!el)return;const action=actionAtEvidence(data,{...evidence,video_ms:el.currentTime*1000});
          if(action!=null && Math.abs(action-time*1000)>.5)onTime(action/1000);
        }} onError={()=>setVideoError('该证据视频暂时无法播放；空间记录仍可查看。')}/><div className="ve-actions"><button aria-label="技能证据上一原生帧" onClick={()=>step(-1)}>← 上一帧</button><button aria-label="技能证据下一原生帧" onClick={()=>step(1)}>下一帧 →</button><output>源 PTS {seconds(videoAt ?? evidence.video_ms)}</output><button onClick={()=>{const ev=abilityEvidence(selected,spatial);if(ev)seek(ev);}}>回到证据时间</button></div><small>原生帧间隔 {evidence.frame_ms.toFixed(3)} ms。回合时间只在已标定直播段内同步。</small></> : <p>该记录没有可定位的原视频证据，未生成虚构的视频时间。</p>}
        {videoError && <p role="alert">{videoError}</p>}
        <div className="ve-actions">{evidenceRows.map((ev,i)=><button key={`${ev.asset_id}-${ev.video_ms}`} onClick={()=>seek(ev)}>视频证据 {i+1} · {seconds(ev.video_ms)}</button>)}<button onClick={()=>onTime(selected.cast_action_ms/1000)}>回合定位至 RIB 施放</button><a href={abilityHref(data.map_id,data.round_num,selected)}>此技能深链接</a></div>
      </div>
    </div>}
  </section>;
}
