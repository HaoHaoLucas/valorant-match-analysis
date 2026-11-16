import {TacticalMap} from '../components/TacticalMap';
import {boundaryText, omenFlightDetails, observedGeometryAt, visualSpatialSamples, visiblePositions,
  type EnrichmentPayload, type Evidence, type UtilityInstance} from '../lib/enrichment';

export function OmenFlightDetail({item,data,time,onEvidence}:{item:UtilityInstance;data:EnrichmentPayload;time:number;onEvidence:(ev:Evidence)=>void}) {
  const flight=omenFlightDetails(item,data);
  if(!flight)return null;
  const samples=flight.spatial ? visualSpatialSamples(flight.spatial) : [];
  const ms=time*1000;
  const current=samples.find(s=>s.action_ms!=null && s.action_ms<=ms && ms<s.action_ms+(flight.evidence?.frame_ms || 0));
  const frame=observedGeometryAt(item,ms);
  const shape=frame?.geometry;
  const points=visiblePositions(data,ms).map(p=>({x:p.x,y:p.y,name:data.players.find(v=>v.player_id===p.player_id)?.name}));
  const seek=(video_ms:number)=>{if(flight.evidence)onEvidence({...flight.evidence,video_ms});};
  return <section className="ve-omen-flight" aria-label="Omen 烟动画证据">
    <h4>Omen 移动动画与烟体</h4>
    <div className="ve-ability-spatial"><div><div className="ve-map">
      <TacticalMap geometry={data.geometry} points={points} compact showSites={false}/>
      <svg className="ve-overlay" viewBox="0 0 100 100" aria-label="Omen 烟动画路径">
        {shape?.kind==='circle' && <circle className="ve-omen-footprint" cx={shape.center![0]} cy={shape.center![1]} r={shape.radius!}><title>当前游标可见烟体，轮廓为圆形拟合，生效另行确认</title></circle>}
        <g className="ve-ability-visual">
          {samples.length>1 && <polyline points={samples.map(s=>s.point.join(',')).join(' ')}><title>所选动画的历史采样，连线不补充遮挡缺口</title></polyline>}
          {samples.map((s,i)=><circle key={s.video_ms} cx={s.point[0]} cy={s.point[1]} r={s===current?1.2:.55}
            role="button" tabIndex={0} aria-label={`烟动画采样 ${i+1}`} onClick={()=>seek(s.video_ms)}
            onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();seek(s.video_ms);}}}>
            <title>视频 {(s.video_ms/1000).toFixed(3)} s · ({s.point[0].toFixed(2)}%, {s.point[1].toFixed(2)}%)</title>
          </circle>)}
        </g>
      </svg>
    </div><small>路径为历史观测；烟体仅在当前游标有观测时显示。所有视觉坐标直接使用底图百分比。</small></div>
    <div className="ve-spatial-description">
      {flight.predictions.map(p=><div key={p.cast_id} aria-label="Omen 距离到达推算">
        {p.status==='inferred' ? <>
          <p>按距离推算飞行耗时<strong>{(p.travel_ms!/1000).toFixed(3)} s</strong></p>
          <p>预计到达（回合行动时间）<strong>{(p.predicted_action_ms!/1000).toFixed(3)} s</strong></p>
          <p>预计到达范围（源视频）<strong>{p.predicted_video_window_ms ? boundaryText(p.predicted_video_window_ms) : '未知'}</strong></p>
          <small>施放时刻＋距离÷动画实测速度。范围包含视频对齐误差与尚未标定的模型容差；不表示烟已生效。</small>
          {p.time_compatible===false && <p role="status">预计到达与动画观测不兼容，需要复核。</p>}
          {p.source_corridor_compatible===false && <p role="status">施放源点偏离动画路径，需要复核归属。</p>}
          <button disabled={p.predicted_video_ms==null || !flight.evidence} onClick={()=>seek(p.predicted_video_ms!)}>定位预计到达</button>
        </> : <p>距离到达推算未知：{p.reason}</p>}
      </div>)}
      <p>动画到达范围（源视频）<strong>{flight.arrival?boundaryText(flight.arrival):'未知'}</strong></p>
      <p>烟体首次可见范围（源视频）<strong>{flight.appearance?boundaryText(flight.appearance):'未知'}</strong></p>
      <p>{item.active_intervals.length?'生效区间见独立生效轨道':'生效未知'}</p>
      <p>动画路径 {samples.length} 个原生采样 · {flight.spatial?.quality.time_error_ms==null?'总时间误差未测定':`路径总时间误差上界 ${flight.spatial.quality.time_error_ms.toFixed(1)} ms`}</p>
      <small>到达与烟体出现分别记录。动画起点被头像遮挡时，施放源点关联属于推断；动画停止不等于开始遮挡。</small>
      {!flight.spatial && <p role="status">当前版本缺少可用路径，旧路径时间未沿用。</p>}
      <div className="ve-actions">
        <button disabled={!samples.length || !flight.evidence} onClick={()=>seek(samples[0].video_ms)}>查看移动动画</button>
        <button disabled={flight.arrival?.latest_ms==null || !flight.evidence} onClick={()=>seek(flight.arrival!.latest_ms!)}>定位动画到达</button>
        <button disabled={flight.appearance?.latest_ms==null || !flight.evidence} onClick={()=>seek(flight.appearance!.latest_ms!)}>定位烟体首次可见</button>
      </div>
    </div></div>
  </section>;
}
