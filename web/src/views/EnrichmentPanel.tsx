import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { TacticalMap } from '../components/TacticalMap';
import { useTheme } from '../lib/theme';
import {
  attributionCounts, attributionText, boundaryText, groupUtilityTracks, intervalStateAt, lifecycleText, observedGeometryAt, qualityTier,
  geometryAt, methodText, statusText, ultAt, utilityTiming, visiblePositions, smokeTimingDisplay,
  type Collection, type EnrichmentPayload, type EnrichmentRecord, type Evidence,
  type Shape, type UtilityInstance,
} from '../lib/enrichment';
import { agentName } from '../lib/display';
import { EnrichmentSkills } from './EnrichmentSkills';
import { OmenFlightDetail } from './OmenFlightDetail';
import { SmokeTimingSummary, SmokeTimingDetail } from './SmokeTiming';
import { SmokePositions } from './SmokePositions';
import { OmenSmokes, OmenSmokeLayer } from './OmenSmokes';
import { OmenLocations } from './OmenLocations';
import { SmokeLocations } from './SmokeLocations';
import './EnrichmentPanel.css';

const EnrichmentReview = lazy(() => import('./EnrichmentReview'));
const EnrichmentReviewQueue = lazy(() => import('./EnrichmentReviewQueue').then(module => ({ default: module.EnrichmentReviewQueue })));
const EnrichmentReferences = lazy(() => import('./EnrichmentReferences').then(module => ({ default: module.EnrichmentReferences })));
const EnrichmentAlignmentReview = lazy(() => import('./EnrichmentAlignmentReview').then(module => ({ default: module.EnrichmentAlignmentReview })));

type Props = { data: EnrichmentPayload | null; error: string; loading: boolean; time: number; onTime: (s: number) => void; onData: (data: EnrichmentPayload) => void; onRetry: () => void; onOmenSelect: (id: string) => void; onLocationSelect: (id: string) => void; onSmokeSelect:(id:string|null,cast:string|null)=>void };
function ShapeView({ shape }: { shape: Shape }) {
  return shape.kind === 'circle' ? <circle cx={shape.center![0]} cy={shape.center![1]} r={shape.radius!}/>
    : shape.kind === 'polygon' ? <polygon points={shape.points.map(p => p.join(',')).join(' ')}/>
      : <polyline points={shape.points.map(p => p.join(',')).join(' ')}/>;
}

export function EnrichmentPanel({ data, error, loading, time, onTime, onData, onRetry, onOmenSelect, onLocationSelect, onSmokeSelect }: Props) {
  const { resolved } = useTheme();
  const [teamColors, setTeamColors] = useState({ atk: '#d39155', def: '#65b7b0' });
  useEffect(() => { const styles=getComputedStyle(document.documentElement); setTeamColors({atk:styles.getPropertyValue('--atk').trim() || '#d39155',def:styles.getPropertyValue('--def').trim() || '#65b7b0'}); }, [resolved]);
  const [selected, setSelected] = useState<{ collection: Collection; id: string } | null>(null);
  const [reviewOpen, setReviewOpen] = useState(()=>new URLSearchParams(location.search).get('enrichment_review')==='1');
  const [reviewLoaded, setReviewLoaded] = useState(false);
  const [referenceMode, setReferenceMode] = useState(()=>new URLSearchParams(location.search).get('enrichment_reference')==='1');
  const [showPossible, setShowPossible] = useState(true);
  const [showOmen, setShowOmen] = useState(true);
  const [showLowOmen, setShowLowOmen] = useState(true);
  const [previewOmen, setPreviewOmen] = useState(false);
  const [selectedOmen, setSelectedOmen] = useState<string|null>(null);
  const [ownershipView, setOwnershipView] = useState(true);
  const [ownerFilter, setOwnerFilter] = useState('');
  const [agentFilter, setAgentFilter] = useState('');
  const [attributionFilter, setAttributionFilter] = useState('resolved');
  const [message, setMessage] = useState('');
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const identity = data ? `${data.map_id}:${data.round_num}` : '';
  useEffect(()=>{setSelectedOmen(new URLSearchParams(location.search).get('omen_smoke'));setPreviewOmen(false);},[identity]);
  useEffect(() => { setSelected(null); setReviewOpen(new URLSearchParams(location.search).get('enrichment_review')==='1'); setReviewLoaded(false); setEvidence(null); setMessage(''); }, [identity]);
  useEffect(()=>{
    const id=new URLSearchParams(location.search).get('utility');
    const item=data?.utility_instances.find(u=>u.id===id || u.legacy_ids?.includes(id || ''));
    if(item){setSelected({collection:'utility_instances',id:item.id});setEvidence(item.evidence[0]);}
  },[identity,data?.generation]);
  useEffect(() => {setOwnerFilter('');setAgentFilter('');setAttributionFilter('resolved');}, [identity]);
  useEffect(() => {
    if (video.current && evidence) video.current.currentTime = evidence.video_ms / 1000;
  }, [evidence]);
  useEffect(() => {
    const segment = data?.alignment?.find(s => s.kind === 'live' && s.action_start_ms <= time*1000 && time*1000 < s.action_end_ms);
    if (video.current?.paused && segment && evidence?.asset_id === data?.source.asset_id) {
      const seconds = (segment.video_start_ms + (time*1000-segment.action_start_ms)/(segment.action_end_ms-segment.action_start_ms)*(segment.video_end_ms-segment.video_start_ms))/1000;
      if (Math.abs(video.current.currentTime-seconds)>.05) video.current.currentTime=seconds;
    }
  }, [data, time, evidence]);

  if (error) return <section className="ve-panel"><h2>二维站位与视频证据</h2><p role="alert">{error}</p><button onClick={onRetry}>重新加载补充数据</button></section>;
  if (!data) return <section className="ve-panel"><h2>二维站位与视频证据</h2><p>{loading ? '正在读取回合数据…' : '选择地图与回合后查看。'}</p></section>;
  if (referenceMode) return <Suspense fallback={<section className="ve-panel"><p role="status">正在加载参考标注…</p></section>}><EnrichmentReferences mapId={data.map_id} roundNum={data.round_num} geometry={data.geometry} onExit={()=>setReferenceMode(false)}/></Suspense>;
  const ms = time * 1000;
  const acceptedOmen = data.omen_smokes?.selection_mode==='cast_anchored_accepted';
  const comparedOmen = acceptedOmen ? data.omen_smokes_legacy : data.omen_smokes_candidate;
  const omenData = previewOmen && comparedOmen ? {...data, omen_smokes:comparedOmen} : data;
  const trackStart = Math.min(0, ...(data.alignment || []).filter(s => s.kind === 'live').map(s => s.action_start_ms));
  const trackSpan = Math.max(1, data.action_end_ms-trackStart);
  const trackX = (at: number) => (at-trackStart)/trackSpan;
  const hasEnrichment = data.status === 'available';
  const hasUtility = hasEnrichment && data.utility_instances.length > 0;
  const hasUltimate = hasEnrichment && data.ultimate_timeline.length > 0;
  const hasAbilityObservations = hasEnrichment && (data.ability_observations || []).length > 0;
  const record = selected ? data[selected.collection].find(r => r.id === selected.id) : undefined;
  const draft = record;
  const utility = record && 'category' in record ? record : null;
  const timing = utility ? utilityTiming(utility, data.casts || []) : null;
  const ownershipCounts = attributionCounts(data.utility_instances);
  const confirmedUtilityCount = new Set(data.utility_instances.filter(item=>item.geometry_frames.length && item.quality.status==='confirmed').map(item=>item.attribution?.group_id || item.id)).size;
  const countGroups = (predicate:(item:UtilityInstance)=>boolean) => new Set(data.utility_instances.filter(item=>item.geometry_frames.length && predicate(item)).map(item=>item.attribution?.group_id || item.id)).size;
  const sourceActivityCount = countGroups(item=>!!item.source_active_spans?.length);
  const actionActivityCount = countGroups(item=>!!item.active_intervals.length);
  const ownershipVisible = (item: typeof data.utility_instances[number]) => {
    const player = data.players.find(p => p.player_id === item.player_id);
    const state = item.attribution?.status || 'unknown';
    return (!ownerFilter || item.player_id === ownerFilter) && (!agentFilter || player?.agent === agentFilter)
      && (attributionFilter === 'all' || (attributionFilter === 'resolved' ? ['inferred','reviewed'].includes(state) : state === attributionFilter));
  };
  const displayUtilities = data.utility_instances.map(item=>smokeTimingDisplay(item,data));
  const trackGroups = groupUtilityTracks(displayUtilities.filter(item => ownershipVisible(item)
    && (item.active_intervals.length || (showPossible && item.possible_active_intervals?.length) || (ownershipView && item.geometry_frames.length))),ms);
  const dots = visiblePositions(data, ms).map(p => {
    const player = data.players.find(r => r.player_id === p.player_id);
    return { x: p.x, y: p.y, name: player?.name, fill: player?.team === data.attacker_team ? teamColors.atk : teamColors.def };
  });
  const overlays = displayUtilities.flatMap(item => {
    const changed = item;
    if (!ownershipVisible(changed) && selected?.id !== changed.id) return [];
    const state=intervalStateAt(changed,ms);
    const frame = ownershipView || (showPossible && state==='possible') ? observedGeometryAt(changed, ms) : geometryAt(changed, ms);
    return frame ? [{ item: changed, frame, state }] : [];
  });
  const openRecord = (collection: Collection, item: EnrichmentRecord, targetMs = ms) => {
    setSelected({ collection, id: item.id }); setMessage('');
    const frames = 'geometry_frames' in item ? item.geometry_frames : [];
    const index = Math.max(0, frames.findIndex(f => f.action_ms <= targetMs && targetMs < f.valid_until_ms));
    setEvidence(frames[index]?.evidence ?? item.evidence[0]);
    if (frames.length && !(frames[index].action_ms <= targetMs && targetMs < frames[index].valid_until_ms)) onTime(frames[index].action_ms / 1000);
  };
  const showEvidence = (ev: Evidence) => {
    setEvidence(ev);
    const segment = data.alignment?.find(s => s.kind === 'live' && s.video_start_ms <= ev.video_ms && ev.video_ms < s.video_end_ms);
    if (segment && ev.asset_id === data.source.asset_id) onTime((segment.action_start_ms + (ev.video_ms-segment.video_start_ms)/(segment.video_end_ms-segment.video_start_ms)*(segment.action_end_ms-segment.action_start_ms))/1000);
  };
  const selectOmen = (id: string) => {
    setSelectedOmen(id);
    onOmenSelect(id);
  };
  const stepFrame=(direction:number)=>{
    if(!video.current || !evidence)return;
    video.current.pause();
    showEvidence({...evidence,video_ms:Math.max(0,video.current.currentTime*1000+direction*Math.max(.001,evidence.frame_ms))});
  };
  return <section className="ve-panel" aria-label="技能与大招补充数据">
    <header><div><h2>二维站位与视频证据</h2><p>{hasEnrichment ? '选择选手或烟墙记录查看来源视频，与上方回合时间同步。' : '本回合暂无视频补充数据，仍可查看回放中的选手站位。'}</p></div></header>
    <p className="ve-data-note">站位来自 rib.gg 二维回放，约每秒采样，不包含高度。{hasEnrichment && '烟墙位置与大招观测来自视频补充，施放、画面可见和开始遮挡分别记录。'}</p>
    <SmokeLocations key={`smokes-${identity}`} data={data} onData={onData} onTime={onTime} onSelect={onSmokeSelect}/>
    <OmenLocations key={`locations-${identity}`} data={data} time={time} onTime={onTime} onSelect={onLocationSelect}/>
    <details open={!!selectedOmen}><summary>逐施放计时与旧版对照</summary>
    <SmokeTimingSummary data={data} onEvidence={showEvidence} onOpen={u=>openRecord('utility_instances',u)}/>
    {data.omen_smokes_candidate?.track_artifact_status==='available'&&<label className="ve-actions"><input type="checkbox" checked={previewOmen} onChange={e=>setPreviewOmen(e.target.checked)}/>{acceptedOmen?'查看旧版对照结果':'预览原生追踪对照结果（不替换默认）'}</label>}
    <OmenSmokes key={`omen-${identity}`} data={omenData} time={time} onTime={onTime} selected={selectedOmen}
      onSelect={selectOmen}
      show={showOmen} showLow={showLowOmen} onShow={setShowOmen} onShowLow={setShowLowOmen}/>
    </details>
    <SmokePositions key={identity} data={data} onData={onData} onTime={onTime}/>
    {hasUtility && <div className="ve-actions ve-ownership-filters">
      <label>地图图层<select aria-label="技能地图图层" value={ownershipView ? 'ownership' : 'activation'} onChange={e=>setOwnershipView(e.target.value==='ownership')}><option value="ownership">归属位置（生效另行确认）</option><option value="activation">技能生效</option></select></label>
      {!ownershipView && <label><span><input type="checkbox" checked={showPossible} onChange={e=>setShowPossible(e.target.checked)}/> 显示可能生效范围</span></label>}
      <label>选手筛选<select aria-label="归属选手筛选" value={ownerFilter} onChange={e=>setOwnerFilter(e.target.value)}><option value="">全部选手</option>{data.players.map(p=><option key={p.player_id} value={p.player_id}>{p.name} · {agentName(p.agent)}</option>)}</select></label>
      <label>特工筛选<select aria-label="归属特工筛选" value={agentFilter} onChange={e=>setAgentFilter(e.target.value)}><option value="">全部特工</option>{[...new Set(data.players.map(p=>p.agent))].map(agent=><option key={agent} value={agent}>{agentName(agent)}</option>)}</select></label>
      <label>归属状态<select aria-label="归属状态筛选" value={attributionFilter} onChange={e=>setAttributionFilter(e.target.value)}><option value="resolved">已有归属</option><option value="all">全部候选及施放线索</option>{Object.entries(attributionText).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></label>
      <p>视觉实例：自动归属 {ownershipCounts.inferred} · 归属已复核 {ownershipCounts.reviewed} · 歧义 {ownershipCounts.ambiguous} · 未归属 {ownershipCounts.unknown}。完整技能已确认 {confirmedUtilityCount}。已按实例分组，施放线索不计入。{ownershipView && ' 当前图层表示观测位置，不代表正在遮挡。'}</p>
      <p aria-label="生效片段覆盖">原视频生效片段已复核 {sourceActivityCount} 个实例 · 计入对齐误差后有保守行动区间 {actionActivityCount} 个。片段不等于完整生命周期，研究精度另行验收。</p>
    </div>}
    <div className="ve-layout"><div><div className="ve-map">
      <TacticalMap geometry={data.geometry} points={dots} compact showSites={false}/>
      {showOmen&&<OmenSmokeLayer data={omenData} time={time} showLow={showLowOmen} onSelect={id=>{selectOmen(id);document.querySelector('.ve-omen-smokes')?.scrollIntoView({block:'start'});}}/>}
      {hasUtility && <svg className="ve-overlay" viewBox="0 0 100 100" aria-label="烟墙观测位置">
        {overlays.map(({ item, frame, state }) => <g key={item.id} role="button" tabIndex={0} aria-label={`${item.ability_id || '技能观测'}，查看证据`} className={`ve-shape ve-${item.category} ve-${frame.quality.status}${!ownershipView && state==='possible'?' ve-possible-shape':''}${selected?.id === item.id ? ' is-selected' : ''}`}
          onClick={() => openRecord('utility_instances', item)}
          onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); openRecord('utility_instances', item); } }}>
          <title>{item.ability_id || '待归属技能'} · {statusText[frame.quality.status]}</title><ShapeView shape={frame.geometry}/>
        </g>)}
      </svg>}
    </div>{hasUtility && <p className="ve-legend"><span>实线：已确认</span><span>虚线：待复核</span><span>点线：可能生效</span><span>未知缺口不延续几何</span></p>}</div>
    <div className="ve-rosters">{['A','B'].map(team => <div key={team}><h3>{data.players.find(p => p.team === team)?.team_name} <small>{team === data.attacker_team ? '进攻' : '防守'}</small></h3>
      {data.players.filter(p => p.team === team).map(p => { const obs = ultAt(data.ultimate_timeline, p.player_id, ms); return <div className="ve-player" key={p.player_id}>
        {hasUltimate ? <><button disabled={!obs} onClick={() => obs && openRecord('ultimate_timeline', obs)}><span>{p.name}<small>{agentName(p.agent)}</small></span><strong>{obs?.quality.status !== 'unknown' ? `${obs?.points ?? '—'} / ${obs?.required ?? '—'}` : '— / —'}</strong><small>{obs ? statusText[obs.quality.status] : '未观测'}</small></button>
          <svg viewBox="0 0 240 20" className="ve-ult-track" aria-label={`${p.name} 大招点数时间线`}>
            {data.ultimate_timeline.filter(r => r.player_id === p.player_id && r.points != null && r.required != null && r.quality.status !== 'unknown').map(r => <line key={r.id} x1={240*trackX(r.start_ms)} x2={240*trackX(r.end_ms)} y1={18-16*r.points!/r.required!} y2={18-16*r.points!/r.required!} strokeDasharray={r.quality.status === 'confirmed' ? undefined : '2 2'} onClick={() => { onTime(r.start_ms/1000); openRecord('ultimate_timeline',r); }}/>) }
            <line className="ve-now" x1={240*trackX(ms)} x2={240*trackX(ms)} y1="0" y2="20"/>
          </svg><small>{obs?.active === true ? '大招生效中' : obs?.ready === true ? '大招已就绪' : ''}</small>
        </> : <div className="ve-player-identity"><span>{p.name}</span><small>{agentName(p.agent)}</small></div>}
      </div>; })}</div>)}</div></div>
    {hasAbilityObservations && <EnrichmentSkills key={identity} data={data} time={time} onTime={onTime}/>}
    {hasUtility && <div className="ve-tracks"><h3>{ownershipView ? '烟墙归属与观测时间线' : '烟墙生效时间线'}</h3>{!data.utility_instances.some(item => item.active_intervals.length) && <p>本回合尚无已确定生效区间；归属结果可独立查看。</p>}
      {trackGroups.map(({id,item,members,observedIntervals,activeIntervals,possibleIntervals}) => {const player=data.players.find(p=>p.player_id===item.player_id);return <div className="ve-track-row" key={id}><button onClick={() => openRecord('utility_instances',item)}>{player && <span>{player.name} · {agentName(player.agent)}<br/></span>}{item.ability_id || (item.category === 'wall' ? '待归属墙体' : '待归属烟')}<small>{!item.geometry_frames.length ? 'RIB 施放线索，未匹配画面' : attributionText[item.attribution?.status || 'unknown']}{members.length>1 ? ` · ${members.length} 个片段` : ''}{!activeIntervals.length ? ' · 生效未知' : ''}</small></button><div className="ve-track">
        {ownershipView && observedIntervals.map((range,i) => <button key={`visible-${i}`} className="ve-visible" style={{left:`${Math.max(0,trackX(range.start_ms)*100)}%`,width:`${Math.max(.2,(range.end_ms-range.start_ms)/trackSpan*100)}%`}} title="画面可见，生效未确认" onClick={() => {const member=members.find(m=>observedGeometryAt(m,range.start_ms)) || item;onTime(range.start_ms/1000);openRecord('utility_instances',member,range.start_ms); }}/>) }
        {showPossible && possibleIntervals.map((range,i)=><button key={`possible-${i}`} className="ve-possible" style={{left:`${Math.max(0,trackX(range.start_ms)*100)}%`,width:`${Math.max(.2,(Math.min(data.action_end_ms,range.end_ms)-Math.max(trackStart,range.start_ms))/trackSpan*100)}%`}} title={`可能生效 ${(range.start_ms/1000).toFixed(3)}–${(range.end_ms/1000).toFixed(3)} s`} onClick={()=>{onTime(range.start_ms/1000);openRecord('utility_instances',item,range.start_ms);}}/>) }
        {activeIntervals.map((range,i) => <button key={i} className={item.category} style={{ left: `${Math.max(0,trackX(range.start_ms)*100)}%`, width: `${Math.max(.2,(Math.min(data.action_end_ms,range.end_ms)-Math.max(trackStart,range.start_ms))/trackSpan*100)}%` }} title={`确定生效 ${(range.start_ms/1000).toFixed(3)}–${(range.end_ms/1000).toFixed(3)}s`} onClick={() => { onTime(range.start_ms/1000); openRecord('utility_instances',item,range.start_ms); }}/>) }
        <span className="ve-track-cursor" style={{left:`${trackX(ms)*100}%`}}/>
      </div></div>;})}
    </div>}
    {selected && draft && <div className="ve-detail"><header><div><h3>{'points' in draft ? '大招观测' : draft.ability_id || '技能观测'}</h3><p>{methodText[draft.quality.method]} · {statusText[draft.quality.status]}</p></div><button onClick={() => {setSelected(null);setEvidence(null);}}>关闭详情</button></header>
      <div className="ve-evidence">{evidence && <video ref={video} src={`/api/enrichment/assets/${evidence.asset_id}`} controls preload="metadata" onLoadedMetadata={() => { if (video.current) video.current.currentTime=evidence.video_ms/1000; }} onTimeUpdate={() => {
        if (!video.current || video.current.paused) return;
        const pts=video.current.currentTime*1000, segment=data.alignment?.find(s=>s.kind==='live'&&s.video_start_ms<=pts&&pts<s.video_end_ms);
        if(segment) onTime((segment.action_start_ms+(pts-segment.video_start_ms)/(segment.video_end_ms-segment.video_start_ms)*(segment.action_end_ms-segment.action_start_ms))/1000);
      }} onError={() => setMessage('证据视频暂时无法播放，请稍后重试或打开原始视频。')}/>}
        <div><p>来源时间 {evidence ? `${(evidence.video_ms/1000).toFixed(3)} s` : '—'}</p><div className="ve-actions"><button disabled={!evidence} onClick={()=>stepFrame(-1)} aria-label="上一原生帧">← 上一帧</button><button disabled={!evidence} onClick={()=>stepFrame(1)} aria-label="下一原生帧">下一帧 →</button></div><small>按素材帧间隔 {evidence?.frame_ms.toFixed(3) || '—'} ms 步进</small>{draft.evidence.map((ev,i) => <button key={i} onClick={() => showEvidence(ev)}>证据 {i+1}</button>)}
          {!!utility?.attribution?.evidence.length && <div aria-label="归属过程证据"><p>归属过程：查看队伍颜色及烟体变化</p>{utility.attribution.evidence.map((ev,i) => <button key={`${ev.video_ms}-${i}`} onClick={() => showEvidence(ev)}>归属证据 {i+1}</button>)}</div>}
          {data.source.video_url && <p><a href={data.source.video_url} target="_blank" rel="noreferrer">打开原始视频 ↗</a></p>}
          <p>时间误差：{draft.quality.time_error_ms == null ? '未测定' : `${draft.quality.time_error_ms} ms`}<br/>空间误差：{draft.quality.spatial_error_percent == null ? '未测定' : `${draft.quality.spatial_error_percent}%`}</p>
          {utility && timing && <div aria-label="技能时序来源">
            {utility.attribution && <p>{attributionText[utility.attribution.status]} · {utility.attribution.reason}<br/>兼容的施放记录：{utility.attribution.candidates.length} 条</p>}
            <p>RIB 施放：{timing.cast ? <button onClick={() => onTime(timing.cast!.action_ms/1000)}>{(timing.cast.action_ms/1000).toFixed(3)} s</button> : '未关联'}</p>
            <p>首次画面可见：{timing.firstVisibleMs == null ? '未知' : `${(timing.firstVisibleMs/1000).toFixed(3)} s`}<br/>部署：{utility.deployed_ms == null ? '未知' : `${(utility.deployed_ms/1000).toFixed(3)} s`}</p>
            {timing.activations.map((range, i) => <p key={i}>第 {i+1} 段可确认生效片段起点：{(range.start_ms/1000).toFixed(3)} s{range.sinceCastMs != null && <> · 距施放 {(range.sinceCastMs/1000).toFixed(3)} s</>}</p>)}
            <small>画面首次可见不代表生成或生效。距施放的差值可能包含飞行、展开、等待开启及视频对齐误差。完全展开须另行核对几何帧。</small>
          </div>}
        </div></div>
      {utility && <OmenFlightDetail item={utility} data={data} time={time} onEvidence={showEvidence}/>}
      {utility && <SmokeTimingDetail item={utility} data={data} onEvidence={showEvidence}/>}
      {utility && <div className="ve-lifecycle" aria-label="生命周期与独立质量"><div className="ve-quality-grid"><p>归属<strong>{attributionText[utility.attribution?.status || 'unknown']}</strong></p><p>几何<strong>{qualityTier(observedGeometryAt(utility,ms)?.quality)}</strong></p><p>生效时间<strong>{qualityTier(utility.lifecycle_quality)}</strong></p><p>整体<strong>{qualityTier(utility.quality)}</strong></p></div><p className="ve-lifecycle-note">视觉状态：{utility.visual_status === 'observed' ? '已观测' : utility.visual_status === 'reviewed' ? '已复核' : utility.visual_status === 'candidate' ? '候选' : '未知'} · 部署状态：{utility.activation_state === 'deployed' ? '已部署，生效仍需确认' : utility.activation_state === 'active' ? '已有生效片段（精度另计）' : '未知'}</p>
        {utility.alignment_version && <small>对齐版本 {utility.alignment_version}</small>}
        <div className="ve-lifecycle-events">{(utility.lifecycle_events || []).map(event=><article key={event.id}><strong>{lifecycleText[event.kind]}</strong><span>{boundaryText(event.window)}</span><small>对齐误差 {event.alignment_error_ms==null?'未知':`${event.alignment_error_ms.toFixed(1)} ms`} · 视觉边界误差 {event.observation_error_ms==null?'未知':`${event.observation_error_ms.toFixed(1)} ms`}</small><small>{qualityTier(event.quality)}</small>{event.evidence.map((ev,i)=><button key={i} onClick={()=>showEvidence(ev)}>边界证据 {i+1}</button>)}</article>)}</div>
        {!utility.lifecycle_events?.length && <p>尚无已识别生命周期边界，首次可见不补记为开启。</p>}
        {!!utility.attribution?.candidates.length && <details><summary>候选保留与排除理由</summary>{utility.attribution.candidates.map(c=><div className="ve-candidate-reason" key={c.cast_id}><strong>{data.players.find(p=>p.player_id===c.player_id)?.name || c.player_id} · {c.ability_id} · {c.retained===false?'已排除':'保留'}</strong><p>{c.retained===false?c.rejection_reason:c.reason}</p>{c.time_delta_window && <small>施放至出现兼容范围 {boundaryText(c.time_delta_window)}</small>}</div>)}</details>}
      </div>}
    </div>}
    {message && <p className="ve-message" role="status">{message}</p>}
    {hasEnrichment && <details className="ve-review-disclosure" open={reviewOpen} onToggle={event => { setReviewOpen(event.currentTarget.open); if (event.currentTarget.open) setReviewLoaded(true); }}>
      <summary>补充数据复核 <span>编辑观测、查看修正历史与原始数据</span></summary>
      {reviewOpen && <Suspense fallback={<p role="status">正在加载复核队列…</p>}><button className="ve-reference-link" onClick={()=>setReferenceMode(true)}>独立参考标注（隐藏预测）</button><EnrichmentAlignmentReview data={data} onData={onData}/><EnrichmentReviewQueue mapId={data.map_id} roundNum={data.round_num} revision={data.revision} onSelect={item=>{
        const utility=data.utility_instances.find(u=>u.id===item.utility_id);
        if(utility){setAttributionFilter('all');openRecord('utility_instances',utility,item.action_ms ?? ms);if(item.action_ms!=null)onTime(item.action_ms/1000);}
      }}/></Suspense>}
      {(reviewOpen || reviewLoaded) && <Suspense fallback={<p role="status">正在加载标注工具…</p>}><EnrichmentReview key={identity} data={data} time={time} onTime={onTime} onData={onData} initialSelection={selected}/></Suspense>}
    </details>}
  </section>;
}

