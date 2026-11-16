import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { TacticalMap } from '../components/TacticalMap';
import { useTheme } from '../lib/theme';
import {
  attributionCounts, attributionText, boundaryText, groupUtilityTracks, lifecycleText, manualOwnership, observedGeometryAt,
  geometryAt, methodText, saveCorrection, statusText, translateShape, ultAt, utilityTiming, visiblePositions,
  type Collection, type EnrichmentPayload, type EnrichmentRecord, type Evidence, type GeometryFrame,
  type Shape, type LifecycleEvent,
} from '../lib/enrichment';
import { agentName } from '../lib/display';
import { boundaryEvidenceFrames, invalidateLifecycleBoundaries, lifecycleNeedsReview, parseLifecycleProposal, type ProposalBinding } from '../lib/lifecycleReview';
import './EnrichmentPanel.css';

type Props = { data: EnrichmentPayload; time: number; onTime: (s: number) => void; onData: (data: EnrichmentPayload) => void; initialSelection: { collection: Collection; id: string } | null };
const copy = <T,>(v: T): T => structuredClone(v);
const nullableNumber = (s: string) => s.trim() === '' ? null : Number(s);
function ShapeView({ shape }: { shape: Shape }) {
  return shape.kind === 'circle' ? <circle cx={shape.center![0]} cy={shape.center![1]} r={shape.radius!}/>
    : shape.kind === 'polygon' ? <polygon points={shape.points.map(p => p.join(',')).join(' ')}/>
      : <polyline points={shape.points.map(p => p.join(',')).join(' ')}/>;
}

export default function EnrichmentReview({ data, time, onTime, onData, initialSelection }: Props) {
  const { resolved } = useTheme();
  const [teamColors, setTeamColors] = useState({ atk: '#d39155', def: '#65b7b0' });
  useEffect(() => { const styles=getComputedStyle(document.documentElement); setTeamColors({atk:styles.getPropertyValue('--atk').trim() || '#d39155',def:styles.getPropertyValue('--def').trim() || '#65b7b0'}); }, [resolved]);
  const [selected, setSelected] = useState<{ collection: Collection; id: string } | null>(null);
  const [draft, setDraft] = useState<EnrichmentRecord | null>(null);
  const review = true;
  const [ownershipView, setOwnershipView] = useState(true);
  const [ownerFilter, setOwnerFilter] = useState('');
  const [agentFilter, setAgentFilter] = useState('');
  const [attributionFilter, setAttributionFilter] = useState('resolved');
  const [applyOwnershipGroup, setApplyOwnershipGroup] = useState(true);
  const [note, setNote] = useState('');
  const [message, setMessage] = useState('');
  const [saving, setSaving] = useState(false);
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [proposalText, setProposalText] = useState('');
  const [proposalBinding, setProposalBinding] = useState<ProposalBinding | null>(null);
  const [acceptUnknownLifecycle, setAcceptUnknownLifecycle] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const drag = useRef<{ x: number; y: number; shape: Shape; vertex: number | null } | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const currentIdentity = useRef('');
  const identity = data ? `${data.map_id}:${data.round_num}` : '';
  currentIdentity.current = identity;
  useEffect(() => {
    currentIdentity.current = identity;
    const initialRecord = initialSelection ? data[initialSelection.collection].find(row => row.id === initialSelection.id) : undefined;
    setSelected(initialRecord ? initialSelection : null); setDraft(initialRecord ? copy(initialRecord) : null);
    const frames = initialRecord && 'geometry_frames' in initialRecord ? initialRecord.geometry_frames : [];
    const initialFrame = Math.max(0, frames.findIndex(frame => frame.action_ms <= time * 1000 && time * 1000 < frame.valid_until_ms));
    setFrameIndex(initialFrame); setNote(''); setApplyOwnershipGroup(true);
    setProposalText(''); setProposalBinding(null); setAcceptUnknownLifecycle(false);
    setEvidence(frames[initialFrame]?.evidence ?? initialRecord?.evidence[0] ?? null); setMessage(''); setSaving(false);
    return () => { currentIdentity.current = ''; };
  }, [identity,initialSelection?.collection,initialSelection?.id]);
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

  const ms = time * 1000;
  const trackStart = Math.min(0, ...(data.alignment || []).filter(s => s.kind === 'live').map(s => s.action_start_ms));
  const trackSpan = Math.max(1, data.action_end_ms-trackStart);
  const trackX = (at: number) => (at-trackStart)/trackSpan;
  const all = [...data.ultimate_timeline, ...data.utility_instances];
  const pending = all.filter(r => r.quality.status !== 'confirmed').length;
  const record = selected ? data[selected.collection].find(r => r.id === selected.id) : undefined;
  const utility = draft && 'category' in draft ? draft : null;
  const lifecycleInvalidated = utility ? lifecycleNeedsReview(utility) : false;
  const timing = utility ? utilityTiming(utility, data.casts || []) : null;
  const originalGroup = record && 'category' in record ? record.attribution?.group_id : undefined;
  const groupMembers = originalGroup ? data.utility_instances.filter(r=>r.attribution?.group_id===originalGroup) : [];
  const ownershipCounts = attributionCounts(data.utility_instances);
  const confirmedUtilityCount = new Set(data.utility_instances.filter(item=>item.geometry_frames.length && item.quality.status==='confirmed').map(item=>item.attribution?.group_id || item.id)).size;
  const ownershipVisible = (item: typeof data.utility_instances[number]) => {
    const player = data.players.find(p => p.player_id === item.player_id);
    const state = item.attribution?.status || 'unknown';
    return (!ownerFilter || item.player_id === ownerFilter) && (!agentFilter || player?.agent === agentFilter)
      && (attributionFilter === 'all' || (attributionFilter === 'resolved' ? ['inferred','reviewed'].includes(state) : state === attributionFilter));
  };
  const trackGroups = groupUtilityTracks(data.utility_instances.filter(item => ownershipVisible(item)
    && (review || item.active_intervals.length || (ownershipView && item.geometry_frames.length))),ms);
  const activeFrame = utility?.geometry_frames[frameIndex];
  const dots = visiblePositions(data, ms).map(p => {
    const player = data.players.find(r => r.player_id === p.player_id);
    return { x: p.x, y: p.y, name: player?.name, fill: player?.team === data.attacker_team ? teamColors.atk : teamColors.def };
  });
  const displayUtilities = utility && !data.utility_instances.some(item => item.id === utility.id) ? [...data.utility_instances,utility] : data.utility_instances;
  const overlays = displayUtilities.flatMap(item => {
    const changed = utility?.id === item.id ? utility : item;
    if (!ownershipVisible(changed) && selected?.id !== changed.id) return [];
    const frame = ownershipView || review ? observedGeometryAt(changed, ms) : geometryAt(changed, ms);
    return frame ? [{ item: changed, frame }] : [];
  });
  const openRecord = (collection: Collection, item: EnrichmentRecord, targetMs = ms) => {
    setSelected({ collection, id: item.id }); setDraft(copy(item)); setNote(''); setMessage('');
    setApplyOwnershipGroup(true);
    setProposalText(''); setProposalBinding(null); setAcceptUnknownLifecycle(false);
    const frames = 'geometry_frames' in item ? item.geometry_frames : [];
    const index = Math.max(0, frames.findIndex(f => f.action_ms <= targetMs && targetMs < f.valid_until_ms));
    setFrameIndex(index); setEvidence(frames[index]?.evidence ?? item.evidence[0]);
    if (frames.length && !(frames[index].action_ms <= targetMs && targetMs < frames[index].valid_until_ms)) onTime(frames[index].action_ms / 1000);
  };
  const showEvidence = (ev: Evidence) => {
    setEvidence(ev);
    const segment = data.alignment?.find(s => s.kind === 'live' && s.video_start_ms <= ev.video_ms && ev.video_ms < s.video_end_ms);
    if (segment && ev.asset_id === data.source.asset_id) onTime((segment.action_start_ms + (ev.video_ms-segment.video_start_ms)/(segment.video_end_ms-segment.video_start_ms)*(segment.action_end_ms-segment.action_start_ms))/1000);
  };
  const stepFrame=(direction:number)=>{
    if(!video.current || !evidence)return;
    video.current.pause();showEvidence({...evidence,video_ms:Math.max(0,video.current.currentTime*1000+direction*Math.max(.001,evidence.frame_ms))});
  };
  const addObservation = (kind: 'ultimate' | 'smoke' | 'wall') => {
    const asset = data.source.asset_id;
    const segments = data.alignment || [];
    const segment = segments.find(s => s.kind === 'live' && s.action_start_ms <= ms && ms < s.action_end_ms);
    if (!asset || !segment) { setMessage('当前时刻没有已标定的视频证据，请先选择可复核时刻。'); return; }
    const ev: Evidence = { asset_id: asset, frame_ms: 1000/60, video_ms: segment.video_start_ms + (ms-segment.action_start_ms)/(segment.action_end_ms-segment.action_start_ms)*(segment.video_end_ms-segment.video_start_ms) };
    const quality = { status: 'candidate' as const, method: 'manual' as const, score: 0, time_error_ms: null, spatial_error_percent: null, reason: '人工补充，待核对证据' };
    const id = `manual-${crypto.randomUUID()}`;
    if (kind === 'ultimate') openRecord('ultimate_timeline', { id, player_id: data.players[0].player_id, start_ms: ms, end_ms: ms+100, points: null, required: null, ready: null, active: null, evidence: [ev], quality });
    else openRecord('utility_instances', { id, category: kind, ability_id: null, player_id: null, cast_id: null, deployed_ms: null, activation_state: 'unknown', active_intervals: [], observed_intervals: [{ start_ms: ms, end_ms: ms+100 }], geometry_frames: [{ action_ms: ms, valid_until_ms: ms+100, geometry: kind === 'smoke' ? {kind:'circle',center:[50,50],radius:3,points:[]} : {kind:'polyline',center:null,radius:null,points:[[40,50],[60,50]]}, evidence: ev, quality }], evidence: [ev], quality });
  };
  const update = (patch: Partial<EnrichmentRecord>) => { if (draft) setDraft({ ...draft, ...patch } as EnrichmentRecord); };
  const editBoundaries = (events: LifecycleEvent[], changedIds: string[]) => {
    if (!utility) return;
    setDraft(invalidateLifecycleBoundaries(utility, events, changedIds)); setAcceptUnknownLifecycle(false);
    setMessage('边界已修改：旧生效区间、源视频边界映射和误差结论已失效。请核对原视频并重新编译提案，或保存为生效未知。');
  };
  const importProposal = () => {
    if (!utility) return;
    try {
      const result = parseLifecycleProposal(proposalText, data, utility);
      setDraft(result.record); setProposalBinding(result.binding); setNote(result.note); setApplyOwnershipGroup(false); setAcceptUnknownLifecycle(false);
      setMessage('提案已导入草稿，尚未保存。请查看边界前后帧和修改前后对照。');
      const first = result.record.lifecycle_events?.find(event => event.kind === 'activation_start')?.evidence[0];
      if (first) showEvidence(first);
    } catch (error) { setMessage((error as Error).message); }
  };
  const editFrame = (patch: Partial<GeometryFrame>) => {
    if (utility) update({ geometry_frames: utility.geometry_frames.map((f, i) => i === frameIndex ? { ...f, ...patch } : f) });
  };
  const point = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: (e.clientX - box.left) / box.width * 100, y: (e.clientY - box.top) / box.height * 100 };
  };
  const persist = async (operation: 'upsert' | 'delete' | 'revert', revision?: number) => {
    if (!note.trim()) { setMessage('请填写复核依据。'); return; }
    if (operation === 'upsert' && proposalBinding && (proposalBinding.generation !== data.generation || proposalBinding.revision !== data.revision)) {
      setMessage('导入后数据版本已变化，请撤销草稿并重新编译提案。'); return;
    }
    if (operation === 'upsert' && lifecycleInvalidated && !acceptUnknownLifecycle) {
      setMessage('请重新编译已核对证据的提案，或确认将本次修改保存为生效未知。'); return;
    }
    const startedFor = identity;
    setSaving(true); setMessage('');
    try {
      let change;
      if (operation === 'revert') change = { operation, revert_revision: revision, note } as const;
      else if (selected && draft) {
        const manual = copy(draft);
        if ('category' in manual && lifecycleNeedsReview(manual)) {
          Object.assign(manual, invalidateLifecycleBoundaries(manual, manual.lifecycle_events || [], []));
        }
        manual.quality.method = 'manual';
        if ('geometry_frames' in manual) manual.geometry_frames.forEach((f,i) => {
          const before=record && 'geometry_frames' in record ? record.geometry_frames[i] : undefined;
          if (!before || JSON.stringify(before)!==JSON.stringify(f)) f.quality.method='manual';
        });
        change = { operation, collection: selected.collection, record_id: selected.id, record: operation === 'upsert' ? manual : undefined, note,
          ...(operation==='upsert' && 'category' in manual && manual.attribution?.method==='manual' && applyOwnershipGroup && originalGroup ? {attribution_group_id:originalGroup} : {}) };
      } else return;
      const value = await saveCorrection(data, change);
      if (currentIdentity.current !== startedFor) return;
      onData(value); setMessage('已保存，修正历史已记录。');
      setProposalBinding(null);
      if (selected) { const row = value[selected.collection].find(r => r.id === selected.id); setDraft(row ? copy(row) : null); }
    } catch (err) { if (currentIdentity.current === startedFor) setMessage((err as Error).message); }
    finally { if (currentIdentity.current === startedFor) setSaving(false); }
  };
  return <section className="ve-review" aria-label="标注编辑工作区">
    <header><div><h3>编辑视频观测</h3><p>选择地图形状、时间线或选手观测，再核对证据并填写修改依据。当前 {pending} 条待复核。</p></div></header>
    <p>击杀与施放时间以 RIB 为准；烟墙的位置和生效由视频补充。施放、画面可见与开始遮挡分别记录。</p>
    <div className="ve-actions ve-ownership-filters">
      <label>地图图层<select aria-label="技能地图图层" value={ownershipView ? 'ownership' : 'activation'} onChange={e=>setOwnershipView(e.target.value==='ownership')}><option value="ownership">归属位置（生效另行确认）</option><option value="activation">技能生效</option></select></label>
      <label>选手筛选<select aria-label="归属选手筛选" value={ownerFilter} onChange={e=>setOwnerFilter(e.target.value)}><option value="">全部选手</option>{data.players.map(p=><option key={p.player_id} value={p.player_id}>{p.name} · {agentName(p.agent)}</option>)}</select></label>
      <label>特工筛选<select aria-label="归属特工筛选" value={agentFilter} onChange={e=>setAgentFilter(e.target.value)}><option value="">全部特工</option>{[...new Set(data.players.map(p=>p.agent))].map(agent=><option key={agent} value={agent}>{agentName(agent)}</option>)}</select></label>
      <label>归属状态<select aria-label="归属状态筛选" value={attributionFilter} onChange={e=>setAttributionFilter(e.target.value)}><option value="resolved">已有归属</option><option value="all">全部候选及施放线索</option>{Object.entries(attributionText).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></label>
      <p>视觉实例：自动归属 {ownershipCounts.inferred} · 归属已复核 {ownershipCounts.reviewed} · 歧义 {ownershipCounts.ambiguous} · 未归属 {ownershipCounts.unknown}。完整技能已确认 {confirmedUtilityCount}。已按实例分组，施放线索不计入。{ownershipView && ' 当前图层表示观测位置，不代表正在遮挡。'}</p>
    </div>
    {review && <div className="ve-actions"><button disabled={!data.players.length} onClick={() => addObservation('ultimate')}>补充大招观测</button><button onClick={() => addObservation('smoke')}>补充烟</button><button onClick={() => addObservation('wall')}>补充墙</button><p>灰色轨道表示画面中可见；生效状态需要单独确认。新增形状是待拖动的标注占位。</p></div>}
    <div className="ve-layout"><div><div className="ve-map">
      <TacticalMap geometry={data.geometry} points={dots} compact showSites={false}/>
      <svg ref={svg} className="ve-overlay" viewBox="0 0 100 100" aria-label="烟墙几何覆盖层"
        onPointerMove={e => {
          if (!drag.current || !activeFrame) return;
          const p = point(e), d = drag.current;
          if (d.vertex == null) editFrame({ geometry: translateShape(d.shape, p.x - d.x, p.y - d.y) });
          else editFrame({ geometry: { ...d.shape, points: d.shape.points.map((v, i) => i === d.vertex ? [Math.max(0, Math.min(100, p.x)), Math.max(0, Math.min(100, p.y))] : v) } });
        }} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
        {overlays.map(({ item, frame }) => <g key={item.id} className={`ve-shape ve-${item.category} ve-${frame.quality.status}${selected?.id === item.id ? ' is-selected' : ''}`}
          onClick={() => { if (selected?.id !== item.id) openRecord('utility_instances', item); }}
          onPointerDown={e => {
            if (!review || selected?.id !== item.id || !activeFrame || frame.action_ms !== activeFrame.action_ms) return;
            const owner = e.currentTarget.ownerSVGElement!; owner.setPointerCapture(e.pointerId);
            const b = owner.getBoundingClientRect();
            drag.current = { x: (e.clientX - b.left) / b.width * 100, y: (e.clientY - b.top) / b.height * 100, shape: copy(activeFrame.geometry), vertex: null };
          }}><title>{item.ability_id || '待归属技能'} · {statusText[frame.quality.status]}</title><ShapeView shape={frame.geometry}/></g>)}
        {review && activeFrame && activeFrame.action_ms <= ms && ms < activeFrame.valid_until_ms && activeFrame.geometry.kind !== 'circle' && activeFrame.geometry.points.map(([x,y], i) => <circle key={i} className="ve-handle" cx={x} cy={y} r="0.8" onPointerDown={e => {
          e.stopPropagation(); svg.current?.setPointerCapture(e.pointerId); drag.current = { x, y, shape: copy(activeFrame.geometry), vertex: i };
        }}/>) }
      </svg>
    </div><p className="ve-legend"><span>实线：已确认</span><span>虚线：待复核</span><span>不可见时段不延续几何</span></p></div>
    <div className="ve-rosters">{['A','B'].map(team => <div key={team}><h3>{data.players.find(p => p.team === team)?.team_name} <small>{team === data.attacker_team ? '进攻' : '防守'}</small></h3>
      {data.players.filter(p => p.team === team).map(p => { const obs = ultAt(data.ultimate_timeline, p.player_id, ms); return <div className="ve-player" key={p.player_id}>
        <button disabled={!obs} onClick={() => obs && openRecord('ultimate_timeline', obs)}><span>{p.name}<small>{agentName(p.agent)}</small></span><strong>{obs?.quality.status !== 'unknown' ? `${obs?.points ?? '—'} / ${obs?.required ?? '—'}` : '— / —'}</strong><small>{obs ? statusText[obs.quality.status] : '未观测'}</small></button>
        <svg viewBox="0 0 240 20" className="ve-ult-track" aria-label={`${p.name} 大招点数时间线`}>
          {data.ultimate_timeline.filter(r => r.player_id === p.player_id && r.points != null && r.required != null && r.quality.status !== 'unknown').map(r => <line key={r.id} x1={240*trackX(r.start_ms)} x2={240*trackX(r.end_ms)} y1={18-16*r.points!/r.required!} y2={18-16*r.points!/r.required!} strokeDasharray={r.quality.status === 'confirmed' ? undefined : '2 2'} onClick={() => { onTime(r.start_ms/1000); openRecord('ultimate_timeline',r); }}/>) }
          <line className="ve-now" x1={240*trackX(ms)} x2={240*trackX(ms)} y1="0" y2="20"/>
        </svg><small>{obs?.active === true ? '大招生效中' : obs?.ready === true ? '大招已就绪' : ''}</small>
      </div>; })}</div>)}</div></div>
    <div className="ve-tracks"><h3>{ownershipView ? '烟墙归属与观测时间线' : '烟墙生效时间线'}</h3>{!data.utility_instances.some(item => item.active_intervals.length) && <p>本回合尚无已确定生效区间；归属结果可独立查看。</p>}
      {trackGroups.map(({id,item,members,observedIntervals}) => {const player=data.players.find(p=>p.player_id===item.player_id);return <div className="ve-track-row" key={id}><button onClick={() => openRecord('utility_instances',item)}>{player && <span>{player.name} · {agentName(player.agent)}<br/></span>}{item.ability_id || (item.category === 'wall' ? '待归属墙体' : '待归属烟')}<small>{!item.geometry_frames.length ? 'RIB 施放线索，未匹配画面' : attributionText[item.attribution?.status || 'unknown']}{members.length>1 ? ` · ${members.length} 个片段` : ''}{!item.active_intervals.length ? ' · 生效未知' : ''}</small></button><div className="ve-track">
        {(ownershipView || review) && observedIntervals.map((range,i) => <button key={`visible-${i}`} className="ve-visible" style={{left:`${Math.max(0,trackX(range.start_ms)*100)}%`,width:`${Math.max(.2,(range.end_ms-range.start_ms)/trackSpan*100)}%`}} title="画面可见，生效未确认" onClick={() => {const member=members.find(m=>observedGeometryAt(m,range.start_ms)) || item;onTime(range.start_ms/1000);openRecord('utility_instances',member,range.start_ms); }}/>) }
        {item.active_intervals.map((range,i) => <button key={i} className={item.category} style={{ left: `${Math.max(0,trackX(range.start_ms)*100)}%`, width: `${Math.max(.2,(Math.min(data.action_end_ms,range.end_ms)-Math.max(trackStart,range.start_ms))/trackSpan*100)}%` }} title={`${(range.start_ms/1000).toFixed(3)}–${(range.end_ms/1000).toFixed(3)}s`} onClick={() => { onTime(range.start_ms/1000); openRecord('utility_instances',item,range.start_ms); }}/>) }
      </div></div>;})}
    </div>
    {selected && draft && <div className="ve-detail"><header><div><h3>{'points' in draft ? '大招观测' : draft.ability_id || '技能观测'}</h3><p>{methodText[draft.quality.method]} · {statusText[draft.quality.status]}</p></div><button onClick={() => {setSelected(null);setDraft(null);setEvidence(null);}}>关闭详情</button></header>
      <div className="ve-evidence">{evidence && <video ref={video} src={`/api/enrichment/assets/${evidence.asset_id}`} controls preload="metadata" onLoadedMetadata={() => { if (video.current) video.current.currentTime=evidence.video_ms/1000; }} onTimeUpdate={() => {
        if (!video.current || video.current.paused) return;
        const pts=video.current.currentTime*1000, segment=data.alignment?.find(s=>s.kind==='live'&&s.video_start_ms<=pts&&pts<s.video_end_ms);
        if(segment) onTime((segment.action_start_ms+(pts-segment.video_start_ms)/(segment.video_end_ms-segment.video_start_ms)*(segment.action_end_ms-segment.action_start_ms))/1000);
      }} onError={() => setMessage('证据视频暂时无法播放，请稍后重试或打开原始视频。')}/>}
        <div><p>来源时间 {evidence ? `${(evidence.video_ms/1000).toFixed(3)} s` : '—'}</p><div className="ve-actions"><button disabled={!evidence} onClick={()=>stepFrame(-1)} aria-label="上一原生帧">← 上一帧</button><button disabled={!evidence} onClick={()=>stepFrame(1)} aria-label="下一原生帧">下一帧 →</button></div>{draft.evidence.map((ev,i) => <button key={i} onClick={() => showEvidence(ev)}>证据 {i+1}</button>)}
          {!!utility?.attribution?.evidence.length && <div aria-label="归属过程证据"><p>归属过程：查看队伍颜色及烟体变化</p>{utility.attribution.evidence.map((ev,i) => <button key={`${ev.video_ms}-${i}`} onClick={() => showEvidence(ev)}>归属证据 {i+1}</button>)}</div>}
          {data.source.video_url && <p><a href={data.source.video_url} target="_blank" rel="noreferrer">打开原始视频 ↗</a></p>}
          <p>时间误差：{draft.quality.time_error_ms == null ? '未测定' : `${draft.quality.time_error_ms} ms`}<br/>空间误差：{draft.quality.spatial_error_percent == null ? '未测定' : `${draft.quality.spatial_error_percent}%`}</p>
          {utility && timing && <div aria-label="技能时序来源">
            {utility.attribution && <p>{attributionText[utility.attribution.status]} · {utility.attribution.reason}<br/>兼容的施放记录：{utility.attribution.candidates.length} 条</p>}
            <p>RIB 施放：{timing.cast ? <button onClick={() => onTime(timing.cast!.action_ms/1000)}>{(timing.cast.action_ms/1000).toFixed(3)} s</button> : '未关联'}</p>
            <p>首次画面可见：{timing.firstVisibleMs == null ? '未知' : `${(timing.firstVisibleMs/1000).toFixed(3)} s`}<br/>部署：{utility.deployed_ms == null ? '未知' : `${(utility.deployed_ms/1000).toFixed(3)} s`}</p>
            {timing.activations.map((range, i) => <p key={i}>第 {i+1} 次开始遮挡：{(range.start_ms/1000).toFixed(3)} s{range.sinceCastMs != null && <> · 距施放 {(range.sinceCastMs/1000).toFixed(3)} s</>}</p>)}
            <small>画面首次可见不代表生成或生效。距施放的差值可能包含飞行、展开、等待开启及视频对齐误差。完全展开须另行核对几何帧。</small>
          </div>}
        </div></div>
      {review && <div className="ve-editor"><label>选手<select aria-label="归属选手" value={draft.player_id ?? ''} onChange={e => update('category' in draft ? manualOwnership(draft,{player_id:e.target.value || null,cast_id:null}) : {player_id:e.target.value})}>{'category' in draft && <option value="">待归属</option>}{data.players.map(p=><option value={p.player_id} key={p.player_id}>{p.name}</option>)}</select></label>
        {'points' in draft ? <>
          <label>当前点数<input type="number" min="0" max="30" value={draft.points ?? ''} onChange={e=>update({points:nullableNumber(e.target.value),ready:null})}/></label>
          <label>所需点数<input type="number" min="1" max="30" value={draft.required ?? ''} onChange={e=>update({required:nullableNumber(e.target.value),ready:null})}/></label>
          {(['ready','active'] as const).map(key=><label key={key}>{key==='ready'?'就绪状态':'生效状态'}<select value={draft[key] == null ? '' : String(draft[key])} onChange={e=>update({[key]:e.target.value===''?null:e.target.value==='true'})}><option value="">未知</option><option value="true">是</option><option value="false">否</option></select></label>)}
          <label>开始（秒）<input type="number" step="0.001" value={draft.start_ms/1000} onChange={e=>update({start_ms:Number(e.target.value)*1000})}/></label><label>结束（秒）<input type="number" step="0.001" value={draft.end_ms/1000} onChange={e=>update({end_ms:Number(e.target.value)*1000})}/></label>
        </> : <><details className="ve-wide ve-proposal"><summary>导入生命周期提案</summary><p>导入本回合、本实例的编译结果作为草稿。提案必须匹配当前生成版本和修正版本，导入不会写入修正历史。</p><label>读取提案文件<input type="file" accept="application/json,.json" onChange={async e=>{const file=e.target.files?.[0];if(!file)return;if(file.size>5_000_000){setMessage('提案文件超过 5 MB，请使用单实例提案。');return;}try{setProposalText(await file.text());}catch{setMessage('无法读取提案文件。');}}}/></label><label>生命周期提案 JSON<textarea value={proposalText} onChange={e=>setProposalText(e.target.value)} spellCheck={false}/></label><button disabled={!proposalText.trim()} onClick={importProposal}>校验并导入草稿</button></details>
          {lifecycleInvalidated && <div className="ve-wide ve-lifecycle-invalid" role="alert"><strong>生效边界待重新复核</strong><p>已清除确定／可能区间、旧源视频边界映射及误差结论。下方前后帧仅保留为复核线索；修改行动时间不会自动推定视频边界。核对证据后重新编译并导入提案，或将本次修改保存为生效未知。</p><label><span><input type="checkbox" checked={acceptUnknownLifecycle} onChange={e=>setAcceptUnknownLifecycle(e.target.checked)}/> 我确认仅保存待复核边界，生效区间与时间精度保持未知</span></label></div>}
          <label>技能标识<input value={draft.ability_id ?? ''} onChange={e=>update(manualOwnership(draft,{ability_id:e.target.value || null,cast_id:null}))}/></label>
          <label>关联 RIB 施放<select value={draft.cast_id ?? ''} onChange={e=>{const cast=data.casts?.find(c=>c.id===e.target.value);update(manualOwnership(draft,cast ? {cast_id:cast.id,player_id:cast.player_id,ability_id:cast.ability_id} : {cast_id:null}));}}><option value="">未关联具体施放</option>{(data.casts || []).filter(c=>c.category===draft.category).map(c=><option key={c.id} value={c.id}>{draft.attribution?.candidates.some(candidate=>candidate.cast_id===c.id) ? '候选 · ' : ''}{(c.action_ms/1000).toFixed(3)} s · {data.players.find(p=>p.player_id===c.player_id)?.name || c.player_id} · {c.ability_id}</option>)}</select></label>
          <button onClick={()=>update(manualOwnership(draft,{player_id:null,ability_id:null,cast_id:null}))}>标记归属无法判断</button>
          {groupMembers.length>1 && <label className="ve-wide"><span><input type="checkbox" style={{width:'auto'}} checked={applyOwnershipGroup} onChange={e=>setApplyOwnershipGroup(e.target.checked)}/> 归属修改应用于此实例的 {groupMembers.length} 个片段</span><small>只同步归属，其他片段的几何和生效区间保持原值。</small></label>}
          <label>部署时间（秒，可留空）<input type="number" step="0.001" value={draft.deployed_ms == null ? '' : draft.deployed_ms/1000} onChange={e=>update({deployed_ms:e.target.value.trim()==='' ? null : Number(e.target.value)*1000})}/></label>
          <label>部署状态<select disabled={lifecycleInvalidated} value={draft.activation_state ?? 'unknown'} onChange={e=>update({activation_state:e.target.value as typeof draft.activation_state})}><option value="unknown">未知</option><option value="preview">部署预览</option><option value="deployed">已部署</option><option value="active">正在生效</option></select></label>
          <button onClick={() => update({geometry_frames:[...draft.geometry_frames,{action_ms:ms,valid_until_ms:ms+100,geometry:draft.category==='smoke'?{kind:'circle',center:[50,50],radius:3,points:[]}:{kind:'polyline',center:null,radius:null,points:[[40,50],[60,50]]},evidence:evidence ?? draft.evidence[0],quality:{...draft.quality,status:'candidate'}}]})}>增加几何关键帧</button>
          {draft.active_intervals.map((r,i)=><fieldset key={i}><legend>生效区间 {i+1}</legend>{(['start_ms','end_ms'] as const).map(key=><label key={key}>{key==='start_ms'?'开始':'结束'}（秒）<input type="number" step="0.001" value={r[key]/1000} onChange={e=>update({active_intervals:draft.active_intervals.map((v,j)=>i===j?{...v,[key]:Number(e.target.value)*1000}:v)})}/></label>)}<button onClick={()=>update({active_intervals:draft.active_intervals.filter((_,j)=>j!==i)})}>移除此区间</button></fieldset>)}
          <button disabled={lifecycleInvalidated} onClick={()=>update({active_intervals:[...draft.active_intervals,{start_ms:ms,end_ms:ms+100}]})}>增加生效区间</button>
          {(draft.possible_active_intervals || []).map((r,i)=><fieldset key={`possible-${i}`}><legend>可能生效区间 {i+1}</legend>{(['start_ms','end_ms'] as const).map(key=><label key={key}>{key==='start_ms'?'开始':'结束'}（秒）<input type="number" step="0.001" value={r[key]/1000} onChange={e=>update({possible_active_intervals:draft.possible_active_intervals!.map((v,j)=>i===j?{...v,[key]:Number(e.target.value)*1000}:v)})}/></label>)}<button onClick={()=>update({possible_active_intervals:draft.possible_active_intervals!.filter((_,j)=>j!==i)})}>移除此范围</button></fieldset>)}
          <button disabled={lifecycleInvalidated} onClick={()=>update({possible_active_intervals:[...(draft.possible_active_intervals || []),{start_ms:ms,end_ms:ms+100}]})}>增加可能生效范围</button>
          {(draft.lifecycle_events || []).map((event,i)=><fieldset key={event.id} data-boundary-id={event.id} aria-label={`生命周期边界 ${i+1}`}><legend>边界 {i+1}</legend><select aria-label={`边界 ${i+1} 类型`} value={event.kind} onChange={e=>editBoundaries(draft.lifecycle_events!.map((v,j)=>i===j?{...v,kind:e.target.value as LifecycleEvent['kind']}:v),[event.id])}>{Object.entries(lifecycleText).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select>{(['earliest_ms','latest_ms'] as const).map(key=><label key={key}>{key==='earliest_ms'?'最早':'最晚'}（秒，可留空）<input aria-label={`边界 ${i+1} ${key==='earliest_ms'?'最早':'最晚'}`} type="number" step=".001" value={event.window[key]==null?'':event.window[key]!/1000} onChange={e=>editBoundaries(draft.lifecycle_events!.map((v,j)=>i===j?{...v,window:{...v.window,[key]:e.target.value.trim()===''?null:Number(e.target.value)*1000}}:v),[event.id])}/></label>)}<small>行动范围 {boundaryText(event.window)}</small><small>源视频范围 {event.video_window_ms ? boundaryText(event.video_window_ms) : '待重新核对'}</small><small>对齐误差 {event.alignment_error_ms == null ? '未知' : `${event.alignment_error_ms.toFixed(1)} ms`} · 视觉边界误差 {event.observation_error_ms == null ? '未知' : `${event.observation_error_ms.toFixed(1)} ms`}</small><small>边界总时间误差 {event.quality.time_error_ms == null ? '未知' : `${event.quality.time_error_ms.toFixed(1)} ms`}</small><div className="ve-actions">{boundaryEvidenceFrames(event).map(({label,evidence:ev})=><button key={label} aria-label={`边界 ${i+1} ${label}`} onClick={()=>showEvidence(ev)}>{label} · {(ev.video_ms/1000).toFixed(3)} s</button>)}</div>{event.evidence.length<2 && <small>尚无可配对的前后帧，不能据此确认状态变化。</small>}<button onClick={()=>editBoundaries(draft.lifecycle_events!.filter((_,j)=>i!==j),[event.id])}>移除此边界</button></fieldset>)}
          <button disabled={!evidence} onClick={()=>{const id=`manual-event-${crypto.randomUUID()}`;editBoundaries([...(draft.lifecycle_events || []),{id,kind:'first_seen',window:{earliest_ms:null,latest_ms:null},video_window_ms:null,evidence:[evidence!],quality:{...draft.quality,status:'unknown',method:'manual',time_error_ms:null,reason:'人工添加边界，需核对原视频范围'}}],[id]);}}>按当前视频帧补充边界</button>
          <label>生效时间复核<select disabled={lifecycleInvalidated} value={draft.lifecycle_quality?.status || 'unknown'} onChange={e=>update({lifecycle_quality:{...(draft.lifecycle_quality || draft.quality),method:'manual',status:e.target.value as 'unknown'|'candidate'|'confirmed'}})}><option value="unknown">无法判断</option><option value="candidate">已复核 · 精度待验收</option><option value="confirmed">研究精度达标</option></select></label>
          <label>生效总时间误差（ms）<input disabled={lifecycleInvalidated} type="number" min="0" value={draft.lifecycle_quality?.time_error_ms ?? ''} onChange={e=>update({lifecycle_quality:{...(draft.lifecycle_quality || draft.quality),method:'manual',time_error_ms:nullableNumber(e.target.value)}})}/></label>
          <label>几何证据帧<select value={frameIndex} onChange={e=>{const n=Number(e.target.value);setFrameIndex(n);setEvidence(draft.geometry_frames[n]?.evidence ?? draft.evidence[0]);onTime(draft.geometry_frames[n].action_ms/1000);}}>{draft.geometry_frames.map((f,i)=><option key={i} value={i}>{(f.action_ms/1000).toFixed(3)} s</option>)}</select></label>
          {activeFrame && <><label>几何有效至（秒）<input type="number" step="0.001" value={activeFrame.valid_until_ms/1000} onChange={e=>editFrame({valid_until_ms:Number(e.target.value)*1000})}/></label>
            {activeFrame.geometry.kind==='circle' && <label>烟半径（底图百分比）<input type="number" step="0.01" min="0.01" value={activeFrame.geometry.radius!} onChange={e=>editFrame({geometry:{...activeFrame.geometry,radius:Number(e.target.value)}})}/></label>}
            <p>在当前证据时刻拖动地图中的形状；墙线与多边形可拖动顶点。形状只在有效时间段显示。</p>
          </>}
        </>}
        <label>复核结果<select value={draft.quality.status} onChange={e=>update({quality:{...draft.quality,status:e.target.value as typeof draft.quality.status}})}><option value="candidate">待复核</option><option value="confirmed" disabled={lifecycleInvalidated}>已确认</option><option value="unknown">无法判断</option></select></label>
        <label>总时间误差上界（ms）<input disabled={lifecycleInvalidated} type="number" min="0" value={draft.quality.time_error_ms ?? ''} onChange={e=>update({quality:{...draft.quality,time_error_ms:nullableNumber(e.target.value)}})}/></label>
        {utility && <label>空间误差上界（%）<input type="number" min="0" step="0.01" value={draft.quality.spatial_error_percent ?? ''} onChange={e=>update({quality:{...draft.quality,spatial_error_percent:nullableNumber(e.target.value)}})}/></label>}
        {utility && <button onClick={()=>update({geometry_frames:utility.geometry_frames.map(f=>({...f,quality:{...draft.quality,method:'manual'}}))})}>将复核精度应用于此实例全部几何帧</button>}
        <label className="ve-wide">复核依据<textarea value={note} onChange={e=>setNote(e.target.value)} placeholder="记录画面证据、修改原因及误差测量依据"/></label>
        <details className="ve-wide"><summary>修改前后对照</summary><div className="ve-diff"><pre>{JSON.stringify(record,null,2)}</pre><pre>{JSON.stringify(draft,null,2)}</pre></div></details>
        <div className="ve-actions"><button disabled={saving || (lifecycleInvalidated && !acceptUnknownLifecycle)} onClick={()=>persist('upsert')}>保存修正</button><button disabled={saving} onClick={()=>persist('delete')}>排除此观测</button><button onClick={()=>{if(record)setDraft(copy(record));setProposalBinding(null);setAcceptUnknownLifecycle(false);setMessage('未保存修改已撤销。');}}>撤销未保存修改</button></div>
      </div>}
    </div>}
    {review && <details><summary>修正历史 · {data.history.length}</summary>{!selected && <label>撤销依据<input value={note} onChange={e=>setNote(e.target.value)}/></label>}{data.history.map(h=><div className="ve-history" key={h.revision}><span>#{h.revision} · {h.note}</span><button disabled={saving} onClick={()=>persist('revert',h.revision)}>撤销这次修正</button></div>)}</details>}
    {message && <p className="ve-message" role="status">{message}</p>}
    <details><summary>原始覆盖与质量数据（JSON）</summary><pre>{JSON.stringify(data.coverage,null,2)}</pre></details>
  </section>;
}
