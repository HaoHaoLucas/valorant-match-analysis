import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { api, type AnalysisQuery, type AnalysisEvent, type EventsPayload } from '../api';
import { TacticalMap, ribToPlot } from '../components/TacticalMap';
import { eventXY, eventRegion, filterCombat, inBin, medianTime, regionLabelAnchor, sourceRounds, timeBins, type EventPosition } from './eventModel';
import './EventExplorer.css';
import { CustomRegionEditor, useCustomRegions } from './CustomRegionEditor';
import { customRegionAt, type CustomRegionSet } from '../lib/customRegions';


function applyCustomRegions(data:EventsPayload|null, custom:CustomRegionSet):EventsPayload|null {
  if (!data || custom.mode!=='custom') return data;
  const {min,max}=data.geometry.bounds;
  const assign=(xy:[number,number]|null|undefined)=>{
    if(!xy || !xy.every(Number.isFinite) || xy[0]<min.x || xy[0]>max.x || xy[1]<min.y || xy[1]>max.y) return 'unknown';
    return customRegionAt(ribToPlot(...xy,min,max,data.geometry.map_name),custom.regions);
  };
  return {...data,regions:{...data.regions,version:'我的区域 · 本机',regions:custom.regions,ambiguous:[]},
    events:data.events.map(e=>e.kind==='kill'?{...e,actor_region:assign(e.actor_xy),target_region:assign(e.target_xy)}:e)};
}

type State = Record<string,string>;
type OpenReplay = (map: string, round: number, time?: number) => void;

function useEvents(query: AnalysisQuery | null, enabled = true) {
  const key = JSON.stringify(query), [result,setResult] = useState<{key:string; data:EventsPayload; retry:number}|null>(null);
  const [error,setError] = useState(''), [retry,setRetry] = useState(0), [loading,setLoading] = useState(false);
  useEffect(()=>{
    if (!query || !enabled || (result?.key===key && result.retry===retry)) return;
    const controller = new AbortController();
    setLoading(true); setError('');
    api.analysisEvents(query,controller.signal).then(data=>{if(!controller.signal.aborted)setResult({key,data,retry});})
      .catch(e=>{if(!controller.signal.aborted)setError(e.message || String(e));})
      .finally(()=>{if(!controller.signal.aborted)setLoading(false);});
    return ()=>controller.abort();
  },[key,enabled,retry]);
  return {data:result?.key===key ? result.data : null,error,loading,retry:()=>setRetry(v=>v+1)};
}

export function MapSize({children}: {children:ReactNode}) {
  const dialog=useRef<HTMLDialogElement>(null), [open,setOpen]=useState(false);
  useEffect(()=>{if(open)dialog.current?.showModal();},[open]);
  return <><div className="ev-map-normal">{children}</div><button className="ev-enlarge" type="button" onClick={()=>setOpen(true)}>放大查看 ↗</button>
    <dialog className="fw-dialog ev-map-dialog" ref={dialog} onClose={()=>setOpen(false)}><header><h2>地图详情</h2><button aria-label="关闭放大地图" onClick={()=>dialog.current?.close()}>×</button></header>{open && children}</dialog></>;
}

function Status({loading,error,retry}: {loading:boolean;error:string;retry:()=>void}) {
  return error ? <div role="alert" className="ev-status">{error}<button onClick={retry}>重新加载事件</button></div> : loading ? <p role="status" className="ev-status">正在读取击杀与下包事件…</p> : null;
}

function EventList({data,events,onOpenReplay}: {data:EventsPayload;events:AnalysisEvent[];onOpenReplay:OpenReplay}) {
  const [page,setPage]=useState(0), signature=events.map(e=>e.id).join(',');
  useEffect(()=>setPage(0),[signature]);
  const rows=events.slice(page*30,(page+1)*30);
  const rounds=sourceRounds(data,events);
  return <div className="ev-evidence"><h3>事件与来源 <span>{events.length} 次 / {rounds.length} 回合</span></h3>
    <div className="ev-scroll"><table><thead><tr><th>行动时间</th><th>事件</th><th>来源</th></tr></thead><tbody>{rows.map(e=><tr key={e.id}><td>{e.t.toFixed(1)}s</td><td>{e.actor_name}{e.kind==='kill'?` → ${e.target_name}`:` · ${e.site==='unknown'?'未归属':e.site} 下包`}</td><td><button data-round-key={`${e.map_id}:${e.round_num}`} onClick={()=>onOpenReplay(e.map_id,e.round_num,e.t)}>{e.map_id} · R{e.round_num} ↗</button></td></tr>)}</tbody></table></div>
    {!events.length && <p className="ev-note">当前条件没有事件。请选择选手，或扩大时间与比赛范围。</p>}
    {events.length>30 && <div className="ev-tools"><button disabled={!page} onClick={()=>setPage(p=>p-1)}>上一页</button><span>{page+1} / {Math.ceil(events.length/30)}</span><button disabled={(page+1)*30>=events.length} onClick={()=>setPage(p=>p+1)}>下一页</button></div>}
    <details><summary>来源回合 · 去重后 {rounds.length} 回合</summary><div className="ev-rounds">{rounds.map(r=><button key={r.key} data-round-key={r.key} onClick={()=>onOpenReplay(r.map_id,r.round_num,events.find(e=>e.round_key===r.key)?.t)}>{r.opponent} · {r.map_id} R{r.round_num}</button>)}</div></details>
  </div>;
}

function RegionOverlay({data}: {data:EventsPayload}) {
  return <svg className="ev-boundaries" viewBox="0 0 100 100" aria-label="具体地名区域边界">{data.regions.regions.map(r=>{const [lx,ly]=regionLabelAnchor(r.polygon);return <g key={r.id}><polygon points={r.polygon.map(p=>p.join(',')).join(' ')}><title>{r.name} · {r.original_name}</title></polygon><text className={r.group==='自定义'?'ev-label-custom':'ev-label-system'} x={lx} y={ly}>{r.name}</text></g>;})}{data.regions.ambiguous.map((p,i)=><polygon key={`a${i}`} className="ev-ambiguous" points={p.map(v=>v.join(',')).join(' ')}/> )}</svg>;
}

export function CombatExplorer({query,lineup,players,initial,onStateChange,onOpenReplay,active}: {
  query:AnalysisQuery|null;lineup:string;players:string[];initial:State;onStateChange:(q:State)=>void;onOpenReplay:OpenReplay;active:boolean;
}) {
  const loaded=useEvents(query,active),custom=useCustomRegions(query?.map||'');
  const {error,loading,retry}=loaded;
  const data=useMemo(()=>applyCustomRegions(loaded.data,custom),[loaded.data,custom.mode,custom.regions]);
  const [position,setPosition]=useState<EventPosition>(initial.event_position==='actor'?'actor':'target');
  const [from,setFrom]=useState(Number(initial.event_from)||0), [to,setTo]=useState(initial.event_to ? Number(initial.event_to):null);
  const [mode,setMode]=useState<'heat'|'dots'>(initial.event_layer==='dots'?'dots':'heat');
  const [radius,setRadius]=useState(Number(initial.event_radius)||2.4),[regions,setRegions]=useState(initial.event_regions==='true');
  const [nearby,setNearby]=useState<string[]|null>(null);
  const cb=useRef(onStateChange);cb.current=onStateChange;
  useEffect(()=>{cb.current({event_position:position,event_from:String(from),event_to:to==null?'':String(to),event_layer:mode,event_radius:String(radius),event_regions:String(regions)});},[position,from,to,mode,radius,regions]);
  useEffect(()=>{if(data){setFrom(v=>Math.min(v,data.t_max));setTo(v=>v==null?null:Math.min(v,data.t_max));}},[data]);
  const end=to==null?data?.t_max||0:Math.min(to,data?.t_max||to);
  const events=useMemo(()=>data?filterCombat(data.events,players,lineup,from,end):[],[data,players.join(','),lineup,from,end]);
  const plotted=events.filter(e=>eventXY(e,position));
  const signature=events.map(e=>e.id).join(',');
  useEffect(()=>setNearby(null),[signature,position]);
  const dots=plotted.map(e=>{const [x,y]=eventXY(e,position)!;return {x,y,r:.7,opacity:.8};});
  const map=data && <div className="ev-interactive-map"><TacticalMap geometry={data.geometry} points={dots} mode={mode} radius={radius}/>{regions && <RegionOverlay data={data}/>}
    {mode==='dots' && plotted.map(e=>{const [x,y]=ribToPlot(...eventXY(e,position)!,data.geometry.bounds.min,data.geometry.bounds.max,data.geometry.map_name);return <button className="ev-hit" key={e.id} style={{left:`${x}%`,top:`${y}%`}} title={`${e.t.toFixed(1)}s ${e.actor_name} → ${e.target_name}`} aria-label={`查看 ${e.actor_name} ${e.t.toFixed(1)} 秒附近事件`} onClick={()=>{setNearby(plotted.filter(other=>{const [ox,oy]=ribToPlot(...eventXY(other,position)!,data.geometry.bounds.min,data.geometry.bounds.max,data.geometry.map_name);return Math.hypot(ox-x,oy-y)<=2;}).map(other=>other.id));}}/>;})}</div>;
  return <div className="ev-combat"><div className="ev-tools"><label>观察位置<select aria-label="交火位置口径" value={position} onChange={e=>setPosition(e.target.value as EventPosition)}><option value="target">敌方死亡位置</option><option value="actor">我方出手位置</option></select></label><label>图层<select aria-label="交火图层" value={mode} onChange={e=>setMode(e.target.value as 'heat'|'dots')}><option value="heat">热力图</option><option value="dots">散点图</option></select></label><label className="ev-check"><input type="checkbox" checked={regions} onChange={e=>setRegions(e.target.checked)}/>区域边界</label></div>
    {data && <CustomRegionEditor key={data.geometry.map_name} geometry={data.geometry} onApplied={()=>setRegions(true)}/>}
    <p className="ev-note">同一批我方击杀的两个位置 · 不应用站位存活人数或阵型筛选</p>
    <Status loading={loading} error={error} retry={retry}/>
    {!loading && !error && data && <><div className="ev-combat-grid"><div><MapSize>{map}</MapSize><div className="ev-range"><button aria-pressed={from===0 && to==null} onClick={()=>{setFrom(0);setTo(null);}}>整回合</button><label>从<input aria-label="交火开始秒" type="number" min={0} max={end} value={from} onChange={e=>setFrom(Math.max(0,Math.min(end,Number(e.target.value))))}/></label><label>到<input aria-label="交火结束秒" type="number" min={from} max={data.t_max} value={end} onChange={e=>setTo(Math.max(from,Math.min(data.t_max,Number(e.target.value))))}/></label><span>秒</span></div>
      <label className="ev-slider">起点<input aria-label="交火范围起点" type="range" min={0} max={data.t_max} value={from} onChange={e=>setFrom(Math.min(end,Number(e.target.value)))}/></label><label className="ev-slider">终点<input aria-label="交火范围终点" type="range" min={0} max={data.t_max} value={end} onChange={e=>setTo(Math.max(from,Number(e.target.value)))}/></label>
      {mode==='heat' && <label className="ev-slider">平滑<input aria-label="交火热力平滑" type="range" min={1} max={5} step={.2} value={radius} onChange={e=>setRadius(Number(e.target.value))}/></label>}</div>
      <div className="ev-summary"><h3>交火样本</h3><dl><dt>击杀事件</dt><dd>{events.length}</dd><dt>涉及回合</dt><dd>{sourceRounds(data,events).length}</dd><dt>可定位事件</dt><dd>{plotted.length}</dd><dt>坐标缺失</dt><dd>{events.length-plotted.length}</dd><dt>未分区事件</dt><dd>{events.filter(e=>eventRegion(e,position)==='unknown').length}</dd></dl><p>选中 {players.length} 位我方选手。每次击杀计一次；敌方死亡位置始终对应所选选手完成的击杀。</p><p>热力颜色为当前样本相对密度，不表示击杀成功率。</p></div></div>
      <p className="ev-note">{custom.mode==='custom'?'当前使用自定义二维区域；重叠与未覆盖位置记为未分区。':'默认按官方与社区常用报点划分二维区域；重叠、越界与未覆盖位置记为未分区。'}{data.missing_rounds>0 && ` 有 ${data.missing_rounds} 个回合缺少可用事件数据。`}</p>
      {nearby && <button className="ev-enlarge" onClick={()=>setNearby(null)}>查看全部事件（当前为附近 {nearby.length} 次）</button>}
      <EventList data={data} events={nearby?events.filter(e=>nearby.includes(e.id)):events} onOpenReplay={onOpenReplay}/></>}
  </div>;
}

export function TempoEvidence({query,initial,onStateChange,onOpenReplay}: {query:AnalysisQuery|null;initial:State;onStateChange:(q:State)=>void;onOpenReplay:OpenReplay}) {
  const loaded=useEvents(query),custom=useCustomRegions(query?.map||'');
  const {error,loading,retry}=loaded;
  const data=useMemo(()=>applyCustomRegions(loaded.data,custom),[loaded.data,custom.mode,custom.regions]);
  const [selected,setSelected]=useState<string[]|null>(initial.tempo_players!==undefined && initial.tempo_players!=='all'?initial.tempo_players.split(',').filter(Boolean):null);
  const [position,setPosition]=useState<EventPosition>(initial.tempo_position==='actor'?'actor':'target');
  const [percent,setPercent]=useState(initial.tempo_percent==='true');
  const [region,setRegion]=useState(initial.tempo_region||''),[bin,setBin]=useState<number|null>(initial.tempo_bin!==undefined && initial.tempo_bin!==''?Number(initial.tempo_bin):null),[site,setSite]=useState(initial.tempo_site||'');
  const cb=useRef(onStateChange);cb.current=onStateChange;
  useEffect(()=>{cb.current({tempo_position:position,tempo_percent:String(percent),tempo_region:region,tempo_bin:bin==null?'':String(bin),tempo_site:site,tempo_players:selected==null?'all':selected.join(',')});},[selected,position,percent,region,bin,site]);
  const players=selected ?? data?.players.map(p=>p.player_id) ?? [];
  const attacks=data?.rounds.filter(r=>r.side==='atk')||[];
  const plants=data?.events.filter(e=>e.kind==='plant' && e.side==='atk')||[];
  const kills=data?.events.filter(e=>e.kind==='kill' && e.side==='atk' && players.includes(e.actor_id))||[];
  const bins=timeBins([...plants,...kills]);
  const sites=data?[...data.regions.sites].sort((a,b)=>a.id.localeCompare(b.id)):[];
  const groupRank:Record<string,number>={A:0,B:1,C:2,Mid:3,"Attacker Side":4,"Defender Side":5,"自定义":6,"未分区":7};
  const evidenceRef=useRef<HTMLDivElement>(null);
  useEffect(()=>{if(site||region)requestAnimationFrame(()=>evidenceRef.current?.scrollIntoView({behavior:"smooth",block:"nearest"}));},[site,region,bin]);
  const labels=data?[...data.regions.regions,{id:'unknown',name:'未分区',group:'未分区',original_name:'Unknown',polygon:[]}].sort((a,b)=>(groupRank[a.group]??6)-(groupRank[b.group]??6)||a.name.localeCompare(b.name)):[];
  const visibleRegions=labels.filter(r=>kills.some(e=>eventRegion(e,position)===r.id));
  const evidence=site ? plants.filter(e=>(site==='all' || e.site===site) && (bin==null || inBin(e,bin))) : region ? kills.filter(e=>(region==='all'||eventRegion(e,position)===region) && (bin==null||inBin(e,bin))) : [];
  return <section className="ev-tempo" aria-label="包点与区域节奏"><header><span className="eyebrow">区域事件 · rib.gg</span><h2>区域事件时间分布</h2><p>按包点与区域拆解事件发生时间；行动开始为 0 秒，每格 10 秒。点击数字查看来源。</p></header><Status loading={loading} error={error} retry={retry}/>
    {!loading && !error && data && (attacks.length ? <>
      <h3>各包点下包节奏</h3><p className="ev-note">{attacks.length} 个进攻回合 · {plants.length} 次有效下包 · {attacks.length-new Set(plants.map(e=>e.round_key)).size} 回合未下包。占比以全部有效下包为分母，不受下方击杀选手筛选影响。</p>
      <div className="ev-site-cards">{[...sites,{id:'unknown',name:'未归属'}].map(s=>{const es=plants.filter(e=>e.site===s.id), median=medianTime(es);return <button key={s.id} aria-pressed={site===s.id && bin==null} onClick={()=>{setSite(s.id);setRegion('');setBin(null);}}><span>{s.name}</span><strong>{es.length}<small> 次</small></strong><span>{plants.length?(es.length/plants.length*100).toFixed(1):'0'}% · 中位 {median==null?'—':median.toFixed(1)+'s'}</span></button>;})}</div>
      <details className="ev-unplanted"><summary>未下包回合 · {attacks.length-new Set(plants.map(e=>e.round_key)).size} 回合</summary><div className="ev-rounds">{attacks.filter(r=>!plants.some(e=>e.round_key===r.key)).map(r=><button key={r.key} data-round-key={r.key} onClick={()=>onOpenReplay(r.map_id,r.round_num)}>{r.opponent} · {r.map_id} R{r.round_num}</button>)}</div></details>
      <div className="ev-scroll"><table className="ev-matrix"><thead><tr><th>包点 / 时间</th>{bins.map(b=><th key={b}>{b}–{b+10}s</th>)}</tr></thead><tbody>{[...sites,{id:'unknown',name:'未归属'}].map(s=><tr key={s.id}><th>{s.name}</th>{bins.map(b=>{const count=plants.filter(e=>e.site===s.id && inBin(e,b)).length;return <td key={b}><button disabled={!count} aria-label={`${s.name} ${b} 到 ${b+10} 秒 ${count} 次下包`} className={count?'ev-cell-active':''} aria-pressed={site===s.id && bin===b} onClick={()=>{setSite(s.id);setRegion('');setBin(b);}}>{count||'—'}</button></td>;})}</tr>)}</tbody></table></div>
      <h3>各区域击杀节奏</h3><CustomRegionEditor key={data.geometry.map_name} geometry={data.geometry} onApplied={()=>{setRegion('');setBin(null);}}/><div className="ev-tools"><label>区域归属<select aria-label="节奏区域口径" value={position} onChange={e=>{setPosition(e.target.value as EventPosition);setRegion('');setBin(null);}}><option value="target">敌方死亡区域</option><option value="actor">我方出手区域</option></select></label><label>显示<select aria-label="节奏显示单位" value={percent?'percent':'count'} onChange={e=>setPercent(e.target.value==='percent')}><option value="count">事件数</option><option value="percent">区域内时间占比</option></select></label><button onClick={()=>setSelected(null)}>全选选手</button><button onClick={()=>setSelected([])}>清空选手</button></div>
      {selected && selected.some(id=>!data.players.some(p=>p.player_id===id)) && <p className="ev-note">部分已选选手不在当前比赛范围内；可全选当前选手重新研究。</p>}
      <div className="ev-player-picks">{data.players.map(p=><button key={p.player_id} aria-pressed={players.includes(p.player_id)} onClick={()=>setSelected(players.includes(p.player_id)?players.filter(id=>id!==p.player_id):[...players,p.player_id])}>{p.name}</button>)}</div>
      <p className="ev-note">{kills.length} 次击杀 · {new Set(kills.map(e=>e.round_key)).size} 个回合 · {kills.filter(e=>eventRegion(e,position)==='unknown').length} 次未分区（含坐标缺失）。时间区间左闭右开；超过 180 秒的空时间箱省略，实际事件仍逐箱展示。</p>
      <div className="ev-scroll"><table className="ev-matrix"><thead><tr><th>区域 / 样本数</th>{bins.map(b=><th key={b}>{b}–{b+10}s</th>)}</tr></thead><tbody>{visibleRegions.map(r=>{const es=kills.filter(e=>eventRegion(e,position)===r.id);return <tr key={r.id}><th><button onClick={()=>{setRegion(r.id);setSite('');setBin(null);}}>{r.name} · {es.length}</button></th>{bins.map(b=>{const count=es.filter(e=>inBin(e,b)).length;return <td key={b}><button disabled={!count} className={count?'ev-cell-active':''} style={count?{background:`color-mix(in srgb, var(--brand) ${15+Math.round(count/es.length*35)}%, var(--bg-1))`}:undefined} aria-label={`${r.name} ${b} 到 ${b+10} 秒 ${count} 次击杀`} aria-pressed={region===r.id && bin===b} onClick={()=>{setRegion(r.id);setSite('');setBin(b);}}>{count?(percent?(count/es.length*100).toFixed(0)+'%':count):'—'}</button></td>;})}</tr>;})}</tbody></table></div>
      {!kills.length && <p className="ev-note">当前选手范围没有进攻击杀事件。</p>}
      <details className="ev-region-detail"><summary>查看地图分区与口径 · {data.regions.version}</summary><p className="ev-note">{custom.mode==='custom'?'显示自定义区域。未覆盖、重叠或无坐标的事件保留为未分区。':'绿色边界为默认官方/社区常用报点分区。未覆盖、重叠或无坐标的事件不会强行归入最近地名。'}</p><MapSize><div className="ev-interactive-map"><TacticalMap geometry={data.geometry} points={[]} compact/><RegionOverlay data={data}/></div></MapSize></details>
      {data.missing_rounds>0 && <p role="status">另有 {data.missing_rounds} 个回合缺少可用事件数据，未纳入上述分母。</p>}
      {(site||region) && <div className="ev-selected-evidence" ref={evidenceRef}><div className="ev-tools"><h3>{site?(site==='unknown'?'未归属包点':site+' 包点'):labels.find(r=>r.id===region)?.name} · {bin==null?'全部时间':`${bin}–${bin+10}s`}</h3><button onClick={()=>{setSite('');setRegion('');setBin(null);}}>关闭明细</button></div><EventList data={data} events={evidence} onOpenReplay={onOpenReplay}/></div>}
    </> : <p className="ev-status">当前筛选没有可用的进攻回合。请选择进攻或全部攻防，并确认比赛范围。</p>)}
  </section>;
}
