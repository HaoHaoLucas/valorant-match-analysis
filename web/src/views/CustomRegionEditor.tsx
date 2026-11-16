import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type PointerEvent } from 'react';
import type { EventRegion, MapGeometry } from '../api';
import { TacticalMap } from '../components/TacticalMap';
import { emptyRegionSet, isRectangle, nameError, parseRegionSet, rectangle, regionStorageKey, validPolygon, type CustomRegionSet, type Point } from '../lib/customRegions';
import './CustomRegionEditor.css';

const CHANGED='fieldwork-regions-changed';
function subscribe(listener:()=>void) {
  window.addEventListener(CHANGED,listener);window.addEventListener('storage',listener);
  return ()=>{window.removeEventListener(CHANGED,listener);window.removeEventListener('storage',listener);};
}
function read(map:string) {try{return localStorage.getItem(regionStorageKey(map));}catch{return null;}}

export function useCustomRegions(map:string) {
  const raw=useSyncExternalStore(subscribe,()=>read(map),()=>null);
  const parsed=useMemo(()=>{try{return {value:parseRegionSet(raw),error:''};}catch(e){return {value:emptyRegionSet(),error:String((e as Error).message)};}},[raw]);
  function commit(change:(previous:CustomRegionSet)=>CustomRegionSet) {
    const previous=parseRegionSet(localStorage.getItem(regionStorageKey(map)));
    const next=change(previous);parseRegionSet(JSON.stringify(next));
    localStorage.setItem(regionStorageKey(map),JSON.stringify(next));
    window.dispatchEvent(new Event(CHANGED));
  }
  return {...parsed.value,error:parsed.error,commit};
}

export function CustomRegionEditor({geometry,onApplied}: {geometry:MapGeometry;onApplied?:()=>void}) {
  const map=geometry.map_name,store=useCustomRegions(map),dialog=useRef<HTMLDialogElement>(null);
  const [open,setOpen]=useState(false),[draft,setDraft]=useState<Point[]|null>(null),[name,setName]=useState(''),[editing,setEditing]=useState<string|null>(null);
  const [error,setError]=useState(''),[message,setMessage]=useState('');
  const [tool,setTool]=useState<'rectangle'|'polygon'>('rectangle'),[closed,setClosed]=useState(false);
  const anchor=useRef<Point|null>(null),nameInput=useRef<HTMLInputElement>(null),deleted=useRef<EventRegion|null>(null);
  useEffect(()=>{if(open)dialog.current?.showModal();},[open]);
  useEffect(()=>{dialog.current?.close();setOpen(false);reset();deleted.current=null;},[map]);
  const reset=()=>{setDraft(null);setClosed(false);setName('');setEditing(null);setError('');anchor.current=null;};
  const start=()=>{reset();setMessage('');setOpen(true);};
  function coords(e:PointerEvent<SVGSVGElement>):Point {
    const box=e.currentTarget.getBoundingClientRect();
    return [Math.max(0,Math.min(100,(e.clientX-box.left)/box.width*100)),Math.max(0,Math.min(100,(e.clientY-box.top)/box.height*100))].map(v=>Math.round(v*100)/100) as Point;
  }
  function save() {
    if(tool==='polygon' && !closed){setError('请先点击“闭合区域”，再保存。');return;}
    if (!draft || !validPolygon(draft)) {setError('边界无效：至少需要 3 个点，不能交叉、重叠或面积过小。');return;}
    const problem=nameError(name,store.regions,editing||undefined);if(problem){setError(problem);nameInput.current?.focus();return;}
    const region:EventRegion={id:editing || `custom-${crypto.randomUUID()}`,name:name.trim(),original_name:name.trim(),group:'自定义',polygon:draft};
    try {
      store.commit(previous=>{
        const duplicate=nameError(name,previous.regions,editing||undefined);if(duplicate)throw Error(duplicate);
        if (editing && !previous.regions.some(r=>r.id===editing)) throw Error('这个区域已被删除，请新建区域。');
        const regions=editing?previous.regions.map(r=>r.id===editing?region:r):[...previous.regions,region];
        if(regions.length>64)throw Error('每张地图最多保存 64 个区域。');
        return {version:1,mode:'custom',regions};
      });
      reset();setMessage(`已保存「${region.name}」，当前统计已使用我的区域。`);onApplied?.();
    } catch(e) {setError(`未保存：${(e as Error).message}`);}
  }
  function remove(region:EventRegion) {
    try {store.commit(previous=>({...previous,regions:previous.regions.filter(r=>r.id!==region.id)}));deleted.current=region;reset();setMessage(`已删除「${region.name}」，可以撤销。`);onApplied?.();}catch(e){setError(`未删除：${(e as Error).message}`);}
  }
  function undo() {
    const region=deleted.current;if(!region)return;
    try {store.commit(previous=>{
      if(previous.regions.some(r=>r.id===region.id))return previous;
      const problem=nameError(region.name,previous.regions);if(problem)throw Error(problem);
      return {...previous,regions:[...previous.regions,region]};
    });deleted.current=null;setMessage('已恢复区域。');onApplied?.();}catch(e){setError((e as Error).message);}
  }
  function closePolygon() {
    if(!validPolygon(draft)){setError('无法闭合：至少需要 3 个点，边界不能交叉、重叠或面积过小。');return;}
    setClosed(true);setError('');nameInput.current?.focus();
  }
  function addPoint(point:Point) {
    if(closed){setError('区域已闭合，可调整下方顶点坐标，或点击“重画边界”。');return;}
    if((draft?.length||0)>=64){setError('每个区域最多 64 个顶点。');return;}
    setDraft(previous=>[...(previous||[]),point]);setError('');
  }
  const edges=tool==='rectangle' && draft?.length===4 ? [draft[0][0],draft[0][1],draft[2][0],draft[2][1]] : [20,20,40,40];
  function changeEdge(index:number,value:number) {
    const values=[...edges];values[index]=Math.max(0,Math.min(100,value));
    setDraft([[values[0],values[1]],[values[2],values[1]],[values[2],values[3]],[values[0],values[3]]]);
  }
  return <><div className="cr-toolbar"><label>区域方案<select aria-label="区域方案" value={store.mode} onChange={e=>{try{const mode=e.target.value as 'system'|'custom';store.commit(previous=>({...previous,mode}));setError('');onApplied?.();}catch(err){setError((err as Error).message);}}}><option value="system">系统区域</option><option value="custom">我的区域（{store.regions.length}）</option></select></label><button type="button" onClick={start}>框选并命名区域</button><span>按地图保存在当前浏览器</span></div>
    {!open && (error||store.error) && <p role="alert" className="cr-error">{error||store.error}</p>}
    {!open && store.mode==='custom' && !store.regions.length && <p className="ev-note">这张地图还没有自定义区域。点击“框选并命名区域”开始绘制，或切回系统区域。</p>}
    <dialog ref={dialog} className="fw-dialog cr-dialog" onClose={()=>{setOpen(false);anchor.current=null;}}><header><div><span className="eyebrow">{map.toUpperCase()} / 我的区域</span><h2>框选并命名区域</h2></div><button aria-label="关闭区域编辑器" onClick={()=>dialog.current?.close()}>×</button></header>
      {open && <><p className="cr-instructions">矩形：按住拖动。多边形：沿边缘依次点击，最后点击起点或“闭合区域”，适合斜边、转角和不规则区域。多个区域重叠的位置记为未分区。</p>
      <div className="cr-tools"><label>绘制方式 <select aria-label="绘制方式" value={tool} onChange={e=>{setTool(e.target.value as 'rectangle'|'polygon');setDraft(null);setClosed(false);setError('');anchor.current=null;}}><option value="rectangle">矩形</option><option value="polygon">多边形</option></select></label>
        {tool==='polygon' && <><button type="button" disabled={!draft?.length} onClick={()=>{setDraft(draft?.slice(0,-1)||null);setClosed(false);setError('');}}>撤销上一点</button><button type="button" disabled={closed || (draft?.length||0)<3} onClick={closePolygon}>闭合区域</button><span>{draft?.length||0} / 64 个顶点 · {closed?'已闭合':'待闭合'}</span></>}
        <button type="button" onClick={()=>{setDraft(null);setClosed(false);setError('');}}>重画边界</button>
      </div><div className="cr-layout"><div><div className="cr-map"><TacticalMap geometry={geometry} points={[]} compact/>
        <svg className="cr-draw" viewBox="0 0 100 100" aria-label={tool==='polygon'?'逐点绘制地图区域':'拖动框选地图区域'} onPointerDown={e=>{if(e.button!==0 && e.pointerType==='mouse')return;e.preventDefault();const point=coords(e);if(tool==='polygon'){const first=draft?.[0],box=e.currentTarget.getBoundingClientRect();if(!closed && first && (draft?.length||0)>=3 && Math.hypot((point[0]-first[0])*box.width/100,(point[1]-first[1])*box.height/100)<=12)closePolygon();else addPoint(point);return;}anchor.current=point;setDraft(rectangle(point,point));setError('');e.currentTarget.setPointerCapture(e.pointerId);}} onPointerMove={e=>{if(anchor.current)setDraft(rectangle(anchor.current,coords(e)));}} onPointerUp={e=>{if(!anchor.current)return;const next=rectangle(anchor.current,coords(e));anchor.current=null;setDraft(next);if(e.currentTarget.hasPointerCapture(e.pointerId))e.currentTarget.releasePointerCapture(e.pointerId);if(!validPolygon(next))setError('框选范围太小，请重新拖动。');else nameInput.current?.focus();}} onPointerCancel={()=>{anchor.current=null;if(tool==='rectangle')setDraft(null);}}>
          {store.regions.map((r,i)=><g key={r.id} className={editing===r.id?'cr-existing is-editing':'cr-existing'}><polygon points={r.polygon.map(p=>p.join(',')).join(' ')}/><text x={r.polygon[0][0]+.8} y={r.polygon[0][1]+2.5}>{i+1}. {r.name}</text></g>)}
          {draft && (tool==='polygon' && !closed ? <polyline className="cr-draft cr-open" points={draft.map(p=>p.join(',')).join(' ')}/> : <polygon className="cr-draft" points={draft.map(p=>p.join(',')).join(' ')}/>)}
          {tool==='polygon' && draft?.map((p,i)=><circle key={i} className={i===0?'cr-vertex cr-first':'cr-vertex'} cx={p[0]} cy={p[1]} r={i===0?1:.65}/>)}
        </svg></div><details className="cr-coordinates"><summary>精确调整范围 / 键盘输入</summary>{tool==='rectangle'?<div>{['左边界','上边界','右边界','下边界'].map((label,i)=><label key={label}>{label} %<input aria-label={label} type="number" min={0} max={100} step={.1} value={edges[i]} onChange={e=>changeEdge(i,Number(e.target.value))}/></label>)}</div>:<><ol className="cr-vertices">{draft?.map((p,i)=><li key={i}><span>点 {i+1}</span>{(['X','Y'] as const).map((axis,j)=><label key={axis}>{axis} %<input aria-label={`顶点 ${i+1} ${axis}`} type="number" min={0} max={100} step={.1} value={p[j]} onChange={e=>{const value=Math.max(0,Math.min(100,Number(e.target.value)));setDraft(previous=>previous?.map((v,k)=>k===i?[j===0?value:v[0],j===1?value:v[1]]:v)||null);setError('');}}/></label>)}</li>)}</ol><button className="cr-add-point" type="button" disabled={closed || (draft?.length||0)>=64} onClick={()=>addPoint([50,50])}>添加顶点坐标</button></>}</details></div>
        <aside><form onSubmit={e=>{e.preventDefault();save();}}><h3>{editing?'调整区域':'新建区域'}</h3><label htmlFor={`region-name-${map}`}>区域名称</label><input ref={nameInput} id={`region-name-${map}`} aria-label="区域名称" placeholder="例如：A 主道、B 点入口" maxLength={40} value={name} onChange={e=>setName(e.target.value)}/><div className="cr-actions"><button className="cr-save" type="submit">{editing?'保存修改':'保存区域'}</button><button type="button" onClick={()=>{reset();setMessage('');}}>重新开始</button></div></form>
          {(error||store.error) && <p role="alert" className="cr-error">{error||store.error}</p>}{message && <p role="status" className="cr-message">{message}</p>}{deleted.current && <button className="cr-undo" onClick={undo}>撤销删除</button>}
          <h3>已保存 · {store.regions.length}</h3><ol className="cr-list">{store.regions.map((r,i)=><li key={r.id}><strong>{i+1}. {r.name}</strong><div><button onClick={()=>{setEditing(r.id);setName(r.name);setDraft(r.polygon);setTool(isRectangle(r.polygon)?'rectangle':'polygon');setClosed(true);setError('');setMessage('');nameInput.current?.focus();}}>调整 / 重命名</button><button aria-label={`删除 ${r.name}`} onClick={()=>remove(r)}>删除</button></div></li>)}</ol>
          <p className="cr-footnote">保存后，交火图与区域击杀节奏会使用这套边界。区域属于本浏览器的 {map} 地图，刷新后仍保留。</p>
        </aside></div></>}
    </dialog></>;
}
