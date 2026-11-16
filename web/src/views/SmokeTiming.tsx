import {abilityHref, boundaryText, type EnrichmentPayload, type Evidence, type UtilityInstance} from '../lib/enrichment';
import {useEffect, useState} from 'react';
import {EvidencePlayer} from './EnrichmentReviewQueue';

const names:Record<string,string>={'dark-cover':'Omen · Dark Cover',cove:'Harbor · Cove','poison-cloud':'Viper · Poison Cloud','cyber-cage':'Cypher · Cyber Cage'};
const states:Record<string,string>={geometry_linked:'已关联烟位',ambiguous_geometry:'烟位归属有歧义',point_only:'已有位置候选，烟体轮廓未知',path_only:'仅观测到路径',no_supported_geometry:'缺少可靠烟位'};
const reasons:Record<string,string>={mechanism_calibration_missing:'缺少经过核验的机制参数与标定',attribution_unresolved:'归属未确定',
  activation_event_missing:'缺少开启事件',match_patch_unverified:'比赛版本未核验',metric_scale_unverified:'地图距离单位未核验',
  launch_semantics_unverified:'RIB 事件与发射阶段尚未核验',exact_cast_unresolved:'具体施放未确定',
  height_uncertainty_unbounded:'高度或下落影响尚未确定',metric_distance_missing_or_stale:'距离标定缺失或几何已修改',
  calibration_alignment_changed:'对齐更新，标定需要重新核对',agent_ability_conflict:'特工与技能冲突',cast_identity_conflict:'施放归属冲突',
  independent_boundary_conflict:'机制推算与独立生效观测冲突，已停止填入推算时间'};

export function SmokeTimingSummary({data,onEvidence,onOpen}:{data:EnrichmentPayload;onEvidence:(e:Evidence)=>void;onOpen:(u:UtilityInstance)=>void}) {
  const [cue,setCue]=useState<Evidence|null>(null);
  useEffect(()=>setCue(null),[data.map_id,data.round_num]);
  const timing=data.smoke_timing;
  if(!timing || timing.status==='not_processed')return null;
  if(timing.status==='error')return <p role="alert">烟机制数据暂不可用：{timing.reason}。其他回放数据仍可查看。</p>;
  const linked=timing.cast_ledger.filter(c=>c.status==='geometry_linked').length;
  const points=timing.cast_ledger.filter(c=>c.status==='point_only').length;
  return <details className="ve-smoke-timing"><summary>烟数据处理记录 · {timing.cast_ledger.length} 条线索 · {linked} 条已关联烟位{points>0 && ` · ${points} 条仅有位置候选`}</summary>
    <p>线索可能对应部署或再次操作，不等于烟实例数。参数缺失保留未知；推算与实测分别展示。</p>
    <ul>{timing.cast_ledger.map(c=>{
      const instance=timing.instances.find(i=>c.instance_ids.includes(i.instance_id));
      const item=data.utility_instances.find(u=>instance?.utility_ids.includes(u.id));
      const observation=data.ability_observations?.find(o=>o.cast_id===c.cast_id);
      return <li key={c.cast_id}><strong>{data.players.find(p=>p.player_id===c.player_id)?.name} · {names[c.ability_id]}</strong>
        <p>RIB {(c.action_ms/1000).toFixed(3)} s · {states[c.status] || c.status}</p>
        <div className="ve-actions">{item && <button onClick={()=>onOpen(item)}>查看烟位与时间</button>}
          {!!c.point_ids?.length && observation && <a href={abilityHref(data.map_id,data.round_num,observation)}>查看位置候选与证据</a>}
          {c.independent_position_ids?.map(id=><a key={id} href={`/?view=replay&map=${data.map_id}&round=${data.round_num}&smoke_position=${encodeURIComponent(id)}`}>查看独立烟位证据</a>)}
          {c.evidence[0] && <button onClick={()=>{setCue(c.evidence[0]);onEvidence(c.evidence[0]);}}>定位施放线索视频</button>}</div></li>;
    })}</ul>
    {cue && <div aria-label="烟施放线索视频"><EvidencePlayer evidence={cue} onFrame={onEvidence}/></div>}
  </details>;
}

export function SmokeTimingDetail({item,data,onEvidence}:{item:UtilityInstance;data:EnrichmentPayload;onEvidence:(e:Evidence)=>void}) {
  const row=data.smoke_timing?.instances.find(i=>i.utility_ids.includes(item.id));
  if(!row)return null;
  const bounds=(v:[number,number])=>boundaryText({earliest_ms:v[0],latest_ms:v[1]});
  return <section className="ve-smoke-timing" aria-label="烟机制与生效时间"><h4>烟机制与生效时间</h4>
    <p>{row.quality.research_confirmed?'研究精度达标':item.source_active_spans?.length?'已有原视频生效片段 · 完整生命周期另行核对':row.predictions.length?'机制推算 · 待独立验收':row.active_intervals.length?'已有生效观测':'生效时间未知'}{row.model_version && ` · ${row.model_version}`}</p>
    {!!item.source_active_spans?.length && <div aria-label="原视频实测生效片段">
      <p>片段起止是观察范围，不是烟的生成、消散时刻。行动时间附带对齐误差。</p>
      {item.source_active_spans.map(span=><article key={span.reference_id}>
        <p>{span.reviewer_type==='assistant_visual_review'?'助手视觉复核':'用户复核'} · 原视频 {(span.video_start_ms/1000).toFixed(3)}–{(span.video_end_ms/1000).toFixed(3)} s</p>
        <p>行动时间 {(span.action_start_ms/1000).toFixed(3)}–{(span.action_end_ms/1000).toFixed(3)} s · 对齐误差 ±{(span.alignment_error_ms/1000).toFixed(3)} s</p>
        <p>{span.note}</p>{span.evidence.map((ev,i)=><button key={i} onClick={()=>onEvidence(ev)}>生效片段{ i===0?'起点':'终点'}证据</button>)}
      </article>)}
    </div>}
    {row.predictions.map((p,i)=><p key={i}>预计开始：{bounds(p.start)}；预计结束：{p.end?bounds(p.end):'未知'}</p>)}
    {item.lifecycle_events?.filter(e=>e.kind==='activation_start'||e.kind==='activation_end').map(e=><article key={e.id} aria-label="实测遮挡边界">
      <p>{e.kind==='activation_start'?'开始遮挡':'结束遮挡'} · {e.quality.method==='manual'?'视觉复核':'自动观测'}</p>
      {e.video_window_ms && <p>原视频边界：{boundaryText(e.video_window_ms)}</p>}
      <p>行动时间范围：{boundaryText(e.window)}{e.alignment_error_ms!=null && ` · 对齐误差 ±${(e.alignment_error_ms/1000).toFixed(3)} s`}</p>
      <p>单个边界不代表完整生命周期；显示范围包含不确定性。</p>
      {e.evidence.map((ev,i)=><button key={i} onClick={()=>onEvidence(ev)}>边界{ i===0?'前':'后'}原始帧</button>)}
    </article>)}
    {row.reason_codes.length>0 && <ul>{row.reason_codes.map(r=><li key={r}>{reasons[r] || r}</li>)}</ul>}
    <small>时间公式使用对应特工参数。视频中的到达、首次可见和开始遮挡分别记录，未知缺口不补画。</small>
    {row.evidence[0] && <div className="ve-actions"><button onClick={()=>onEvidence(row.evidence[0])}>查看烟位证据</button></div>}
  </section>;
}
