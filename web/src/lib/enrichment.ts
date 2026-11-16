import type { MapGeometry } from '../api';

export type Evidence = { asset_id: string; video_ms: number; frame_ms: number; crop?: [number, number, number, number] | null };
export type Quality = { status: 'candidate' | 'confirmed' | 'unknown'; method: 'observed' | 'inferred' | 'manual'; score: number; time_error_ms: number | null; spatial_error_percent: number | null; reason: string | null };
export type Shape = { kind: 'circle' | 'polygon' | 'polyline'; center: [number, number] | null; radius: number | null; points: [number, number][] };
export type UltObservation = { id: string; player_id: string; start_ms: number; end_ms: number; points: number | null; required: number | null; ready: boolean | null; active: boolean | null; evidence: Evidence[]; quality: Quality };
export type GeometryFrame = { action_ms: number; valid_until_ms: number; geometry: Shape; evidence: Evidence; quality: Quality };
export type Interval = { start_ms: number; end_ms: number };
export type SourceActivitySpan = { video_start_ms:number; video_end_ms:number; action_start_ms:number; action_end_ms:number; alignment_error_ms:number; evidence:Evidence[]; reviewer:string; reviewer_type:'human'|'assistant_visual_review'; reference_id:string; note:string; quality:Quality };
export type BoundaryWindow = { earliest_ms: number | null; latest_ms: number | null };
export type SmokeAppearance = {semantics:'minimap_body_appearance_proxy';video_window_ms:BoundaryWindow;action_window_ms:BoundaryWindow;evidence:Evidence[]};
export type OmenArrivalEstimate = {
  path_id: string; cast_id: string; player_id: string; status: 'inferred' | 'unknown'; reason: string;
  travel_ms?: number; predicted_action_ms?: number; predicted_video_ms?: number | null;
  predicted_video_window_ms?: BoundaryWindow; time_compatible?: boolean | null;
  source_corridor_compatible?: boolean; alignment_error_ms?: number; model_tolerance_ms?: number;
};
export type LifecycleEvent = { id: string; kind: 'marker' | 'first_seen' | 'expanded' | 'deployed' | 'activation_start' | 'activation_end' | 'occluded' | 'last_seen'; window: BoundaryWindow; video_window_ms?: BoundaryWindow | null; alignment_error_ms?: number | null; observation_error_ms?: number | null; evidence: Evidence[]; quality: Quality };
export type AttributionCandidate = { cast_id: string; player_id: string; ability_id: string; reason: string; retained?: boolean; rejection_reason?: string | null; time_delta_window?: BoundaryWindow | null; evidence?: Evidence[] };
export type Attribution = { status: 'unknown' | 'ambiguous' | 'inferred' | 'reviewed'; method: 'rule' | 'manual'; group_id: string; candidates: AttributionCandidate[]; evidence: Evidence[]; reason: string; features: Record<string, unknown> };
export type UtilityInstance = { id: string; ability_id: string | null; player_id: string | null; category: 'smoke' | 'wall'; cast_id: string | null; deployed_ms: number | null; activation_state?: 'unknown' | 'preview' | 'deployed' | 'active'; visual_status?: 'candidate' | 'observed' | 'reviewed' | 'unknown'; observed_intervals?: Interval[]; active_intervals: Interval[]; geometry_frames: GeometryFrame[]; evidence: Evidence[]; quality: Quality; attribution?: Attribution | null; lifecycle_events?: LifecycleEvent[]; possible_active_intervals?: Interval[]; lifecycle_quality?: Quality | null; source_active_spans?: SourceActivitySpan[]; alignment_version?: string | null; component_ids?: string[]; legacy_ids?: string[]; compatible_ability_ids?: string[] };
export type RibPoint = { x: number; y: number };
export type RibDirection = { dx: number; dy: number; snapshot_id?: string | null; snapshot_dt_ms?: number | null };
export type AbilitySpatialSample = {
  video_ms: number; action_ms: number | null; alignment_error_ms: number | null;
  observation_error_ms: number | null; point: [number, number];
};
export type AbilityVisualSpatial = {
  id: string; kind: 'point' | 'path' | 'direction'; coordinate_space: 'plot_percent'; map_asset_version: string;
  samples: AbilitySpatialSample[]; direction?: RibDirection | null; alignment_version: string | null;
  evidence: Evidence[]; quality: Quality;
  association: { status: Attribution['status']; candidate_cast_ids: string[]; reason: string };
};
export type AbilityObservation = {
  id: string; cast_id: string; player_id: string; agent: string | null; ability_id: string;
  family: 'point' | 'projectile' | 'directional' | 'movement' | 'self' | 'trap' | 'ultimate' | 'unknown';
  cast_action_ms: number; cast_video_ms: number | null; cast_video_window_ms?: BoundaryWindow | null;
  alignment_error_ms: number | null; cast_pos_rib: RibPoint | null; direction_rib: RibDirection | null;
  trajectory_rib: RibPoint[]; evidence: Evidence[]; quality: Quality; provenance: 'rib_cast' | 'visual' | 'manual';
  visual_status: 'unobserved' | 'candidate' | 'observed' | 'reviewed'; event_role: 'cast_source' | 'movement_sample' | 'repeat_observation' | 'unknown';
  repeat_group_id: string | null; canonical_cast_id: string | null; source_event_ids: string[]; alignment_version: string | null; reason: string;
  visual_spatial?: AbilityVisualSpatial[];
};
export type EnrichmentRecord = UltObservation | UtilityInstance;
export type Collection = 'ultimate_timeline' | 'utility_instances';
export type RibCast = { id: string; action_ms: number; player_id: string; ability_id: string; category: 'smoke' | 'wall' };
export type ReviewChange = { expected_revision: number; generation: string; operation: 'upsert' | 'delete' | 'revert'; collection?: Collection; record_id?: string; record?: EnrichmentRecord; revert_revision?: number; note: string; attribution_group_id?: string };
export type EnrichmentPayload = {
  smoke_locations?: {version:string;generation:string;revision:number;status:string;acceptance:string;model_sha256:string|null;rows:SmokeLocation[];attribution_policy_version?:string;omen_time_window?:{lookback_ms:number;forward_allowance_ms:number};raw_position_count?:number;instance_count?:number;instance_grouping?:{status:string;version?:string;conflicts:unknown[]}};
  smoke_casts?: (RibCast & {agent:string;mechanism:string;cast_pos_rib?:{x:number;y:number}|null;cast_pos_plot_percent?:[number,number]|null;position_ids:string[];candidate_position_ids:string[];status:string;video_coverage?:{status:'covered'|'uncovered'|'unknown';reason:string;segment_kinds?:string[]}})[];
  smoke_positions?: EnrichmentPayload['smoke_position_candidates'];
  omen_smokes?: OmenSmokes;
  omen_locations?: OmenLocations;
  omen_smokes_candidate?: OmenSmokes;
  omen_smokes_legacy?: OmenSmokes;
  provisional_omen_timing?: {status:string;rows:{cast_id:string;predictions:{position_id:string;candidate_activation_action_ms:number;estimated_arrival_action_ms:number;total_error_ms:null}[]}[]};
  smoke_position_candidates?: (AbilityVisualSpatial & {position_basis:'terminal_marker'|'smoke_body'|'unclassified';landing_status?:'body_supported'|'marker_inferred'|'needs_review';center_basis?:string|null;supporting_path_ids?:string[];first_observation:'appearance_candidate'|'left_censored';compatible_ability_ids:string[];legacy_ids:string[];appearance?:SmokeAppearance|null})[];
  status: 'available' | 'absent'; map_id: string; round_num: number; generation: string; revision: number;
  action_end_ms: number; attacker_team: string; geometry: MapGeometry;
  players: { player_id: string; name: string; team: string; team_name: string; agent: string }[];
  positions: { player_id: string; action_ms: number; valid_until_ms: number; x: number; y: number }[];
  ultimate_timeline: UltObservation[]; utility_instances: UtilityInstance[]; ability_observations: AbilityObservation[];
  casts?: RibCast[];
  omen_arrivals?: { version: string; status: string; records: OmenArrivalEstimate[] };
  smoke_timing?: SmokeTiming;
  source: { video_url?: string; asset_id?: string; [key: string]: unknown };
  coverage: Record<string, unknown>;
  alignment?: { video_start_ms: number; video_end_ms: number; action_start_ms: number; action_end_ms: number; kind: string; error_ms?: number; id?: string }[];
  history: (Omit<ReviewChange,'collection'> & { collection?:Collection|'smoke_positions'|'smoke_position_candidates'|'ability_observations'; revision: number; created_at: string })[];
};

export type OmenSmoke = {
  id:string; cast_id:string; player_id:string; cast_action_ms:number;
  center_plot_percent:[number,number]|null; position_basis:string|null;
  status:'estimated'|'located'|'missing_position'; confidence:'reviewed'|'supported'|'low'|'unknown';
  reason:string; observation_ids:string[]; evidence:Evidence[]; revision:number;
  estimate:null|{start_ms:number;end_ms:number;travel_ms:number;estimated_arrival_action_ms:number;duration_ms:number;total_error_ms:null;parameter_digest:string};
  alternatives:{center_plot_percent:[number,number];observation_ids:string[];reason:string;confidence:string;reserved_by_other_cast:boolean}[];
  association_alternatives?:{cast_id:string;player_id:string;reason:string}[];
  basis?:'manual'|'flight_path'|'flight_partial'|'body_fallback'|'legacy_fallback'|null;
  track_ids?:string[];
  arrival_observation?:{semantics:string;video_window_ms:[number,number];action_window_ms:[number,number]}|null;
  diagnostics?:{reason_codes:string[];track_count:number;artifact_status:string};
};

export type SmokeLocation = {
  id:string;legacy_ids:string[];center_plot_percent:[number,number];position_basis:string;
  player_id:string|null;ability_id:string|null;agent:string|null;team:string|null;cast_id:string|null;
  ownership_status:string;candidate_cast_ids:string[];reason:string;evidence:Evidence[];
  source_video_window_ms:[number,number];cast_pos_rib:{x:number;y:number}|null;
  cast_pos_plot_percent:[number,number]|null;conflicts:string[];detection_confidence:number|null;
  position_quality:Quality;association_confidence?:number|null;center_basis?:string|null;
  center_dispersion_native_px?:number|null;candidate_event_group?:string[]|null;
  center_native?:[number,number]|null;
  association_basis?:'time_unique'|'path'|'manual'|null;
  instance_id?:string|null;member_position_ids?:string[];observed_frame_count?:number|null;
  possible_same_instance_ids?:string[];
};
export function lastPositionRevision(data:Pick<EnrichmentPayload,'history'>,collection:string,id:string|null):number|null {
  const disabled=new Set<number>();
  for(const change of [...data.history].reverse()) {
    if(disabled.has(change.revision))continue;
    if(change.operation==='revert'&&change.revert_revision!=null)disabled.add(change.revert_revision);
  }
  return [...data.history].reverse().find(c=>!disabled.has(c.revision)&&c.collection===collection&&c.record_id===id&&c.operation==='upsert')?.revision??null;
}
export type OmenLocation = {
  id:string; legacy_ids:string[]; center_plot_percent:[number,number];
  position_basis:string; position_quality:string; omen_status:'supported'|'possible';
  player_id:string|null; team:string|null; cast_id:string|null;
  ownership_status:'reviewed'|'cast'|'player'|'team'|'unknown';
  candidate_cast_ids:string[]; supported_cast_ids:string[]; evidence:Evidence[];
  source_video_window_ms:[number,number]; conflicts:string[];
  estimate:OmenSmoke['estimate']; arrival_observation:OmenSmoke['arrival_observation'];
};
export type OmenLocations = {version:string;generation:string;revision:number;coordinate_space:string;track_artifact_status:string;rows:OmenLocation[];counts?:Record<string,number>};
export function omenLocationsAt(data:EnrichmentPayload, mode:'overview'|'timed', ms:number, filter='all'):OmenLocation[] {
  const result=data.omen_locations;
  if(!result || result.generation!==data.generation || result.revision!==data.revision)return [];
  return result.rows.filter(r=>(filter==='all'||(filter==='resolved'?!!r.player_id:!r.player_id))
    && (mode==='overview'||(ms<data.action_end_ms && !!r.estimate && r.estimate.start_ms<=ms && ms<r.estimate.end_ms)));
}
export function omenLocationExport(data:EnrichmentPayload) {
  return {map_id:data.map_id,round_num:data.round_num,...data.omen_locations};
}
export type OmenSmokes = {version:string;status:string;coordinate_space:string;time_origin:string;parameter_digest:string;parameters:Record<string,unknown>;generation:string;revision:number;rows:OmenSmoke[];assumptions:string[];research_confirmed:false;track_artifact_status?:string;selection_mode?:string;rollout_reason_codes?:string[]};
export function omenSmokesAt(data:EnrichmentPayload, ms:number, includeLow=true):OmenSmoke[] {
  const result=data.omen_smokes;
  if(!result || result.revision!==data.revision || result.generation!==data.generation || ms>=data.action_end_ms)return [];
  return result.rows.filter(r=>r.center_plot_percent && r.estimate && r.estimate.start_ms<=ms && ms<r.estimate.end_ms && (includeLow || r.confidence!=='low'));
}
export function omenSmokeExport(data:EnrichmentPayload) {
  return {map_id:data.map_id,round_num:data.round_num,...data.omen_smokes};
}

export type SmokeTiming = {
  version: string; status: string; reason?: string;
  cast_ledger: {cast_id:string; player_id:string; ability_id:string; action_ms:number;
    status:string; instance_ids:string[]; candidate_instance_ids:string[]; point_ids?:string[]; independent_position_ids?:string[]; evidence:Evidence[]}[];
  instances: {instance_id:string; utility_ids:string[]; player_id:string|null; ability_id:string|null;
    status:string; reason_codes:string[]; active_intervals:Interval[]; evidence:Evidence[];
    model_version?:string; predictions:{start:[number,number]; end:[number,number]|null; formula:string}[];
    quality:{research_confirmed:boolean}}[];
};

// Display-only intervals: never save mechanism estimates into a human edit.
// Intersect with observed geometry spans so an unreadable gap stays empty.
export function smokeTimingDisplay(item: UtilityInstance, data: EnrichmentPayload): UtilityInstance {
  const row=data.smoke_timing?.instances.find(r=>r.utility_ids.includes(item.id));
  if(!row?.predictions.length)return item;
  const possible=row.predictions.flatMap(p=>p.end ? item.geometry_frames.flatMap(f=>{
    const start_ms=Math.max(p.start[0],f.action_ms), end_ms=Math.min(p.end![1],f.valid_until_ms);
    return end_ms>start_ms ? [{start_ms,end_ms}] : [];
  }) : []);
  return {...item,possible_active_intervals:mergeIntervals([...(item.possible_active_intervals || []),...possible])};
}

export const statusText = { candidate: '待复核', confirmed: '已确认', unknown: '无法判断' };
export const methodText = { observed: '画面识别', inferred: '规则推算', manual: '人工复核' };
export const attributionText = { unknown: '归属未知', ambiguous: '归属有歧义', inferred: '自动推断归属', reviewed: '归属已复核' };
export const lifecycleText: Record<LifecycleEvent['kind'], string> = { marker:'部署标记', first_seen:'首次可见', expanded:'展开完成', deployed:'已部署', activation_start:'开始遮挡', activation_end:'结束遮挡', occluded:'失去观测', last_seen:'最后可见' };
export function boundaryText(window: BoundaryWindow) {
  const seconds = (v: number) => `${(v/1000).toFixed(3)} s`;
  if (window.earliest_ms == null && window.latest_ms == null) return '边界未知';
  if (window.earliest_ms == null) return `不晚于 ${seconds(window.latest_ms!)}`;
  if (window.latest_ms == null) return `不早于 ${seconds(window.earliest_ms)}`;
  return window.earliest_ms === window.latest_ms ? seconds(window.earliest_ms) : `${seconds(window.earliest_ms)} – ${seconds(window.latest_ms)}`;
}
export function qualityTier(quality?: Quality | null) {
  if (!quality || quality.status === 'unknown') return '未知';
  if (quality.status === 'confirmed') return '研究精度达标';
  return quality.method === 'manual' ? '已复核 · 精度待验收' : '自动推断 · 待复核';
}
export function intervalStateAt(item: UtilityInstance, ms: number): 'definite' | 'possible' | 'unknown' {
  if (item.active_intervals.some(r=>r.start_ms<=ms && ms<r.end_ms)) return 'definite';
  if ((item.possible_active_intervals || []).some(r=>r.start_ms<=ms && ms<r.end_ms)) return 'possible';
  return 'unknown';
}
export function mergeIntervals(ranges: Interval[]): Interval[] {
  const merged: Interval[]=[];
  for (const range of ranges.map(r=>({...r})).sort((a,b)=>a.start_ms-b.start_ms)) {
    const last=merged.at(-1);
    if (last && range.start_ms<=last.end_ms) last.end_ms=Math.max(last.end_ms,range.end_ms);
    else merged.push(range);
  }
  return merged;
}
export function attributionCounts(items: UtilityInstance[]) {
  const groups = new Map<string, Attribution['status']>();
  const rank = {unknown: 0, ambiguous: 1, inferred: 2, reviewed: 3};
  for (const item of items) {
    if (!item.geometry_frames.length) continue;
    const attr = item.attribution;
    const key = attr?.group_id || item.id, status = attr?.status || 'unknown';
    if (!groups.has(key) || rank[status] > rank[groups.get(key)!]) groups.set(key, status);
  }
  return [...groups.values()].reduce((counts, status) => ({...counts,[status]:counts[status]+1}), {unknown:0,ambiguous:0,inferred:0,reviewed:0});
}
export function observedGeometryAt(item: UtilityInstance, ms: number): GeometryFrame | undefined {
  return item.geometry_frames.find(f => f.quality.status !== 'unknown' && f.action_ms <= ms && ms < f.valid_until_ms);
}
export function groupUtilityTracks(items: UtilityInstance[], ms: number) {
  const groups = new Map<string, UtilityInstance[]>();
  for (const item of items) {
    const key = item.attribution?.group_id || item.id;
    groups.set(key,[...(groups.get(key) || []),item]);
  }
  return [...groups.entries()].map(([id,members]) => {
    const item = members.find(member=>observedGeometryAt(member,ms)) || members[0];
    const ranges = members.flatMap(member=>member.observed_intervals || []).map(range=>({...range})).sort((a,b)=>a.start_ms-b.start_ms);
    const observedIntervals: {start_ms:number;end_ms:number}[]=[];
    for (const range of ranges) {
      const last = observedIntervals.at(-1);
      if (last && range.start_ms<=last.end_ms) last.end_ms=Math.max(last.end_ms,range.end_ms);
      else observedIntervals.push(range);
    }
    return {id,item,members,observedIntervals,activeIntervals:mergeIntervals(members.flatMap(m=>m.active_intervals || [])),possibleIntervals:mergeIntervals(members.flatMap(m=>m.possible_active_intervals || []))};
  });
}
export function manualOwnership(item: UtilityInstance, patch: Partial<UtilityInstance>): Partial<UtilityInstance> {
  const updated = {...item,...patch};
  if (!updated.geometry_frames.length) return patch;
  const resolved = updated.player_id != null;
  return {...patch, ...(!resolved ? {ability_id:null,cast_id:null} : {}), attribution:{
    status:resolved ? 'reviewed' : 'unknown', method:'manual', group_id:updated.cast_id ? `cast-${updated.cast_id}` : item.attribution?.group_id || item.id,
    candidates:item.attribution?.candidates || [], evidence:item.attribution?.evidence.length ? item.attribution.evidence : item.evidence,
    reason:resolved ? '人工选择归属；复核依据记录在修正历史中' : '人工标记无法判断归属', features:item.attribution?.features || {},
  }};
}
export function utilityTiming(item: UtilityInstance, casts: RibCast[]) {
  const cast = casts.find(c => c.id === item.cast_id);
  const visible = (item.observed_intervals || []).map(r => r.start_ms);
  const activations = [...item.active_intervals].sort((a, b) => a.start_ms - b.start_ms);
  return {
    cast,
    firstVisibleMs: visible.length ? Math.min(...visible) : null,
    activations: activations.map(range => ({ ...range, sinceCastMs: cast ? range.start_ms - cast.action_ms : null })),
  };
}
export function ultAt(rows: UltObservation[], pid: string, ms: number): UltObservation | undefined {
  return rows.find(r => r.player_id === pid && r.start_ms <= ms && ms < r.end_ms);
}
export function geometryAt(item: UtilityInstance, ms: number): GeometryFrame | undefined {
  if (item.quality.status === 'unknown') return undefined;
  if (!item.active_intervals.some(r => r.start_ms <= ms && ms < r.end_ms)) return undefined;
  return item.geometry_frames.find(r => r.quality.status !== 'unknown' && r.action_ms <= ms && ms < r.valid_until_ms);
}
export function visiblePositions(data: EnrichmentPayload, ms: number) {
  return data.positions.filter(p => p.action_ms <= ms && ms < p.valid_until_ms);
}

/** Spatial observations are already in plot_percent; never send them through ribToPlot. */
export function visualSpatialSamples(spatial: AbilityVisualSpatial): AbilitySpatialSample[] {
  if (spatial.coordinate_space !== 'plot_percent' || !spatial.evidence.length) return [];
  return spatial.samples.filter(s => s.point.length === 2 && s.point.every(v => Number.isFinite(v) && v >= 0 && v <= 100));
}
export function abilitySpatialState(observation: AbilityObservation): 'observed' | 'candidate' | 'direction' | 'unknown' {
  const spatial = (observation.visual_spatial || []).filter(s => visualSpatialSamples(s).length > 0 && s.quality.status !== 'unknown');
  if (spatial.some(s => s.quality.method !== 'inferred' && ['inferred', 'reviewed'].includes(s.association.status))) return 'observed';
  if (spatial.length) return 'candidate';
  return observation.direction_rib ? 'direction' : 'unknown';
}
export const abilitySpatialText = { observed: '有视觉空间证据', candidate: '视觉候选 · 待复核', direction: '仅快照推断方向', unknown: '空间结果未知' };
export function filterAbilityObservations(observations: AbilityObservation[], filters: {player?: string; family?: string; spatial?: string; unique?: boolean} = {}) {
  const matching = observations.filter(o => (!filters.player || o.player_id === filters.player)
    && (!filters.family || o.family === filters.family) && (!filters.spatial || abilitySpatialState(o) === filters.spatial))
    .slice().sort((a, b) => a.cast_action_ms - b.cast_action_ms);
  if (!filters.unique) return matching;
  const groups = new Map<string, AbilityObservation>();
  for (const observation of matching) {
    const id = observation.repeat_group_id || observation.id;
    const previous = groups.get(id);
    // Retain a member carrying spatial evidence; grouping is a display choice, not a new cast claim.
    if (!previous || (!previous.visual_spatial?.length && observation.visual_spatial?.length)) groups.set(id, observation);
  }
  return [...groups.values()].sort((a, b) => a.cast_action_ms - b.cast_action_ms);
}
export function abilityEvidence(observation: AbilityObservation, spatial?: AbilityVisualSpatial): Evidence | undefined {
  return spatial?.evidence[0] || observation.visual_spatial?.find(s => s.evidence.length)?.evidence[0] || observation.evidence[0];
}

/** Link by the observed path ID, never by nearest cast or player position. */
export function omenFlightDetails(item: UtilityInstance, data: EnrichmentPayload) {
  const raw = item.attribution?.features.omen_flight;
  if (item.ability_id !== 'dark-cover' || !raw || typeof raw !== 'object') return null;
  const feature = raw as Record<string, unknown>;
  if (typeof feature.path_id !== 'string') return null;
  const spatial = (data.ability_observations || []).flatMap(o => o.visual_spatial || []).find(s =>
    s.id === feature.path_id && s.kind === 'path' && s.alignment_version === item.alignment_version
    && s.evidence.some(e => e.asset_id === data.source.asset_id));
  const evidence = spatial?.evidence.find(e => e.asset_id === data.source.asset_id)
    || item.attribution?.evidence.find(e => e.asset_id === data.source.asset_id);
  function window(value: unknown): BoundaryWindow | null {
    if (!value || typeof value !== 'object') return null;
    const v = Array.isArray(value) ? {earliest_ms:value[0], latest_ms:value[1]} : value as BoundaryWindow;
    if (!(v.earliest_ms === null || (typeof v.earliest_ms === 'number' && Number.isFinite(v.earliest_ms) && v.earliest_ms >= 0))
      || typeof v.latest_ms !== 'number' || !Number.isFinite(v.latest_ms) || v.latest_ms < 0
      || (v.earliest_ms !== null && v.earliest_ms > v.latest_ms)) return null;
    return {earliest_ms:v.earliest_ms, latest_ms:v.latest_ms};
  }
  // Stale/manual geometry must not display old arrival times as current evidence.
  if (!spatial) return {pathId:feature.path_id, spatial:undefined, evidence, arrival:null, appearance:null, predictions:[] as OmenArrivalEstimate[]};
  const predictions = (data.omen_arrivals?.records || []).filter(r =>
    r.path_id === feature.path_id && r.player_id === item.player_id && (!item.cast_id || r.cast_id === item.cast_id));
  return {pathId:feature.path_id, spatial, evidence,
    arrival:window(feature.arrival_video_window_ms), appearance:window(feature.appearance_video_window_ms), predictions};
}
export function actionAtEvidence(data: Pick<EnrichmentPayload, 'alignment' | 'source'>, evidence: Evidence): number | null {
  if (evidence.asset_id !== data.source.asset_id) return null;
  const segment = data.alignment?.find(s => s.kind === 'live' && s.video_start_ms <= evidence.video_ms && evidence.video_ms < s.video_end_ms);
  if (!segment || segment.video_end_ms <= segment.video_start_ms) return null;
  return segment.action_start_ms + (evidence.video_ms - segment.video_start_ms) / (segment.video_end_ms - segment.video_start_ms) * (segment.action_end_ms - segment.action_start_ms);
}
export function evidenceAtAction(data: Pick<EnrichmentPayload, 'alignment' | 'source'>, actionMs: number, evidence: Evidence): Evidence | undefined {
  if (evidence.asset_id !== data.source.asset_id) return undefined;
  const segment = data.alignment?.find(s => s.kind === 'live' && s.action_start_ms <= actionMs && actionMs < s.action_end_ms);
  if (!segment || segment.action_end_ms <= segment.action_start_ms) return undefined;
  return {...evidence, video_ms: segment.video_start_ms + (actionMs - segment.action_start_ms) / (segment.action_end_ms - segment.action_start_ms) * (segment.video_end_ms - segment.video_start_ms)};
}
export function abilityHref(mapId: string, roundNum: number, observation: Pick<AbilityObservation, 'id' | 'cast_action_ms'>) {
  return `/?${new URLSearchParams({view:'replay',map:mapId,round:String(roundNum),event_t:String(observation.cast_action_ms/1000),skill:observation.id})}`;
}
export function translateShape(shape: Shape, dx: number, dy: number): Shape {
  const vertices = shape.kind === 'circle' ? [shape.center!] : shape.points;
  const pad = shape.kind === 'circle' ? shape.radius! : 0;
  const xs = vertices.map(p => p[0]), ys = vertices.map(p => p[1]);
  dx = Math.max(-Math.min(...xs) + pad, Math.min(100 - Math.max(...xs) - pad, dx));
  dy = Math.max(-Math.min(...ys) + pad, Math.min(100 - Math.max(...ys) - pad, dy));
  return shape.kind === 'circle' ? { ...shape, center: [shape.center![0] + dx, shape.center![1] + dy] }
    : { ...shape, points: shape.points.map(([x, y]) => [x + dx, y + dy]) };
}

export async function getEnrichment(map: string, round: number, signal?: AbortSignal): Promise<EnrichmentPayload> {
  const res = await fetch(`/api/maps/${encodeURIComponent(map)}/rounds/${round}/enrichment`, { signal });
  const value = await res.json();
  if (!res.ok) throw new Error(typeof value.detail === 'string' ? value.detail : '补充数据读取失败');
  return value;
}
export async function saveCorrection(data: EnrichmentPayload, change: Omit<ReviewChange, 'expected_revision' | 'generation'>): Promise<EnrichmentPayload> {
  const res = await fetch(`/api/maps/${encodeURIComponent(data.map_id)}/rounds/${data.round_num}/enrichment/corrections`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...change, expected_revision: data.revision, generation: data.generation }),
  });
  const value = await res.json();
  if (!res.ok) throw new Error(typeof value.detail === 'string' ? value.detail : '修正未保存，请检查数值与时间范围');
  return value;
}

export type ReviewQueueItem = {id:string;map_id:string;round_num:number;utility_id:string|null;position_id?:string;kind:string;priority:number;reason:string;action_ms:number|null;evidence:Evidence[];candidates:AttributionCandidate[];status:string;generation:string;revision?:number};
export type ReviewQueuePage = {items:ReviewQueueItem[];total:number;offset:number;limit:number;indexed_rounds:number;index_status?:string;errors?:{index:string;reason:string}[]};
export type ReferenceSource = {reference_id:string;map_id:string;round_num:number;category:'smoke'|'wall';evidence:Evidence[];video_window_ms?:BoundaryWindow;instruction?:string;source_version:string};
export type ReferenceAnnotation = {outcome:'identified'|'unknown';player_id:string|null;ability_id:string|null;cast_id:string|null;geometry_frames:GeometryFrame[];lifecycle_events:LifecycleEvent[];evidence:Evidence[];note:string;reviewer:string;reviewer_type:'human'|'assistant_visual_review';elapsed_ms:number};
export type ReferencePacket = {source:ReferenceSource;source_digest:string;revision:number;submitted:boolean;annotation:ReferenceAnnotation|null};
export type ReferenceTask = {reference_id:string;map_id:string;round_num:number;asset_id:string;video_start_ms:number;video_end_ms:number;mode:string;status:string};
export type ReferenceSlot = {reference_id:string;slot_id:string;round_task_id:string|null;map_id:string;round_num:number|null;category:'smoke'|'wall';status:string};
export type ReferencePage = {items:ReferencePacket[];source_tasks?:ReferenceTask[];detail_reference_slots?:ReferenceSlot[];assignment_revision?:number;manifest_digest?:string|null;submission_progress?:{predictions_allowed:boolean;required_slot_count:number;submitted_slot_count:number;unassigned_slot_ids:string[];pending_reference_ids:string[];unfinished_source_task_ids:string[]};context:{players:EnrichmentPayload['players'];casts:RibCast[];map_id:string;round_num:number;geometry?:MapGeometry};blind:boolean;predictions?:UtilityInstance[]};
async function readResponse<T>(res: Response): Promise<T> {
  const value=await res.json();
  if (!res.ok) throw new Error(typeof value.detail==='string' ? value.detail : '复核数据请求失败');
  return value;
}
export async function getReviewQueue(map: string, offset=0, signal?:AbortSignal):Promise<ReviewQueuePage> {
  const query=new URLSearchParams({status:'pending',offset:String(offset),limit:'10'});
  if(map) query.set('map_id',map);
  return readResponse(await fetch(`/api/enrichment/review-queue?${query}`,{signal}));
}
export async function getReferences(map:string, round:number, signal?:AbortSignal, referenceId?:string, predictions=false):Promise<ReferencePage> {
  const query=new URLSearchParams();
  if(referenceId) query.set('reference_id',referenceId);
  if(predictions) query.set('include_predictions','true');
  return readResponse(await fetch(`/api/maps/${encodeURIComponent(map)}/rounds/${round}/enrichment/references?${query}`,{signal}));
}
export async function submitReference(packet:ReferencePacket, annotation:ReferenceAnnotation):Promise<Pick<ReferencePacket,'revision'|'source_digest'|'annotation'|'submitted'>> {
  return readResponse(await fetch(`/api/maps/${encodeURIComponent(packet.source.map_id)}/rounds/${packet.source.round_num}/enrichment/corrections`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({operation:'submit_reference',reference_id:packet.source.reference_id,source_digest:packet.source_digest,expected_revision:packet.revision,record:annotation}),
  }));
}
export async function assignReferenceSource(map:string, round:number, page:ReferencePage, slot:ReferenceSlot, task:ReferenceTask):Promise<{packet:ReferencePacket}> {
  return readResponse(await fetch(`/api/maps/${encodeURIComponent(map)}/rounds/${round}/enrichment/corrections`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({operation:'assign_reference_source',reference_id:slot.reference_id,source_task_id:task.reference_id,category:slot.category,expected_revision:page.assignment_revision ?? 0,manifest_digest:page.manifest_digest}),
  }));
}
export function reviewHref(item: Pick<ReviewQueueItem,'map_id'|'round_num'|'action_ms'|'utility_id'|'position_id'>) {
  const query=new URLSearchParams({view:'replay',map:item.map_id,round:String(item.round_num),event_t:String((item.action_ms ?? 0)/1000),enrichment_review:'1'});
  if(item.utility_id) query.set('utility',item.utility_id);
  if(item.position_id) query.set('smoke_position',item.position_id);
  return `/?${query}`;
}
