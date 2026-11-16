import type { BoundaryWindow, EnrichmentPayload, Evidence, LifecycleEvent, Quality, SourceActivitySpan, UtilityInstance } from './enrichment';

export const LIFECYCLE_REVIEW_REQUIRED = '边界已修改，需从原视频重新复核；旧生效区间及时间误差已清除。';
type JsonObject = Record<string, unknown>;
export type ProposalBinding = { generation: string; revision: number };
const object = (value: unknown): value is JsonObject => !!value && typeof value === 'object' && !Array.isArray(value);
const fail = (message: string): never => { throw new Error(message); };
const number = (value: unknown, label: string, nonnegative = false): number => {
  if (typeof value !== 'number' || !Number.isFinite(value) || (nonnegative && value < 0)) fail(`${label}不是有效数值。`);
  return value as number;
};
const optionalNumber = (value: unknown, label: string) => value == null ? null : number(value, label, true);
const canonical = (value: unknown): string => JSON.stringify(value, (_, v) => object(v) ? Object.fromEntries(Object.keys(v).sort().map(key => [key, v[key]])) : v);
const kinds = new Set(['marker', 'first_seen', 'expanded', 'deployed', 'activation_start', 'activation_end', 'occluded', 'last_seen']);

function windowValue(value: unknown, label: string): BoundaryWindow {
  if (!object(value)) return fail(`${label}缺失。`);
  const earliest_ms = value.earliest_ms == null ? null : number(value.earliest_ms, label);
  const latest_ms = value.latest_ms == null ? null : number(value.latest_ms, label);
  if (earliest_ms != null && latest_ms != null && latest_ms < earliest_ms) fail(`${label}的最晚时间早于最早时间。`);
  return { earliest_ms, latest_ms };
}

function qualityValue(value: unknown): Quality {
  if (!object(value) || !['candidate', 'unknown', 'confirmed'].includes(String(value.status)) || !['manual', 'observed', 'inferred'].includes(String(value.method))) return fail('提案质量字段不完整。');
  const score = value.score == null ? 0 : number(value.score, '质量分数', true);
  if (score > 1) fail('质量分数不能超过 1。');
  return { status: value.status as Quality['status'], method: value.method as Quality['method'], score,
    time_error_ms: optionalNumber(value.time_error_ms, '时间误差'), spatial_error_percent: optionalNumber(value.spatial_error_percent, '空间误差'),
    reason: value.reason == null ? null : String(value.reason) };
}

function evidenceValue(value: unknown, asset: string | undefined): Evidence {
  if (!object(value) || value.asset_id !== asset || !asset) return fail('边界证据不属于当前源视频。');
  const frame_ms = number(value.frame_ms, '原生帧间隔', true);
  if (frame_ms <= 0) fail('原生帧间隔必须大于 0。');
  const evidence: Evidence = { asset_id: asset, video_ms: number(value.video_ms, '证据源时间', true), frame_ms };
  if (value.crop != null) {
    if (!Array.isArray(value.crop) || value.crop.length !== 4 || !value.crop.every(v => typeof v === 'number' && Number.isFinite(v))) fail('证据裁剪范围无效。');
    evidence.crop = value.crop as Evidence['crop'];
  }
  return evidence;
}

function intervalValues(value: unknown) {
  if (!Array.isArray(value)) return fail('提案缺少生效区间数组。');
  const intervals = value.map(row => {
    if (!object(row)) return fail('提案区间格式错误。');
    const start_ms = number(row.start_ms, '区间开始'), end_ms = number(row.end_ms, '区间结束');
    if (end_ms <= start_ms) fail('生效区间必须具有正时长。');
    return { start_ms, end_ms };
  }).sort((a, b) => a.start_ms - b.start_ms);
  if (intervals.some((row, i) => i > 0 && row.start_ms < intervals[i - 1].end_ms)) fail('提案生效区间不能重叠。');
  return intervals;
}

/** Import only compiler-owned lifecycle fields; identity and geometry remain bound to the current record. */
export function parseLifecycleProposal(text: string, data: EnrichmentPayload, current: UtilityInstance) {
  let value: unknown;
  try { value = JSON.parse(text); } catch { return fail('提案不是有效的 JSON。'); }
  if (!object(value) || !object(value.correction)) return fail('提案尚无可提交的生命周期修正；请先补齐前后帧和连续遮挡证据。');
  const path = /^\/api\/maps\/([0-9]+-m[0-9]+)\/rounds\/([1-9][0-9]*)\/enrichment\/corrections$/.exec(String(value.submit_to));
  if (!path || path[1] !== data.map_id || Number(path[2]) !== data.round_num
      || (value.map_id != null && value.map_id !== data.map_id) || (value.round_num != null && value.round_num !== data.round_num)) fail('提案地图或回合与当前页面不一致。');
  const correction = value.correction;
  if (correction.operation !== 'upsert' || correction.collection !== 'utility_instances') fail('只能导入烟墙生命周期 upsert 提案。');
  if (correction.generation !== data.generation) fail('提案生成版本已过期，请基于当前数据重新编译。');
  if (correction.expected_revision !== data.revision) fail('提案修正版本已过期，请保留现有修正并重新编译。');
  if (correction.record_id !== current.id || (value.record_id != null && value.record_id !== current.id)) fail('提案实例与当前选择不一致。');
  const record = correction.record;
  if (!object(record) || record.id !== current.id || record.category !== current.category) return fail('提案实例身份无效。');
  if (value.record != null && canonical(value.record) !== canonical(record)) fail('提案记录与待提交记录不一致。');
  for (const key of ['player_id', 'ability_id', 'cast_id', 'geometry_frames'] as const) {
    if (canonical(record[key] ?? null) !== canonical(current[key] ?? null)) fail('提案的归属或几何已与当前实例不同，请重新编译。');
  }
  if (typeof record.alignment_version !== 'string' || !record.alignment_version) fail('提案缺少对齐版本。');
  if (!Array.isArray(record.lifecycle_events)) return fail('提案缺少生命周期边界。');
  const events: LifecycleEvent[] = record.lifecycle_events.map(event => {
    if (!object(event) || typeof event.id !== 'string' || !event.id || !kinds.has(String(event.kind)) || !Array.isArray(event.evidence) || !event.evidence.length) return fail('提案边界或证据格式错误。');
    return { id: event.id, kind: event.kind as LifecycleEvent['kind'], window: windowValue(event.window, '行动时间范围'),
      video_window_ms: event.video_window_ms == null ? null : windowValue(event.video_window_ms, '源视频范围'),
      alignment_error_ms: optionalNumber(event.alignment_error_ms, '对齐误差'), observation_error_ms: optionalNumber(event.observation_error_ms, '观测误差'),
      evidence: event.evidence.map(ev => evidenceValue(ev, data.source.asset_id)), quality: qualityValue(event.quality) };
  });
  if (new Set(events.map(event => event.id)).size !== events.length) fail('提案包含重复边界编号。');
  const lifecycle_quality = qualityValue(record.lifecycle_quality);
  if (lifecycle_quality.status === 'confirmed' || events.some(event => event.quality.status === 'confirmed')) fail('编译提案不能替代独立精度验收，请保留候选或未知状态。');
  if (!Array.isArray(record.evidence) || !record.evidence.length) fail('提案缺少实例视频证据。');
  const mergedEvidence = [...current.evidence, ...(record.evidence as unknown[]).map(ev => evidenceValue(ev, data.source.asset_id))];
  const rawSpans = record.source_active_spans ?? [];
  if (!Array.isArray(rawSpans)) return fail('原视频生效片段格式错误。');
  const source_active_spans: SourceActivitySpan[] = rawSpans.map(span => {
    if (!object(span) || !Array.isArray(span.evidence) || !['human', 'assistant_visual_review'].includes(String(span.reviewer_type))
        || !['reviewer', 'reference_id', 'note'].every(key => typeof span[key] === 'string' && String(span[key]).trim())) return fail('原视频片段缺少复核者或证据。');
    const video_start_ms = number(span.video_start_ms, '视频起点', true), video_end_ms = number(span.video_end_ms, '视频终点', true);
    const action_start_ms = number(span.action_start_ms, '行动起点'), action_end_ms = number(span.action_end_ms, '行动终点');
    const evidence = span.evidence.map(ev => evidenceValue(ev, data.source.asset_id));
    if (video_end_ms <= video_start_ms || action_end_ms <= action_start_ms
        || ![video_start_ms, video_end_ms].every(t => evidence.some(ev => Math.abs(ev.video_ms - t) <= ev.frame_ms + 1e-6))) return fail('原视频片段起止或证据端点不一致。');
    const quality = qualityValue(span.quality);
    if (quality.status === 'confirmed') return fail('原视频片段不能直接标为独立精度验收通过。');
    return {video_start_ms, video_end_ms, action_start_ms, action_end_ms, evidence, quality,
      alignment_error_ms: number(span.alignment_error_ms, '片段对齐误差', true),
      reviewer: String(span.reviewer), reviewer_type: span.reviewer_type as SourceActivitySpan['reviewer_type'],
      reference_id: String(span.reference_id), note: String(span.note)};
  });
  const imported: UtilityInstance = { ...structuredClone(current), evidence: [...new Map(mergedEvidence.map(ev => [canonical(ev), ev])).values()],
    source_active_spans,
    active_intervals: intervalValues(record.active_intervals), possible_active_intervals: intervalValues(record.possible_active_intervals ?? []),
    lifecycle_events: events, lifecycle_quality, alignment_version: record.alignment_version as string,
    activation_state: record.activation_state === 'active' ? 'active' : 'unknown',
    quality: { ...qualityValue(record.quality), status: 'candidate', method: 'manual' } };
  if (!imported.active_intervals.length && imported.activation_state === 'active') fail('没有确定区间时不能标为正在生效。');
  return { record: imported, note: typeof correction.note === 'string' ? correction.note : '',
    binding: { generation: data.generation, revision: data.revision } satisfies ProposalBinding };
}

/** Source frames remain useful evidence, but they no longer claim to establish an edited action boundary. */
export function invalidateLifecycleBoundaries(current: UtilityInstance, events: LifecycleEvent[], changedIds: string[]): UtilityInstance {
  const changed = new Set(changedIds);
  return { ...current, active_intervals: [], possible_active_intervals: [], source_active_spans: [], activation_state: 'unknown', alignment_version: null,
    lifecycle_events: events.map(event => changed.has(event.id) ? { ...event, video_window_ms: null, alignment_error_ms: null, observation_error_ms: null,
      quality: { ...event.quality, status: 'unknown', method: 'manual', time_error_ms: null, reason: LIFECYCLE_REVIEW_REQUIRED } } : event),
    lifecycle_quality: { ...(current.lifecycle_quality || current.quality), status: 'unknown', method: 'manual', time_error_ms: null, reason: LIFECYCLE_REVIEW_REQUIRED },
    quality: { ...current.quality, status: 'candidate', method: 'manual', time_error_ms: null, reason: LIFECYCLE_REVIEW_REQUIRED } };
}

export function lifecycleNeedsReview(utility: UtilityInstance) {
  return utility.lifecycle_quality?.reason === LIFECYCLE_REVIEW_REQUIRED;
}

export function boundaryEvidenceFrames(event: LifecycleEvent) {
  const sorted = [...event.evidence].sort((a, b) => a.video_ms - b.video_ms);
  return sorted.length > 1 ? [{ label: '前帧', evidence: sorted[0] }, { label: '后帧', evidence: sorted[sorted.length - 1] }]
    : sorted.map(evidence => ({ label: '证据帧', evidence }));
}
