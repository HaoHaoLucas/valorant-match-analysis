"""Audit real Omen review coverage without counting cues as smoke instances."""
from __future__ import annotations

import json
from collections import Counter

from .replay import context
from .smoke_timing import MAPS, for_payload
from .store import ROOT, atomic_json, load


def build(root=ROOT):
    ledger, instances, errors = [], [], []
    for mid in MAPS:
        config = json.loads((root / 'configs' / f'{mid}.json').read_text(encoding='utf-8'))
        for rnd in config['rounds']:
            n = rnd['round_num']
            data, history = load(mid, n, root)
            if not data:
                errors.append({'map_id': mid, 'round_num': n, 'reason': 'missing_round'})
                continue
            timing = for_payload(context(mid, n) | data | {'revision': len(history)}, root)
            if timing['status'] == 'error':
                errors.append({'map_id': mid, 'round_num': n, 'reason': timing['reason']})
            for cue in timing['cast_ledger']:
                if cue['ability_id'] == 'dark-cover':
                    ledger.append({'map_id': mid, 'round_num': n, **cue})
            for item in timing['instances']:
                if item['ability_id'] != 'dark-cover':
                    continue
                spans = item.get('source_active_spans', [])
                boundaries = [e for e in item['observed_events'] if e['kind'] in {'activation_start', 'activation_end'}]
                instances.append({'map_id': mid, 'round_num': n, 'instance_id': item['instance_id'],
                    'utility_ids': item['utility_ids'], 'cast_id': item['cast_id'], 'player_id': item['player_id'],
                    'source_active_spans': spans, 'active_intervals': item['active_intervals'],
                    'activation_boundaries': boundaries, 'predictions': item['predictions'],
                    'research_confirmed': item['quality']['research_confirmed'],
                    'remaining': (['source_obstruction_review'] if not spans else [])
                        + [kind for kind in ('activation_start', 'activation_end') if not any(e['kind']==kind for e in boundaries)]
                        + item['reason_codes']})
    counts = {'rib_cues': len(ledger), 'attributed_geometry_groups': len(instances),
        'with_reviewed_source_activity': sum(bool(i['source_active_spans']) for i in instances),
        'with_conservative_action_interval': sum(bool(i['active_intervals']) for i in instances),
        'with_start_boundary': sum(any(e['kind']=='activation_start' for e in i['activation_boundaries']) for i in instances),
        'with_end_boundary': sum(any(e['kind']=='activation_end' for e in i['activation_boundaries']) for i in instances),
        'reviewed_source_spans': sum(len(i['source_active_spans']) for i in instances),
        'with_start_and_end_boundaries': sum({'activation_start', 'activation_end'} <=
            {e['kind'] for e in i['activation_boundaries']} for i in instances),
        'with_formula_prediction': sum(bool(i['predictions']) for i in instances),
        'research_confirmed': sum(i['research_confirmed'] for i in instances),
        'cue_dispositions': dict(Counter(c['status'] for c in ledger)),
        'reviewer_types': dict(Counter(s['reviewer_type'] for i in instances for s in i['source_active_spans']))}
    spatial_audits = []
    for path in sorted((root / 'validation/omen-lifecycle').glob('spatial-binding-audit-*.json')):
        audit = json.loads(path.read_text(encoding='utf-8'))
        spatial_audits.extend({'audit_file': path.relative_to(root).as_posix(), **row} for row in audit['rows'])
    report = {'version': 'omen-lifecycle-coverage-3', 'completion': 'incomplete', 'counts': counts,
        'spatial_audit_history': spatial_audits,
        'count_basis': 'effective correction journals, excluding reverted annotations; historical packets are not references',
        'source_frame_ms': 1001/60, 'independent_holdout_processed': False,
        'automatic_vs_review': {'automatic': {'calibrated_source_spans': sum(s['quality']['method'] != 'manual'
                for i in instances for s in i['source_active_spans'])},
            'after_review': counts, 'user_reviewed_instances': sum(any(s['reviewer_type'] == 'human'
                for s in i['source_active_spans']) for i in instances)},
        'precision': 'not_independently_measured', 'errors': errors, 'instances': instances, 'cast_ledger': ledger}
    atomic_json(root / 'reports/omen-lifecycle-coverage.json', report)
    lines = ['# Omen 原视频生效片段与剩余缺口', '',
        '状态：未完成。内部生效片段不等于完整生成—消散区间，助手复核不是独立验收。', '',
        '| 项目 | 数量 |', '|---|---:|', *[f'| {k} | {v} |' for k, v in counts.items() if isinstance(v, int)], '',
        '| 地图 / 回合 | 施放记录 | 原视频可见生效片段（秒） | 行动对齐误差 |', '|---|---|---|---|']
    for i in instances:
        for s in i['source_active_spans']:
            lines.append(f"| {i['map_id']} R{i['round_num']} | {i['cast_id']} | {s['video_start_ms']/1000:.3f}–{s['video_end_ms']/1000:.3f} | ±{s['alignment_error_ms']/1000:.3f} s |")
    lines += ['', '| 地图 / 回合 | 实测边界 | 原视频范围（秒） | 行动时间总误差 |', '|---|---|---|---|']
    for i in instances:
        for e in i['activation_boundaries']:
            w = e.get('video_window_ms')
            if w and w.get('earliest_ms') is not None and w.get('latest_ms') is not None:
                lines.append(f"| {i['map_id']} R{i['round_num']} | {e['kind']} | {w['earliest_ms']/1000:.3f}–{w['latest_ms']/1000:.3f} | ±{e['quality']['time_error_ms']/1000:.3f} s |")
    if spatial_audits:
        lines += ['', '## 画面与烟位绑定复查', '',
            '以下为历史撤回记录，不计入有效生效片段；当前计数仅读取撤销后的有效修正。', '',
            '| 地图 / 回合 | 实例 | 复查结果 | 撤回修订 | 原因 |', '|---|---|---|---|---|']
        for row in spatial_audits:
            lines.append(f"| {row['map_id']} R{row['round_num']} | {row['record_id']} | {row['status']} | {row['reverted_revisions']} | {row['reason']} |")
    lines += ['', '## 尚未满足的交付项', '',
        f"- 首批至少 10 个有效实例：当前 {counts['with_reviewed_source_activity']} 个；完整生命周期、独立时钟锚点和原生帧起止边界仍需补齐。",
        '- 官方历史 6400 / 15 秒已单独保存，比赛适用性、地图尺度及发射/展开合并延迟未核验，未启用公式。',
        '- 298 条线索均保留状态；未关联或归属歧义不能记为完成。其余烟位尚未补齐生命周期。',
        '- 272-m1 保持未处理，不能用本批开发集助手复核替代独立验收。', '',
        '重建本报告：`.venv-vod/Scripts/python -m src.vod_enrichment.omen_lifecycle_report`。',
        '真实标注：`exports/vod_enrichment/validation/omen-lifecycle/`；写入沿用 corrections.jsonl，并可按 revision 撤销。']
    (root / 'reports/omen-lifecycle-coverage.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    result = build()
    print(json.dumps({'counts': result['counts'], 'errors': result['errors']}, ensure_ascii=False))
