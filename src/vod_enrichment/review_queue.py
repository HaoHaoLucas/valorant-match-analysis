"""Small per-round review indexes; queue reads never load full replay artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import store, references


def tasks_for(data: dict, revision: int) -> list[dict]:
    tasks = []
    common = {'map_id': data['map_id'], 'round_num': data['round_num'],
              'generation': data['generation'], 'revision': revision, 'status': 'pending'}
    def add(kind, priority, reason, utility=None, suffix=''):
        utility = utility or {}
        evidence = utility.get('evidence', [])[:3]
        if not evidence:
            evidence = data.get('source', {}).get('evidence', [])[:3]
        frames = utility.get('geometry_frames', [])
        action = frames[0]['action_ms'] if frames else None
        task_key = [common['map_id'], common['round_num'], kind, suffix or utility.get('id')]
        tasks.append(common | {'id': store.digest(task_key)[:24], 'utility_id': utility.get('id'),
                     'kind': kind, 'priority': priority, 'reason': reason, 'action_ms': action,
                     'evidence': evidence, 'candidates': (utility.get('attribution') or {}).get('candidates', []),
                     'alignment_version': utility.get('alignment_version') or data.get('source', {}).get('alignment_version'),
                     'possible_active_intervals': utility.get('possible_active_intervals', [])})
    coverage = data.get('coverage', {})
    alignment_status = coverage.get('alignment_status') or data.get('source', {}).get('alignment_status')
    if (alignment_status in {'coarse_index_only', 'native_clock_candidate'}
            or any(s.get('kind', 'live') == 'live' and s.get('error_ms', 0) > 100 for s in data.get('alignment', []))):
        edges=coverage.get('alignment_diagnostics',{}).get('native_clock_fit',{}).get('edges',[])
        pts=edges[0]['video_ms'] if edges else next((s.get('video_start_ms',s.get('video_ms')) for s in data.get('alignment',[]) if s.get('kind','live')=='live'),None)
        asset=data.get('source',{}).get('asset_id')
        ev=next((e for u in data['utility_instances'] for e in u.get('evidence',[])),None)
        anchor={'evidence':[{'asset_id':asset,'video_ms':pts,'frame_ms':ev['frame_ms'] if ev else 1000/60}]} if asset and pts is not None else None
        add('alignment', 0, '视频对齐误差尚未达到 100 ms；先核对本回合时间锚点',anchor)
    for conflict in coverage.get('review_conflicts', []):
        pool = data.get('smoke_position_candidates',[]) if conflict.get('collection') == 'smoke_position_candidates' else data['utility_instances']
        utility = next((u for u in pool if u['id'] == conflict.get('record_id')), None)
        add('alignment_conflict', 0, conflict.get('reason', '人工记录需要重新核对'), utility, store.digest(conflict))
        if conflict.get('collection') == 'smoke_position_candidates' and utility:
            tasks[-1].update(position_id=utility['id'],utility_id=None,
                             action_ms=utility['samples'][0].get('action_ms'))
    for stage in ('visual_stage', 'attribution_stage', 'positions_stage'):
        if coverage.get(stage) == 'stale':
            add('stale_result', 0, f'{stage} 上游版本已变化，需要重跑', suffix=stage)
    for position in data.get('smoke_position_candidates', []):
        if position['quality']['status'] != 'unknown' and position['association']['status'] != 'reviewed':
            add('smoke_position', 2, position['association']['reason'], position)
            tasks[-1]['position_id'] = position['id']
            tasks[-1]['utility_id'] = None
            tasks[-1]['action_ms'] = position['samples'][0].get('action_ms')
            tasks[-1]['cast_ids'] = position['association']['candidate_cast_ids']
    grouped = set()
    for utility in data['utility_instances']:
        if not utility.get('geometry_frames'):
            continue
        attribution = utility.get('attribution') or {}
        group = attribution.get('group_id') or utility['id']
        if group in grouped:
            continue
        grouped.add(group)
        state = attribution.get('status', 'unknown')
        if state in {'unknown', 'ambiguous'}:
            add('attribution', 1 if state == 'ambiguous' else 2,
                attribution.get('reason') or '视觉实例尚无唯一选手归属', utility)
        if not utility.get('active_intervals') or (utility.get('lifecycle_quality') or {}).get('status') != 'confirmed':
            add('lifecycle', 3, '生效边界或不确定范围待复核；遮挡不等于结束', utility)
    return tasks


def write_index(data: dict, revision: int, root: Path = store.ROOT) -> None:
    from .smoke_timing import for_payload
    from .replay import context
    tasks = tasks_for(data, revision)
    # Generate once at publication time. Queue paging still reads only small
    # indexes and does not load positions or mechanism artifacts.
    try:
        timing = (for_payload(context(data['map_id'], data['round_num']) | data | {'revision': revision}, root)
                  if (root / 'configs' / f"{data['map_id']}.json").exists() else {})
    except FileNotFoundError:
        timing = {}  # Synthetic/imported maps may not exist in the RIB catalog.
    missing = [c for c in timing.get('cast_ledger', []) if c['status'] in {'no_supported_geometry', 'path_only'}]
    if missing:
        tasks.append({'id': store.digest([data['map_id'], data['round_num'], 'smoke_retrieval'])[:24],
            'map_id': data['map_id'], 'round_num': data['round_num'], 'generation': data['generation'],
            'revision': revision, 'status': 'pending', 'kind': 'smoke_retrieval', 'priority': 2,
            'utility_id': None, 'action_ms': missing[0]['action_ms'],
            'reason': f'{len(missing)} 条烟施放线索尚未关联烟位；不代表技能未出现',
            'evidence': next((c['evidence'] for c in missing if c['evidence']), []),
            'candidates': [], 'cast_ids': [c['cast_id'] for c in missing]})
    path = root / 'review-index' / f"{data['map_id']}-r{data['round_num']:03d}.json"
    store.atomic_json(path, {'version': 1, 'map_id': data['map_id'], 'round_num': data['round_num'],
                            'generation': data['generation'], 'revision': revision, 'items': tasks})


def query(*, map_id: str | None = None, status: str = 'pending', offset: int = 0,
          limit: int = 10, root: Path = store.ROOT) -> dict:
    if map_id is not None:
        store.round_dir(map_id, 1, root)
    if status not in {'pending', 'all'} or offset < 0 or not 1 <= limit <= 100:
        raise ValueError('Invalid review queue paging or status')
    directory = root / 'review-index'
    rows, errors, indexed_rounds = [], [], 0
    pattern = f'{map_id}-r*.json' if map_id else '*-r*.json'
    for path in sorted(directory.glob(pattern)):
        try:
            index = json.loads(path.read_text(encoding='utf-8'))
            indexed_rounds += 1
            rows.extend(row for row in index['items'] if status == 'all' or row['status'] == status)
        except (ValueError, KeyError, OSError) as exc:
            errors.append({'index': path.name, 'reason': str(exc)})
    # Holdout source tasks are intentionally indexed as review work, while
    # carrying no model candidates or predicted geometry. They can be submitted
    # later as immutable reference sources through the references endpoint.
    try:
        for task in references.source_tasks(map_id=map_id, root=root):
            if status != 'all' and task['status'] != status:
                continue
            rows.append({'id': store.digest(['holdout', task['reference_id']])[:24],
                         'map_id': task['map_id'], 'round_num': task['round_num'],
                         'utility_id': None, 'kind': 'reference', 'priority': 1,
                         'reason': '盲标来源任务：先锁定视频片段中的烟或墙实例',
                         'action_ms': None,
                         'evidence': [{'asset_id': task['asset_id'], 'video_ms': task['video_start_ms'],
                                      'frame_ms': 1000 / 60}], 'candidates': [],
                         'generation': 'holdout:' + task['reference_id'],
                         'revision': 0, 'status': task['status'],
                         'reference_id': task['reference_id'],
                         'video_window_ms': {'earliest_ms': task['video_start_ms'],
                                             'latest_ms': task['video_end_ms']}})
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        errors.append({'index': 'validation/holdout-manifest.json', 'reason': str(exc)})
    rows.sort(key=lambda row: (row['priority'], row['map_id'], row['round_num'], row['id']))
    end = min(len(rows), offset + limit)
    return {'items': rows[offset:end], 'total': len(rows), 'offset': offset, 'limit': limit,
            'next_offset': end if end < len(rows) else None, 'indexed_rounds': indexed_rounds,
            'index_status': 'partial_error' if errors else 'ready' if indexed_rounds else 'not_built', 'errors': errors}


def rebuild(root: Path = store.ROOT, map_ids: list[str] | None = None) -> int:
    count = 0
    for path in sorted((root / 'maps').glob('*/r*/automatic.json')):
        mid, rn = path.parent.parent.name, int(path.parent.name[1:])
        if map_ids and mid not in map_ids:
            continue
        data, changes = store.load(mid, rn, root)
        if data:
            write_index(data, len(changes), root)
            count += 1
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--maps', nargs='+')
    args = parser.parse_args()
    print(json.dumps({'indexed_rounds': rebuild(map_ids=args.maps)}))
