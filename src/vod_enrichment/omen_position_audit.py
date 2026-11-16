"""Separate missing position inputs from actual source readability findings."""
import json
from collections import Counter

from .replay import context
from .smoke_timing import MAPS
from .store import ROOT, atomic_json, digest, load
from .storage import cache_root


def build(root=ROOT):
    rows = []
    reviews = {}
    endpoint_reviews = {}
    review_file = root/'validation/omen-lifecycle/position-first20-review-20261007.json'
    if review_file.exists():
        endpoint_reviews = {r['cast_id']: r for r in json.loads(review_file.read_text(encoding='utf-8'))['rows']}
    rounds = []
    for path in sorted((root/'validation/omen-lifecycle').glob('source-visibility-reviews-*.json')):
        for review in json.loads(path.read_text(encoding='utf-8'))['rows']:
            reviews[review['cast_id']] = review
    for mid in MAPS:
        cfg = json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        for rnd in cfg['rounds']:
            n = rnd['round_num']
            casts = [c for c in context(mid, n)['casts'] if c['ability_id'] == 'dark-cover']
            data, history = load(mid, n, root)
            directory = root/'maps'/mid/f'r{n:03d}'
            position_file = directory/'smoke-positions.json'
            stage = (data or {}).get('coverage', {}).get('positions_stage', 'not_processed')
            search = {}
            if position_file.exists() and stage == 'processed':
                overlay = json.loads(position_file.read_text(encoding='utf-8'))
                cache = cache_root(root)/'omen-positions'/f"{mid}-r{n:03d}-{overlay['fingerprint']}.json"
                if cache.exists():
                    search = json.loads(cache.read_text(encoding='utf-8'))
            independent = (data or {}).get('smoke_position_candidates', [])
            rounds.append({'map_id': mid, 'round_num': n, 'stage': stage,
                           'detection_records': len(independent), 'rib_omen_cues': len(casts)})
            if not casts:
                continue
            observations = {o['cast_id']: o for o in (data or {}).get('ability_observations', [])}
            path = root/'maps'/mid/f'r{n:03d}'/'omen-flight.json'
            flight = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            endpoints = {d['id']: d['motion']['arrival'] for d in flight.get('diagnostics', []) if d['motion'].get('arrival')}
            for cast in casts:
                cid = cast['id']; obs = observations.get(cid, {})
                shapes, candidates = [], []
                for u in (data or {}).get('utility_instances', []):
                    if not u.get('geometry_frames'):
                        continue
                    if u.get('cast_id') == cid and u.get('ability_id') == 'dark-cover':
                        shapes.append(u['id'])
                    elif any(c.get('retained', True) and c['cast_id'] == cid
                             for c in (u.get('attribution') or {}).get('candidates', [])):
                        candidates.append(u['id'])
                spatial = [p for p in obs.get('visual_spatial', []) if p.get('samples') and p.get('evidence')
                           and p['quality']['status'] != 'unknown']
                points = [p['id'] for p in spatial if p['kind'] == 'point'
                          and p['association']['status'] in {'inferred', 'reviewed'}
                          and p['association']['candidate_cast_ids'] == [cid]]
                points += [p['id'] for p in independent if p['quality']['status'] != 'unknown'
                           and p['association']['status'] in {'inferred', 'reviewed'}
                           and p['association']['candidate_cast_ids'] == [cid]]
                unresolved = [p['id'] for p in independent if p['quality']['status'] != 'unknown'
                              and cid in p['association']['candidate_cast_ids'] and p['id'] not in points]
                paths = [p['id'] for p in spatial if p['kind'] == 'path']
                stops = {p: endpoints[p] for p in paths if p in endpoints}
                reason = ('position_available' if shapes or points else 'candidate_ownership_unresolved' if candidates
                          else 'endpoint_candidate_needs_source_review' if stops else 'path_endpoint_not_established' if paths
                          else 'cast_video_unmapped' if obs.get('cast_video_ms') is None else 'no_position_detection_yet')
                previous_reason = reason
                source_endpoint = endpoint_reviews.get(cid)
                if reason != 'position_available':
                    if source_endpoint and source_endpoint['outcome'] == 'position_candidate_saved':
                        reason = 'source_position_awaiting_association'
                    elif unresolved and reason != 'cast_video_unmapped':
                        reason = 'independent_candidate_needs_review'
                review = reviews.get(cid)
                if review and (review['asset_id'] != cfg['video']['asset_id']
                               or review['alignment_version'] != digest((data or {}).get('alignment', []))):
                    review = None
                rows.append({'map_id': mid, 'round_num': n, 'cast_id': cid, 'player_id': cast['player_id'],
                    'reason': reason, 'video_readability': 'not_determined_by_inventory',
                    'previous_pipeline_reason': previous_reason,
                    'source_frame_review': review,
                    'cast_video_ms': obs.get('cast_video_ms'), 'asset_id': cfg['video']['asset_id'],
                    'geometry_ids': shapes, 'point_ids': points, 'candidate_geometry_ids': candidates,
                    'path_ids': paths, 'endpoint_candidates': stops, 'revision': len(history),
                    'independent_candidate_ids': unresolved, 'position_scan_stage': stage,
                    'endpoint_source_review': endpoint_reviews.get(cid),
                    'searched_live_segments': [s for s in search.get('scan_evidence', []) if 'segment_id' in s],
                    'generation': (data or {}).get('generation')})
    report = {'version': 2, 'counts': dict(Counter(r['reason'] for r in rows)), 'rib_cues': len(rows), 'rows': rows,
              'rounds': rounds, 'round_stage_counts': dict(Counter(r['stage'] for r in rounds)),
              'independent_detection_records': sum(r['detection_records'] for r in rounds),
              'endpoint_review_counts': dict(Counter(r['outcome'] for r in endpoint_reviews.values())),
              'source_review_counts': dict(Counter(r['source_frame_review']['finding'] for r in rows if r['source_frame_review'])),
              'note': 'Missing algorithm output is not unreadable video. Inspect release-end frames before assigning visibility causes.'}
    atomic_json(root/'reports/omen-position-audit.json', report)
    names = {'position_available': '已有可用于候选计算的位置', 'candidate_ownership_unresolved': '已有几何候选，归属未解决',
             'source_position_awaiting_association': '原帧已保存位置候选，待归属',
             'independent_candidate_needs_review': '独立扫描发现候选，待核验位置与归属',
             'endpoint_candidate_needs_source_review': '已有末端候选，等待原帧核对', 'path_endpoint_not_established': '已有路径，末端尚未确定',
             'cast_video_unmapped': '施放尚未映射到视频', 'no_position_detection_yet': '尚无位置检测结果'}
    lines = ['# Omen 落点缺口分类', '', '这些是数据处理状态，不是视频可读性结论。未看原帧的项目不能标成“看不清”。', '',
             '| 状态 | 线索数 |', '|---|---:|']
    lines += [f'| {names[k]} | {v} |' for k, v in report['counts'].items()]
    lines += ['', f"已有 {sum(report['source_review_counts'].values())} 条原帧复查记录；采样帧为非直播画面不等于整个视频没有证据。"]
    lines += ['', f"独立位置扫描：{report['round_stage_counts']}；候选记录 {report['independent_detection_records']} 条（不是去重烟实例数）。",
              f"首批 20 条末端原帧复核：{report['endpoint_review_counts']}。位置候选保存不自动代表归属确定。"]
    lines += ['', '每条施放、视频定位、候选记录与末端坐标见同名 JSON。',
              '复现：`.venv-vod/Scripts/python -m src.vod_enrichment.omen_position_audit`。']
    (root/'reports/omen-position-audit.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    result = build()
    print(json.dumps({'rib_cues': result['rib_cues'], 'counts': result['counts']}))
