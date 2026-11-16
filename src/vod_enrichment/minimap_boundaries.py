"""Local minimap change proposals, never round-end truth or human review.

Legacy times only bound the search. Ranking uses sampled video pixels. A map
disappearing or players becoming still can happen mid-round; all results need
review and their sampling brackets are NOT calibrated event-time intervals.
"""
from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from time import perf_counter
from pathlib import Path

import cv2
import numpy as np

from . import store
from .media import frames
from .smoke_layout import check, template

VERSION = 'minimap-boundary-proposals-2'
SCAN = {'coarse_fps': 2, 'fine_fps': 15, 'local_radius_ms': 2000,
        'persistence_ms': 1000, 'motion_horizon_ms': 500,
        'coarse_max_gap_ms': 750, 'fine_max_gap_ms': 150,
        'native_max_gap_ms': 50, 'max_candidates': 3}


def change_candidates(rows, edge, *, max_gap_ms=750.0):
    """Require a full second of continuous evidence on BOTH sides at any fps."""
    candidates = []
    times = [r['video_ms'] for r in rows]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Samples require unique increasing PTS')
    for i in range(1, len(rows)):
        left = bisect_right(times, times[i-1] - SCAN['persistence_ms']) - 1
        right = bisect_left(times, times[i] + SCAN['persistence_ms'])
        if left < 0 or right >= len(rows):
            continue
        if any(b-a > max_gap_ms for a, b in zip(times[left:right], times[left+1:right+1])):
            continue
        before, after = rows[left:i], rows[i:right+1]
        old_valid = sum(r['layout_valid'] for r in before)
        new_valid = sum(r['layout_valid'] for r in after)
        reason, score = None, 0.0
        if edge == 'end' and old_valid == len(before) and new_valid == 0:
            reason, score = 'minimap_disappeared', 2.0
        elif edge == 'start' and old_valid == 0 and new_valid == len(after):
            reason, score = 'minimap_appeared', 2.0
        elif old_valid == len(before) and new_valid == len(after) and all(r.get('motion') is not None for r in before+after):
            old = float(np.median([r['motion'] for r in before]))
            new = float(np.median([r['motion'] for r in after]))
            high, low = (new, old) if edge == 'start' else (old, new)
            if high >= .002 and low <= high * .35:
                reason = 'motion_started' if edge == 'start' else 'motion_settled'
                score = min(1.0, (high - low) / .02)
        if reason:
            candidates.append({'video_ms': rows[i]['video_ms'],
                               'bracket_ms': [rows[i-1]['video_ms'], rows[i]['video_ms']],
                               'reason': reason, 'ranking_score': score, 'index': i})
    return candidates


def rank_changes(rows, edge):
    """Rank coarse candidates; spacing bounds subsequent fine-scan cost."""
    candidates = change_candidates(rows, edge)
    selected = []
    for row in sorted(candidates, key=lambda r: (-r['ranking_score'], r['video_ms'])):
        if all(abs(row['video_ms'] - old['video_ms']) >= 2500 for old in selected):
            selected.append(row)
        if len(selected) == SCAN['max_candidates']:
            break
    return selected


def choose_refinement(coarse, rows, edge, max_gap_ms):
    matches = [r for r in change_candidates(rows, edge, max_gap_ms=max_gap_ms)
               if r['reason'] == coarse['reason']
               and r['bracket_ms'][0] >= coarse['bracket_ms'][0]
               and r['bracket_ms'][1] <= coarse['bracket_ms'][1]]
    return min(matches, key=lambda r: (abs(r['video_ms']-coarse['video_ms']), -r['ranking_score']), default=None)


def measure_frames(decoded, roi, reference, *, step_ms):
    """Use real PTS, and a ~500ms motion baseline independent of scan fps."""
    rows, crops, times, masks = [], [], [], []
    x, y, w, h = roi
    for pts, frame in decoded:
        if times and pts < times[-1]:
            raise ValueError('Video PTS moved backwards')
        if times and pts == times[-1]:
            continue
        crop = frame[y:y+h, x:x+w].copy()
        layout = check(crop, reference)
        hsv = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2HSV)
        colored = ((hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 140)).astype(np.uint8)
        motion, ref_time, delta = None, None, None
        target = pts - SCAN['motion_horizon_ms']
        index = bisect_left(times, target)
        possible = [j for j in (index-1, index) if 0 <= j < len(times)]
        if possible and target >= (times[0] if times else pts):
            j = min(possible, key=lambda k: abs(times[k]-target))
            history = times[j:] + [pts]
            if (abs(times[j]-target) <= max(40, step_ms*.55)
                    and all(b-a <= step_ms*1.6 for a, b in zip(history, history[1:]))):
                motion = float(np.mean(colored != masks[j]))
                ref_time, delta = times[j], pts-times[j]
        rows.append({'video_ms': pts, 'layout_valid': layout['coordinate_transform_valid'],
                     'layout_score': layout['score'], 'motion': motion,
                     'motion_reference_ms': ref_time, 'motion_delta_ms': delta})
        crops.append(crop)
        times.append(pts)
        masks.append(colored)
    return rows, crops


def merged_windows(candidates, lo, hi):
    windows = sorted((max(lo, c['bracket_ms'][0]-SCAN['local_radius_ms']),
                      min(hi, c['bracket_ms'][1]+SCAN['local_radius_ms'])) for c in candidates)
    merged = []
    for start, end in windows:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def refine_candidates(candidates, edge, scan, lo, hi):
    """Fine scan merged neighborhoods; native refinement only for layout edges.

    scan(start, end, fps) returns measured rows/crops. Failure retains the coarse
    boundary. Motion is intentionally not given native-frame precision.
    """
    windows = merged_windows(candidates, lo, hi)
    fine = [(window, *scan(*window, SCAN['fine_fps'])) for window in windows]
    output = []
    for original in candidates:
        candidate = {k: v for k, v in original.items() if k != 'index'}
        candidate['coarse_video_ms'] = original['video_ms']
        candidate['coarse_bracket_ms'] = list(original['bracket_ms'])
        meta = {'status': 'coarse_only', 'motion_horizon_ms': SCAN['motion_horizon_ms'],
                'note': 'No stable matching fine transition; coarse bracket retained'}
        candidate['refinement'] = meta
        selected_data = None
        for window, rows, crops in fine:
            if not window[0] <= original['video_ms'] <= window[1]:
                continue
            refined = choose_refinement(original, rows, edge, SCAN['fine_max_gap_ms'])
            if refined is None:
                continue
            candidate.update({k: v for k, v in refined.items() if k != 'index'})
            meta.update(status='fine_refined', note='15 fps signal localization; not event-time accuracy', fine_window_ms=window)
            selected_data = (rows, crops)
            if original['reason'].startswith('minimap_'):
                native_window = [max(lo, refined['bracket_ms'][0]-1500), min(hi, refined['bracket_ms'][1]+1500)]
                native_rows, native_crops = scan(*native_window, None)
                native = choose_refinement(refined, native_rows, edge, SCAN['native_max_gap_ms'])
                meta['native_window_ms'] = native_window
                if native is not None:
                    candidate.update({k: v for k, v in native.items() if k != 'index'})
                    meta.update(status='native_refined', note='Adjacent native PTS with stable layout evidence; not round-end truth')
                    selected_data = (native_rows, native_crops)
                else:
                    meta['native_status'] = 'unresolved_keep_fine'
            break
        meta['sampling_bracket_ms'] = list(candidate['bracket_ms'])
        output.append((candidate, selected_data))
    return output


def build_proposals(plan, output):
    """Cache scans by source stat, ROI, windows and implementation digest."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    result = {'version': VERSION, 'status': 'proposal', 'human_verified': False,
              'scan_policy': dict(SCAN),
              'search_source': 'legacy_index_hint', 'signal_source': 'video_minimap_pixels',
              'note': '像素变化候选；不是已识别的胜负时刻。采样区间不是准确率或事件误差保证。', 'sources': {}}
    for source in plan['sources']:
        media = Path(source['media_path'])
        stat = media.stat()
        identity = {'asset_id': source['asset_id'], 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                    'registration': source['registration_candidate'], 'rounds': source['rounds'],
                    'roi_px': source['roi_px'], 'scan_policy': dict(SCAN),
                    'code': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'decoder_code': hashlib.sha256(Path(__file__).with_name('media.py').read_bytes()).hexdigest(),
                    'layout_code': hashlib.sha256(Path(__file__).with_name('smoke_layout.py').read_bytes()).hexdigest()}
        directory = output / store.digest(identity)
        directory.mkdir(exist_ok=True)
        reference = template(source['map_name'], source['registration_candidate'])
        rounds = {}
        for rnd in source['rounds']:
            edges = {}
            for edge in ('start', 'end'):
                cache = directory / f"r{rnd['round_num']}-{edge}.json"
                if cache.exists():
                    import json
                    saved = json.loads(cache.read_text(encoding='utf-8'))
                    images = [image for c in saved['candidates'] for image in c['images'] + c.get('detail_images', [])]
                    if all((output.parent / image['path']).is_file()
                           and hashlib.sha256((output.parent / image['path']).read_bytes()).hexdigest() == image['sha256'] for image in images):
                        edges[edge] = saved
                        continue
                hint = rnd[f'{edge}_ms']
                lo, hi = max(0, hint-15000), hint+15000
                scans = []
                def scan(start, end, fps):
                    began = perf_counter()
                    measured = measure_frames(frames(media, start, end, fps), source['roi_px'], reference,
                                              step_ms=1000/(fps or 60))
                    scans.append({'window_ms': [start, end], 'fps': fps, 'native': fps is None,
                                  'sample_count': len(measured[0]), 'elapsed_seconds': perf_counter()-began,
                                  'samples': measured[0]})
                    return measured
                rows, crops = scan(lo, hi, SCAN['coarse_fps'])
                coarse = rank_changes(rows, edge)
                proposals = []
                for ci, (candidate, refined_data) in enumerate(refine_candidates(coarse, edge, scan, lo, hi)):
                    evidence_rows, evidence_crops = refined_data or (rows, crops)
                    times = [r['video_ms'] for r in evidence_rows]
                    candidate['images'], candidate['detail_images'] = [], []
                    points = [(candidate['video_ms']-1000, '变化前', 'images'),
                              (candidate['video_ms'], '变化时', 'images'),
                              (candidate['video_ms']+1000, '变化后', 'images')]
                    if refined_data:
                        points += [(candidate['bracket_ms'][0], '边界前帧', 'detail_images'),
                                   (candidate['bracket_ms'][1], '边界后帧', 'detail_images')]
                    for number, (time, label, group) in enumerate(points):
                        j = min(range(len(times)), key=lambda k: abs(times[k]-time))
                        path = directory / f"r{rnd['round_num']}-{edge}-{ci}-{number}.jpg"
                        if not cv2.imwrite(str(path), evidence_crops[j]):
                            raise OSError(f'Cannot write {path}')
                        candidate[group].append({'path': path.relative_to(output.parent).as_posix(),
                                                    'video_ms': times[j], 'label': label,
                                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
                    proposals.append(candidate)
                edges[edge] = {'status': 'candidate' if proposals else 'unknown', 'hint_ms': hint,
                               'search_ms': [lo, hi], 'candidates': proposals, 'samples': rows,
                               'scan_passes': scans,
                               'coarse_candidates': [{k: v for k, v in c.items() if k != 'index'} for c in coarse]}
                store.atomic_json(cache, edges[edge])
                print(f"{source['map_id']} round {rnd['round_num']} {edge}: {len(proposals)} visual candidates", flush=True)
            rounds[str(rnd['round_num'])] = edges
        result['sources'][source['map_id']] = {'asset_id': source['asset_id'], 'provenance': identity, 'rounds': rounds}
    store.atomic_json(output / 'proposals.json', result)
    return result
