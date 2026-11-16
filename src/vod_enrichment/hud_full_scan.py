"""Resumable native-PTS observations. Scan fingerprints are independent of merging."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import time

import cv2
import psutil

from . import media, store
from .hud_full_reader import FullReader
from .hud_candidates import CONFIG
from .trajectory_stage0 import read, sha256, immutable_json
from .valoscribe_backend import DEFAULT_CACHE, lock_data, verify
from .replay import REPO, load_replay

ROOT = store.ROOT / 'trajectory' / 'full'


def write_jsonl(path, rows):
    temp = path.with_suffix(path.suffix + '.partial')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    os.replace(temp, path)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def intervals(windows):
    result = []
    for start, end in sorted(windows):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        elif end > start:
            result.append([start, end])
    return result


def trigger(previous, row):
    if previous is None:
        return []
    reasons = []
    a, b = previous['header'], row['header']
    if previous['layout'] != row['layout']:
        reasons.append('layout')
    for field in ('scores', 'clock', 'spike'):
        if a.get(field, {}).get('value') != b.get(field, {}).get('value'):
            reasons.append(field)
    def kills(r):
        return {(v['killer_agent'], v['killer_side'], v['victim_agent'], v['victim_side']) for v in r['killfeed']}
    if kills(previous) != kills(row):
        reasons.append('killfeed')
    for p, q in zip(previous['slots'], row['slots']):
        if (p['health']['value'] != q['health']['value'] or p['death_card'] != q['death_card'] or
                p['ultimate']['points'] != q['ultimate']['points'] or
                [v['charges'] for v in p['abilities'].values()] != [v['charges'] for v in q['abilities'].values()]):
            reasons.append('player_state')
            break
    return reasons


def _work(job):
    root = Path(job['root'])
    folder = root / 'rounds' / job['key']
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / 'complete.json'
    if complete.exists():
        record = read(complete)
        if record['job_hash'] != store.digest(job):
            raise ValueError('Checkpoint input changed')
        for name, digest in record['files'].items():
            if sha256(folder / name) != digest:
                raise ValueError('Checkpoint evidence changed')
        return {**record, 'restored': True}
    cv2.setNumThreads(1)
    started = time.perf_counter()
    reader = FullReader(Path(job['dependency']), Path(job['layout']), job['agents'], ocr=job['ocr'])
    path = Path(job['video_path'])
    previous, rows, triggers = None, [], []
    peak_rss = psutil.Process().memory_info().rss
    for pts, frame in media.frames(path, job['start_ms'], job['end_ms'], fps=5):
        row = reader.read(frame, pts)
        row.update(asset_id=job['asset_id'], map_id=job['map_id'], round_hint=job['round_hint'], sample_pass='base_5fps')
        why = trigger(previous, row)
        if why:
            triggers.append({'start_ms': previous['video_ms'], 'end_ms': pts, 'reasons': why})
        rows.append(row)
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
        previous = row
    # Preserve complete baseline separately; crash during refinement does not publish a checkpoint.
    write_jsonl(folder / 'base.jsonl', rows)
    seen = {round(r['video_ms'], 5) for r in rows}
    fine = intervals([(max(job['start_ms'], t['start_ms']-100), min(job['end_ms'], t['end_ms']+100)) for t in triggers])
    # Native pass is a bounded header/kill first-appearance diagnostic, not another OCR pass.
    native = intervals([(t['start_ms'], t['end_ms']) for t in triggers if set(t['reasons']) & {'clock', 'spike', 'killfeed'}])
    refined = []
    reader.identity = {}
    reader.last_layout = None
    reader.last_ocr = -1e12
    for start, end in fine:
        for pts, frame in media.frames(path, start, end, fps=15):
            if round(pts, 5) in seen:
                continue
            row = reader.read(frame, pts)
            row.update(asset_id=job['asset_id'], map_id=job['map_id'], round_hint=job['round_hint'], sample_pass='refine_15fps')
            refined.append(row)
            seen.add(round(pts, 5))
    write_jsonl(folder / 'refined.jsonl', refined)
    native_rows = []
    for start, end in native:
        for pts, frame in media.frames(path, start, end, fps=None):
            # Native header observations are kept separately, with their own deduplication.
            with reader.cropper.frame_scope(frame):
                killfeed = None
                if any('killfeed' in w['reasons'] and w['start_ms'] <= pts <= w['end_ms'] for w in triggers):
                    killfeed = []
                    for index, entry in enumerate(reader.cropper.crop_killfeed(frame)):
                        for _, detection in reader.cached(('kill', index), entry, lambda: reader.kill._detect_entry(entry, index)):
                            d = detection.model_dump()
                            d.update(score=d.pop('confidence'), confidence=None, entry_index=index)
                            killfeed.append(d)
                native_rows.append({'video_ms': pts, 'header': reader.header(frame), 'killfeed': killfeed,
                                    'asset_id': job['asset_id'], 'map_id': job['map_id'],
                                    'sample_pass': 'native_header', 'trigger_window': [start, end]})
    native_rows = list({round(r['video_ms'], 5): r for r in native_rows}.values())
    write_jsonl(folder / 'native.jsonl', sorted(native_rows, key=lambda r: r['video_ms']))
    immutable_json(folder / 'triggers.json', triggers)
    record = {'job_hash': store.digest(job), 'key': job['key'], 'start_ms': job['start_ms'], 'end_ms': job['end_ms'],
              'base_frames': len(rows), 'refined_frames': len(refined), 'native_frames': len(native_rows),
              'status': 'scanned' if rows else 'missing_video', 'elapsed_seconds': time.perf_counter()-started,
              'peak_memory_bytes': max(peak_rss, psutil.Process().memory_info().rss),
              'files': {name: sha256(folder / name) for name in ('base.jsonl', 'refined.jsonl', 'native.jsonl', 'triggers.json')}}
    immutable_json(complete, record)
    return record


def scan(maps, rounds=None, output=ROOT, dependency=None, layout=CONFIG, workers=2, ocr=True):
    if not maps or len(set(maps)) != len(maps) or any(mid.split('-')[0] == '272' for mid in maps):
        raise ValueError('Explicit unique development maps required; holdout excluded')
    dependency = verify(dependency or DEFAULT_CACHE / lock_data()['commit'])
    sources = {}
    for mid in maps:
        config = read(store.ROOT / 'configs' / f'{mid}.json')
        path = store.asset_path(config['video']['asset_id']).resolve()
        _, replay = load_replay(mid)
        sources[mid] = {'config': config, 'video_path': str(path), 'video_sha256': sha256(path),
                        'agents': sorted(set(replay['agents'].values())),
                        'agent_filter_source': 'rib_map_roster', 'independent_reference': False}
    packages = {}
    for name in ('numpy', 'opencv-contrib-python', 'paddleocr', 'paddlepaddle', 'av', 'pydantic', 'pytesseract', 'psutil'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    manifest = {'version': 'full-hud-scan-1', 'maps': maps, 'rounds': rounds, 'sources': sources,
                'layout': read(layout), 'layout_sha256': sha256(layout), 'dependency': lock_data(),
                'sampling': {'base_fps': 5, 'refine_fps': 15, 'native_header': True, 'ocr_interval_ms': 10000},
                'ocr': ocr, 'packages': packages, 'python': platform.python_version(),
                'code': {n: sha256(Path(__file__).with_name(n)) for n in
                         ('hud_full_scan.py', 'hud_full_reader.py', 'hud_candidates.py', 'valoscribe_backend.py', 'media.py')},
                'independent_reference': False, 'development_exposed': True}
    manifest['local_templates'] = {str(p.relative_to(Path(__file__).parent)): sha256(p) for p in
                                   sorted((Path(__file__).parent / 'templates/hud_americas2026').glob('*')) if p.is_file()}
    if ocr:
        model_root = Path.home() / '.paddlex/official_models'
        manifest['ocr_models'] = {str(p.relative_to(model_root)): sha256(p) for name in
                                 ('PP-OCRv5_mobile_det', 'en_PP-OCRv5_mobile_rec')
                                 for p in sorted((model_root / name).glob('*')) if p.suffix in ('.json', '.pdiparams', '.yml')}
    root = Path(output).resolve() / store.digest(manifest)[:20]
    immutable_json(root / 'run-manifest.json', manifest)
    # Freeze the layout path used by workers; edits to repository config cannot alter a running scan.
    immutable_json(root / 'layout.json', read(layout))
    jobs = []
    for mid, source in sources.items():
        config = source['config']
        for i, rnd in enumerate(config['rounds']):
            if rounds and rnd['round_num'] not in rounds:
                continue
            start = max(0., rnd['segments'][0]['video_start_ms']-3000)
            end = (config['rounds'][i+1]['segments'][0]['video_start_ms']-3000 if i+1 < len(config['rounds']) else
                   min(config['video']['duration_ms'], rnd['segments'][-1]['video_end_ms']+15000))
            jobs.append({'root': str(root), 'dependency': str(dependency), 'layout': str(root / 'layout.json'),
                         'key': f'{mid}-r{rnd["round_num"]:03d}', 'map_id': mid, 'round_hint': rnd['round_num'],
                         'asset_id': config['video']['asset_id'], 'video_path': source['video_path'],
                         'start_ms': start, 'end_ms': end, 'agents': source['agents'], 'ocr': ocr})
    if not jobs:
        raise ValueError('No requested rounds exist')
    if shutil.disk_usage(root).free < 5 * 1024**3:
        raise OSError('Need at least 5 GiB free for observation caches')
    immutable_json(root / 'jobs.json', jobs)
    print(json.dumps({'scan': str(root), 'rounds': len(jobs)}), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_work, job) for job in jobs]
        for f in as_completed(futures):
            result = f.result()
            print(json.dumps({'completed': result['key'], 'base_frames': result['base_frames'],
                              'seconds': result['elapsed_seconds'], 'restored': result.get('restored', False)}), flush=True)
    immutable_json(root / 'scan-complete.json', {'jobs': [j['key'] for j in jobs],
                                               'checkpoints': {j['key']: sha256(root / 'rounds' / j['key'] / 'complete.json') for j in jobs}})
    return root
