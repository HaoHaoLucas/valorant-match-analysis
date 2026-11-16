"""Offline HUD candidates from pinned Valoscribe and optional video-only name OCR.

No RIB/VLR roster lookup, cast inference, reference import, or stable-ID assignment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from . import media, store
from .trajectory_stage0 import contained, immutable_json, local_url, read, sha256, verify_batch
from .valoscribe_backend import DEFAULT_CACHE, load, lock_data

CONFIG = Path(__file__).with_name('hud_americas2026.json')
OUTPUT = store.ROOT / 'trajectory' / 'hud-candidates'
VERSION = 'hud-candidates-1'


def name_observations(result, count=10, row_height=150, min_score=.8):
    """Map OCR boxes back to slots; ambiguous/multi-line rows abstain."""
    grouped = [[] for _ in range(count)]
    for text, score, polygon in zip(result.get('rec_texts', []), result.get('rec_scores', []), result.get('rec_polys', [])):
        ys = np.asarray(polygon, dtype=float)[:, 1]
        index = int(float(ys.mean()) // row_height)
        if not 0 <= index < count or ys.min() < index * row_height or ys.max() >= (index + 1) * row_height:
            continue
        grouped[index].append({'text': str(text).strip(), 'score': float(score)})
    values = []
    for candidates in grouped:
        valid = len(candidates) == 1 and candidates[0]['score'] >= min_score and bool(candidates[0]['text'])
        values.append({'value': candidates[0]['text'] if valid else None,
                       'raw': candidates, 'confidence': None,
                       'reason': None if valid else 'unreadable_or_ambiguous_name'})
    return values


class NameReader:
    def __init__(self, minimum):
        # Existing local models only: a trial must not silently change OCR weights.
        root = Path.home() / '.paddlex' / 'official_models'
        self.paths = [root / n for n in ('PP-OCRv5_mobile_det', 'en_PP-OCRv5_mobile_rec')]
        if not all(p.is_dir() for p in self.paths):
            raise ValueError('Cached PP-OCRv5 mobile models required; use --ocr none for detector-only trial')
        os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
        from paddleocr import PaddleOCR
        self.engine = PaddleOCR(device='cpu', enable_mkldnn=False, use_doc_orientation_classify=False,
                               use_doc_unwarping=False, use_textline_orientation=False,
                               text_detection_model_name=self.paths[0].name,
                               text_recognition_model_name=self.paths[1].name,
                               text_detection_model_dir=str(self.paths[0]),
                               text_recognition_model_dir=str(self.paths[1]))
        self.minimum = minimum

    def fingerprint(self):
        return {p.name: {str(f.relative_to(p)): sha256(f) for f in sorted(p.rglob('*'))
                         if f.is_file() and f.suffix in ('.json', '.yml', '.yaml', '.pdiparams')}
                for p in self.paths}

    def read(self, crops):
        canvas = np.zeros((500, 180, 3), np.uint8)
        for i, row in enumerate(crops):
            image = row['player_name']
            if image.shape[0] > 30 or image.shape[1] > 160:
                raise ValueError('Name ROI incompatible with OCR collage')
            canvas[i * 50 + 10:i * 50 + 10 + image.shape[0], 10:10 + image.shape[1]] = image
        result = list(self.engine.predict(cv2.resize(canvas, None, fx=3, fy=3)))[0].json
        if callable(result):
            result = result()
        if isinstance(result, str):
            result = json.loads(result)
        return name_observations(result.get('res', result), min_score=self.minimum)


def agent_candidate(scores, minimum=.7, margin=.08):
    ranked = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    best = ranked[0] if ranked else (None, 0.)
    gap = best[1] - (ranked[1][1] if len(ranked) > 1 else 0.)
    accepted = best[0] is not None and best[1] >= minimum and gap >= margin
    return {'value': best[0] if accepted else None, 'score': best[1], 'margin': gap,
            'confidence': None, 'top_candidates': [{'agent': a, 'score': s} for a, s in ranked[:3]],
            'reason': None if accepted else 'template_missing_or_ambiguous'}


def ultimate_candidate(raw, visible):
    """Never publish upstream's hardcoded full=7 as an observed point count."""
    out = {'points': None, 'required': None, 'ready': None, 'active': None,
           'confidence': None, 'raw': raw, 'reason': 'hud_or_card_unreadable'}
    if not visible or raw is None or 'error' in raw:
        return out
    if raw['is_full']:
        out.update(ready=True, reason='full_ring_denominator_unverified')
    elif raw['charges'] > 0:
        out.update(points=raw['charges'], ready=False, reason='partial_ring_candidate_denominator_unverified')
    else:
        # Missing rings/death animation can look like zero. Require manual evidence.
        out['reason'] = 'zero_or_missing_ring_ambiguous'
    return out


def validate_layout(config):
    if config['native_size'] != [1920, 1080]:
        raise ValueError('Only native 1920x1080 layout supported')
    base = config['regions']['player_info']
    if base['individual_height'] * 5 + base['offset'] * 4 > base['height']:
        raise ValueError('HUD layout does not contain five rows')
    if min(base['x'], base['y']) < 0 or base['x'] + base['width'] > 960 or base['y'] + base['height'] > 1080:
        raise ValueError('HUD card bounds outside native frame')
    for rect in config['regions']['individual_player_info'].values():
        if min(rect['x'], rect['y']) < 0 or min(rect['width'], rect['height']) <= 0 or rect['x'] + rect['width'] > base['width'] or rect['y'] + rect['height'] > base['individual_height']:
            raise ValueError('HUD element outside card')


def card_rect(config, slot):
    row = config['regions']['player_info']
    x = row['x'] if slot < 5 else 1920 - row['x'] - row['width']
    return [x, row['y'] + slot % 5 * (row['individual_height'] + row['offset']), row['width'], row['individual_height']]


def health_bar_evidence(card, side, layout_ok):
    """Americas 2026 candidate gate, not a calibrated life/health detector.

    A translucent dead card can expose a saturated scene behind it. Require
    team-color horizontal geometry AND bright glyphs in the health-number ROI.
    A missing/occluded bar never establishes death; short low-HP bars can pass.
    """
    out = {'version': 'americas-health-bar-2', 'active_candidate': False,
           'confidence': None, 'reason': 'unsupported_card', 'legacy_fraction': None}
    if card.shape[:2] != (90, 320):
        return out
    normalized = card if side == 'left' else cv2.flip(card, 1)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    saturated = (sat > 100) & (val > 100)
    colored = saturated & ((hue <= 10) | (hue >= 170) | ((hue >= 70) & (hue <= 110)))
    strip = colored[37:44, 60:310]
    columns = np.flatnonzero(strip.sum(axis=0) >= 4)
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    run = max(runs, key=len)
    start, width = (int(run[0]), len(run)) if len(run) else (None, 0)
    contrast = 0.
    if width:
        xs = 60 + run
        contrast = float(colored[37:44, xs].mean() -
                         (colored[33:36, xs].mean() + colored[45:48, xs].mean()) / 2)
    # Presence only: this does not OCR a health value or imply 100 HP.
    digit_pixels = int(((sat[10:30, 265:308] < 80) & (val[10:30, 265:308] > 190)).sum())
    geometry = width >= 4 and start <= 6 and contrast >= .4
    accepted = layout_ok and geometry and digit_pixels >= 12
    out.update(active_candidate=bool(accepted),
               reason='bar_and_health_glyphs' if accepted else
               'layout_unverified' if not layout_ok else 'bar_or_health_glyphs_unconfirmed',
               legacy_fraction=float(saturated[37:44, 60:310].mean()),
               team_color_fraction=float(strip.mean()), run_start_px=start, run_width_px=width,
               vertical_contrast=contrast, health_glyph_pixels=digit_pixels)
    return out


class HudReader:
    def __init__(self, dependency, config_path, names=None):
        self.config = read(config_path)
        validate_layout(self.config)
        self.cropper, self.agents, self.abilities, self.ultimates = load(dependency, config_path)
        self.names = names

    def read(self, frame):
        if list(frame.shape[1::-1]) != self.config['native_size']:
            return {'layout_status': 'unsupported_resolution', 'slots': []}
        gates = self.config['gates']
        with self.cropper.frame_scope(frame):
            crops = self.cropper.crop_player_info(frame)
            agents = []
            for i in range(10):
                _, _, debug = self.agents.detect_with_debug(frame, i)
                scores = {a: v['confidence'] for a, v in debug.get('match_scores', {}).items()}
                agents.append(agent_candidate(scores, gates['agent_min_score'], gates['agent_min_margin']))
            layout_ok = sum(a['value'] is not None for a in agents) >= gates['layout_min_agents']
            names = self.names.read(crops) if self.names and layout_ok else [
                {'value': None, 'raw': [], 'confidence': None,
                 'reason': 'ocr_disabled' if not self.names else 'layout_unverified'} for _ in range(10)]
            slots = []
            for i, crop in enumerate(crops):
                x, y, w, h = card_rect(self.config, i)
                card = frame[y:y+h, x:x+w]
                bar = health_bar_evidence(card, crop['side'], layout_ok)
                readable = bar['active_candidate']
                raw_ultimate = None
                raw_abilities = {}
                if readable:
                    try:
                        value = self.ultimates.detect_ultimate(frame, i, crop['side'])
                        raw_ultimate = {**value[0].model_dump(), 'white_pixel_ratio': float(value[1])} if value else None
                    except ValueError as error:
                        raw_ultimate = {'error': type(error).__name__, 'reason': 'upstream_point_range_or_validation'}
                    raw_abilities = {k: v.model_dump() if v else None for k, v in self.abilities.detect_player_abilities(frame, i, crop['side']).items()}
                abilities = {k: {'charges': raw_abilities.get(k, {}).get('charges') if raw_abilities.get(k) else None,
                                  'ability_id': None, 'active': None, 'confidence': None,
                                  'raw': raw_abilities.get(k), 'reason': 'visual_pips_only_semantics_unverified' if readable else 'hud_or_card_unreadable'}
                             for k in ('ability_1', 'ability_2', 'ability_3')}
                agent = agents[i]
                if not layout_ok:
                    agent = {**agent, 'value': None, 'reason': 'layout_unverified'}
                slots.append({'screen_slot': i, 'screen_side': crop['side'], 'player_uid': None, 'team_uid': None,
                              'card_rect_px': [x, y, w, h], 'card_status': 'active_bar_candidate' if readable else 'unreadable_or_inactive',
                              'health_bar_fraction': bar['legacy_fraction'], 'health_bar_evidence': bar, 'life_state': 'unknown',
                              'name': names[i], 'agent': agent, 'ultimate': ultimate_candidate(raw_ultimate, readable),
                              'abilities': abilities})
        return {'layout_status': 'active_hud_candidate' if layout_ok else 'layout_unverified', 'slots': slots}


def select_rows(selection, split, limit):
    if limit < 1:
        raise ValueError('At least one frame per source required')
    sources = sorted({row['map_id'] for row in selection['rows'] if row['kind'] == 'frame' and (split == 'both' or row['split'] == split)})
    result = []
    for source in sources:
        rows = [r for r in selection['rows'] if r['map_id'] == source and r['kind'] == 'frame']
        result.extend(rows[:limit])
    if not result:
        raise ValueError('No eligible frames')
    if any(r['map_id'].split('-')[0] == '272' or r['split'] not in ('train', 'dev') for r in result):
        raise ValueError('Holdout cannot enter this development trial')
    return result


def summarize(rows):
    groups = {}
    for mid in sorted({r['map_id'] for r in rows}):
        subset = [r for r in rows if r['map_id'] == mid]
        slots = [s for r in subset for s in r['slots']]
        total = len(subset) * 10
        counts = {'name': sum(s['name']['value'] is not None for s in slots),
                  'agent': sum(s['agent']['value'] is not None for s in slots),
                  'ultimate_points': sum(s['ultimate']['points'] is not None for s in slots),
                  'ultimate_ready': sum(s['ultimate']['ready'] is not None for s in slots),
                  'ability_slots': sum(a['charges'] is not None for s in slots for a in s['abilities'].values())}
        groups[mid] = {'split': subset[0]['split'], 'frames': len(subset), 'slot_opportunities': total,
                       'layout_status': dict(Counter(r['layout_status'] for r in subset)), 'candidate_counts': counts,
                       'abstained': {k: (total * 3 if k == 'ability_slots' else total) - v for k, v in counts.items()},
                       'accuracy': None, 'reference_count': 0}
    return {'status': 'candidate_trial_reference_pending', 'sources': groups,
            'calibrated_probabilities': False, 'cast_events_generated': 0, 'stable_id_assignments': 0,
            'independent_reference_writes': 0, 'model_accuracy_evaluated': False}


def export_page(root, manifest, rows, summary):
    data = {'version': VERSION, 'run_id': root.name, 'manifest_sha256': sha256(root / 'run-manifest.json'),
            'rows': rows, 'summary': summary}
    template = Path(__file__).with_name('hud_candidates.html').read_text(encoding='utf-8')
    page = template.replace('__HUD_DATA__', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c'))
    (root / 'review.html').write_text(page, encoding='utf-8')
    lines = ['# HUD 候选试接入', '', '状态：自动候选已生成，独立准确率未评估。', '',
             '| 来源 | 帧 | 姓名候选 | 特工候选 | 大招点数候选 | 技能槽候选 |', '|---|---:|---:|---:|---:|---:|']
    for mid, group in summary['sources'].items():
        c, n = group['candidate_counts'], group['slot_opportunities']
        lines.append(f'| {mid} | {group["frames"]} | {c["name"]}/{n} | {c["agent"]}/{n} | {c["ultimate_points"]}/{n} | {c["ability_slots"]}/{3*n} |')
    lines += ['', '- 数量是产生候选的覆盖数，不是正确数。没有独立 HUD 参考，准确率保持 null。',
              '- 原始满环 7 点已屏蔽；分母未知时满环只给 ready 候选，零环保留未知。',
              '- 技能槽为上游归一化槽序，尚未验证与具体技能名称对应；不生成施放或生效事件。',
              '- HUD 槽位不等于稳定选手/队伍 ID；生命状态保持未知。',
              '- 看过本页的样本需记录候选暴露，不能再称为无预测提示的独立参考。',
              '- 原阶段 0 批次和人工记录未改写。', '']
    (root / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def run(batch, dependency, config_path=CONFIG, output=OUTPUT, split='both', limit=10, ocr='paddle', assisted_only=False):
    batch = Path(batch).resolve()
    batch_manifest, selection = verify_batch(batch, media=True)
    config = read(config_path)
    validate_layout(config)
    eligible = {'rows': [r for r in selection['rows'] if r.get('review_group') == 'assisted']} if assisted_only else selection
    selected = select_rows(eligible, split, limit)
    # Decode only the sources whose content verify_batch actually hashed.
    # An editable discovery source-plan must never redirect this frozen run.
    sources = {r['map_id']: r for r in batch_manifest['sources']}
    for row in selected:
        source = sources[row['map_id']]
        if row['asset_id'] != source['asset_id'] or row['split'] != source['split']:
            raise ValueError('Selection source identity differs from frozen manifest')
    names = NameReader(config['gates']['name_min_score']) if ocr == 'paddle' else None
    reader = HudReader(dependency, config_path, names)
    packages = {}
    for package in ('numpy', 'opencv-python', 'av', 'pydantic', 'paddleocr', 'paddlepaddle'):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    manifest = {'version': VERSION, 'batch_id': batch.name,
                'batch_manifest_sha256': sha256(batch / 'run-manifest.json'),
                'selection_sha256': sha256(batch / 'selection.json'), 'source_plan_sha256': sha256(batch / 'source-plan.json'),
                'upstream': lock_data(), 'layout': config, 'ocr': ocr,
                'ocr_models': names.fingerprint() if names else None, 'packages': packages, 'python': platform.python_version(),
                'code': {n: sha256(Path(__file__).with_name(n)) for n in ('hud_candidates.py', 'hud_candidates.html', 'valoscribe_backend.py', 'media.py')},
                'selected_ids': [r['id'] for r in selected], 'mode': 'video_only', 'input_profile': 'automatic_video',
                'roster_lookup': 'none', 'prediction_exposed': True, 'reference_status': 'not_reference',
                'sampling': 'first N per source from existing seed-42 random list; not selected by detector output'}
    root = Path(output).resolve() / store.digest(manifest)[:20]
    immutable_json(root / 'run-manifest.json', manifest)
    rows = []
    for item in selected:
        target = root / 'observations' / f'{item["id"]}.json'
        if target.exists():
            row = read(target)
            if row['selection_item_sha256'] != store.digest(item) or row['manifest_sha256'] != sha256(root / 'run-manifest.json'):
                raise ValueError('Cached candidate source changed')
            for file, digest in row['evidence_files'].items():
                if sha256(contained(root, file)) != digest:
                    raise ValueError('Cached candidate evidence modified')
        else:
            started = time.perf_counter()
            source = sources[item['map_id']]
            pts, frame = next(media.frames(Path(source['media_path']), item['video_ms'], item['video_ms'] + 1000, fps=None))
            if abs(pts - item['video_ms']) > .1:
                raise ValueError('Decoded PTS does not match frozen selection')
            row = {'id': item['id'], 'map_id': item['map_id'], 'split': item['split'], 'round_num': item['round_num'],
                   'asset_id': item['asset_id'], 'video_ms': pts, 'action_ms': None,
                   'manifest_sha256': sha256(root / 'run-manifest.json'), 'selection_item_sha256': store.digest(item),
                   'review_status': 'candidate_unreviewed', 'prediction_exposed': True, **reader.read(frame)}
            files = {}
            image_path = f'images/{item["id"]}.png'
            (root / 'images').mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(root / image_path), frame):
                raise OSError('Failed to save native evidence')
            files[image_path] = sha256(root / image_path)
            row['frame_path'] = image_path
            row['source_video_url'] = local_url(source['media_path'], root) + f'#t={pts/1000:.3f}'
            for slot in row['slots']:
                x, y, w, h = slot['card_rect_px']
                path = f'images/{item["id"]}-slot-{slot["screen_slot"]}.png'
                if not cv2.imwrite(str(root / path), frame[y:y+h, x:x+w]):
                    raise OSError('Failed to save card evidence')
                files[path] = sha256(root / path)
                slot['image_path'] = path
            row['evidence_files'] = files
            row['elapsed_seconds'] = round(time.perf_counter() - started, 3)
            immutable_json(target, row)
        rows.append(row)
        print(json.dumps({'frame': item['id'], 'layout': row['layout_status']}, ensure_ascii=False), flush=True)
    summary = summarize(rows)
    summary['recorded_processing_seconds'] = round(sum(r['elapsed_seconds'] for r in rows), 3)
    immutable_json(root / 'candidates.json', {'version': VERSION, 'rows': rows})
    immutable_json(root / 'report.json', summary)
    export_page(root, manifest, rows, summary)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--dependency', type=Path, default=DEFAULT_CACHE / lock_data()['commit'])
    parser.add_argument('--layout', type=Path, default=CONFIG)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--split', choices=['train', 'dev', 'both'], default='both')
    parser.add_argument('--limit', type=int, default=10, help='Random frames per source; fixed before inference')
    parser.add_argument('--ocr', choices=['paddle', 'none'], default='paddle')
    parser.add_argument('--assisted-only', action='store_true', help='Exclude blind reference frames before inference')
    args = parser.parse_args()
    root = run(args.batch, args.dependency, args.layout, args.output, args.split, args.limit, args.ocr, args.assisted_only)
    print(json.dumps({'run': str(root), 'review': str(root / 'review.html')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
