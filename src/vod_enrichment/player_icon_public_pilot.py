"""Offline pilot on externally supplied avatar labels; never promotes smoke models."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2] / 'exports/vod_enrichment/yolo/player-icons-public/v7'
PROBE = ROOT.parents[1] / 'omen-sequences/minimap-player-detection-probe/samples.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def prepare():
    import yaml
    raw = ROOT / 'raw'
    names = yaml.safe_load((raw / 'data.yaml').read_text(encoding='utf8'))['names']
    if len(names) != 54 or len(set(names)) != 54:
        raise ValueError('Expected the pinned 54-class export')
    families = defaultdict(list)
    for old_split in ('train', 'valid', 'test'):
        for image in sorted((raw / old_split / 'images').glob('*.jpg')):
            family = image.name.split('.rf.')[0]
            label = image.parent.parent / 'labels' / (image.stem + '.txt')
            ids = []
            for line in label.read_text(encoding='utf8').splitlines():
                c, x, y, w, h = map(float, line.split())
                if not (c.is_integer() and 0 <= c < len(names) and
                        all(0 <= v <= 1 for v in (x, y, w, h)) and w > 0 and h > 0):
                    raise ValueError(f'Invalid annotation: {label}')
                ids.append(int(c))
            group = re.split(r'_frame_', family, flags=re.I)[0] if '_frame_' in family.lower() else 'unknown_source'
            families[family].append(dict(image=image.as_posix(), label=label.as_posix(),
                image_sha256=digest(image), label_sha256=digest(label), original_split=old_split,
                family=family, source_group=group, class_ids=ids))
    rows, excluded = [], []
    for family, variants in sorted(families.items()):
        group = variants[0]['source_group']
        split = 'val' if group == 'icebox' else 'test' if group == 'Pearl' else 'train'
        # Keep a single deterministic exported variant in evaluation, never count
        # three augmented variants as three independent reference images.
        chosen = sorted(variants, key=lambda r: r['image'])
        if split != 'train':
            excluded.extend(chosen[1:])
            chosen = chosen[:1]
        rows.extend(r | dict(split=split) for r in chosen)
    counts = {s: Counter(c for r in rows if r['split'] == s for c in r['class_ids'])
              for s in ('train', 'val', 'test')}
    if set(counts['train']) != set(range(len(names))):
        raise ValueError('Grouping removed a class from training')
    seen = {}
    for r in rows:
        for key in ('family', 'source_group', 'image_sha256'):
            value = (key, r[key])
            if value in seen and seen[value] != r['split']:
                raise ValueError(f'Cross-split overlap: {key}')
            seen[value] = r['split']
    dataset = ROOT / 'grouped-pilot'
    dataset.mkdir(exist_ok=True)
    for split in counts:
        (dataset / f'{split}.txt').write_text(''.join(r['image'] + '\n' for r in rows if r['split'] == split), encoding='utf8')
    config = dict(path=dataset.as_posix(), train='train.txt', val='val.txt', test='test.txt', names=names)
    (dataset / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf8')
    manifest = dict(version='public-icon-pilot-1', source=digest(ROOT / 'dataset.zip'),
        names=names, rows=rows, excluded_augmented_evaluation_variants=excluded,
        split_counts=dict(Counter(r['split'] for r in rows)),
        class_counts={s: {names[c]: n for c, n in v.items()} for s, v in counts.items()},
        grouping='Filename prefix before _frame_; all unidentifiable source prefixes grouped together in train.',
        limitation='Filename groups are not verified series/video IDs. Cross-prefix temporal leakage remains unverified. Validation/test cover only some classes. This is not final acceptance.',
        label_provenance='External CC BY 4.0 annotations, not local human-reviewed labels.',
        source_url='https://universe.roboflow.com/minimapplayerdetection/minimap_player_detection/dataset/7',
        production_eligible=False)
    save(dataset / 'manifest.json', manifest)
    print(json.dumps(dict(counts=manifest['split_counts'], class_coverage={s: len(c) for s, c in counts.items()})), flush=True)
    return dataset


def train(epochs):
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['WANDB_MODE'] = 'disabled'
    import torch
    from ultralytics import YOLO
    from .smoke_training import add_appearance_augmentation
    dataset = ROOT / 'grouped-pilot'
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf8'))
    for row in manifest['rows']:
        if digest(row['image']) != row['image_sha256'] or digest(row['label']) != row['label_sha256']:
            raise ValueError('Frozen training input changed')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this pilot')
    pretrained = ROOT.parents[1] / 'pretrained/yolo11s.pt'
    if not pretrained.is_file():
        raise FileNotFoundError(pretrained)
    settings = dict(data=str(dataset / 'data.yaml'), epochs=epochs, imgsz=640, patience=8,
        seed=42, deterministic=True, device=0, workers=0, amp=False, cache='ram',
        mosaic=0., mixup=0., copy_paste=0., close_mosaic=0, hsv_h=0., hsv_s=0., hsv_v=.12,
        degrees=0., shear=0., perspective=0., flipud=0., fliplr=0., scale=.1, translate=.02,
        project=str(ROOT / 'runs'), exist_ok=False, plots=False, save_period=5)
    request = dict(status='starting', dataset_sha256=digest(dataset / 'manifest.json'),
        pretrained_sha256=digest(pretrained), settings=settings, device=torch.cuda.get_device_name(0),
        purpose='Local avatar preannotations only; no smoke detector promotion.')
    save(ROOT / 'training-status.json', request)
    failures = []
    for batch in (8, 4, 2):
        try:
            model = YOLO(str(pretrained))
            model.add_callback('on_train_start', add_appearance_augmentation)
            def progress(trainer):
                save(ROOT / 'training-status.json', request | dict(status='running',
                    epoch=trainer.epoch + 1, epochs=epochs, batch=batch, run_dir=str(trainer.save_dir)))
            model.add_callback('on_fit_epoch_end', progress)
            result = model.train(**settings, batch=batch, name=f'icons54-e{epochs}-b{batch}')
            weights = Path(model.trainer.best)
            loaded = YOLO(str(weights))
            if list(loaded.names.values()) != manifest['names']:
                raise ValueError('Trained class mapping changed')
            if not all(torch.isfinite(v).all().item() for v in loaded.model.state_dict().values()):
                raise ValueError('Nonfinite model weights')
            candidate = dict(role='external_player_icon_pilot', weights=str(weights),
                model_sha256=digest(weights), classes=manifest['names'], settings=settings | dict(batch=batch),
                dataset_sha256=request['dataset_sha256'], pretrained_sha256=request['pretrained_sha256'],
                validation_metrics=dict(result.results_dict), validation_limit=manifest['limitation'],
                label_provenance=manifest['label_provenance'], production_eligible=False, oom_attempts=failures)
            save(ROOT / 'candidate-model.json', candidate)
            save(ROOT / 'training-status.json', request | dict(status='completed', weights=str(weights)))
            predict()
            return
        except torch.cuda.OutOfMemoryError as exc:
            failures.append(dict(batch=batch, reason=str(exc)))
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            save(ROOT / 'training-status.json', request | dict(status='failed', error=str(exc)))
            raise
    raise RuntimeError('CUDA OOM at all configured batch sizes')


def predict():
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT.parent / 'tools'))
    import supervision as sv
    from ultralytics import YOLO
    meta = json.loads((ROOT / 'candidate-model.json').read_text(encoding='utf8'))
    if digest(meta['weights']) != meta['model_sha256']:
        raise ValueError('Model hash changed')
    probe = json.loads(PROBE.read_text(encoding='utf8'))
    model = YOLO(meta['weights'])
    output = ROOT / 'probe'; output.mkdir(exist_ok=True)
    records, cards = [], []
    for row in probe['images']:
        source = Path(probe['source_root']) / row['image']
        if digest(source) != row['image_sha256']:
            raise ValueError('Probe pixels changed')
        result = model.predict(str(source), imgsz=640, conf=.20, iou=.5, device=0, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        predictions = []
        labels = []
        for box, score, cid in zip(detections.xyxy, detections.confidence, detections.class_id):
            raw_name = model.names[int(cid)]
            side, agent = raw_name.split('_', 1)
            predictions.append(dict(box=box.tolist(), class_name='player_icon', raw_class=raw_name,
                agent_prediction=agent.lower().replace('brimstione', 'brimstone'),
                side_prediction=side, score=float(score), team=None, player_id=None, reviewed=False))
            labels.append(f'{raw_name} {score:.2f}')
        frame = cv2.imread(str(source))
        annotated = sv.BoxAnnotator(thickness=1).annotate(scene=frame.copy(), detections=detections)
        annotated = sv.LabelAnnotator(text_scale=.28, text_thickness=1, text_padding=1).annotate(
            scene=annotated, detections=detections, labels=labels)
        filename = row['id'] + '.jpg'
        cv2.imwrite(str(output / filename), annotated)
        cv2.imwrite(str(output / ('raw-' + filename)), frame)
        records.append(dict(source=row, predictions=predictions))
        cards.append(f'<article><h2>{html.escape(row["map_id"])} R{row["round_num"]} — {len(predictions)} proposals</h2>'
            f'<div><img src="raw-{filename}"><img src="{filename}"></div></article>')
    save(output / 'predictions.json', dict(model=meta, confidence=.20, iou=.5, reviewed=False,
        local_inference=True, native_crop_coordinates=True, rows=records))
    (output / 'review.html').write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Local avatar pilot</title><style>body{background:#111c2a;color:#eef;font:16px system-ui;margin:24px}article{padding:12px;border-bottom:1px solid #456}'
        'article div{display:flex;flex-wrap:wrap;gap:10px}img{width:415px;max-width:100%}h2{font-size:18px}</style>'
        '<h1>本地头像模型：18 张开发截图</h1><p>左侧原图，右侧预测。未经核验；Ally/Enemy 不等于 RIB A/B。此页只读，不覆盖人工标注。</p>'
        + ''.join(cards), encoding='utf8')
    print('Local probe saved:', output / 'review.html', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'train', 'predict'])
    p.add_argument('--epochs', type=int, default=20)
    a = p.parse_args()
    if not 1 <= a.epochs <= 100:
        p.error('epochs must be between 1 and 100')
    if a.command == 'prepare': prepare()
    elif a.command == 'train': train(a.epochs)
    else: predict()


if __name__ == '__main__':
    main()
