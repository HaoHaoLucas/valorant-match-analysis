"""Human-gated two-class context experiment; never replaces the smoke body model."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import shutil

from . import store
from .smoke_dataset import read, sha256
from .smoke_sequence_review import ROOT, validate_record

CLASSES = ('moving_marker', 'player_icon')
VERSION = 'omen-context-training-1'


def freeze(root=ROOT):
    """No pseudo-label fallback, partial review batches or prediction-only negatives."""
    selection = read(root/'selection.json')
    if not selection: raise ValueError('Select and export source sequences first')
    sources = []
    for clip in selection['clips']:
        receipt = read(root/'clips'/clip['id']/'frames.json')
        if not receipt: raise ValueError('Export every selected sequence before freezing')
        sources.extend(receipt['images'])
    reviews = {s: read(root/f'{s}-human-reviews.json') or {'rows': {}} for s in ('train', 'val')}
    rows, excluded, missing = [], [], []
    counts = {s: Counter() for s in reviews}
    groups = {'series_id': {}, 'source_video_id': {}}
    for source in sources:
        split = source['split']
        if split not in reviews: raise ValueError('Final test sources cannot enter this experiment')
        for field, seen in groups.items():
            old = seen.setdefault(source[field], split)
            if old != split: raise ValueError(f'{field} leaks between train and val')
        record = reviews[split]['rows'].get(source['id'])
        if not record:
            missing.append(source['id']); continue
        validate_record(record, source, split)
        if sha256(root/source['image']) != source['image_sha256']:
            raise ValueError('Source pixels changed since review')
        if record['status'] == 'uncertain':
            excluded.append(dict(id=source['id'], reason=record['note'])); continue
        annotations = [a for a in record['annotations'] if a['class_name'] in CLASSES]
        counts[split].update(a['class_name'] for a in annotations)
        rows.append({k: source[k] for k in ('id', 'image', 'image_sha256', 'split', 'width', 'height',
                                          'sequence_id', 'series_id', 'source_video_id', 'cast_ids')} |
                    dict(annotations=annotations, review_sha256=store.digest(record)))
    if missing:
        raise ValueError(f'{len(missing)} source frames await human review; no training snapshot created')
    if any(not counts[s][c] for s in counts for c in CLASSES):
        raise ValueError('Both development splits need reviewed examples of both context classes')
    manifest = dict(version=VERSION, classes=CLASSES, rows=rows, excluded=excluded,
                    selection_sha256=sha256(root/'selection.json'),
                    reviews_sha256={s: sha256(root/f'{s}-human-reviews.json') for s in reviews},
                    counts=counts, validation_role='prediction_exposed_development_validation',
                    training_source_sha256=sha256(Path(__file__)), production_eligible=False)
    destination = root/'datasets'/store.digest(manifest)[:20]
    manifest_path = destination/'manifest.json'
    if not manifest_path.exists():
        for split in reviews:
            for folder in ('images', 'labels'): (destination/folder/split).mkdir(parents=True, exist_ok=True)
        for row in rows:
            image = Path('images')/row['split']/(row['id']+'.png')
            label = Path('labels')/row['split']/(row['id']+'.txt')
            shutil.copyfile(root/row['image'], destination/image)
            labels = []
            for a in row['annotations']:
                x1, y1, x2, y2 = a['box']; w, h = row['width'], row['height']
                labels.append(f'{CLASSES.index(a["class_name"])} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
            (destination/label).write_text('\n'.join(labels)+('\n' if labels else ''), encoding='utf-8')
            row.update(frozen_image=image.as_posix(), frozen_label=label.as_posix(), label_sha256=sha256(destination/label))
        yaml = f'path: {json.dumps(destination.resolve().as_posix())}\ntrain: images/train\nval: images/val\nnames:\n'
        yaml += ''.join(f'  {i}: {name}\n' for i, name in enumerate(CLASSES))
        (destination/'dataset.yaml').write_text(yaml, encoding='utf-8')
        manifest['yaml_sha256'] = sha256(destination/'dataset.yaml')
        store.atomic_json(manifest_path, manifest)
    from .smoke_body_pilot import verify
    verify(destination)
    store.atomic_json(root/'context-dataset.json', dict(path=str(destination.resolve()), manifest_sha256=sha256(manifest_path)))
    return destination


def train(root=ROOT, epochs=100):
    if not 1 <= epochs <= 100: raise ValueError('epochs must be 1..100')
    dataset = freeze(root)  # Gate before even importing GPU libraries.
    import torch
    from ultralytics import YOLO
    from .smoke_training import add_appearance_augmentation
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    pretrained = store.ROOT/'yolo/pretrained/yolo11s.pt'
    settings = dict(data=str(dataset/'dataset.yaml'), imgsz=640, epochs=epochs, patience=20,
                    seed=42, deterministic=True, device=0, workers=0, amp=False,
                    mosaic=0., close_mosaic=0, mixup=0., copy_paste=0., hsv_h=0., hsv_s=0., hsv_v=.12,
                    degrees=0., shear=0., perspective=0., flipud=0., fliplr=0., scale=.1, translate=.02,
                    project=str(root/'runs'), exist_ok=False)
    request = dict(version=VERSION, dataset_manifest_sha256=sha256(dataset/'manifest.json'),
                   pretrained_sha256=sha256(pretrained), settings=settings, status='requested')
    store.atomic_json(root/'context-training-request.json', request)
    errors = []
    for batch in (8, 4, 2):
        try:
            model = YOLO(str(pretrained))
            model.add_callback('on_train_start', add_appearance_augmentation)
            result = model.train(**settings, batch=batch, name=f'yolo11s-context-b{batch}')
            weights = Path(model.trainer.best)
            best = YOLO(str(weights))
            if list(best.names.values()) != list(CLASSES): raise ValueError('Checkpoint class mismatch')
            if not all(torch.isfinite(v).all().item() for v in best.model.state_dict().values()):
                raise ValueError('Checkpoint contains nonfinite values')
            metadata = dict(version=VERSION, role='omen_context', classes=CLASSES, weights=str(weights.resolve()),
                            model_sha256=sha256(weights), acceptance='not_evaluated', production_eligible=False,
                            dataset_manifest_sha256=request['dataset_manifest_sha256'],
                            settings=settings|dict(batch=batch), pretrained_sha256=request['pretrained_sha256'],
                            oom_attempts=errors, device=torch.cuda.get_device_name(0),
                            dependencies={k: importlib.metadata.version(k) for k in ('torch','torchvision','ultralytics','numpy','opencv-python','lap')},
                            training_source_sha256=sha256(Path(__file__)), validation_metrics=dict(result.results_dict))
            store.atomic_json(root/'context-model.json', metadata)
            store.atomic_json(root/'context-training-request.json', request|dict(status='completed', model_sha256=metadata['model_sha256']))
            return metadata
        except torch.cuda.OutOfMemoryError as exc:
            errors.append(dict(batch=batch, reason=str(exc)))
            if 'model' in locals(): del model
            import gc
            gc.collect(); torch.cuda.empty_cache()
    raise RuntimeError('Context training failed at batch 8, 4 and 2')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze', 'train']); parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    print(freeze(args.root) if args.command == 'freeze' else train(args.root, args.epochs))


if __name__ == '__main__': main()
