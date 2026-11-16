"""Local, reproducible YOLO11s training. Never train on pending proposals."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

from . import store
from .smoke_dataset import ROOT, prepare, read, sha256
from .smoke_registry import CLASSES


class NativeAppearanceAugment:
    """Mild non-geometric corruption; boxes, team hues and labels stay aligned."""
    def __call__(self, labels):
        import random
        import cv2
        image=labels['img']
        if random.random()<.15:image=cv2.GaussianBlur(image,(3,3),.4)
        if random.random()<.20:
            ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,random.randint(85,98)])
            if ok:image=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
        labels['img']=image
        return labels


def add_appearance_augmentation(trainer):
    transforms=trainer.train_loader.dataset.transforms
    if transforms.transforms[-1].__class__.__name__!='Format':
        raise RuntimeError('Pinned training transform contract changed')
    transforms.insert(len(transforms.transforms)-1,NativeAppearanceAugment())


def train(root=ROOT, pilot=False, epochs=100):
    dataset = prepare(root, pilot)
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; training was not silently moved to CPU')
    settings = dict(data=str(dataset.resolve()), imgsz=640, epochs=epochs, patience=20,
                    seed=42, deterministic=True, device=0, workers=0, amp=True,
                    mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.0,
                    hsv_v=0.12, degrees=0.0, shear=0.0, perspective=0.0,
                    flipud=0.0, fliplr=0.0, scale=0.1, translate=0.02,
                    project=str((root/'runs').resolve()), exist_ok=False)
    errors=[]
    pretrained=root/'pretrained'/'yolo11s.pt'
    pretrained.parent.mkdir(parents=True,exist_ok=True)
    for batch in (8,4,2):
        try:
            model=YOLO(str(pretrained.resolve()))
            model.add_callback('on_train_start',add_appearance_augmentation)
            result=model.train(**settings,batch=batch,name=f'yolo11s-b{batch}')
            weights=Path(model.trainer.best)
            metadata={'version':'smoke-training-1','weights':str(weights.resolve()),
                      'model_sha256':sha256(weights),'classes':list(CLASSES),'pilot':pilot,
                      'acceptance':'not_evaluated','dataset':read(dataset.parent/'training-input.json'),
                      'pretrained_sha256':sha256(pretrained),
                      'appearance_augmentation':{'blur_probability':.15,'blur_sigma':.4,'jpeg_probability':.2,'jpeg_quality':[85,98]},
                      'settings':settings|{'batch':batch},'oom_attempts':errors,
                      'device':torch.cuda.get_device_name(0),
                      'dependencies':{k:importlib.metadata.version(k) for k in ('torch','torchvision','ultralytics','numpy','opencv-python','lap')},
                      'validation_metrics':dict(result.results_dict)}
            store.atomic_json(root/'candidate-model.json',metadata)
            return metadata
        except torch.cuda.OutOfMemoryError as exc:
            errors.append({'batch':batch,'reason':str(exc)})
            if 'model' in locals():del model
            import gc
            gc.collect();torch.cuda.empty_cache()
    raise RuntimeError('CUDA OOM at batch 8, 4 and 2; no model was promoted')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--pilot',action='store_true');p.add_argument('--epochs',type=int,default=100)
    a=p.parse_args()
    if not 1<=a.epochs<=100:p.error('epochs must be 1..100')
    print(json.dumps(train(a.root,a.pilot,a.epochs),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
