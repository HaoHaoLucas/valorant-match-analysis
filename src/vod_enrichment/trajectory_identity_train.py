"""Bounded nine-agent RGB classification + supervised contrastive GPU pilot.

Two-stage warmup/unfreeze schedule; grouped splits precede pixel loading.
This experimental runner cannot confirm UIDs or enable a production model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from .recognition_data import AGENTS
from .trajectory_identity_model import load_current_inventory, audit_training_manifest, sha256, crop_domain


def split_rows(rows, *, mode='event', holdout_source='910', seed=42):
    if mode not in ('event', 'source'):
        raise ValueError('Unsupported split mode')
    groups = sorted({r['group_id'] for r in rows})
    if mode == 'event':
        # No image-wise random split: whole source/map/round event groups move.
        ranked = sorted(groups, key=lambda g:hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
        heldout = set(ranked[:max(1, len(ranked)//5)])
        train = [i for i,r in enumerate(rows) if r['group_id'] not in heldout]
        test = [i for i,r in enumerate(rows) if r['group_id'] in heldout]
    else:
        train = [i for i,r in enumerate(rows) if r['series_id'] != holdout_source]
        test = [i for i,r in enumerate(rows) if r['series_id'] == holdout_source]
    if not train or not test:
        raise ValueError('Split has an empty partition')
    for field in ('group_id', 'pixel_sha256', 'image_sha256'):
        if {rows[i][field] for i in train} & {rows[i][field] for i in test}:
            raise ValueError(f'{field} leakage across split')
    active = sorted({rows[i]['label'] for i in train})
    return train, test, dict(mode=mode, seed=seed, holdout_source=holdout_source if mode=='source' else None,
        train_samples=len(train), heldout_samples=len(test),
        train_groups=sorted({rows[i]['group_id'] for i in train}),
        heldout_groups=sorted({rows[i]['group_id'] for i in test}),
        active_classes=active, missing_train_classes=[a for a in AGENTS if a not in active],
        active_class_mask=[a in active for a in AGENTS],
        class_counts={a:{'train':sum(rows[i]['label']==a for i in train),
                         'heldout':sum(rows[i]['label']==a for i in test)} for a in AGENTS})


def supervised_contrastive_loss(embeddings, labels, *, temperature=.1):
    """Other views of the same crop provide positives even for singleton classes."""
    import torch
    z = torch.nn.functional.normalize(embeddings, dim=1)
    logits = z @ z.T / temperature
    diagonal = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = labels[:,None].eq(labels[None,:]) & ~diagonal
    logits = logits-logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits-torch.logsumexp(logits.masked_fill(diagonal, -1e9), dim=1, keepdim=True)
    count = positive.sum(dim=1)
    valid = count>0
    return -((log_prob*positive).sum(dim=1)/count.clamp_min(1))[valid].mean()


def train_identity(current_manifest, output_dir, *, imagenet_checkpoint,
                   split_mode='event', holdout_source='910', seed=42,
                   warmup_epochs=2, finetune_epochs=2, batch_size=8, device='cuda'):
    import cv2
    import torch
    import torchvision
    from torchvision import transforms as T
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: no silent device fallback')
    if min(warmup_epochs, finetune_epochs) < 1 or warmup_epochs+finetune_epochs>8:
        raise ValueError('Pilot requires 1..8 total epochs with both stages')
    inventory = load_current_inventory(current_manifest)
    audit, rows = audit_training_manifest(inventory)
    if len(rows)>128:
        raise ValueError('Bounded pilot has a 128-crop limit')
    if any(crop_domain(r)!='minimap_avatar' for r in rows):
        raise ValueError('Separate HUD domains before training')
    train_ix, test_ix, split = split_rows(rows, mode=split_mode, holdout_source=holdout_source, seed=seed)
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    checkpoint = Path(imagenet_checkpoint)
    if sha256(checkpoint) != 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError('Initialization hash mismatch')
    model = torchvision.models.resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.fc = torch.nn.Identity()
    head = torch.nn.Linear(512,len(AGENTS))
    projection = torch.nn.Sequential(torch.nn.Linear(512,128),torch.nn.ReLU(),torch.nn.Linear(128,64))
    model.to(device); head.to(device); projection.to(device)
    to_tensor = T.ToTensor()
    aug = T.Compose([T.RandomResizedCrop(112,scale=(.8,1.)),T.ColorJitter(.15,.15,.15,.03),T.RandomHorizontalFlip(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    eval_transform = T.Compose([T.Resize((112,112)),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    images = []
    for row in rows:
        if sha256(row['image_path'])!=row['image_sha256']:
            raise ValueError('Human crop changed')
        pixels=cv2.imread(row['image_path'])
        if pixels is None:
            raise ValueError('Human crop unreadable')
        images.append(to_tensor(cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)))
    labels = torch.tensor([AGENTS.index(r['label']) for r in rows], device=device)
    mask = torch.tensor(split['active_class_mask'],dtype=torch.bool,device=device)
    history=[]
    for stage,epochs in (('head_warmup',warmup_epochs),('layer3_layer4_finetune',finetune_epochs)):
        for name,p in model.named_parameters():
            p.requires_grad = stage!='head_warmup' and name.startswith(('layer3.','layer4.'))
        parameters=[p for p in list(model.parameters())+list(head.parameters())+list(projection.parameters()) if p.requires_grad]
        optimizer=torch.optim.AdamW(parameters,lr=.001 if stage=='head_warmup' else .0001,weight_decay=.01)
        for epoch in range(epochs):
            # Keep pretrained BN statistics; gradients still update conv weights.
            model.eval(); head.train(); projection.train()
            order=np.asarray(train_ix)[np.random.permutation(len(train_ix))].tolist()
            totals=[]
            for lo in range(0,len(order),batch_size):
                indices=order[lo:lo+batch_size]
                batch=torch.stack([aug(images[i]) for i in indices]+[aug(images[i]) for i in indices]).to(device)
                target=labels[indices].repeat(2)
                features=model(batch)
                logits=head(features).masked_fill(~mask[None,:],-1e4)
                ce=torch.nn.functional.cross_entropy(logits,target)
                contrast=supervised_contrastive_loss(projection(features),target)
                loss=ce+.1*contrast
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite pilot loss; stop without retuning')
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                totals.append([float(loss.detach()),float(ce.detach()),float(contrast.detach())])
            row=dict(stage=stage,epoch=epoch+1,loss=np.mean(totals,axis=0).tolist())
            history.append(row); print(json.dumps(row),flush=True)
    model.eval(); head.eval(); predictions=[]
    with torch.inference_mode():
        for i in test_ix:
            f=model(eval_transform(images[i]).unsqueeze(0).to(device))
            scores=head(f).masked_fill(~mask[None,:],-1e4).softmax(1)[0].cpu().tolist()
            supported=bool(mask[AGENTS.index(rows[i]['label'])])
            predicted=AGENTS[int(np.argmax(scores))]
            predictions.append(dict(sample_id=rows[i]['sample_id'],expected=rows[i]['label'],
                predicted=predicted,expected_supported=supported,scores=dict(zip(AGENTS,scores)),
                crop_domain='minimap_avatar', player_uid=None,verified=False))
    supported=[p for p in predictions if p['expected_supported']]
    torch.save(dict(encoder=model.cpu().state_dict(),classifier=head.cpu().state_dict(),
        projection=projection.cpu().state_dict(),classes=list(AGENTS),active_class_mask=split['active_class_mask']),output/'last.pt')
    report=dict(schema_version='trajectory-identity-trained-pilot-1',status='development_training_completed',
        architecture='resnet18_rgb112_classifier9_projection64',crop_domain='minimap_avatar',
        seed=seed,split=split,loss='cross_entropy + 0.1 * supervised_contrastive',
        augmentation='two_independent_views_random_crop_color_jitter_horizontal_flip',
        warmup_epochs=warmup_epochs,finetune_epochs=finetune_epochs,batch_size=batch_size,
        frozen_layers=['conv1','bn1','layer1','layer2'],bn_statistics='pretrained_frozen',
        data_audit=audit,manifest_sha256=sha256(current_manifest),initialization_sha256=sha256(checkpoint),
        sample_ids=[r['sample_id'] for r in rows],data_sha256=hashlib.sha256(json.dumps([(r['sample_id'],r['image_sha256'],r['group_id']) for r in rows]).encode()).hexdigest(),
        code_sha256=sha256(__file__),weights_sha256=sha256(output/'last.pt'),
        history=history,predictions=predictions,device=device,device_name=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
        supported_accuracy=sum(p['expected']==p['predicted'] for p in supported)/len(supported) if supported else None,
        overall_accuracy=sum(p['expected']==p['predicted'] for p in predictions)/len(predictions),
        unsupported_heldout_samples=len(predictions)-len(supported),torch=torch.__version__,torchvision=torchvision.__version__,
        default_enabled=False,independent_acceptance=False,uid_binding_ready=False,
        elapsed_s=time.monotonic()-started)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--current',required=True);p.add_argument('--output',required=True)
    p.add_argument('--imagenet-checkpoint',required=True);p.add_argument('--split',choices=['event','source'],default='event')
    p.add_argument('--holdout-source',default='910')
    a=p.parse_args()
    train_identity(a.current,a.output,imagenet_checkpoint=a.imagenet_checkpoint,split_mode=a.split,holdout_source=a.holdout_source)
