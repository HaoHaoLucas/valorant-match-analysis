"""Experimental RGB128 identity baseline; fixed-epoch selection, never activation.

Public candidate labels remain weak supervision. Train diagnostics do not measure
generalization, calibration, or independent video recognition capability.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import resnet18, ResNet18_Weights

from .agent_identity_bundle_loader import (
    AgentIdentityBundleDataset, PREPROCESSING_CONTRACT,
    compact_square_rgb128_v1, file_sha256,
)

NORMALIZATION = {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}
FORMAT = 'agent-identity-resnet18-rgb128-1'
BACKGROUND_FORMAT = 'agent-identity-resnet18-rgb128-background-veto-2'


def normalize(images):
    mean = images.new_tensor(NORMALIZATION['mean'])[None, :, None, None]
    std = images.new_tensor(NORMALIZATION['std'])[None, :, None, None]
    return (images - mean) / std


class BundleIdentityModel(nn.Module):
    def __init__(self, classes, *, pretrained=False, background_specialists=False):
        super().__init__()
        self.classes = tuple(classes)
        if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes) or self.classes[-1] != 'non_player':
            raise ValueError('Distinct ordered classes ending in non_player required')
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.identity_head = nn.Linear(512, len(self.classes))
        self.readability_head = nn.Linear(512, 1)
        self.background_heads = nn.Linear(512, 2) if background_specialists else None

    def forward(self, images):
        features = self.backbone(normalize(images))
        logits = self.identity_head(features)
        if self.background_heads is not None:
            # A specialist can reject a crop at P(non_player) >= 0.5. Below that
            # threshold retain the primary classifier's probabilities for tracking.
            specialist = self.background_heads(features).amax(dim=1, keepdim=True)
            rejects = specialist >= torch.logsumexp(logits[:, :-1], dim=1, keepdim=True)
            negative = torch.where(rejects, torch.maximum(logits[:, -1:], specialist), logits[:, -1:])
            logits = torch.cat((logits[:, :-1], negative), dim=1)
        return {'identity_logits': logits,
                'readability_logits': self.readability_head(features).squeeze(-1)}


def masked_losses(outputs, batch):
    """Each head uses only supervised rows and explicit per-row provenance weights."""
    weights = batch['sample_weight']
    identity_mask = batch['identity_mask'].bool()
    readability_mask = batch['readability_mask'].bool()
    zero = outputs['identity_logits'].sum() * 0 + outputs['readability_logits'].sum() * 0
    identity, readability = zero, zero
    if identity_mask.any():
        w = weights[identity_mask]
        identity = (F.cross_entropy(outputs['identity_logits'][identity_mask],
                    batch['identity_target'][identity_mask], reduction='none') * w).sum() / w.sum()
    if readability_mask.any():
        w = weights[readability_mask]
        readability = (F.binary_cross_entropy_with_logits(outputs['readability_logits'][readability_mask],
                       batch['readability_target'][readability_mask], reduction='none') * w).sum() / w.sum()
    return identity + readability, identity, readability


class VerifiedSnapshot(Dataset):
    """RAM snapshot after strict initial verification; native and standard files stay immutable.

    Every source is verified by the bundle loader at construction and again when
    copied through __getitem__. No resize is performed on standard RGB128 images.
    The receipt binds the snapshot to manifest, row order and crop hashes.
    """
    def __init__(self, dataset):
        self.rows, self.classes = dataset.rows, dataset.classes
        self.images = torch.empty((len(dataset), 3, 128, 128), dtype=torch.uint8)
        self.targets = {key: [] for key in ('identity_target', 'identity_mask', 'readability_target',
                                          'readability_mask', 'sample_weight')}
        for i in range(len(dataset)):
            item = dataset[i]
            self.images[i] = (item['image'] * 255).round().to(torch.uint8)
            for key in self.targets:
                self.targets[key].append(item[key])
        self.targets = {key: torch.tensor(value, dtype=(torch.bool if key.endswith('mask') else
                        torch.long if key == 'identity_target' else torch.float32))
                        for key, value in self.targets.items()}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return dict(image=self.images[index], **{k: v[index] for k, v in self.targets.items()})


def sampling_weights(rows):
    """Equal mass per supervised class and one additional masked-identity bucket.

    Weak versus human trust is preserved in loss weights, not silently promoted by
    resampling. With five negatives this deliberately oversamples those examples;
    resulting non-player probabilities must not be described as calibrated.
    """
    keys = [r['identity_target'] if r['identity_mask'] else 'masked_identity' for r in rows]
    counts = Counter(keys)
    return torch.tensor([1 / counts[k] for k in keys], dtype=torch.double)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


class BundlePredictor:
    def __init__(self, model, metadata, device):
        self.model, self.metadata, self.device = model.eval(), metadata, torch.device(device)
        self.classes = tuple(metadata['class_order'])

    @torch.inference_mode()
    def predict(self, native_square):
        image = compact_square_rgb128_v1(native_square)
        tensor = torch.from_numpy(np.asarray(image).transpose(2, 0, 1).copy()).float()[None] / 255
        outputs = self.model(tensor.to(self.device))
        probabilities = outputs['identity_logits'].softmax(-1)[0].cpu().tolist()
        index = int(np.argmax(probabilities))
        return {'candidate_agent': self.classes[index], 'identity_probabilities': dict(zip(self.classes, probabilities)),
                'readability_probability': float(outputs['readability_logits'].sigmoid()[0]),
                'calibrated': False, 'experimental_only': True, 'active_enabled': False,
                'missing_target_agents': self.metadata['missing_target_agents']}


def load_package(checkpoint, *, expected_sha256=None, device='cpu'):
    if expected_sha256 and file_sha256(checkpoint) != expected_sha256:
        raise ValueError('Checkpoint hash mismatch')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    meta = payload['metadata']
    if (meta['format'] not in (FORMAT, BACKGROUND_FORMAT) or meta['preprocessing_contract'] != PREPROCESSING_CONTRACT
            or meta['normalization'] != NORMALIZATION):
        raise ValueError('Unsupported package contract')
    model = BundleIdentityModel(meta['class_order'], background_specialists=meta['format'] == BACKGROUND_FORMAT).to(device)
    model.load_state_dict(payload['model_state'])
    return BundlePredictor(model, meta, device)


def warm_start_by_class(model, checkpoint):
    """Copy shared features and semantic head rows; newly introduced rows keep seeded init."""
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    meta = payload['metadata']
    old_classes = meta['class_order']
    if (meta.get('format') != FORMAT or meta.get('preprocessing_contract') != PREPROCESSING_CONTRACT
            or meta.get('normalization') != NORMALIZATION or len(set(old_classes)) != len(old_classes)
            or not old_classes or old_classes[-1] != 'non_player'):
        raise ValueError('Unsupported warm-start package contract')
    old = payload['model_state']
    state = model.state_dict()
    for name in state:
        if name not in ('identity_head.weight', 'identity_head.bias'):
            state[name].copy_(old[name])
    copied = []
    for new_index, name in enumerate(model.classes):
        if name in old_classes:
            old_index = old_classes.index(name)
            state['identity_head.weight'][new_index].copy_(old['identity_head.weight'][old_index])
            state['identity_head.bias'][new_index].copy_(old['identity_head.bias'][old_index])
            copied.append(name)
    model.load_state_dict(state)
    return dict(checkpoint_sha256=file_sha256(checkpoint), parent_metadata=payload['metadata'], copied_classes=copied,
                new_classes=[c for c in model.classes if c not in old_classes], mapping='by_class_name')


def resume_metadata(saved, current):
    """Retain frozen initialization lineage after checking continuation inputs."""
    for key in ('manifest_sha256', 'class_order', 'config', 'snapshot_sha256'):
        if saved[key] != current[key]:
            raise ValueError(f'Resume contract mismatch: {key}')
    return saved


def train(manifest, out, *, epochs=20, batch_size=64, seed=20261116, weak_weight=.5,
          learning_rate=3e-4, device='cuda', resume=None, mild_augmentation=True, warm_start=None,
          allow_assistant_weak=False, assistant_weak_weight=.25):
    if resume and warm_start:
        raise ValueError('Resume and warm start are mutually exclusive')
    if epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError('Positive training budget required')
    out, manifest = Path(out).resolve(), Path(manifest).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists() and not resume:
        raise ValueError('Existing run requires explicit resume')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest_hash = file_sha256(manifest)
    dataset = AgentIdentityBundleDataset(manifest, split='train', allow_weak=True, weak_weight=weak_weight,
        allow_assistant_weak=allow_assistant_weak, assistant_weak_weight=assistant_weak_weight)
    snapshot = VerifiedSnapshot(dataset)
    if file_sha256(manifest) != manifest_hash:
        raise ValueError('Manifest changed during snapshot')
    receipt = {'manifest_sha256': manifest_hash, 'records_sha256': file_sha256(dataset._path(dataset.manifest['records'])),
               'rows': [{k: r.get(k) for k in ('sample_id', 'crop_sha256', 'native_crop_sha256', 'trust', 'pool',
                'split', 'identity_target', 'identity_mask', 'readability_target', 'readability_mask')}
                        for r in dataset.rows], 'snapshot_mode': 'verified_immutable_ram_uint8_rgb128'}
    snapshot_hash = hashlib.sha256(json.dumps(receipt, indent=2, ensure_ascii=False).encode('utf-8')).hexdigest()
    local_cache = Path(__file__).resolve().parents[2] / 'exports/vod_enrichment/trajectory/stage1/experiments/torch-cache'
    if (local_cache / 'checkpoints/resnet18-f37072fd.pth').exists():
        torch.hub.set_dir(str(local_cache))
    weights_path = Path(torch.hub.get_dir()) / 'checkpoints/resnet18-f37072fd.pth'
    saved = torch.load(resume, map_location='cpu', weights_only=True) if resume else None
    if not weights_path.exists() and not resume and not warm_start:
        resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    weights_hash = (saved['metadata'].get('pretrained_weights_sha256') if resume else
                    file_sha256(weights_path) if not warm_start or weights_path.exists() else None)
    if not resume and not warm_start and (not weights_hash or not weights_hash.startswith('f37072fd')):
        raise ValueError('Official pretrained weight hash prefix mismatch')
    config = dict(epochs=epochs, batch_size=batch_size, seed=seed, weak_weight=weak_weight,
                  learning_rate=learning_rate, device=device, mild_augmentation=mild_augmentation,
                  allow_assistant_weak=allow_assistant_weak, assistant_weak_weight=assistant_weak_weight)
    supervised_agents = {dataset.classes[row['identity_target']] for row in dataset.rows
                         if row['identity_mask']}
    metadata = dict(format=FORMAT, class_order=list(dataset.classes), preprocessing_contract=PREPROCESSING_CONTRACT,
        normalization=NORMALIZATION, manifest_path=str(manifest), manifest_sha256=manifest_hash,
        snapshot_sha256=snapshot_hash, config=config,
        source_code_sha256={name: file_sha256(Path(__file__).with_name(name)) for name in
            ('agent_identity_bundle_train.py', 'agent_identity_bundle_loader.py', 'agent_identity_veto_refresh.py')},
        architecture='torchvision.resnet18 + identity_linear512 + readability_linear512',
        pretrained_initialization='ResNet18_Weights.IMAGENET1K_V1',
        pretrained_weights_path=str(weights_path), pretrained_weights_sha256=weights_hash,
        sampler='inverse_class_count_with_one_masked_identity_bucket; replacement; epoch_size=train_rows',
        weak_supervision='public_weak candidate identity only; explicit experimental loss weight',
        augmentation='per_image_brightness_and_contrast_uniform_0.9_to_1.1_no_geometry' if mild_augmentation else 'none',
        selection='predeclared_final_epoch_no_development_selection',
        missing_target_agents=[c for c in dataset.manifest['target_agents'] if c not in supervised_agents],
        train_rows=len(dataset), pool_counts=dict(Counter(r['pool'] for r in dataset.rows)),
        independent_test=False, calibrated=False, active_enabled=False,
        limitations=['Weak labels dominate; row-IID train diagnostics measure fitting only.',
                     'Development has limited class/source coverage and cannot select this fixed-epoch model.',
                     'Rejection and readability have not been independently calibrated.'],
        runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None))
    model = BundleIdentityModel(dataset.classes, pretrained=resume is None and warm_start is None).to(device)
    if warm_start:
        metadata['warm_start'] = warm_start_by_class(model, warm_start)
        metadata['pretrained_initialization'] = 'parent_checkpoint_by_class_name'
    metadata['weak_supervision'] = 'public_weak and opt-in assistant_weak identity-only; separate explicit loss weights'
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=learning_rate*.05)
    scaler = torch.amp.GradScaler('cuda', enabled=device.startswith('cuda'))
    generator = torch.Generator().manual_seed(seed)
    start = 1
    if resume:
        metadata = resume_metadata(saved['metadata'], metadata)
        model.load_state_dict(saved['model_state']); optimizer.load_state_dict(saved['optimizer_state'])
        scheduler.load_state_dict(saved['scheduler_state']); scaler.load_state_dict(saved['scaler_state'])
        torch.set_rng_state(saved['torch_rng']); generator.set_state(saved['sampler_rng'])
        if device.startswith('cuda'):
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        start = saved['epoch'] + 1
    if not resume:
        _write_json(out / 'snapshot.json', receipt)
        _write_json(out / 'run.json', metadata)
    sampler = WeightedRandomSampler(sampling_weights(dataset.rows), len(dataset), replacement=True, generator=generator)
    loader = DataLoader(snapshot, batch_size=batch_size, sampler=sampler, num_workers=0,
                        pin_memory=device.startswith('cuda'))
    print(json.dumps({'event': 'training_started', 'metadata': metadata}), flush=True)
    for epoch in range(start, epochs + 1):
        began = time.monotonic(); model.train()
        totals = Counter()
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            images = batch.pop('image').float() / 255
            if mild_augmentation:
                shape = (len(images), 1, 1, 1)
                contrast = torch.empty(shape, device=device).uniform_(.9, 1.1)
                brightness = torch.empty(shape, device=device).uniform_(.9, 1.1)
                images = ((images - images.mean((2, 3), keepdim=True)) * contrast + images.mean((2, 3), keepdim=True))
                images = (images * brightness).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=device.startswith('cuda')):
                outputs = model(images)
                loss, identity, readable = masked_losses(outputs, batch)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss; checkpoint not advanced')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer); scaler.update()
            mask = batch['identity_mask']
            totals.update(loss=float(loss.detach()), identity_loss=float(identity.detach()), readability_loss=float(readable.detach()),
                          steps=1, identity_n=int(mask.sum()),
                          identity_correct=int((outputs['identity_logits'].argmax(-1)[mask] == batch['identity_target'][mask]).sum()))
        scheduler.step()
        diagnostic = dict(epoch=epoch, seconds=time.monotonic()-began,
                          **{k: totals[k]/totals['steps'] for k in ('loss', 'identity_loss', 'readability_loss')},
                          sampled_train_identity_accuracy=totals['identity_correct']/max(1, totals['identity_n']),
                          diagnostic_only=True, learning_rate=optimizer.param_groups[0]['lr'])
        checkpoint = out / f'epoch-{epoch:03d}.pt'
        torch.save(dict(metadata=metadata, model_state=model.state_dict(), epoch=epoch,
                        optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                        scaler_state=scaler.state_dict(), torch_rng=torch.get_rng_state(),
                        sampler_rng=generator.get_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.startswith('cuda') else []), checkpoint)
        diagnostic.update(checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint))
        with (out / 'epochs.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(diagnostic) + '\n')
        print(json.dumps(diagnostic), flush=True)
    checkpoint = out / f'epoch-{epochs:03d}.pt'
    selected_hash = file_sha256(checkpoint)
    predictor = load_package(checkpoint, expected_sha256=selected_hash, device='cpu')
    smoke_row = dataset.rows[0]
    result = predictor.predict(dataset._path(smoke_row['native_crop_path']))
    _write_json(out / 'selected.json', dict(checkpoint=str(checkpoint), checkpoint_sha256=selected_hash,
        epoch=epochs, selection=metadata['selection'], reload_smoke_sample=smoke_row['sample_id'],
        reload_smoke_prediction=result, active_enabled=False))
    print(json.dumps({'event': 'complete', 'checkpoint': str(checkpoint), 'sha256': selected_hash}), flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train')
    training.add_argument('--manifest', required=True); training.add_argument('--out', required=True)
    training.add_argument('--epochs', type=int, default=20); training.add_argument('--batch-size', type=int, default=64)
    training.add_argument('--weak-weight', type=float, default=.5); training.add_argument('--seed', type=int, default=20261116)
    training.add_argument('--device', default='cuda'); training.add_argument('--resume')
    training.add_argument('--warm-start'); training.add_argument('--allow-assistant-weak', action='store_true')
    training.add_argument('--assistant-weak-weight', type=float, default=.25)
    training.add_argument('--no-augmentation', action='store_true')
    prediction = sub.add_parser('predict')
    prediction.add_argument('--checkpoint', required=True); prediction.add_argument('--image', required=True)
    prediction.add_argument('--sha256'); prediction.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.command == 'train':
        train(args.manifest, args.out, epochs=args.epochs, batch_size=args.batch_size,
              weak_weight=args.weak_weight, seed=args.seed, device=args.device, resume=args.resume,
              mild_augmentation=not args.no_augmentation, warm_start=args.warm_start,
              allow_assistant_weak=args.allow_assistant_weak, assistant_weak_weight=args.assistant_weak_weight)
    else:
        print(json.dumps(load_package(args.checkpoint, expected_sha256=args.sha256, device=args.device).predict(args.image)))


if __name__ == '__main__':
    main()
