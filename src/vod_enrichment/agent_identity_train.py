"""Full-class identity experiments; never changes production/legacy pointers.

Train uses audited crops, predict uses pixels only, and neither assigns player UIDs.
An unreadable player supervises readability but has no identity target.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image, ImageFilter

from .agent_identity_data import MODEL_AGENTS, audit_manifest
from .agent_identity_geometry import (render_aligned_crop, POLICY_VERSION,
                                      OUTPUT_SIZE, CONTEXT_PER_SIDE, PADDING_RGB)

CLASSES = tuple(MODEL_AGENTS) + ('non_player',)
ALIGNMENT_POLICY = POLICY_VERSION
PREPROCESSING = dict(version='ring-center-scale-rgb128-2', size=OUTPUT_SIZE,
                     fill=list(PADDING_RGB), interpolation='opencv_linear',
                     mean=[.485, .456, .406], std=[.229, .224, .225],
                     preserve_context=True, alignment_policy=ALIGNMENT_POLICY,
                     geometry_policy_status='uncalibrated_machine_proposals',
                     context_per_side=CONTEXT_PER_SIDE, target_center_xy=[63.5, 63.5],
                     negative_route='negative_raw_bbox', negative_fill=[0, 0, 0])
REVIEW_STATES = {'human_verified', 'external_reviewed'}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def letterbox_rgb(image, size=128):
    """Preserve the entire context crop and aspect ratio, including tiny avatars."""
    image = image.convert('RGB') if isinstance(image, Image.Image) else Image.fromarray(image).convert('RGB')
    if min(image.size) <= 0:
        raise ValueError('Empty crop')
    scale = size / max(image.size)
    resized = image.resize(tuple(max(1, round(v * scale)) for v in image.size), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size), (0, 0, 0))
    canvas.paste(resized, ((size-resized.width)//2, (size-resized.height)//2))
    return canvas


def preprocess(image, *, augment=False, rng=None):
    """Normalize already standardized pixels; never silently crop/resize again."""
    import torch
    rng = rng or random
    if not isinstance(image, Image.Image) or image.mode != 'RGB' or image.size != (128, 128):
        raise ValueError('Expected standardized RGB128 crop from shared geometry renderer')
    if augment:
        if rng.random() < .5:
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=rng.randint(65, 95))
            buffer.seek(0)
            image = Image.open(buffer).convert('RGB')
        if rng.random() < .5:
            side = rng.randint(100, 127)
            image = image.resize((side, side), Image.Resampling.BILINEAR).resize((128, 128), Image.Resampling.BILINEAR)
        if rng.random() < .25:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.1, .6)))
        # Translation on a padded canvas retains context; avoid wrapped pixels.
        canvas = Image.new('RGB', (136, 136))
        canvas.paste(image, (4+rng.randint(-3, 3), 4+rng.randint(-3, 3)))
        image = canvas.crop((4, 4, 132, 132))
    values = np.asarray(image, dtype=np.float32).copy()/255.
    values = (values-np.array(PREPROCESSING['mean'], np.float32))/np.array(PREPROCESSING['std'], np.float32)
    return torch.from_numpy(values.transpose(2, 0, 1).copy())


def targets(row):
    """Unknown player identities never become background negatives."""
    reviewed = (row.get('review_state') in REVIEW_STATES and bool(row.get('reviewer'))
                and not row.get('synthetic') and row.get('label_source') not in ('machine', 'machine_proposal', 'template'))
    readable = row.get('readability')
    aligned = alignment_accepted(row)
    negative = row.get('crop_route') == 'negative_raw_bbox'
    readability = (float(readable == 'readable') if reviewed and row.get('is_player') is True
                   and (readable == 'readable' and aligned or readable == 'unreadable' and (aligned or negative)) else -1.)
    identity = -100
    if reviewed and row.get('identity_eligible') is True:
        if row.get('is_player') is False and row.get('agent') == 'non_player' and (aligned or negative):
            identity = len(MODEL_AGENTS)
        elif row.get('is_player') is True and readable == 'readable' and row.get('agent') in MODEL_AGENTS and aligned:
            identity = CLASSES.index(row['agent'])
    return identity, readability


def alignment_renderable(row):
    alignment = row.get('alignment') or {}
    return (alignment.get('policy_version') == ALIGNMENT_POLICY
            and alignment.get('source_coordinate_space') == 'downloaded_image_pixels'
            and isinstance(alignment.get('center_xy'), (list, tuple))
            and len(alignment['center_xy']) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in alignment['center_xy'])
            and isinstance(alignment.get('diameter_px'), (int, float))
            and math.isfinite(alignment['diameter_px']) and alignment['diameter_px'] > 0
            and (alignment.get('accepted') is True or alignment.get('human_confirmed') is True))


def alignment_accepted(row):
    """The current proposal policy has no calibrated automatic training path.

    A future validated center detector can automate alignment under a versioned
    policy; a caller-supplied trust flag cannot certify this candidate policy.
    """
    alignment = row.get('alignment') or {}
    return (alignment_renderable(row) and alignment.get('human_confirmed') is True
            and bool(alignment.get('aligned_pixel_sha256')))


def verify_aligned_pixels(image, alignment):
    if image.mode != 'RGB' or image.size != (OUTPUT_SIZE, OUTPUT_SIZE):
        raise ValueError('Shared geometry must produce standardized RGB128 pixels')
    expected = alignment.get('aligned_pixel_sha256')
    if alignment.get('human_confirmed') is True and not expected:
        raise ValueError('Human-confirmed alignment requires reviewed aligned pixel hash')
    if expected and hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest() != expected:
        raise ValueError('Reviewed aligned pixel hash mismatch')
    return image


def load_crop(row):
    """Render once from source-frame coordinates; raw boxes are negative-only."""
    if sha256(row['image_path']) != row['image_sha256']:
        raise ValueError(f'Image changed: {row["sample_id"]}')
    with Image.open(row['image_path']) as source:
        image = source.convert('RGB')
    source_image = image
    box = row.get('bbox_xyxy')
    if box is not None:
        if len(box) != 4 or not all(isinstance(v, int) for v in box):
            raise ValueError('Crop bbox must use integer pixel coordinates')
        x1, y1, x2, y2 = box
        if not 0 <= x1 < x2 <= image.width or not 0 <= y1 < y2 <= image.height:
            raise ValueError('Crop bbox outside source image')
        image = image.crop(box)
    pixel_hash = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
    if pixel_hash != row.get('pixel_sha256'):
        raise ValueError('Crop pixel hash mismatch')
    if alignment_renderable(row):
        return verify_aligned_pixels(render_aligned_crop(source_image, row), row['alignment'])
    if row.get('crop_route') == 'negative_raw_bbox':
        return letterbox_rgb(image)
    raise ValueError('Player crop alignment is not accepted; raw bbox resize is forbidden')


def training_readiness(manifest, *, formal=False):
    """First-pass gate, deliberately separate from final data/acceptance quotas."""
    audit = audit_manifest(manifest, formal=formal)
    errors = list(audit.get('errors', []))
    counts = {split: Counter() for split in ('train', 'validation')}
    supervised = Counter()
    for row in manifest.get('samples', []):
        if row.get('split') not in counts:
            continue
        identity, readable = targets(row)
        if row.get('is_player') is True and row.get('readability') == 'readable' and not alignment_accepted(row):
            errors.append(f'{row.get("sample_id")}: readable player alignment not accepted')
        if identity >= 0:
            counts[row['split']][CLASSES[identity]] += 1
        if readable >= 0:
            supervised[row['split']] += 1
    for agent in MODEL_AGENTS:
        quota = audit['readiness'][agent]
        if quota['first_pass_missing']:
            errors.append(f'{agent}: train {quota["train"]}/100 first-pass minimum (unique pixels)')
        if quota['validation'] < 1:
            errors.append(f'{agent}: validation has no support')
    for split in counts:
        if counts[split]['non_player'] < 1:
            errors.append(f'{split}: non_player has no reviewed support')
        if not supervised[split]:
            errors.append(f'{split}: readability has no reviewed support')
    return dict(status='ready' if not errors else 'blocked', errors=errors,
                stage='formal_29_class_training' if formal else 'first_pass_29_class_training', class_counts={s: dict(c) for s, c in counts.items()},
                audit=audit, independent_acceptance=False)


@dataclass(frozen=True)
class TrainConfig:
    architecture: str = 'resnet18'
    seed: int = 42
    microbatch: int = 16
    effective_batch: int = 64
    warmup_epochs: int = 5
    finetune_epochs: int = 60
    patience: int = 10
    weight_decay: float = .01
    device: str = 'cuda'

    def validate(self):
        if self.architecture not in ('resnet18', 'convnext_tiny'):
            raise ValueError('Unsupported architecture')
        if self.seed not in (42, 43, 44):
            raise ValueError('Use a preregistered seed: 42, 43, 44')
        if not 1 <= self.microbatch <= 16 or self.effective_batch != 64 or 64 % self.microbatch:
            raise ValueError('Use microbatch <=16 dividing effective batch64')
        if self.warmup_epochs != 5 or not 1 <= self.finetune_epochs <= 60 or self.patience != 10:
            raise ValueError('Formal schedule requires warmup5, fine1..60, patience10')


def build_model(architecture='resnet18', *, imagenet=True, checkpoint=None):
    import torch
    from torch import nn
    from torchvision import models
    if checkpoint and imagenet:
        enum = models.ResNet18_Weights.IMAGENET1K_V1 if architecture == 'resnet18' else models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        expected_prefix = enum.url.rsplit('-', 1)[1].split('.')[0]
        if not sha256(checkpoint).startswith(expected_prefix):
            raise ValueError('Checkpoint is not the specified ImageNet initialization')
    if architecture == 'resnet18':
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if imagenet and not checkpoint else None
        backbone = models.resnet18(weights=weights)
        dimension = backbone.fc.in_features
        if checkpoint:
            backbone.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        backbone.fc = nn.Identity()
    elif architecture == 'convnext_tiny':
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if imagenet and not checkpoint else None
        backbone = models.convnext_tiny(weights=weights)
        dimension = backbone.classifier[-1].in_features
        if checkpoint:
            backbone.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        backbone.classifier[-1] = nn.Identity()
    else:
        raise ValueError('Unsupported architecture')

    class IdentityModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(dimension, len(CLASSES))
            self.readability = nn.Linear(dimension, 1)

        def forward(self, images):
            features = self.backbone(images)
            return self.classifier(features), self.readability(features).squeeze(1), nn.functional.normalize(features, dim=1)

    model = IdentityModel()
    if imagenet:
        enum = models.ResNet18_Weights.IMAGENET1K_V1 if architecture == 'resnet18' else models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        initialization = Path(checkpoint) if checkpoint else Path(torch.hub.get_dir())/'checkpoints'/enum.url.rsplit('/', 1)[-1]
        model.initialization_sha256 = sha256(initialization)
    return model


def multitask_loss(outputs, identity, readability):
    import torch
    logits, readable, _ = outputs
    identity_valid = identity >= 0
    readable_valid = readability >= 0
    identity_loss = torch.nn.functional.cross_entropy(logits[identity_valid], identity[identity_valid]) if identity_valid.any() else logits.sum()*0
    readability_loss = torch.nn.functional.binary_cross_entropy_with_logits(readable[readable_valid], readability[readable_valid]) if readable_valid.any() else readable.sum()*0
    return identity_loss + readability_loss


class CropDataset:
    def __init__(self, rows, augment=False):
        self.rows, self.augment = rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        tensor = preprocess(load_crop(row), augment=self.augment)
        identity, readability = targets(row)
        return tensor, identity, np.float32(readability)


def balanced_weights(rows):
    labels = [identity if identity >= 0 else 'unreadable_player' for identity, _ in map(targets, rows)]
    counts = Counter(labels)
    return [1/counts[label] for label in labels]


def validation_macro_accuracy(model, loader, device):
    import torch
    correct, counts = Counter(), Counter()
    model.eval()
    with torch.inference_mode():
        for images, labels, _ in loader:
            predicted = model(images.to(device))[0].argmax(1).cpu()
            for target, prediction in zip(labels.tolist(), predicted.tolist()):
                if 0 <= target < len(MODEL_AGENTS):
                    counts[target] += 1
                    correct[target] += target == prediction
    if any(counts[i] == 0 for i in range(len(MODEL_AGENTS))):
        raise ValueError('Validation missing a class: cannot mask classes in macroaccuracy')
    return sum(correct[i]/counts[i] for i in range(len(MODEL_AGENTS)))/len(MODEL_AGENTS)


def require_ignored_output(path):
    """Model artifacts live only in the repository's ignored VOD exports tree."""
    root = Path(__file__).resolve().parents[2]/'exports'/'vod_enrichment'
    result = Path(path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('Output must be under ignored exports/vod_enrichment')
    return result


def export_package(model, output, *, architecture, provenance, history=None):
    import torch
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), output/'model.pt')
    metadata = dict(schema_version='agent-identity-package-1', architecture=architecture,
                    classes=list(CLASSES), preprocessing=PREPROCESSING,
                    classes_sha256=object_sha256(list(CLASSES)),
                    preprocessing_sha256=object_sha256(PREPROCESSING),
                    weights_sha256=sha256(output/'model.pt'), provenance=provenance,
                    calibration=dict(status='uncalibrated', temperature=1., fitted_on=None),
                    history=history or [], default_enabled=False, independent_acceptance=False,
                    uid_binding_ready=False)
    metadata['calibration_sha256'] = object_sha256(metadata['calibration'])
    write_json(output/'package.json', metadata)
    return metadata


def train(manifest_path, output_dir, *, config=None, imagenet_checkpoint=None, formal=False):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    config = config or TrainConfig()
    config.validate()
    manifest = read_json(manifest_path)
    readiness = training_readiness(manifest, formal=formal)
    if readiness['status'] != 'ready':
        raise ValueError('Training blocked:\n'+'\n'.join(map(str, readiness['errors'])))
    output = require_ignored_output(output_dir)
    if output.exists():
        raise ValueError('Use a new output directory')
    if config.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent fallback')
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows = manifest['samples']
    usable = lambda r: targets(r)[0] >= 0 or targets(r)[1] >= 0
    train_rows = [r for r in rows if r['split'] == 'train' and usable(r)]
    val_rows = [r for r in rows if r['split'] == 'validation' and usable(r)]
    sampler = WeightedRandomSampler(balanced_weights(train_rows), len(train_rows), replacement=True,
                                   generator=torch.Generator().manual_seed(config.seed))
    loader = DataLoader(CropDataset(train_rows, True), batch_size=config.microbatch, sampler=sampler, num_workers=0)
    val_loader = DataLoader(CropDataset(val_rows), batch_size=config.microbatch, num_workers=0)
    model = build_model(config.architecture, imagenet=True, checkpoint=imagenet_checkpoint).to(config.device)
    output.mkdir(parents=True)
    best, stale, history = -1., 0, []
    for stage, epochs in (('warmup', config.warmup_epochs), ('finetune', config.finetune_epochs)):
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(stage == 'finetune')
        head_parameters = list(model.classifier.parameters()) + list(model.readability.parameters())
        groups = [dict(params=head_parameters, lr=1e-3 if stage == 'warmup' else 5e-4)]
        if stage == 'finetune':
            groups.append(dict(params=model.backbone.parameters(), lr=1e-4))
        optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if stage == 'finetune' else None
        for epoch in range(epochs):
            model.train()
            # Small microbatches: preserve ImageNet BN statistics in both phases.
            for module in model.backbone.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
            if stage == 'warmup':
                model.backbone.eval()
            optimizer.zero_grad(set_to_none=True)
            losses, total = 0., 0
            for step, (images, identities, readability) in enumerate(loader):
                # Normalize each accumulation window by its actual sample count,
                # including the final partial effective batch.
                start = (step*config.microbatch//64)*64
                window_samples = min(64, len(train_rows)-start)
                loss = multitask_loss(model(images.to(config.device)), identities.to(config.device), readability.to(config.device))
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                (loss * len(images)/window_samples).backward()
                if (step+1) % (64//config.microbatch) == 0 or step+1 == len(loader):
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                losses += float(loss.detach())*len(images); total += len(images)
            metric = validation_macro_accuracy(model, val_loader, config.device)
            history.append(dict(stage=stage, epoch=epoch+1, loss=losses/total, validation_macro_accuracy=metric))
            print(json.dumps(history[-1]), flush=True)
            if metric > best:
                best, stale = metric, 0
                torch.save(model.state_dict(), output/'best-state.pt')
            elif stage == 'finetune':
                stale += 1
            if scheduler:
                scheduler.step()
            if stage == 'finetune' and stale >= config.patience:
                break
        stale = 0
    model.load_state_dict(torch.load(output/'best-state.pt', map_location=config.device, weights_only=True))
    provenance = dict(kind='real_first_pass_training', manifest_sha256=sha256(manifest_path),
                      config=asdict(config), code_sha256=sha256(__file__), readiness=readiness,
                      initialization='ImageNet1K', initialization_sha256=model.initialization_sha256,
                      validation_macro_accuracy=best)
    return export_package(model, output, architecture=config.architecture, provenance=provenance, history=history)


class Predictor:
    def __init__(self, package_dir, *, device='cpu', calibration=None):
        import torch
        package_dir = Path(package_dir)
        self.metadata = read_json(package_dir/'package.json')
        m = self.metadata
        if m.get('preprocessing', {}).get('version') != PREPROCESSING['version']:
            raise ValueError('Unsupported preprocessing version; legacy packages require their original runner')
        for key, value in (('classes', list(CLASSES)), ('preprocessing', PREPROCESSING)):
            if m[key] != value or m[key+'_sha256'] != object_sha256(value):
                raise ValueError(f'Package {key} mismatch')
        if sha256(package_dir/'model.pt') != m['weights_sha256']:
            raise ValueError('Model weights hash mismatch')
        if object_sha256(m['calibration']) != m['calibration_sha256']:
            raise ValueError('Calibration hash mismatch')
        self.policy = calibration or m['calibration']
        if self.policy.get('status') == 'calibrated':
            if self.policy.get('fitted_on') != 'validation' or not self.policy.get('manifest_sha256'):
                raise ValueError('Calibration must name validation manifest provenance')
            if self.policy.get('model_sha256') != m['weights_sha256']:
                raise ValueError('Calibration belongs to a different model')
            if not math.isfinite(self.policy.get('temperature', 0)) or self.policy['temperature'] <= 0:
                raise ValueError('Invalid calibration temperature')
            for key in ('min_confidence', 'max_non_player', 'min_readability'):
                if not 0 <= self.policy.get(key, -1) <= 1:
                    raise ValueError('Invalid calibration threshold: '+key)
        self.device = device
        self.model = build_model(m['architecture'], imagenet=False).to(device)
        self.model.load_state_dict(torch.load(package_dir/'model.pt', map_location=device, weights_only=True))
        self.model.eval()

    def predict(self, image, *, alignment=None, standardized=False, crop_route=None, bbox_xyxy=None):
        """Full source pixels + alignment, or explicit pre-rendered RGB128.

        ``standardized=True`` means geometry was applied exactly once upstream.
        Only an accepted alignment can produce an accepted identity prediction.
        The negative_raw_bbox path always rejects identity, regardless of scores.
        """
        import torch
        geometry_row = dict(alignment=alignment, crop_route=crop_route)
        aligned = alignment_renderable(geometry_row)
        identity_geometry_eligible = alignment_accepted(geometry_row)
        if not aligned and crop_route != 'negative_raw_bbox':
            raise ValueError('Inference requires accepted alignment or explicit negative crop route')
        if not standardized:
            if aligned:
                image = render_aligned_crop(image, geometry_row)
            else:
                if bbox_xyxy is None:
                    raise ValueError('Negative full-frame inference requires bbox_xyxy')
                image = letterbox_rgb(image.crop(bbox_xyxy))
        if aligned:
            verify_aligned_pixels(image, alignment)
        with torch.inference_mode():
            logits, readability, embedding = self.model(preprocess(image).unsqueeze(0).to(self.device))
            scores = (logits/self.policy.get('temperature', 1.)).softmax(1)[0].cpu().tolist()
            readable = float(readability.sigmoid()[0])
        agent_index = int(np.argmax(scores[:-1]))
        confidence, non_player = scores[agent_index], scores[-1]
        reason = 'uncalibrated'
        if not aligned:
            reason = 'unaligned_negative_crop'
        elif not identity_geometry_eligible:
            reason = 'geometry_unconfirmed'
        elif self.policy.get('status') == 'calibrated':
            reason = ('non_player' if non_player > self.policy['max_non_player'] else
                      'unreadable' if readable < self.policy['min_readability'] else
                      'low_confidence' if confidence < self.policy['min_confidence'] else None)
        return dict(predicted_agent=MODEL_AGENTS[agent_index], confidence=confidence,
                    class_scores=dict(zip(CLASSES, scores)), non_player_probability=non_player,
                    readability=readable, embedding=embedding[0].cpu().tolist(),
                    accepted=reason is None, rejection_reason=reason)


def predict_manifest(package_dir, manifest_path, output_dir, *, split='independent_test', device='cpu', calibration=None):
    """Freeze predictions without accessing agent/readability reference fields."""
    predictor = Predictor(package_dir, device=device, calibration=calibration)
    output = require_ignored_output(output_dir)
    if output.exists():
        raise ValueError('Use a new prediction output directory')
    output.mkdir(parents=True)
    predictions = []
    for row in read_json(manifest_path)['samples']:
        if row['split'] != split:
            continue
        image_row = {key: row.get(key) for key in ('sample_id', 'image_path', 'image_sha256', 'bbox_xyxy', 'pixel_sha256', 'alignment', 'crop_route')}
        predictions.append(dict(sample_id=row['sample_id'], **predictor.predict(load_crop(image_row),
            standardized=True, alignment=image_row['alignment'], crop_route=image_row['crop_route'])))
    if not predictions:
        raise ValueError('No prediction inputs in requested split')
    write_json(output/'predictions.json', predictions)
    metadata = dict(schema_version='agent-identity-predictions-1', split=split,
                    frozen_before_reference=True, manifest_sha256=sha256(manifest_path),
                    model_sha256=predictor.metadata['weights_sha256'],
                    package_sha256=sha256(Path(package_dir)/'package.json'),
                    classes_sha256=object_sha256(list(CLASSES)),
                    preprocessing_sha256=object_sha256(PREPROCESSING),
                    calibration_sha256=object_sha256(predictor.policy),
                    predictions_sha256=sha256(output/'predictions.json'),
                    reference_fields_accessed=False)
    write_json(output/'freeze.json', metadata)
    return metadata


def prepare_yolo(manifest_path, output_dir):
    """Only explicit exhaustive full-frame annotations can supervise detection.

    ``yolo_frames`` records must contain image_path/sha256, split, group_id,
    complete_annotations=true, geometry_eligible=true, review_state, and
    annotations=[{agent,bbox_xyxy,geometry_eligible,review_state}]. Crops are
    deliberately never converted to full-frame detection annotations.
    """
    manifest = read_json(manifest_path)
    frames = manifest.get('yolo_frames', [])
    if not frames:
        raise ValueError('YOLO blocked: no exhaustively labelled geometry-eligible full frames')
    output = require_ignored_output(output_dir)
    if output.exists():
        raise ValueError('Use a new YOLO dataset directory')
    counts = {s: Counter() for s in ('train', 'validation')}
    groups, hashes, prepared = {}, {}, []
    for frame in frames:
        split = frame['split']
        if split not in counts:
            continue
        if frame.get('complete_annotations') is not True or frame.get('geometry_eligible') is not True or frame.get('review_state') not in REVIEW_STATES or not frame.get('reviewer'):
            raise ValueError('YOLO requires complete, reviewed, geometry-eligible full frames')
        series = str(frame.get('series_id') or '')
        if not series or series in ('272', '274') or series == '270' and frame.get('round_num') == 13:
            raise ValueError('YOLO unknown/protected/development source cannot train or tune')
        if split == 'validation' and frame.get('previously_used') is not False:
            raise ValueError('YOLO validation must be unused')
        for key in ('series_id', 'source_family'):
            value = frame.get(key)
            if value:
                allocation = (key, value)
                if allocation in groups and groups[allocation] != split:
                    raise ValueError('YOLO source crosses splits')
                groups[allocation] = split
        group = frame.get('group_id')
        if not group or group in groups and groups[group] != split:
            raise ValueError('YOLO group leakage or absent group')
        groups[group] = split
        image_hash = sha256(frame['image_path'])
        if image_hash != frame['image_sha256'] or image_hash in hashes:
            raise ValueError('YOLO changed/duplicate frame pixels')
        hashes[image_hash] = split
        with Image.open(frame['image_path']) as image:
            width, height = image.size
            rgb = image.convert('RGB')
            pixels = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        if ('pixels', pixels) in hashes:
            raise ValueError('YOLO duplicate decoded frame pixels')
        hashes[('pixels', pixels)] = split
        labels = []
        for annotation in frame.get('annotations', []):
            if annotation.get('agent') not in MODEL_AGENTS or annotation.get('geometry_eligible') is not True or annotation.get('review_state') not in REVIEW_STATES:
                raise ValueError('YOLO frame has incomplete identity/geometry labels')
            x1, y1, x2, y2 = annotation['bbox_xyxy']
            if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                raise ValueError('YOLO box outside full frame')
            cls = MODEL_AGENTS.index(annotation['agent'])
            labels.append(f'{cls} {(x1+x2)/2/width:.9f} {(y1+y2)/2/height:.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}')
            counts[split][annotation['agent']] += 1
        prepared.append((frame, labels))
    missing = [f'{split}:{agent}' for split, classes in counts.items() for agent in MODEL_AGENTS if classes[agent] == 0]
    if missing:
        raise ValueError('YOLO blocked: missing full-label class support '+', '.join(missing))
    for index, (frame, labels) in enumerate(prepared):
        split = frame['split']
        images, targets_dir = output/'images'/split, output/'labels'/split
        images.mkdir(parents=True, exist_ok=True); targets_dir.mkdir(parents=True, exist_ok=True)
        name = f'{index:07d}'
        shutil.copyfile(frame['image_path'], images/(name+Path(frame['image_path']).suffix))
        (targets_dir/(name+'.txt')).write_text('\n'.join(labels)+'\n', encoding='utf-8')
    # JSON syntax is valid YAML and avoids adding a dependency to preparation.
    write_json(output/'dataset.yaml', dict(path=str(output), train='images/train', val='images/validation', names=dict(enumerate(MODEL_AGENTS))))
    write_json(output/'provenance.json', dict(manifest_sha256=sha256(manifest_path), class_counts={s: dict(c) for s, c in counts.items()}, full_frames_only=True))
    return output/'dataset.yaml'


def train_yolo(manifest_path, output_dir, *, weights, device='0', seed=42):
    output = require_ignored_output(output_dir)
    dataset = prepare_yolo(manifest_path, output/'dataset')  # gate before loading GPU/dependencies
    from ultralytics import YOLO
    source = YOLO(str(weights))
    if len(source.names) != 54:
        raise ValueError('YOLO control requires the compatible original54-class checkpoint')
    model = YOLO('yolo11s.yaml').load(str(weights))
    return model.train(data=str(dataset), project=str(output), name='train', imgsz=640,
                       epochs=100, patience=15, seed=seed, device=device, batch=16,
                       mosaic=0., mixup=0., fliplr=0., flipud=0., degrees=0.,
                       hsv_h=0., hsv_s=0., hsv_v=0., exist_ok=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('readiness', 'train', 'predict', 'prepare-yolo', 'train-yolo'):
        sub = commands.add_parser(name)
        sub.add_argument('--manifest', required=True)
        sub.add_argument('--output', required=name != 'readiness')
        if name == 'train':
            sub.add_argument('--architecture', choices=['resnet18', 'convnext_tiny'], default='resnet18')
            sub.add_argument('--imagenet-checkpoint')
            sub.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
            sub.add_argument('--microbatch', type=int, default=16)
            sub.add_argument('--device', default='cuda')
            sub.add_argument('--formal', action='store_true', help='Require final data quotas before training')
        if name == 'readiness':
            sub.add_argument('--formal', action='store_true')
        if name == 'predict':
            sub.add_argument('--package', required=True)
            sub.add_argument('--split', default='independent_test')
            sub.add_argument('--device', default='cpu')
            sub.add_argument('--calibration')
        if name == 'train-yolo':
            sub.add_argument('--weights', required=True)
            sub.add_argument('--device', default='0')
    args = parser.parse_args(argv)
    if args.command == 'readiness':
        report = training_readiness(read_json(args.manifest), formal=args.formal)
        if args.output:
            write_json(args.output, report)
        print(json.dumps(report, indent=2))
        return 0 if report['status'] == 'ready' else 2
    if args.command == 'train':
        train(args.manifest, args.output, config=TrainConfig(architecture=args.architecture, seed=args.seed, microbatch=args.microbatch, device=args.device), imagenet_checkpoint=args.imagenet_checkpoint, formal=args.formal)
    elif args.command == 'predict':
        predict_manifest(args.package, args.manifest, args.output, split=args.split, device=args.device, calibration=read_json(args.calibration) if args.calibration else None)
    elif args.command == 'prepare-yolo':
        prepare_yolo(args.manifest, args.output)
    else:
        train_yolo(args.manifest, args.output, weights=args.weights, device=args.device)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
