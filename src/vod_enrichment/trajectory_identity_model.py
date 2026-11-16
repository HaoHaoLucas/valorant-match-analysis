"""CPU RGB/embedding identity pilots using verified training crops only.

Nine agent classes are not ten player identities. Missing classes stay unsupported.
No templates, machine labels, protected frames, or development crops train here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .recognition_data import AGENTS
from .recognition_data import audit as audit_recognition
from .trajectory_stage1_experiments import audit_samples


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit_training_manifest(manifest):
    if manifest.get('identity_inventory_verified'):
        rows = manifest['samples']
        errors, eligible, excluded, seen = [], [], [], set()
        for r in rows:
            original = r.get('original_record', {})
            reason = None
            if r.get('split') != 'train':
                reason = 'not_training_split'
            elif str(r.get('series_id')) not in ('134', '270', '910') or (str(r.get('series_id')) == '270' and r.get('round_num') == 13):
                reason = 'source_not_allocated_to_training'
            elif r.get('task') != 'agent' or r.get('is_player') is not True or r.get('agent_readable') is not True or r.get('agent') not in AGENTS:
                reason = 'not_readable_target_agent'
            elif original.get('reviewer_type') != 'human' or original.get('verified') is not True or not original.get('reviewer'):
                reason = 'not_human_confirmed'
            elif original.get('synthetic') or original.get('label_source') in ('template', 'machine', 'machine_proposal'):
                reason = 'synthetic_or_machine_label'
            key = r.get('pixel_sha256') or r.get('image_sha256')
            if key in seen:
                reason = 'duplicate_pixels'
            if reason:
                excluded.append(dict(sample_id=r.get('sample_id'), reason=reason))
            else:
                seen.add(key)
                eligible.append(dict(r, label=r['agent'], group_id=r['map_id']+':'+r['event_block']))
        counts = dict(Counter(r['label'] for r in eligible))
        return dict(legacy_contract={'errors': errors, 'status':'passed'},
            inventory_provenance=manifest['inventory_provenance'], eligible_count=len(eligible),
            class_counts=counts, requested_classes=list(AGENTS),
            class_support={a:dict(clear_samples=counts.get(a,0), event_groups=sorted({r['group_id'] for r in eligible if r['label']==a}), sources=sorted({r['map_id'] for r in eligible if r['label']==a})) for a in AGENTS},
            missing_classes=[a for a in AGENTS if a not in counts],
            event_groups=sorted({r['group_id'] for r in eligible}),
            crop_domains=dict(Counter(crop_domain(r) for r in eligible)),
            sources=sorted({r['map_id'] for r in eligible}), excluded=excluded,
            strict_new_recognition_contract_ready=False,
            limitations=['Legacy seven-class labels retain missing colour/observer/blindness metadata',
                'Some classes occur in one event group: event/source holdouts have absent classes',
                'No independent test footage loaded; no confidence calibration',
                'Agent class cannot identify ten stable players without human initialization'],
            protected={'272':'protected','274':'development_only','270_round_13':'protected_eval',
                'rib:912':'independent_test_no_training','vods:1866':'calibration_no_training'},
            training_ready_nine_classes=not any(a not in counts for a in AGENTS)), eligible
    rows = manifest.get('samples', [])
    legacy = audit_samples(rows)
    eligible, excluded = [], []
    for r in rows:
        reason = None
        if r.get('split') != 'train':
            reason = 'not_training_split'
        elif r.get('map_id') != '270-m1' or r.get('round_num') == 13:
            reason = 'source_not_explicit_legacy_training_source'
        elif (r.get('reviewer_type') != 'human' or r.get('verified') is not True or
              not r.get('reviewer') or r.get('visually_identifiable') is not True):
            reason = 'human_clear_identity_not_confirmed'
        elif r.get('label') not in AGENTS:
            reason = 'not_target_agent_class'
        elif r.get('synthetic') or r.get('label_source') in ('template', 'machine', 'machine_proposal'):
            reason = 'synthetic_or_machine_label'
        if reason:
            excluded.append(dict(sample_id=r.get('sample_id'), reason=reason))
        else:
            eligible.append(r)
    counts = dict(Counter(r['label'] for r in eligible))
    groups = sorted({r['group_id'] for r in eligible})
    return dict(legacy_contract=legacy, eligible_count=len(eligible), class_counts=counts,
        requested_classes=list(AGENTS), missing_classes=[a for a in AGENTS if a not in counts],
        event_groups=groups, sources=sorted({r['map_id'] for r in eligible}),
        excluded=excluded, strict_new_recognition_contract_ready=False,
        limitations=['Legacy human labels lack explicit prediction-blind readability and four-way allocation',
                    'Single training source cannot establish source-held-out generalization',
                    'Agent classification alone cannot bind same-agent opposing players'],
        protected={'272':'protected', '274':'development_only', '270_round_13':'protected_eval',
                   'rib:912':'independent_test_no_training', 'vods:1866':'calibration_no_training'},
        training_ready_nine_classes=not any(a not in counts for a in AGENTS)), eligible


def load_current_inventory(current_path):
    """Read only the latest declared inventory; verify pinned nonsuperseded lineage."""
    current_path = Path(current_path).resolve()
    root = current_path.parent
    current = json.loads(current_path.read_text(encoding='utf-8-sig'))
    dataset_path = root/current['combined_dataset']
    inventory_path = root/current['unified_crop_ledger']
    # The report must explicitly name CURRENT's combined dataset as its source.
    report_path = root/current['unified_inventory']
    inventory = json.loads(inventory_path.read_text(encoding='utf-8-sig'))
    pins = current['file_sha256']
    for path in (dataset_path, inventory_path, report_path):
        relative = path.relative_to(root).as_posix()
        if pins.get(relative) != sha256(path):
            raise ValueError('CURRENT artifact hash mismatch: '+relative)
    superseded = set(current['superseded'])
    for pin in inventory['sources']:
        path = Path(pin['path']).resolve()
        if any(p in superseded for p in path.parts) or sha256(path) != pin['sha256']:
            raise ValueError('Superseded or changed inventory source')
    if str(dataset_path) not in [str(Path(s['path']).resolve()) for s in inventory['sources']]:
        raise ValueError('Inventory does not derive from CURRENT dataset')
    dataset = json.loads(dataset_path.read_text(encoding='utf-8-sig'))
    check = audit_recognition(dataset)
    if check['errors']:
        raise ValueError('; '.join(check['errors']))
    for pin in inventory['sources'][1:]:
        legacy = json.loads(Path(pin['path']).read_text(encoding='utf-8-sig'))
        if audit_samples(legacy['samples'])['errors']:
            raise ValueError('Legacy import failed human/split audit')
    known_manifests = {p['sha256'] for p in inventory['sources']}
    for row in inventory['samples']:
        if row.get('source_manifest_sha256') not in known_manifests:
            raise ValueError('Inventory row lacks pinned source manifest')
    inventory['identity_inventory_verified'] = True
    inventory['inventory_provenance'] = dict(current_path=str(current_path),
        current_sha256=sha256(current_path), inventory_path=str(inventory_path),
        inventory_sha256=sha256(inventory_path), sources=inventory['sources'],
        superseded_excluded=sorted(superseded), current_recognition_audit=check)
    return inventory


def crop_domain(row):
    """Infer only from the documented crop producer, never from agent labels."""
    original = row.get('original_record', row)
    if original.get('minimap_path') and original.get('minimap_box'):
        return 'minimap_avatar'
    if row.get('legacy') and original.get('purpose') == 'agent_classifier' and original.get('box'):
        return 'minimap_avatar'
    if original.get('slot_id') or original.get('purpose') in ('hud_life', 'hud_card'):
        return 'hud_card_or_portrait'
    return 'unknown_crop_domain'


def _normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _centroids(features, labels, indices):
    active = sorted({labels[i] for i in indices})
    if not active:
        return active, np.empty((0, features.shape[1]), np.float32)
    return active, _normalize([features[[i for i in indices if labels[i] == a]].mean(0) for a in active])


def grouped_evaluation(features, labels, groups):
    """Each held-out temporal event group is excluded entirely before fitting."""
    predictions = []
    for group in sorted(set(groups)):
        train = [i for i, g in enumerate(groups) if g != group]
        active, prototypes = _centroids(features, labels, train)
        for i, g in enumerate(groups):
            if g != group:
                continue
            scores = features[i] @ prototypes.T
            pred = active[int(scores.argmax())] if active else None
            predictions.append(dict(index=i, event_group=group, expected=labels[i],
                predicted=pred, expected_class_seen_in_training=labels[i] in active))
    seen = [r for r in predictions if r['expected_class_seen_in_training']]
    return dict(split='leave_one_training_event_group_out', predictions=predictions,
        folds=[dict(heldout_group=g, train_samples=sum(x!=g for x in groups),
            test_samples=sum(x==g for x in groups), train_classes=sorted({labels[i] for i,x in enumerate(groups) if x!=g}),
            train_class_counts=dict(Counter(labels[i] for i,x in enumerate(groups) if x!=g)),
            heldout_class_counts=dict(Counter(labels[i] for i,x in enumerate(groups) if x==g)),
            missing_train_classes=[a for a in AGENTS if a not in {labels[i] for i,x in enumerate(groups) if x!=g}]) for g in sorted(set(groups))],
        status='insufficient_event_groups' if len(set(groups)) < 2 else 'development_diagnostic',
        accuracy=sum(r['predicted'] == r['expected'] for r in predictions)/len(predictions) if predictions and len(set(groups)) > 1 else None,
        supported_accuracy=sum(r['predicted'] == r['expected'] for r in seen)/len(seen) if seen else None,
        heldout_samples=len(predictions), expected_class_unsupported=sum(not r['expected_class_seen_in_training'] for r in predictions),
        independent_acceptance=False)


def train_identity_pilot(manifest_path, output_dir, *, imagenet_checkpoint, max_samples=128):
    """Fit RGB and frozen RGB ResNet18 embedding prototypes on CPU, never download."""
    import cv2
    import torch
    import torchvision
    started = time.monotonic()
    manifest_path = Path(manifest_path)
    manifest = (load_current_inventory(manifest_path) if manifest_path.name == 'CURRENT.json'
                else json.loads(manifest_path.read_text(encoding='utf-8-sig')))
    if manifest_path.name != 'CURRENT.json' and manifest.get('identity_inventory_verified'):
        raise ValueError('Only CURRENT lineage validation may enable unified inventory')
    audit, rows = audit_training_manifest(manifest)
    if audit['legacy_contract']['errors']:
        raise ValueError('; '.join(audit['legacy_contract']['errors']))
    if not rows:
        raise ValueError('No verified eligible human identity labels')
    if len(rows) > max_samples:
        raise ValueError('Explicit small pilot sample limit exceeded')
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    checkpoint = Path(imagenet_checkpoint)
    if sha256(checkpoint) != 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError('Unexpected ImageNet initialization hash')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = torchvision.models.resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    preprocess = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.transforms()
    rgb_features, tensors = [], []
    for row in rows:
        if sha256(row['image_path']) != row['image_sha256']:
            raise ValueError('Human crop hash drift')
        bgr = cv2.imread(row['image_path'])
        if bgr is None:
            raise ValueError('Unreadable human crop')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Preserve RGB colour rather than reusing the old grayscale-only model.
        rgb_features.append(cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA).reshape(-1)/255)
        tensors.append(preprocess(torch.from_numpy(rgb.copy()).permute(2, 0, 1)))
    with torch.inference_mode():
        embedding = torch.cat([model(torch.stack(tensors[i:i+8])) for i in range(0, len(tensors), 8)]).numpy()
    features = {'rgb_8x8': _normalize(rgb_features), 'rgb_resnet18_embedding': _normalize(embedding)}
    labels = [r['label'] for r in rows]
    groups = [r['group_id'] for r in rows]
    results = {}
    for method, f in features.items():
        active, prototypes = _centroids(f, labels, list(range(len(labels))))
        np.savez_compressed(output/f'{method}.npz', classes=np.asarray(active), prototypes=prototypes)
        results[method] = grouped_evaluation(f, labels, groups)
        results[method]['feature_dimensions'] = int(f.shape[1])
        results[method]['source_holdout'] = grouped_evaluation(f, labels, [r['map_id'].split('-m')[0] for r in rows])
        results[method]['source_holdout']['split'] = 'leave_one_training_source_out'
        results[method]['by_crop_domain'] = {}
        for domain in sorted({crop_domain(r) for r in rows}):
            ix = [i for i,r in enumerate(rows) if crop_domain(r)==domain]
            results[method]['by_crop_domain'][domain] = grouped_evaluation(f[ix], [labels[i] for i in ix], [groups[i] for i in ix])
    report = dict(schema_version='trajectory-identity-pilot-1', audit=audit,
        experiments=results, device='cpu', backbone='ImageNet1K_ResNet18_frozen',
        model_kind='cosine_class_centroids', backbone_finetuned=False,
        score_type='cosine_similarity_not_calibrated_probability',
        manifest_sha256=sha256(manifest_path), initialization_sha256=sha256(checkpoint),
        code_sha256=sha256(__file__), sample_ids=[r['sample_id'] for r in rows],
        status='nine_agent_development_pilot' if audit['training_ready_nine_classes'] else 'partial_class_development_pilot', nine_class_model_complete=audit['training_ready_nine_classes'],
        player_uid_model_trained=False, identity_binding_ready=False,
        independent_acceptance=False, elapsed_s=time.monotonic()-started)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def score_identity_crop(crop_bgr, prototype_path, *, min_similarity=.85, min_margin=.1):
    """RGB-only pilot inference; abstain rather than claim absent agent classes.

    Thresholds are uncalibrated defaults. Return scores as machine candidates,
    never a player UID or reviewed identity. Embedding inference needs the same
    pinned backbone and is deliberately not silently substituted here.
    """
    import cv2
    payload = np.load(prototype_path, allow_pickle=False)
    active = payload['classes'].tolist()
    prototypes = payload['prototypes']
    if prototypes.shape[1] != 192:
        raise ValueError('This scorer requires RGB 8x8 prototypes')
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    f = _normalize(cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA).reshape(1, -1)/255)[0]
    scores = f @ prototypes.T
    order = np.argsort(-scores)
    top = int(order[0])
    margin = float(scores[top]-scores[order[1]]) if len(order)>1 else 0.
    label = active[top] if float(scores[top]) >= min_similarity and margin >= min_margin else None
    return dict(agent_candidate=label, scores={a: float(scores[active.index(a)]) if a in active else None for a in AGENTS},
        margin=margin, unsupported_classes=[a for a in AGENTS if a not in active],
        player_uid=None, verified=False, source='machine_identity_pilot',
        calibrated=False, independent_acceptance=False)


def prepare_gap_review(anchor_set_path, pilot_report_path, output_dir, *, limit=30):
    """A bounded development confirmation packet; all new truth fields are null."""
    import html
    if not 1 <= limit <= 30:
        raise ValueError('Review limit must be 1..30')
    anchors = json.loads(Path(anchor_set_path).read_text(encoding='utf-8-sig'))
    pilot = json.loads(Path(pilot_report_path).read_text(encoding='utf-8-sig'))
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    pool = anchors['candidates']+anchors.get('partitions', {}).get('template_match_map_time_unconfirmed', [])
    selected = []
    for c in sorted(pool, key=lambda r:-r['quality']['score']):
        if any(abs(c['video_ms']-q['video_ms'])<2000 and np.linalg.norm(np.asarray(c['center_crop_px'])-q['center_crop_px'])<30 for q in selected):
            continue
        selected.append(c)
        if len(selected)>=limit:
            break
    rows = [dict(sample_id=c['candidate_id'], crop_path=c['crop_path'], frame_path=c['frame_path'],
        crop_sha256=c['crop_sha256'], video_ms=c['video_ms'], round_uid=c.get('round_uid'),
        crop_domain='minimap_avatar', source_map_uid=anchors.get('map_uid'),
        map_partition=c.get('map_partition', 'unconfirmed'), event_block=c.get('round_uid'),
        agent=None, player_uid=None, map_name=None, readable=None, is_player=None,
        label_source=None, reviewer=None, verified=False, prediction_seen=True,
        annotation_mode='assisted_development', training_allowed=False) for c in selected]
    packet = dict(schema_version='identity-gap-review-1', status='awaiting_human_review',
        anchor_set_sha256=sha256(anchor_set_path), pilot_report_sha256=sha256(pilot_report_path),
        source_event_class_support=pilot['audit'], requested_fields=['is_player','readable','map_name','agent','player_uid'],
        samples=rows, missing_support_requirements=[dict(agent=a,
            current_clear_samples=pilot['audit']['class_counts'].get(a,0),
            current_support=pilot['audit'].get('class_support',{}).get(a),
            instruction='New eligible training source/event group required; current packet alone cannot establish it') for a in AGENTS],
        uid_binding_gap='No machine candidate is a confirmed stable player identity',
        domain_policy='Minimap avatar samples only; HUD card/portrait accuracy is unavailable')
    (output/'review-manifest.json').write_text(json.dumps(packet, indent=2), encoding='utf-8')
    items = ''.join('<figure><img width="110" src="'+html.escape(Path(r['crop_path']).as_uri())+'"><figcaption>'+html.escape(r['sample_id'])+' PTS '+str(r['video_ms'])+'</figcaption></figure>' for r in rows)
    page = '<!doctype html><meta charset="utf-8"><title>Identity development review</title><h1>身份研发审查包</h1><p>机器质量候选，可能含技能杂物。人工确认地图、可读性、英雄及稳定选手身份。JSON中全部真值留空；禁止将本包自动作为训练真值。</p>'+items
    (output/'review.html').write_text(page, encoding='utf-8')
    return packet


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--imagenet-checkpoint', required=True)
    a = p.parse_args()
    result = train_identity_pilot(a.manifest, a.output, imagenet_checkpoint=a.imagenet_checkpoint)
    print(json.dumps({k: result[k] for k in ('status', 'nine_class_model_complete', 'elapsed_s')}))
