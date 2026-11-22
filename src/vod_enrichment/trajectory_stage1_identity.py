"""Independent crop experiments; human review is required before training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .agent_names import agent_key
from . import store
from .trajectory_stage1_experiments import audit_samples


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def import_reviews(review_file, batch, output):
    """Validate human decisions against immutable crop metadata; retain rejects."""
    original = read(Path(batch)/'review-manifest.json')
    reviewed = read(review_file)
    if reviewed.get('reference') != original['reference']:
        raise ValueError('Review reference binding changed')
    originals = {s['sample_id']: s for s in original['samples']}
    rows = reviewed.get('samples', [])
    if len(rows) != len(originals) or {r['sample_id'] for r in rows} != set(originals):
        raise ValueError('Review sample inventory changed')
    accepted, excluded = [], []
    protected = ('map_id','round_num','split','group_id','image_path','image_sha256',
                 'pixel_sha256','source_image_sha256','video_ms','box','purpose')
    seen = set()
    for row in rows:
        sid = row['sample_id']
        if sid in seen:
            raise ValueError('Duplicate review sample')
        seen.add(sid)
        before = originals[sid]
        if any(row.get(k) != before.get(k) for k in protected):
            raise ValueError(f'{sid}: protected sample metadata changed')
        if digest(before['image_path']) != before['image_sha256']:
            raise ValueError(f'{sid}: crop bytes changed')
        # Known localization error is not an ambiguous-agent training example.
        reason = 'upstream_localization_error' if sid == '270-m1-frame-031-icon-06' else None
        if not reason and (row.get('reviewer_type') != 'human' or not row.get('reviewer')
                           or row.get('verified') is not True):
            reason = 'not_human_confirmed'
        if not reason and row.get('review_decision') not in ('clear','non_player'):
            reason = 'real_player_agent_unreadable'
        if reason:
            excluded.append(dict(sample_id=sid, reason=reason, record=row))
        else:
            accepted.append(row)
    audit = audit_samples(accepted)
    if audit['errors']:
        raise ValueError('; '.join(audit['errors']))
    output = Path(output)
    if output.exists():
        raise ValueError('Import output must be new')
    output.mkdir(parents=True)
    (output/'human-reviews.json').write_bytes(Path(review_file).read_bytes())
    result = dict(version='stage1-human-crop-import-1',
        source_sha256=digest(review_file), batch_manifest_sha256=digest(Path(batch)/'review-manifest.json'),
        samples=accepted, excluded=excluded, classes=dict(Counter(r['label'] for r in accepted)),
        non_player_training_ready=any(r['label']=='non_player' for r in accepted))
    store.atomic_json(output/'training-manifest.json', result)
    return result


def prepare_review(preflight, output, limit=30):
    """Derive unverified crops only from allowed training-source frames."""
    import cv2
    if not 1 <= limit <= 30:
        raise ValueError('Review batches must contain 1..30 samples')
    pre = read(preflight)
    snap_pin = pre['provenance']['snapshot']
    if digest(snap_pin['path']) != snap_pin['sha256']:
        raise ValueError('Frozen reference changed')
    snapshot = read(snap_pin['path'])
    stage0 = Path(pre['provenance']['selection']['path']).parent
    if digest(stage0 / 'selection.json') != pre['provenance']['selection']['sha256']:
        raise ValueError('Selection changed')
    selection = read(stage0 / 'selection.json')
    output = Path(output)
    if (output / 'review-manifest.json').exists():
        raise ValueError('Use a new output directory; review batches are immutable')
    candidates = []
    for frame in selection['rows']:
        if (frame['kind'] != 'frame' or frame['map_id'] != '270-m1'
                or frame['round_num'] == 13 or frame.get('training_use') != 'train_candidate'):
            continue
        review = snapshot['reviews']['rows'].get(frame['id'], {})
        if review.get('status') != 'confirmed' or review.get('reviewer_type') != 'human':
            continue
        roster = snapshot['setup']['inputs']['270-m1']['roster']
        for index, annotation in enumerate(review.get('annotations', [])):
            slot = annotation.get('player_slot')
            if type(slot) is not int or not 1 <= slot <= len(roster) or not annotation.get('center_readable'):
                continue
            player = roster[slot-1]
            if player.get('agent'):
                candidates.append((frame, index, annotation, player))
    # Balance agents and avoid adjacent crops of the same player where possible.
    counts, selected, seen = Counter(), [], set()
    while candidates and len(selected) < limit:
        candidates.sort(key=lambda c: (counts[c[3]['agent']], c[0]['id'], c[1]))
        frame, index, annotation, player = candidates.pop(0)
        source = stage0 / frame['image_path']
        if digest(source) != frame['image_sha256']:
            raise ValueError('Source image changed')
        image = cv2.imread(str(source))
        x1, y1, x2, y2 = annotation['box']
        pad = 2
        bounds = [max(0, math.floor(x1)-pad), max(0, math.floor(y1)-pad),
                  min(image.shape[1], math.ceil(x2)+pad), min(image.shape[0], math.ceil(y2)+pad)]
        crop = image[bounds[1]:bounds[3], bounds[0]:bounds[2]]
        if crop.size == 0:
            continue
        pixel_hash = hashlib.sha256(crop.tobytes()).hexdigest()
        if pixel_hash in seen:
            continue
        seen.add(pixel_hash)
        sid = f"{frame['id']}-icon-{index:02d}"
        target = output / 'crops' / (sid + '.png')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), crop):
            raise OSError('Cannot save crop')
        selected.append(dict(sample_id=sid, map_id='270-m1', round_num=frame['round_num'],
            split='train', group_id=f"270-m1-r{frame['round_num']:03d}",
            image_path=str(target.resolve()), image_sha256=digest(target), pixel_sha256=pixel_hash,
            purpose='agent_classifier', suggested_label=player['agent'], label='unknown',
            player_uid=player['player_uid'], team_uid=player['team_uid'],
            video_ms=frame['video_ms'], source_image_sha256=frame['image_sha256'],
            box=bounds, verified=False, reviewer_type=None, visually_identifiable=None,
            confirmed_no_player=False))
        counts[player['agent']] += 1
    manifest = dict(version='stage1-crop-review-1', reference=snap_pin,
                    samples=selected, agent_counts=dict(counts), labels_are_candidates=True)
    store.atomic_json(output / 'review-manifest.json', manifest)
    payload = json.dumps(manifest, ensure_ascii=False).replace('<', '\\u003c')
    html = '''<!doctype html><meta charset="utf-8"><title>Stage 1 crop review</title>
<style>body{font:16px sans-serif;max-width:1100px;margin:auto;background:#181b22;color:#eee}
article{display:inline-block;width:310px;padding:20px;vertical-align:top}img{width:180px;height:180px;image-rendering:pixelated}select,input{padding:8px;background:white;color:black;max-width:100%}option{background:white;color:black}button{padding:16px}</style>
<h1>头像视觉核验（最多30张）</h1><p>候选特工不等于已核验。仅在头像纹理足以确认特工时选择“可辨”；真头像但认不清选择“不可辨”。明确没有头像才选择 non_player。无法确定保留未核验。</p>
<label>核验人 <input id="reviewer"></label><button id="save">下载人工核验记录</button><main></main>
<script>const data=PAYLOAD;const main=document.querySelector('main');
data.samples.forEach((s,i)=>{const a=document.createElement('article');
a.innerHTML=`<p>${s.sample_id}</p><img src="crops/${s.sample_id}.png"><p>候选 ${s.suggested_label} / R${s.round_num}</p><select><option value="pending">未核验</option><option value="clear">可辨认：确认下方特工</option><option value="unclear">不可辨认：真实头像</option><option value="non_player">明确非头像</option><option value="wrong">候选错误，待修订</option></select><p>正确特工：<input class="agent" value="${s.suggested_label}"></p>`;
a.querySelector('.agent').oninput=e=>{s.corrected_label=e.target.value.trim().toLowerCase();s.player_uid=null;s.team_uid=null;a.querySelector('select').dispatchEvent(new Event('change'));};
a.querySelector('select').onchange=e=>{const v=e.target.value,label=s.corrected_label??s.suggested_label;s.verified=['clear','unclear','non_player'].includes(v)&&(v!=='clear'||!!label);s.visually_identifiable=v==='clear';s.confirmed_no_player=v==='non_player';s.label=v==='clear'?label:v==='non_player'?'non_player':'unknown';s.review_decision=v;};main.append(a);});
document.querySelector('#save').onclick=()=>{const who=document.querySelector('#reviewer').value.trim();if(!who){alert('请填写核验人');return;}data.samples.forEach(s=>{if(s.verified){s.reviewer=who;s.reviewer_type='human';s.reviewed_at=new Date().toISOString();}});const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='human-crop-reviews.json';a.click();};</script>'''.replace('PAYLOAD', payload)
    (output / 'review.html').write_text(html, encoding='utf-8')
    return {'status': 'awaiting_human_review', 'samples': len(selected), 'review': str((output/'review.html').resolve())}


def texture(image):
    """Remove external team ring; grayscale internal texture avoids hue binding."""
    import cv2
    import numpy as np
    if image is None or image.size == 0:
        raise ValueError('Empty identity crop')
    image = cv2.resize(image, (64, 64))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    yy, xx = np.ogrid[:64, :64]
    gray[(xx-31.5)**2+(yy-31.5)**2 > 23**2] = 127
    return np.repeat(gray[..., None], 3, axis=2)


def prepare_errors(preflight, baseline, output, limit=30):
    """Review leads only: unmatched detections are never automatic negatives."""
    import cv2
    if not 1 <= limit <= 30:
        raise ValueError('Review limit must be 1..30')
    pre = read(preflight)
    base = Path(baseline)
    scoring = read(base/'baseline.json')
    if digest(base/'predictions.json') != scoring['predictions_sha256']:
        raise ValueError('Baseline prediction drift')
    predicted = {r['id']:r for r in read(base/'predictions.json')['frames']}
    selection_pin = pre['provenance']['selection']
    if digest(selection_pin['path']) != selection_pin['sha256']:
        raise ValueError('Selection drift')
    frames = {r['id']:r for r in read(selection_pin['path'])['rows'] if r['kind']=='frame'}
    source_root = Path(selection_pin['path']).parent
    output = Path(output)
    if output.exists():
        raise ValueError('Review output must be new')
    samples, seen = [], set()
    for finding in scoring['findings']:
        frame = frames[finding['id']]
        if (frame['map_id']!='270-m1' or frame['round_num']==13
                or frame.get('training_use')!='train_candidate'):
            continue
        source = source_root/frame['image_path']
        if digest(source)!=frame['image_sha256']:
            raise ValueError('Training-source image drift')
        image = cv2.imread(str(source))
        for index in finding['false_positive_indices']:
            if len(samples)>=limit:
                break
            box = predicted[frame['id']]['detections'][index]['box']
            a,b,c,d = box
            bounds=[max(0,math.floor(a)),max(0,math.floor(b)),
                    min(image.shape[1],math.ceil(c)),min(image.shape[0],math.ceil(d))]
            crop=image[bounds[1]:bounds[3],bounds[0]:bounds[2]]
            pixels=hashlib.sha256(crop.tobytes()).hexdigest()
            if not crop.size or pixels in seen:
                continue
            seen.add(pixels)
            sid=f"{frame['id']}-error-{index:02d}"
            path=output/'crops'/(sid+'.png');path.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(path),crop):
                raise OSError('Cannot save error crop')
            context=output/'context'/(sid+'.png');context.parent.mkdir(parents=True,exist_ok=True)
            marked=image.copy();cv2.rectangle(marked,(bounds[0],bounds[1]),(bounds[2],bounds[3]),(255,0,255),1)
            cv2.imwrite(str(context),marked)
            samples.append(dict(sample_id=sid,map_id='270-m1',round_num=frame['round_num'],
                split='train',group_id=f"270-m1-r{frame['round_num']:03d}",purpose='agent_classifier',
                image_path=str(path.resolve()),image_sha256=digest(path),pixel_sha256=pixels,
                source_image_sha256=frame['image_sha256'],video_ms=frame['video_ms'],box=bounds,
                label='unknown',suggested_label='unknown',verified=False,reviewer_type=None,
                visually_identifiable=None,confirmed_no_player=False,
                candidate_reason='unmatched_detector_prediction_requires_human_inspection'))
    if not samples:
        raise ValueError('No eligible training-source errors')
    manifest=dict(version='stage1-crop-review-1',reference=pre['provenance']['snapshot'],
        samples=samples,labels_are_candidates=True,baseline_sha256=digest(base/'baseline.json'))
    store.atomic_json(output/'review-manifest.json',manifest)
    # Reuse the same review interactions without regenerating or relabeling crops.
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        prepare_review(preflight,temporary,limit=1)
        page=(Path(temporary)/'review.html').read_text(encoding='utf-8')
    prefix,rest=page.split('const data=',1);_,suffix=rest.split(';const main=',1)
    page=prefix+'const data='+json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')+';const main='+suffix
    page=page.replace('<h1>头像视觉核验（最多30张）</h1>',
        '<h1>检测错误定向核验</h1><p>未匹配不等于非头像。请查看上下文，确认没有真实头像才选非头像；技能遮挡下的真头像仍是真头像。</p>')
    page=page.replace('<p>候选 ${s.suggested_label}',
        '<p><a href="context/${s.sample_id}.png" target="_blank">查看原小地图与目标框</a></p><p>候选 ${s.suggested_label}')
    (output/'review.html').write_text(page,encoding='utf-8')
    return dict(status='awaiting_human_review',samples=len(samples),review=str((output/'review.html').resolve()))


def train(manifest, output, epochs=10, device='cpu'):
    """Fixed ImageNet ResNet-18 candidate. Dev/eval pixels are never loaded."""
    rows = read(manifest)['samples']
    audit = audit_samples(rows)
    if audit['errors']:
        raise ValueError('; '.join(audit['errors']))
    rows = [r for r in rows if r['split'] == 'train' and r['purpose'] == 'agent_classifier']
    classes = sorted({r['label'] for r in rows})
    if 'non_player' not in classes or len(classes) < 2:
        raise ValueError('Verified non_player and agent samples are required')
    if type(epochs) is not int or epochs < 1:
        raise ValueError('epochs must be positive')
    output = Path(output)
    if output.exists():
        raise ValueError('Candidate output must be new')
    import cv2
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import torchvision
    import random
    import numpy as np
    torch.set_num_threads(4)
    torch.hub.set_dir(str(output.parent/'torch-cache'))
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    images, targets = [], []
    for row in rows:
        if digest(row['image_path']) != row['image_sha256']:
            raise ValueError('Training crop hash drift')
        pixels = texture(cv2.imread(row['image_path']))
        tensor = torch.from_numpy(pixels).permute(2,0,1)
        images.append(preprocess(tensor)); targets.append(classes.index(row['label']))
    model = torchvision.models.resnet18(weights=weights)
    initial_checkpoint = Path(torch.hub.get_dir())/'checkpoints'/Path(weights.url).name
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=.001)
    dataset = torch.utils.data.TensorDataset(torch.stack(images), torch.tensor(targets))
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True,
        generator=torch.Generator().manual_seed(42), num_workers=0)
    losses = []
    for _ in range(epochs):
        model.eval()  # Fixed pretrained batchnorm statistics for tiny batches.
        total = 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(x)
        losses.append(total / len(dataset))
    output.mkdir(parents=True)
    torch.save({'state_dict': model.cpu().state_dict(), 'classes': classes}, output/'last.pt')
    config = dict(version='stage1-resnet18-1', architecture='resnet18',
        initialization='IMAGENET1K_V1', frozen_backbone=True, epochs=epochs, seed=42,
        initialization_sha256=digest(initial_checkpoint),
        optimizer='AdamW', learning_rate=.001, batch_size=16,
        preprocessing='64px_grayscale_inner_radius23_then_imagenet_transforms',
        torch=torch.__version__, torchvision=torchvision.__version__,
        manifest_sha256=digest(manifest), weights_sha256=digest(output/'last.pt'),
        classes=classes, sample_count=len(rows), training_loss=losses,
        default_enabled=False, evaluation_required=True)
    store.atomic_json(output/'candidate.json', config)
    return config


class CropClassifier:
    """Pinned, independent crop scores. No roster, RIB or reference access."""
    def __init__(self, candidate, device='cpu'):
        import torch
        import torchvision
        root=Path(candidate)
        config=read(root/'candidate.json')
        if digest(root/'last.pt')!=config['weights_sha256']:
            raise ValueError('Classifier weight hash drift')
        payload=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
        self.classes=payload['classes']
        if self.classes!=config['classes']:
            raise ValueError('Classifier class inventory mismatch')
        self.model=torchvision.models.resnet18(weights=None)
        self.model.fc=torch.nn.Linear(self.model.fc.in_features,len(self.classes))
        self.model.load_state_dict(payload['state_dict'])
        self.device=device
        self.model.to(device).eval()
        self.preprocess=torchvision.models.ResNet18_Weights.IMAGENET1K_V1.transforms()

    def scores(self,image):
        import torch
        tensor=torch.from_numpy(texture(image)).permute(2,0,1)
        with torch.inference_mode():
            probabilities=self.model(self.preprocess(tensor).unsqueeze(0).to(self.device)).softmax(1)[0]
        return dict(zip(self.classes,probabilities.cpu().tolist()))


class AgentTemplates:
    """Pinned training-only texture templates."""
    def __init__(self, manifest):
        import cv2
        from .trajectory_stage1_templates import feature
        rows=read(manifest)['samples']
        if audit_samples(rows)['errors'] or any(r['split']!='train' for r in rows):
            raise ValueError('Invalid template training manifest')
        self.entries=[]
        for row in rows:
            if digest(row['image_path'])!=row['image_sha256']:
                raise ValueError('Template crop drift')
            if row['label']!='non_player':
                self.entries.append((row['label'],feature(cv2.imread(row['image_path']))))

    def scores(self,image):
        import numpy as np
        from .trajectory_stage1_templates import feature
        f=feature(image);scores={}
        for label,vector in self.entries:
            scores[label]=max(scores.get(label,-1),float(np.dot(f,vector)))
        return scores


def bind_agent(scores, roster, colour, team_bindings, *, threshold, margin):
    """Abstain unless agent texture and named HUD team uniquely bind a player."""
    ordered=sorted(scores.items(),key=lambda pair:pair[1],reverse=True)
    result=dict(player_uid=None,reason='agent_texture_abstained',scores=[],
        agent_candidates=[dict(agent=a,score=s) for a,s in ordered],team_colour=colour,confidence=None,
        team_bindings={key:sorted(values) for key,values in team_bindings.items()})
    if (not ordered or ordered[0][0]=='non_player' or ordered[0][1]<threshold
            or len(ordered)>1 and ordered[0][1]-ordered[1][1]<margin):
        return result
    teams=team_bindings.get(colour.get('label'),set())
    if len(teams)!=1:
        return dict(result,reason='team_colour_binding_unknown_or_conflicting')
    team=next(iter(teams))
    if any(team in values and key!=colour.get('label') for key,values in team_bindings.items()):
        return dict(result,reason='team_has_conflicting_colours')
    players=[p for p in roster if agent_key(p.agent)==agent_key(ordered[0][0]) and p.team_uid==team]
    if len(players)!=1:
        return dict(result,reason='agent_roster_ambiguous')
    return dict(result,player_uid=players[0].player_uid,reason='independent_agent_and_named_hud_team',
                agent=ordered[0][0],compatible_team_uid=team)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare-review')
    prep.add_argument('--preflight', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--limit', type=int, default=30)
    trainer = sub.add_parser('train')
    trainer.add_argument('--manifest', type=Path, required=True)
    trainer.add_argument('--output', type=Path, required=True)
    trainer.add_argument('--epochs', type=int, default=10)
    trainer.add_argument('--device', default='cpu')
    importer = sub.add_parser('import-reviews')
    importer.add_argument('--review-file', type=Path, required=True)
    importer.add_argument('--batch', type=Path, required=True)
    importer.add_argument('--output', type=Path, required=True)
    errors = sub.add_parser('prepare-errors')
    errors.add_argument('--preflight', type=Path, required=True)
    errors.add_argument('--baseline', type=Path, required=True)
    errors.add_argument('--output', type=Path, required=True)
    errors.add_argument('--limit', type=int, default=30)
    args = vars(parser.parse_args(argv)); command = args.pop('command')
    result = (prepare_review(**args) if command == 'prepare-review' else
              import_reviews(**args) if command == 'import-reviews' else
              prepare_errors(**args) if command == 'prepare-errors' else train(**args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
