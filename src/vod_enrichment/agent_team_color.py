"""Experimental red/teal CNN, explicit weak color provenance and fixed-epoch training.

Unknown is abstention, never an inferred training label. Source-family holdout and
assistant labels are weak diagnostics, not a human gold or independent benchmark.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn

from .agent_identity_bundle_loader import (PREPROCESSING_CONTRACT, compact_square_rgb128_v1,
                                           file_sha256, pixel_sha256)

CLASSES=('red','teal')
FORMAT='team-color-tinycnn-rgb128-v1'


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _relative(root,value):
    path=Path(value)
    if path.is_absolute() or '..' in path.parts or not (root/path).resolve().is_relative_to(root):
        raise ValueError('Source crop path escapes bundle')
    return root/path


def validate_manifest(manifest):
    if (manifest.get('format')!='team-color-data-v1' or manifest.get('class_order')!=list(CLASSES)
            or manifest.get('preprocessing_contract')!=PREPROCESSING_CONTRACT):
        raise ValueError('Unsupported color manifest contract')
    rows=manifest.get('samples',[])
    if not rows:raise ValueError('Empty color manifest')
    ids=set();groups={};pixels={}
    for row in rows:
        if not row.get('sample_id') or row['sample_id'] in ids:raise ValueError('Duplicate or missing sample ID')
        ids.add(row['sample_id'])
        if (row.get('color') not in CLASSES or type(row.get('target')) is not int
                or row['target']!=CLASSES.index(row['color'])):
            raise ValueError('Color-target semantic mismatch')
        if row.get('split') not in ('train','family_diagnostic','assistant_external_diagnostic','excluded_duplicate_of_diagnostic'):
            raise ValueError('Unsupported color split')
        if row.get('trust') not in ('public_weak','assistant_weak'):
            raise ValueError('Unsupported color label trust')
        if row['trust']=='assistant_weak' and row['split']!='assistant_external_diagnostic':
            raise ValueError('Assistant weak labels are diagnostic only')
        if row['group_id']=='public-v7:unknown-source' and row['split'] not in ('train','excluded_duplicate_of_diagnostic'):
            raise ValueError('Unknown source is training only')
        if row['split'].startswith('excluded'):continue
        for name,table in [('group_id',groups),('native_pixel_sha256',pixels),('standard_pixel_sha256',pixels)]:
            key=(name,row[name])
            if key in table and table[key]!=row['split']:raise ValueError('Group or crop pixels cross color splits')
            table[key]=row['split']
    return rows


def prepare(bundle_manifest,out,*,heldout_group='public-v7:KruvsEG'):
    source=Path(bundle_manifest).resolve();output=Path(out).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty color data output')
    output.mkdir(parents=True,exist_ok=True)
    source_hash=file_sha256(source);bundle=read(source)
    if bundle.get('preprocessing_contract')!=PREPROCESSING_CONTRACT:
        raise ValueError('Unexpected source preprocessing contract')
    rows=[]
    for raw in bundle['samples']:
        if raw['split']!='train' or raw['trust'] not in ('public_weak','assistant_weak'):
            continue
        if raw['trust']=='public_weak':
            original=raw['provenance']['original_record'];name=original.get('original_class_name','')
            prefix=name.split('_',1)[0]
            if prefix not in ('Ally','Enemy'):
                raise ValueError('Explicit public Ally/Enemy class is required')
            color='teal' if prefix=='Ally' else 'red'
            split='family_diagnostic' if raw['group_id']==heldout_group else 'train'
            label_source='public_original_class_prefix_visually_checked_weak'
        else:
            color=raw.get('color')
            if color not in CLASSES:
                continue  # Missing color is not unknown ground truth.
            split='assistant_external_diagnostic';label_source='assistant_visual_color_weak_not_human'
        rows.append(dict(sample_id=raw['sample_id'],color=color,target=CLASSES.index(color),
            split=split,trust=raw['trust'],label_source=label_source,agent=raw.get('agent'),
            group_id=raw['group_id'],series_id=raw.get('series_id'),
            native_path=str(_relative(source.parent,raw['native_crop_path'])),
            standard_path=str(_relative(source.parent,raw['crop_path'])),
            native_sha256=raw['native_crop_sha256'],standard_sha256=raw['crop_sha256'],
            native_pixel_sha256=raw['native_pixel_sha256'],standard_pixel_sha256=raw['pixel_sha256']))
    if not any(r['split']=='family_diagnostic' for r in rows):
        raise ValueError('Chosen heldout source family absent')
    # Exact native and standardized duplicates cannot cross allocations. Holdout wins.
    held={field:{r[field] for r in rows if r['split']!='train'} for field in ('native_pixel_sha256','standard_pixel_sha256')}
    for row in rows:
        if row['split']=='train' and any(row[field] in held[field] for field in held):
            row['split']='excluded_duplicate_of_diagnostic'
    metadata=dict(format='team-color-data-v1',source_bundle=str(source),source_bundle_sha256=source_hash,
        class_order=list(CLASSES),preprocessing_contract=PREPROCESSING_CONTRACT,samples=rows,
        policy=dict(heldout_group=heldout_group,unknown_source_train_only=True,assistant_external_only=True,
            missing_color_not_a_class=True,public_prefix_mapping={'Ally':'teal','Enemy':'red'},
            human_color_gold=False,independent_benchmark=False),
        counts={split:dict(Counter(r['color'] for r in rows if r['split']==split)) for split in sorted({r['split'] for r in rows})})
    if file_sha256(source)!=source_hash:
        raise ValueError('Source bundle changed')
    validate_manifest(metadata)
    write(output/'manifest.json',metadata)
    # Deterministic 44 native examples: two per color/source family, nearest-neighbor display only.
    groups=sorted({r['group_id'] for r in rows if r['trust']=='public_weak'})
    canvas=Image.new('RGB',(640,110*len(groups)),(235,235,235));draw=ImageDraw.Draw(canvas)
    selected=[]
    for j,group in enumerate(groups):
        draw.text((5,j*110+5),group,fill=(0,0,0))
        k=0
        for color in CLASSES:
            candidates=sorted([r for r in rows if r['group_id']==group and r['color']==color],key=lambda r:r['sample_id'])[:2]
            for row in candidates:
                with Image.open(row['native_path']) as im:
                    canvas.paste(im.resize((64,64),Image.Resampling.NEAREST),(200+k*100,j*110+15))
                draw.text((200+k*100,j*110+82),color,fill=(0,0,0));selected.append(row);k+=1
    canvas.save(output/'public-prefix-visual-audit.png')
    write(output/'public-prefix-visual-audit.json',dict(samples=selected,visual_status='pending_assistant_view',
        labels_remain_weak=True,display_resize_only='nearest_neighbor_not_model_input'))
    return metadata


class ColorCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,32,3,2,1),nn.GroupNorm(8,32),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Linear(64,2)
    def forward(self,images):
        return self.head(self.features((images-.5)/.5).flatten(1))


def decide(probabilities,*,threshold=.9,margin=.2):
    if set(probabilities)!=set(CLASSES) or any(not np.isfinite(v) or not 0<=v<=1 for v in probabilities.values()):
        raise ValueError('Explicit finite red/teal probabilities required')
    if not np.isfinite(threshold) or not np.isfinite(margin) or not 0<=threshold<=1 or not 0<=margin<=1:
        raise ValueError('Invalid abstention policy')
    if abs(sum(probabilities.values())-1)>1e-5:
        raise ValueError('Color probabilities must sum to one')
    ordered=sorted(probabilities,key=lambda c:-probabilities[c]);candidate=ordered[0]
    score=probabilities[candidate];gap=score-probabilities[ordered[1]]
    accepted=score>=threshold and gap>=margin
    return dict(candidate_color=candidate,color=candidate if accepted else None,
        probabilities=probabilities,score=score,margin=gap,
        rejection_reason=None if accepted else 'fixed_score_or_margin_abstention',
        calibrated=False,human_confirmed=False,experimental_only=True,active_enabled=False)


class TeamColor:
    def __init__(self,checkpoint,expected_sha256,device='cpu'):
        if not expected_sha256 or file_sha256(checkpoint)!=expected_sha256:
            raise ValueError('Pinned color checkpoint SHA256 mismatch')
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True);meta=payload['metadata']
        if meta['format']!=FORMAT or meta['class_order']!=list(CLASSES) or meta['preprocessing_contract']!=PREPROCESSING_CONTRACT:
            raise ValueError('Unsupported team color package')
        self.model=ColorCNN().to(device);self.model.load_state_dict(payload['model_state']);self.model.eval()
        self.device=device;self.metadata=meta;self.checkpoint_sha256=expected_sha256
        self.classes=CLASSES
    def predict_batch(self,crops_bgr):
        images=[]
        for crop in crops_bgr:
            array=np.asarray(crop)
            if array.dtype!=np.uint8 or array.ndim!=3 or array.shape[2]!=3 or array.shape[0]!=array.shape[1]:
                raise ValueError('Native uint8 BGR square required')
            rgb=Image.fromarray(array[:,:,::-1].copy());standard=compact_square_rgb128_v1(rgb)
            images.append(torch.from_numpy(np.asarray(standard).transpose(2,0,1).copy()).float()/255)
        if not images:
            return []
        with torch.inference_mode():
            probs=self.model(torch.stack(images).to(self.device)).softmax(-1).cpu().tolist()
        return [dict(decide(dict(zip(CLASSES,p)),**self.metadata['rejection_policy']),
            checkpoint_sha256=self.checkpoint_sha256) for p in probs]


def snapshot(manifest,split):
    validate_manifest(manifest)
    rows=[r for r in manifest['samples'] if r['split']==split]
    images=torch.empty((len(rows),3,128,128),dtype=torch.uint8)
    for i,row in enumerate(rows):
        if file_sha256(row['native_path'])!=row['native_sha256'] or file_sha256(row['standard_path'])!=row['standard_sha256']:
            raise ValueError('Immutable source crop hash mismatch')
        with Image.open(row['native_path']) as native,Image.open(row['standard_path']) as standard:
            if standard.mode!='RGB' or standard.size!=(128,128):
                raise ValueError('Expected existing RGB128 standard crop')
            if pixel_sha256(native)!=row['native_pixel_sha256'] or pixel_sha256(standard)!=row['standard_pixel_sha256']:
                raise ValueError('Source crop pixel mismatch')
            if compact_square_rgb128_v1(native).tobytes()!=standard.tobytes():
                raise ValueError('Standard image differs from shared native RGB128 preprocessing')
            images[i]=torch.from_numpy(np.asarray(standard).transpose(2,0,1).copy())
    return rows,images


def train(manifest_path,out,*,epochs=20,seed=20261117,device='cuda',batch_size=128):
    if type(epochs) is not int or epochs<=0 or type(batch_size) is not int or batch_size<2:
        raise ValueError('Positive fixed epochs and batch size>=2 required')
    output=Path(out).resolve();path=Path(manifest_path).resolve()
    validate_manifest(read(path))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty training output')
    output.mkdir(parents=True,exist_ok=True)
    (output/'executed-source.py').write_bytes(Path(__file__).read_bytes())
    executed_source_hash=file_sha256(output/'executed-source.py')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    digest=file_sha256(path);manifest=read(path);rows,images=snapshot(manifest,'train')
    if any(r['trust']!='public_weak' for r in rows):
        raise ValueError('This fixed protocol trains public weak only')
    targets=torch.tensor([r['target'] for r in rows],dtype=torch.long)
    counts=Counter(r['target'] for r in rows)
    if set(counts)!={0,1}:raise ValueError('Both colors required')
    weights=torch.tensor([1/counts[r['target']] for r in rows],dtype=torch.double)
    generator=torch.Generator().manual_seed(seed)
    sampler=torch.utils.data.WeightedRandomSampler(weights,len(rows),replacement=True,generator=generator)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images,targets),sampler=sampler,batch_size=batch_size,num_workers=0)
    model=ColorCNN().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=.00005)
    metadata=dict(format=FORMAT,class_order=list(CLASSES),preprocessing_contract=PREPROCESSING_CONTRACT,
        architecture='3conv_GN_SiLU_16_32_64_global_average_linear2',initialization='seeded_random_no_identity_weights',
        manifest_sha256=digest,source_bundle_sha256=manifest['source_bundle_sha256'],epochs=epochs,seed=seed,
        train_rows=len(rows),training_colors=dict(Counter(r['color'] for r in rows)),
        training_trust='public_weak_only',assistant_training_rows=0,weak_weight=.5,
        weak_weight_note='all training labels have same weak trust; common0.5 factor cancels normalized loss',
        sampler='inverse_color_count_replacement_epochsize_trainrows',
        augmentation='per_image_brightness_and_contrast_0.9_1.1_no_hue_no_geometry',
        rejection_policy=dict(threshold=.9,margin=.2),selection='fixed_final_epoch_no_development_selection',
        calibrated=False,active_enabled=False,human_color_gold=False,independent_benchmark=False,
        limitations=['Public file families are not verified matches; unknown source may overlap heldout family.',
            'Assistant77 diagnostic labels are weak and only two newer series; no human color gold.',
            'Binary confidence abstention does not establish out-of-distribution unknown detection.',
            'Screen color does not identify a team without independent named HUD mapping.'],
        source_code_sha256=executed_source_hash,parameter_count=sum(p.numel() for p in model.parameters()))
    write(output/'run.json',metadata)
    write(output/'snapshot.json',dict(manifest_sha256=digest,rows=[{k:r[k] for k in
        ('sample_id','color','split','trust','group_id','native_sha256','standard_sha256')} for r in rows]))
    diagnostics=[]
    for epoch in range(1,epochs+1):
        began=time.monotonic();model.train();loss_sum=correct=total=0
        for pixels,target in loader:
            x=pixels.to(device).float()/255;y=target.to(device)
            shape=(len(x),1,1,1);brightness=torch.empty(shape,device=device).uniform_(.9,1.1)
            contrast=torch.empty(shape,device=device).uniform_(.9,1.1)
            mean=x.mean((2,3),keepdim=True);x=((x-mean)*contrast+mean).mul(brightness).clamp(0,1)
            optimizer.zero_grad(set_to_none=True);logits=model(x);loss=nn.functional.cross_entropy(logits,y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite color loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            loss_sum+=float(loss.detach())*len(y);correct+=int((logits.argmax(-1)==y).sum());total+=len(y)
        scheduler.step();row=dict(epoch=epoch,seconds=time.monotonic()-began,loss=loss_sum/total,
            sampled_training_label_agreement=correct/total,diagnostic_only=True)
        diagnostics.append(row);print(json.dumps(row),flush=True)
    if file_sha256(path)!=digest:raise ValueError('Training manifest changed')
    checkpoint=output/f'epoch-{epochs:03d}.pt';torch.save(dict(metadata=metadata,model_state=model.state_dict(),epoch=epochs),checkpoint)
    sha=file_sha256(checkpoint);reloaded=TeamColor(checkpoint,sha,'cpu')
    with Image.open(rows[0]['native_path']) as im:smoke=np.asarray(im)[:,:,::-1].copy()
    write(output/'epochs.json',diagnostics);write(output/'selected.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=sha,
        epoch=epochs,selection=metadata['selection'],reload_smoke=reloaded.predict_batch([smoke])[0]))
    return checkpoint


def evaluate(manifest_path,checkpoint,out,*,device='cuda'):
    path=Path(manifest_path).resolve();output=Path(out).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use an empty evaluation output')
    output.mkdir(parents=True,exist_ok=True)
    manifest=read(path);digest=file_sha256(checkpoint);model=TeamColor(checkpoint,digest,device)
    if model.metadata['manifest_sha256']!=file_sha256(path):raise ValueError('Wrong color evaluation bundle')
    torch.set_num_threads(4);sections={};predictions={}
    for split in ('train','family_diagnostic','assistant_external_diagnostic'):
        rows,images=snapshot(manifest,split);correct=accepted=accepted_correct=0;by_color=Counter();by_series={}
        with torch.inference_mode():
            for start in range(0,len(rows),128):
                probs=model.model(images[start:start+128].to(device).float()/255).softmax(-1).cpu().tolist()
                for row,p in zip(rows[start:start+128],probs):
                    pred = decide(dict(zip(CLASSES, p)), **model.metadata['rejection_policy'])
                    match = pred['candidate_color'] == row['color']
                    correct+=match;accepted+=pred['color'] is not None;accepted_correct+=match and pred['color'] is not None
                    by_color[row['color']]+=1;series=str(row.get('series_id'))
                    bucket=by_series.setdefault(series,dict(rows=0,correct=0,accepted=0,accepted_correct=0))
                    bucket['rows']+=1;bucket['correct']+=match;bucket['accepted']+=pred['color'] is not None;bucket['accepted_correct']+=match and pred['color'] is not None
                    predictions[row['sample_id']]=dict(pred,reference_color=row['color'],trust=row['trust'],split=split,group_id=row['group_id'])
        sections[split]=dict(rows=len(rows),colors=dict(by_color),top1_label_agreement=correct/max(1,len(rows)),
            correct=correct,accepted=accepted,accepted_correct=accepted_correct,abstained=len(rows)-accepted,
            accepted_label_agreement=accepted_correct/accepted if accepted else None,by_series=by_series)
    report=dict(checkpoint_sha256=digest,class_order=list(CLASSES),sections=sections,rejection_policy=model.metadata['rejection_policy'],
        selection=model.metadata['selection'],human_color_gold=False,independent_benchmark=False,
        calibrated=False,active_enabled=False,limitations=model.metadata['limitations'])
    write(output/'report.json',report);write(output/'predictions.json',predictions)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('prepare');b.add_argument('--bundle',required=True);b.add_argument('--out',required=True)
    for name in ('train','evaluate'):
        c=sub.add_parser(name);c.add_argument('--manifest',required=True);c.add_argument('--out',required=True);c.add_argument('--device',default='cuda')
        if name=='train':c.add_argument('--epochs',type=int,default=20)
        else:c.add_argument('--checkpoint',required=True)
    a=p.parse_args()
    if a.command=='prepare':result=prepare(a.bundle,a.out)['counts']
    elif a.command=='train':result=str(train(a.manifest,a.out,epochs=a.epochs,device=a.device))
    else:result=evaluate(a.manifest,a.checkpoint,a.out,device=a.device)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
