"""Native ultimate-ring pilot: zero/positive appearance, isolated from life models."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import cv2
import numpy as np
from .recognition_review import read,sha,check_source
from . import store

CLASSES=['zero_points','positive_points']
VERSION='ultimate-ring-resnet18-pilot-1'


def ring_input(image):
    """Mask the agent icon; preserve native ring pixels before letterboxing."""
    h,w=image.shape[:2]
    yy,xx=np.ogrid[:h,:w];radius=np.sqrt((xx-w//2)**2+(yy-h//2)**2)
    # Same normalized ring region for both screen sides. No frame/agent IDs.
    mask=(radius>=min(h,w)*.30)&(radius<=min(h,w)*.50)
    out=np.full_like(image,127);out[mask]=image[mask]
    return out


def prepare(batch,reference,output):
    batch,reference,output=Path(batch),Path(reference),Path(output)
    if output.exists():raise ValueError('Use a new model experiment directory')
    manifest=read(batch/'review-manifest.json');refs=read(reference)['references']
    bykey={(r['asset_id'],r['video_ms'],r['slot_index']):r for r in refs}
    samples=[];pixels={};groups={}
    # Fixed before inference: round 1 training, round 2 development; no calibration.
    for unit in manifest['samples']:
        key=(unit['asset_id'],unit['video_ms'],unit['slot_index']);ref=bykey.get(key)
        if not ref:continue
        label=ref['labels'].get('ultimate_points',{})
        if not (label.get('verified') is True and label.get('readable') is True and label.get('validity')=='applicable'):continue
        if label.get('reviewer_type')!='human' or label.get('label_source')!='human_video':raise ValueError('Human resource labels required')
        check_source(unit['map_id'],unit['split'],unit['round_num'])
        if unit['round_num'] not in (1,2):raise ValueError('Allocate additional rounds explicitly')
        role='train' if unit['round_num']==1 else 'development'
        if unit['split']=='development' and role=='train':raise ValueError('Development source cannot train')
        crop=unit['fields']['ultimate_points']['crop']
        if sha(crop['path'])!=crop['image_sha256'] or crop['image_sha256']!=label['crop_sha256']:raise ValueError('ROI drift')
        image=cv2.imread(crop['path']);masked=ring_input(image)
        digest=hashlib.sha256(masked.tobytes()).hexdigest();group=(unit['asset_id'],unit['event_block'])
        if group in groups and groups[group]!=role:raise ValueError('Round leakage')
        if digest in pixels and pixels[digest]!=role:raise ValueError('Identical input crosses roles')
        groups[group]=role;pixels[digest]=role
        samples.append(dict(unit_id=unit['unit_id'],asset_id=unit['asset_id'],video_ms=unit['video_ms'],
            slot_index=unit['slot_index'],map_id=unit['map_id'],round_num=unit['round_num'],group=list(group),
            original_split=unit['split'],role=role,label=CLASSES[int(label['value']>0)],
            points=label['value'],native_path=crop['path'],native_sha256=crop['image_sha256']))
    if {r['label'] for r in samples if r['role']=='train'}!=set(CLASSES):raise ValueError('Training requires both zero/positive examples')
    if not any(r['role']=='development' for r in samples):raise ValueError('No held-round development samples')
    output.mkdir(parents=True)
    for row in samples:
        target=output/'ring-inputs'/f'{row["unit_id"]}.png';target.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(target),ring_input(cv2.imread(row['native_path'])))
        row.update(input_path=str(target.resolve()),input_sha256=sha(target))
    store.atomic_json(output/'dataset.json',dict(version=VERSION,samples=samples,reference_sha256=sha(reference),
        batch_sha256=sha(batch/'review-manifest.json'),counts=dict(Counter(r['role']+':'+r['label'] for r in samples)),
        calibration_status='missing_no_threshold_selection_or_runtime_promotion',independent_acceptance=False))
    return dict(samples=len(samples),output=str(output.resolve()))


def tensor(image):
    import torch
    # Preserve aspect; 224-square ROI inputs contain no name, life or economy.
    h,w=image.shape[:2];scale=224/max(h,w);res=cv2.resize(image,(round(w*scale),round(h*scale)))
    canvas=np.full((224,224,3),127,np.uint8);y=(224-res.shape[0])//2;x=(224-res.shape[1])//2
    canvas[y:y+res.shape[0],x:x+res.shape[1]]=res
    value=torch.from_numpy(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255
    return (value-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


def experiment(output,epochs=80):
    import torch
    import torchvision
    output=Path(output);dataset=read(output/'dataset.json')
    if (output/'predictions.json').exists():raise ValueError('Experiment already frozen')
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    weights=Path('exports/vod_enrichment/trajectory/stage1/experiments/torch-cache/checkpoints/resnet18-f37072fd.pth')
    model=torchvision.models.resnet18(weights=None)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    for p in model.parameters():p.requires_grad=False
    # Extract pretrained features once; train only the separate resource-task head.
    model.fc=torch.nn.Identity();model.eval();rows=dataset['samples']
    images=[]
    for r in rows:
        if sha(r['input_path'])!=r['input_sha256']:raise ValueError('Derived input drift')
        images.append(tensor(cv2.imread(r['input_path'])))
    with torch.inference_mode():features=model(torch.stack(images)).clone()
    features=features.clone();head=torch.nn.Linear(512,2)
    training=[i for i,r in enumerate(rows) if r['role']=='train']
    x=features[training];y=torch.tensor([CLASSES.index(rows[i]['label']) for i in training])
    optimizer=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.01)
    # Fixed epoch budget, no selection on the held-round labels.
    history=[]
    for epoch in range(epochs):
        optimizer.zero_grad();logits=head(x);loss=torch.nn.functional.cross_entropy(logits,y)
        loss.backward();optimizer.step();history.append(float(loss.detach()))
    model.fc=head;model.eval()
    checkpoint=output/'candidate.pt';torch.save(dict(state_dict=model.state_dict(),classes=CLASSES),checkpoint)
    predictions=[]
    with torch.inference_mode():scores=head(features).softmax(1).tolist()
    for row,probs in zip(rows,scores):predictions.append(dict(unit_id=row['unit_id'],scores=dict(zip(CLASSES,probs)),
        predicted=CLASSES[int(probs[1]>probs[0])],role=row['role']))
    # Freeze scores before joining held-round labels for reporting.
    store.atomic_json(output/'predictions.json',dict(version=VERSION,samples=predictions,weights_sha256=sha(checkpoint)))
    byid={r['unit_id']:r for r in rows};metrics={}
    for role in ('train','development'):
        confusion=Counter()
        for p in predictions:
            if p['role']==role:confusion[byid[p['unit_id']]['label']+'->'+p['predicted']]+=1
        metrics[role]=dict(confusion=dict(confusion),correct=sum(v for k,v in confusion.items() if k.split('->')[0]==k.split('->')[1]),total=sum(confusion.values()))
    config=dict(version=VERSION,architecture='resnet18_frozen_encoder_separate_linear_head',classes=CLASSES,
        epochs=epochs,seed=42,pretrained_sha256=sha(weights),dataset_sha256=sha(output/'dataset.json'),
        weights_path=str(checkpoint.resolve()),weights_sha256=sha(checkpoint),training_loss=history[-1],
        calibration_status='missing',threshold=None,default_enabled=False,independent_acceptance=False,metrics=metrics,
        limitations=['Two rounds from one source; not source-independent accuracy',
            'No ready/full or unreadable class examples; zero/positive ring classification only',
            'No calibrated threshold; argmax scores are uncalibrated development candidates'])
    store.atomic_json(output/'candidate.json',config)
    return config


class UltimateZeroReader:
    """Explicit opt-in development candidate; no human references loaded at inference."""
    def __init__(self,path):
        import torch
        import torchvision
        path=Path(path);self.config=read(path)
        if sha(self.config['weights_path'])!=self.config['weights_sha256']:raise ValueError('Resource model drift')
        self.model=torchvision.models.resnet18(weights=None);self.model.fc=torch.nn.Linear(512,2)
        self.model.load_state_dict(torch.load(self.config['weights_path'],map_location='cpu',weights_only=True)['state_dict']);self.model.eval()
        self.version=VERSION+':'+self.config['weights_sha256'][:12]

    def predict(self,image):
        import torch
        with torch.inference_mode():probs=self.model(tensor(ring_input(image))[None]).softmax(1)[0].tolist()
        return dict(state=CLASSES[int(probs[1]>probs[0])],scores=dict(zip(CLASSES,probs)),
            version=self.version,accepted=False,calibrated=False)


def refine_ultimate(base,image,reader):
    """Only resolve an observed empty ring; never replace positive/full readings."""
    from copy import deepcopy
    result=deepcopy(base);visual=base.get('raw') or {}
    if base.get('points') is not None or base.get('ready') is not None:return result
    if visual.get('charges')!=0 or visual.get('is_full') is not False:return result
    prediction=reader.predict(image)
    result['zero_model']=prediction
    if prediction['state']=='zero_points':
        result.update(points=0,ready=False,reason='experimental_zero_ring_model_candidate')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare')
    for name in ('batch','reference','output'):a.add_argument('--'+name,type=Path,required=True)
    a=sub.add_parser('experiment');a.add_argument('--output',type=Path,required=True);a.add_argument('--epochs',type=int,default=80)
    args=vars(p.parse_args());command=args.pop('command');print((prepare if command=='prepare' else experiment)(**args))
