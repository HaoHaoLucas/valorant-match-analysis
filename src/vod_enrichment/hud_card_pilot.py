"""First dedicated card-appearance model; small grouped development pilot only."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import os

from .recognition_review import read,sha,check_source
from . import store

CLASSES=['alive_visible','dead_visible']


def validate_partition(rows):
    groups={};pixels={}
    for row in rows:
        check_source(row['map_id'],row['original_split'],row['round_num'])
        if row['label'] not in CLASSES:raise ValueError('Binary pilot does not support unreadable cards')
        if row['role'] not in ('train','validation','development'):raise ValueError('Unsupported pilot role')
        if row['original_split']=='development' and row['role']!='development':raise ValueError('Development leakage')
        for table,key in ((groups,row['group']),(pixels,row['native_sha256'])):
            if key in table and table[key]!=row['role']:raise ValueError('Event or image crosses roles')
            table[key]=row['role']
    for role in ('train','validation'):
        if {r['label'] for r in rows if r['role']==role}!=set(CLASSES):raise ValueError('Training/validation must contain both appearance classes')


def prepare(root,output):
    import cv2
    from .hud_information import native_regions
    from .recognition_crops import hud_card
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new pilot directory')
    current=read(root/'CURRENT.json');layout=Path(__file__).with_name('hud_americas2026.json');cfg=read(layout)
    output.mkdir(parents=True);rows=[];seen={}
    # Partition fixed by entire map/round before any model scores exist.
    validation_rounds={5,15,27}
    for batch,folder in current['authoritative_imports'].items():
        for r in read(root/folder/'human-manifest.json')['samples']:
            if r['task']!='hud_life':continue
            if r.get('verified') is not True or r.get('reviewer_type')!='human':raise ValueError('Explicit human card labels required')
            check_source(r['map_id'],r['split'],r['round_num'])
            if r['card_state'] not in CLASSES:continue
            if r['map_id'] not in ('270-m1','270-m2'):raise ValueError('Allocate new pilot sources explicitly before training')
            frame=next(f for f in r['timeline'] if f['video_ms']==r['annotation_video_ms'])
            path=root/batch/frame['context_path']
            if sha(path)!=r['files'][frame['context_path']]:raise ValueError('Human evidence drift')
            image=cv2.imread(str(path));side,n=r['slot_id'].split('-');slot=int(n)-1+(5 if side=='right' else 0)
            boxes=native_regions(cfg,'active',slot,image.shape);x,y,w,h=boxes['card'];nx,ny,nw,nh=boxes['player_name']
            native=image[y:y+h,x:x+w];rgb,transform=hud_card(native,[nx-x,ny-y,nw,nh])
            group=f'{r["map_id"]}:r{r["round_num"]}'
            role='development' if r['map_id']=='270-m2' else 'validation' if r['round_num'] in validation_rounds else 'train'
            pixel=hashlib.sha256(native.tobytes()).hexdigest()
            if pixel in seen and seen[pixel]!=role:raise ValueError('Identical cards cross experiment partitions')
            seen[pixel]=role
            native_path=output/'native'/f'{r["sample_id"]}.png';native_path.parent.mkdir(exist_ok=True);cv2.imwrite(str(native_path),native)
            processed=output/'masked'/f'{r["sample_id"]}.png';processed.parent.mkdir(exist_ok=True);cv2.imwrite(str(processed),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            rows.append(dict(sample_id=r['sample_id'],map_id=r['map_id'],round_num=r['round_num'],group=group,
                role=role,original_split=r['split'],label=r['card_state'],life_state=r['life_state'],
                annotation_video_ms=r['annotation_video_ms'],slot_index=slot,asset_id=r['asset_id'],
                native_path=str(native_path.resolve()),native_sha256=sha(native_path),
                input_path=str(processed.resolve()),input_sha256=sha(processed),transform=transform,
                source_reference_sha256=sha(root/folder/'human-manifest.json'),prediction_seen=r['prediction_seen']))
    validate_partition(rows)
    manifest=dict(version='hud-card-pilot-1',samples=rows,classes=CLASSES,
        counts={role:dict(Counter(r['label'] for r in rows if r['role']==role)) for role in ('train','validation','development')},
        missing_class='unreadable_or_transition',label_scope='Only human card-state annotation frames; no adjacent-frame label propagation',
        role_scope='Internal experiment roles within existing train-source series; no independent test',
        layout_sha256=sha(layout),independent_acceptance=False,third_class_supported=False)
    store.atomic_json(output/'dataset.json',manifest);return manifest['counts']


def train(output,mode,epochs=30,seed=42):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import random
    import cv2
    import numpy as np
    import torch
    import torchvision
    output=Path(output);dataset=read(output/'dataset.json');run=output/mode
    if run.exists():raise ValueError('Model run already exists')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    weights=output.parents[3]/'experiments/torch-cache/checkpoints/resnet18-f37072fd.pth'
    if not weights.is_file():
        weights=Path('exports/vod_enrichment/trajectory/stage1/experiments/torch-cache/checkpoints/resnet18-f37072fd.pth')
    if not weights.is_file():raise ValueError('Local pretrained ResNet-18 required; no silent download')
    model=torchvision.models.resnet18(weights=None);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    for p in model.parameters():p.requires_grad=False
    model.fc=torch.nn.Linear(model.fc.in_features,2)
    device='cuda:0' if torch.cuda.is_available() else 'cpu';model.to(device)
    tensors={}
    for role in ('train','validation'):
        rows=[r for r in dataset['samples'] if r['role']==role];images=[]
        for r in rows:
            if sha(r['input_path'])!=r['input_sha256']:raise ValueError('Card input drift')
            rgb=cv2.cvtColor(cv2.imread(r['input_path']),cv2.COLOR_BGR2RGB)
            x=torch.from_numpy(rgb).permute(2,0,1).float()/255
            x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            images.append(x)
        tensors[role]=(torch.stack(images).to(device),torch.tensor([CLASSES.index(r['label']) for r in rows],device=device))
    optimizer=torch.optim.AdamW(model.fc.parameters(),lr=5e-4,weight_decay=1e-4)
    best=None;best_loss=float('inf');history=[]
    for epoch in range(epochs):
        if mode=='partial' and epoch==5:
            for layer in (model.layer3,model.layer4):
                for p in layer.parameters():p.requires_grad=True
            optimizer=torch.optim.AdamW([dict(params=model.fc.parameters(),lr=5e-4),
                dict(params=list(model.layer3.parameters())+list(model.layer4.parameters()),lr=5e-5)],weight_decay=1e-4)
        model.eval()  # Frozen BN statistics; no architecture-specific augmentation.
        x,y=tensors['train'];permutation=torch.randperm(len(y),device=device);total=0
        for indices in permutation.split(32):
            optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(model(x[indices]),y[indices]);loss.backward();optimizer.step();total+=float(loss.detach())*len(indices)
        with torch.inference_mode():
            vx,vy=tensors['validation'];logits=model(vx);val=float(torch.nn.functional.cross_entropy(logits,vy));correct=int((logits.argmax(1)==vy).sum())
        history.append(dict(epoch=epoch+1,training_loss=total/len(y),validation_loss=val,validation_correct=correct))
        if val<best_loss:
            best_loss=val;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=epoch+1
    run.mkdir();torch.save(dict(state_dict=best,classes=CLASSES),run/'best.pt')
    config=dict(architecture='resnet18',mode=mode,seed=seed,epochs=epochs,best_epoch=best_epoch,
        initialization_sha256=sha(weights),dataset_sha256=sha(output/'dataset.json'),weights_sha256=sha(run/'best.pt'),
        preprocessing='Native card -> name mask -> aspect-preserving 224 RGB letterbox -> ImageNet normalization; no center crop',
        device=device,torch=torch.__version__,torchvision=torchvision.__version__,history=history,
        third_class_supported=False,calibrated=False,default_enabled=False)
    store.atomic_json(run/'candidate.json',config);return {k:v for k,v in config.items() if k!='history'}


def evaluate(root,output):
    import cv2
    import torch
    import torchvision
    root,output=Path(root),Path(output);dataset=read(output/'dataset.json');predictions=[]
    torch.set_num_threads(4)
    for mode in ('frozen','partial'):
        run=output/mode;config=read(run/'candidate.json')
        if sha(output/'dataset.json')!=config['dataset_sha256']:raise ValueError('Dataset drift')
        if sha(run/'best.pt')!=config['weights_sha256']:raise ValueError('Model drift')
        payload=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        model=torchvision.models.resnet18(weights=None);model.fc=torch.nn.Linear(model.fc.in_features,2);model.load_state_dict(payload['state_dict']);model.eval()
        for r in dataset['samples']:
            if r['role']=='train':continue
            if sha(r['input_path'])!=r['input_sha256']:raise ValueError('Card input drift')
            rgb=cv2.cvtColor(cv2.imread(r['input_path']),cv2.COLOR_BGR2RGB)
            x=torch.from_numpy(rgb).permute(2,0,1).float()/255
            x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            with torch.inference_mode():probs=model(x[None]).softmax(1)[0].tolist()
            predictions.append(dict(mode=mode,sample_id=r['sample_id'],scores=dict(zip(CLASSES,probs)),
                predicted=CLASSES[max(range(2),key=lambda i:probs[i])]))
    store.atomic_json(output/'predictions.json',dict(samples=predictions,models={m:sha(output/m/'candidate.json') for m in ('frozen','partial')},dataset_sha256=sha(output/'dataset.json')))
    # The held-out role labels join only after predictions are fixed.
    frozen={}
    for receipt in read(root/'fullscreen-001/predictions.json')['clips']:
        if sha(receipt['path'])!=receipt['sha256']:raise ValueError('Frozen reader evidence drift')
        clip=read(receipt['path']);frozen[clip['clip_id']]=clip
    results={};findings=[];byid={r['sample_id']:r for r in dataset['samples']}
    for mode in ('proxy','hp_bar_rules','frozen','partial'):
        for role in ('validation','development'):
            confusion=Counter()
            for r in dataset['samples']:
                if r['role']!=role:continue
                raw=next(o for o in frozen[r['sample_id']]['observations'] if o['video_ms']==r['annotation_video_ms'])['slots'][r['slot_index']]['raw']
                if mode=='proxy':prediction='dead_visible' if raw.get('death_card') else 'unknown'
                elif mode=='hp_bar_rules':
                    hp=raw.get('health',{}).get('value');bar=raw.get('health_bar_evidence',{}).get('active_candidate')
                    prediction='alive_visible' if hp is not None and hp>0 and bar is True else 'dead_visible' if raw.get('death_card') and hp in (None,0) and bar is False else 'unknown'
                else:prediction=next(p['predicted'] for p in predictions if p['mode']==mode and p['sample_id']==r['sample_id'])
                confusion[r['label']+'->'+prediction]+=1
                findings.append(dict(mode=mode,role=role,sample_id=r['sample_id'],expected=r['label'],predicted=prediction))
            tp=confusion['dead_visible->dead_visible'];fp=confusion['alive_visible->dead_visible'];total_dead=sum(v for k,v in confusion.items() if k.startswith('dead_visible->'))
            results[mode+':'+role]=dict(confusion=dict(confusion),death_precision=tp/(tp+fp) if tp+fp else None,death_recall=tp/total_dead if total_dead else None)
    report=dict(purpose='first_binary_card_model_development_pilot',results=results,findings=findings,
        predictions_sha256=sha(output/'predictions.json'),counts=dataset['counts'],independent_acceptance=False,
        limitations=['34 human annotation frames only; no adjacent-frame or boundary-label propagation',
            'Unreadable/transition class has no verified training examples; binary pilot cannot reject this class',
            'Same broadcast series; grouped validation and map development are not independent testing',
            'Single seed; no probability calibration or production adoption',
            'Low-HP numeric labels do not become card-appearance labels; full-clip event metrics unassessed'])
    store.atomic_json(output/'report.json',report);return report['results']


def health_probe(root,output):
    """False-death probe from explicit current-positive HP labels, not card labels."""
    import cv2
    import torch
    import torchvision
    from .hud_information import native_regions
    from .recognition_crops import hud_card
    root,output=Path(root),Path(output);torch.set_num_threads(4)
    cfg=read(Path(__file__).with_name('hud_americas2026.json'))
    refs=read(root/'health-import-001/field-references.json')['references']
    units=read(root/'health-review-001/review-manifest.json')['samples']
    groups={r['group']:r['role'] for r in read(output/'dataset.json')['samples']}
    tensors=[];meta=[]
    for r in refs:
        label=r['labels']['health']
        if not(label.get('verified') is True and label.get('human_checked') is True and
               label.get('readable') is True and label.get('validity')=='applicable' and
               type(label.get('value')) is int and label['value']>0):continue
        check_source(r['map_id'],r['split'],int(r['event_block'].split(':r')[1]))
        unit=next(u for u in units if u['source_sample_id']==r['sample_id'] and u['slot_index']==r['slot_index'] and u['video_ms']==r['video_ms'])
        if sha(root/'health-review-001'/unit['health_path'])!=label['crop_sha256']:raise ValueError('Health reference crop drift')
        if sha(unit['source_frame_path'])!=unit['source_frame_sha256']:raise ValueError('Health frame drift')
        image=cv2.imread(unit['source_frame_path']);boxes=native_regions(cfg,'active',r['slot_index'],image.shape)
        x,y,w,h=boxes['card'];nx,ny,nw,nh=boxes['player_name']
        rgb,_=hud_card(image[y:y+h,x:x+w],[nx-x,ny-y,nw,nh])
        target=output/'health-probe'/f'{unit["unit_id"]}.png';target.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(target),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        x=torch.from_numpy(rgb).permute(2,0,1).float()/255
        tensors.append((x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None])
        meta.append(dict(sample_id=r['sample_id'],video_ms=r['video_ms'],slot_index=r['slot_index'],
            group=r['event_block'],role=groups.get(r['event_block'],'development'),health=label['value'],
            input_sha256=sha(target),input_path=str(target.resolve())))
    predictions=[]
    for mode in ('frozen','partial'):
        candidate=read(output/mode/'candidate.json')
        if sha(output/mode/'best.pt')!=candidate['weights_sha256']:raise ValueError('Model drift')
        model=torchvision.models.resnet18(weights=None);model.fc=torch.nn.Linear(model.fc.in_features,2)
        model.load_state_dict(torch.load(output/mode/'best.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
        with torch.inference_mode():scores=model(torch.stack(tensors)).softmax(1).tolist()
        for r,p in zip(meta,scores):predictions.append(dict(**r,mode=mode,scores=dict(zip(CLASSES,p)),predicted=CLASSES[max(range(2),key=lambda i:p[i])]))
    results={}
    for mode in ('frozen','partial'):
        for subset in ('all','low_hp','outside_training_groups'):
            rows=[r for r in predictions if r['mode']==mode and (subset!='low_hp' or r['health']<=10) and (subset!='outside_training_groups' or r['role']!='train')]
            results[f'{mode}:{subset}']=dict(total=len(rows),false_dead=sum(r['predicted']=='dead_visible' for r in rows))
    report=dict(results=results,predictions=predictions,health_reference_sha256=sha(root/'health-import-001/field-references.json'),
        scope='Current positive HP regression only; not card-label accuracy, death recall, or independent acceptance',
        training_group_overlap_reported=True,default_enabled=False)
    store.atomic_json(output/'health-probe.json',report);return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','train','evaluate','health-probe'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['frozen','partial']);p.add_argument('--epochs',type=int,default=30)
    a=p.parse_args()
    print(prepare(a.root,a.output) if a.command=='prepare' else train(a.output,a.mode,a.epochs) if a.command=='train' else health_probe(a.root,a.output) if a.command=='health-probe' else evaluate(a.root,a.output))
