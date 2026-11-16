"""Fixed detector candidate from verified local frames and human negatives."""
from pathlib import Path
import argparse
import shutil

from . import store
from .trajectory_stage1_identity import read,digest
from .trajectory_stage1_experiments import audit_samples


def train(fold, candidate, negatives, output):
    import yaml
    fold=read(fold);initial=read(candidate);negative_rows=read(negatives)['samples']
    if audit_samples(negative_rows)['errors']:
        raise ValueError('Negative review audit failed')
    rows=[r for r in negative_rows if r['label']=='non_player' and r['confirmed_no_player'] is True]
    if not rows:
        raise ValueError('No human-confirmed negative crops')
    output=Path(output).resolve()
    if output.exists():
        raise ValueError('Candidate directory must be new')
    records=fold['train_records']
    for record in records:
        if not record['id'].startswith(('270-m1-r002-','270-m1-r017-')):
            raise ValueError('Training source/round isolation failed')
        for key in ('image','label'):
            if digest(record[key])!=record[key+'_sha256']:
                raise ValueError('Frozen positive training bytes changed')
    if digest(initial['weights'])!=initial['model_sha256']:
        raise ValueError('Initial detector drift')
    pins=[]
    for record in records:
        for key,folder,extension in (('image','images','.png'),('label','labels','.txt')):
            target=output/'dataset'/folder/'train'/(record['id']+extension)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(record[key],target)
        pins.append(dict(id=record['id'],image_sha256=record['image_sha256'],label_sha256=record['label_sha256']))
    for row in rows:
        if digest(row['image_path'])!=row['image_sha256']:
            raise ValueError('Negative crop drift')
        image=output/'dataset/images/train'/(row['sample_id']+'.png')
        shutil.copyfile(row['image_path'],image)
        (output/'dataset/labels/train'/(row['sample_id']+'.txt')).write_text('')
        pins.append(dict(id=row['sample_id'],image_sha256=row['image_sha256'],label='human_confirmed_empty'))
    data=output/'dataset/data.yaml'
    data.write_text(yaml.safe_dump(dict(path=str(output/'dataset'),train='images/train',val='images/train',names={0:'player_icon'})),encoding='utf-8')
    from .player_icon_circle_v2 import TRAIN_CONFIG
    config={k:v for k,v in TRAIN_CONFIG.items() if k!='batch_order'}
    config.update(batch=8,project=str(output/'runs'),name='candidate',exist_ok=False,data=str(data))
    store.atomic_json(output/'experiment.json',dict(initial_sha256=initial['model_sha256'],
        negative_manifest_sha256=digest(negatives),training_records=pins,config=config,
        evaluation_policy='274 development only for replacement gate; 270 R13 evaluation only'))
    from ultralytics import YOLO
    model=YOLO(initial['weights']);model.train(**config)
    weights=output/'runs/candidate/weights/last.pt'
    result=dict(version='stage1-detector-candidate-1',weights=str(weights),model_sha256=digest(weights),
                classes=['player_icon'],default_enabled=False)
    store.atomic_json(output/'candidate-model.json',result)
    return result


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fold','candidate','negatives','output'):
        p.add_argument('--'+key,type=Path,required=True)
    print(json.dumps(train(**vars(p.parse_args())),indent=2))


if __name__=='__main__':
    main()
