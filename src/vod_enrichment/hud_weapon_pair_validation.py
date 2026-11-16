"""Shadow-test gray verification on labeled new-source crops; never changes policy."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
from .recognition_review import read,sha
from .hud_weapons import WeaponReader,local_gray_score,segment_weapon,POLICY
from . import store


def run(predictions,reference,assets,output):
    output=Path(output)
    if output.exists():raise ValueError('Use a new validation directory')
    data=read(predictions);refs=read(reference)['references']
    layout=Path(__file__).with_name('hud_americas2026.json');reader=WeaponReader(assets,sha(layout))
    training_assets={e['asset_id'] for e in read(assets).get('broadcast_templates',[])}
    if training_assets & {r['asset_id'] for r in refs}:raise ValueError('Validation source overlaps training templates')
    lookup={(r['observation']['asset_id'],r['observation']['video_ms'],s['slot_index']):(r,s)
        for r in data['rows'] for s in r['observation']['slots']}
    rows=[];counts=Counter();classes=defaultdict(Counter)
    for ref in refs:
        if ref.get('split') not in ('calibration','independent_test'):raise ValueError('Held-out source required')
        label=ref['labels'].get('weapon',{})
        if not (label.get('verified') is True and label.get('readable') is True and label.get('validity')=='applicable'
                and label.get('reviewer_type')=='human' and label.get('reviewer') and label.get('label_source')=='human_video'):
            raise ValueError('Readable applicable human weapon reference required')
        row,slot=lookup[(ref['asset_id'],ref['video_ms'],ref['slot_index'])];crop=slot['fields']['weapon']['crop']
        if sha(crop['path'])!=label['crop_sha256']:raise ValueError('Reference crop drift')
        image=cv2.imread(crop['path']);side='left' if ref['slot_index']<5 else 'right'
        actual=reader.read(image,side=side,phase='active',card_visible=True,match_date=data['source']['date'])
        counts['production_verifier_calls']+=bool(actual.get('pair_verifier'))
        counts['production_correct']+=actual['value']==label['value']
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        mask,_=segment_weapon(((gray>POLICY['query_gray_threshold'])&((image.max(2).astype(int)-image.min(2).astype(int))<60)).astype(np.uint8))
        if mask is None:raise ValueError('Human-readable icon lacks model mask; report before skipping')
        if side=='left':mask=cv2.flip(mask,1);gray=cv2.flip(gray,1)
        yy,xx=np.where(mask);query=gray[yy.min():yy.max()+1,xx.min():xx.max()+1]
        ranking=[]
        for name in ('classic','bandit','sheriff','ghost','frenzy','shorty'):
            result=local_gray_score(query,reader.alpha_templates[name])
            if result:result=dict(result,template_source='official_icon')
            for template in reader.broadcast_templates:
                if template['weapon_id']!=name:continue
                candidate=local_gray_score(query,template['gray'])
                if candidate and (result is None or candidate['score']>result['score']):
                    result=dict(candidate,template_source='human_training_crop')
            if result:ranking.append(dict(weapon_id=name,**result))
        ranking.sort(key=lambda r:r['score'],reverse=True)
        value=None
        if len(ranking)>=2 and ranking[0]['score']>=POLICY['minimum_score'] and ranking[0]['score']-ranking[1]['score']>=POLICY['minimum_margin']:
            value=ranking[0]['weapon_id']
        expected=label['value'];pair=expected in ('classic','bandit')
        counts['references']+=1;counts['pair_references' if pair else 'distractor_references']+=1
        counts['shadow_outputs']+=value is not None;counts['shadow_correct']+=value==expected
        counts['shadow_errors']+=value is not None and value!=expected
        counts['distractor_as_pair']+=not pair and value in ('classic','bandit')
        c=classes[expected];c['references']+=1;c['outputs']+=value is not None;c['correct']+=value==expected
        guards=dict(dead=reader.read(image,side=side,phase='active',card_visible=False)['value'] is None,
            unsupported=reader.read(image,side=side,phase='unverified',card_visible=True)['value'] is None,
            blank=reader.read(np.zeros_like(image),side=side,phase='active',card_visible=True)['value'] is None)
        rows.append(dict(asset_id=ref['asset_id'],video_ms=ref['video_ms'],slot_index=ref['slot_index'],expected=expected,
            production_value=actual['value'],production_verifier_called=bool(actual.get('pair_verifier')),
            shadow_value=value,ranking=ranking,crop=crop,guards=guards))
    output.mkdir(parents=True)
    report=dict(mode='unconditional_shadow_gray_branch_production_gates_preserved',counts=dict(counts),
        per_class={k:dict(v) for k,v in classes.items()},rows=rows,all_guard_checks_passed=all(all(r['guards'].values()) for r in rows),
        source_assets_disjoint_from_training=True,parameters_changed=False,policy_sha256=sha(Path(__file__).with_name('hud_weapon_reader_policy.json')),
        assets_sha256=sha(assets),reference_sha256=sha(reference),independent_acceptance=False,
        limitations=['Shadow branch evaluation bypasses production trigger only for diagnostics',
            'No real unreadable references; blank/dead/unsupported checks are guard tests, not measured visual accuracy',
            'Same calibration series previously used; new crops, not an untouched independent test'])
    store.atomic_json(output/'report.json',report)
    return dict(counts=dict(counts),guards=report['all_guard_checks_passed'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('predictions','reference','assets','output'):p.add_argument('--'+n,type=Path,required=True)
    print(run(**vars(p.parse_args())))
