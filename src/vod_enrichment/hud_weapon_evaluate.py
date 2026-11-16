"""Compare frozen weapon readers at exact PTS, with explicit native ROI rebinding."""
import argparse
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
from .recognition_review import read,sha
from .hud_field_evaluation import evaluate_resources
from . import store


def compare(baseline,candidate,reference,output):
    output=Path(output)
    if output.exists():raise ValueError('Use a new evaluation directory')
    old=read(baseline);new=read(candidate);refs=read(reference)['references']
    def indexed(data):
        result={}
        for row in data['rows']:
            for slot in row['observation']['slots']:
                key=(row['observation']['asset_id'],row['observation']['video_ms'],slot['slot_index'])
                if key in result:raise ValueError('Duplicate source/PTS/slot')
                result[key]=(row,slot)
        return result
    before=indexed(old);after=indexed(new);adapted=deepcopy(refs);rebinding=[]
    for ref in adapted:
        key=(ref['asset_id'],ref['video_ms'],ref['slot_index'])
        a,s=before[key];b,t=after[key]
        if a['frame']!=b['frame']:raise ValueError('Source frame changed')
        if sha(a['frame']['path'])!=a['frame']['sha256']:raise ValueError('Source frame drift')
        for name,label in ref['labels'].items():
            old_crop=s['fields'][name]['crop'];new_crop=t['fields'][name]['crop']
            if label['crop_sha256']!=old_crop['image_sha256'] or sha(old_crop['path'])!=label['crop_sha256']:
                raise ValueError('Original human reference crop drift')
            if sha(new_crop['path'])!=new_crop['image_sha256']:raise ValueError('New crop drift')
            image=cv2.imread(b['frame']['path']);x,y,w,h=new_crop['box_px']
            if not np.array_equal(cv2.imread(new_crop['path']),image[y:y+h,x:x+w]):raise ValueError('Crop is not native source evidence')
            if old_crop['image_sha256']!=new_crop['image_sha256']:
                label['original_reference_crop_sha256']=label['crop_sha256']
                label['crop_sha256']=new_crop['image_sha256']
                label['crop_rebinding']='same_source_pts_slot_native_geometry_only_label_value_unchanged'
                rebinding.append(dict(key=list(key),field=name,original=old_crop,replacement=new_crop))
    output.mkdir(parents=True)
    report=dict(baseline=evaluate_resources([r['observation'] for r in old['rows']],refs),
        candidate=evaluate_resources([r['observation'] for r in new['rows']],adapted),
        original_reference_sha256=sha(reference),baseline_predictions_sha256=sha(baseline),
        candidate_predictions_sha256=sha(candidate),crop_rebindings=rebinding,
        purpose='assisted_feedback_not_independent_acceptance',independent_acceptance=False)
    store.atomic_json(output/'report.json',report)
    store.atomic_json(output/'aligned-references.json',dict(version='hud-field-reference-1',references=adapted,
        original_reference_sha256=sha(reference),label_values_changed=False,independent_acceptance=False))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    result=compare(**vars(p.parse_args()))
    print({k:result[k]['fields']['weapon']['all']['counts'] for k in ('baseline','candidate')})
