"""Build an optional broadcast template bank from verified training crops only."""
import argparse
from copy import deepcopy
from pathlib import Path
from .recognition_review import read,sha,check_source
from .hud_weapons import WEAPON_IDS
from . import store


def build(batch,reference,assets,output):
    output=Path(output);reference=Path(reference)
    if output.exists():raise ValueError('Use a new bank directory')
    manifest=read(Path(batch)/'review-manifest.json');refs=read(reference)['references']
    units={(s['asset_id'],s['video_ms'],s['slot_index']):s for s in manifest['samples']}
    entries=[];seen=set()
    for ref in refs:
        key=(ref['asset_id'],ref['video_ms'],ref['slot_index']);unit=units[key]
        if ref.get('split')!='train' or unit.get('split')!='train':raise ValueError('Only training sources may supply templates')
        if ref.get('map_id')!=unit['map_id'] or ref.get('event_block')!=unit['event_block']:raise ValueError('Source grouping mismatch')
        check_source(unit['map_id'],unit['split'],unit['round_num'])
        label=ref.get('labels',{}).get('weapon',{})
        if not (label.get('verified') is True and label.get('readable') is True and label.get('validity')=='applicable'
                and label.get('reviewer_type')=='human' and label.get('reviewer') and label.get('label_source')=='human_video'):
            raise ValueError('Explicit human visual weapon reference required')
        if label.get('value') not in WEAPON_IDS:raise ValueError('Unknown weapon class')
        crop=unit['fields']['weapon']['crop']
        if label.get('crop_sha256')!=crop['image_sha256'] or sha(crop['path'])!=crop['image_sha256']:raise ValueError('Verified crop drift')
        if sha(unit['frame']['path'])!=unit['frame']['sha256']:raise ValueError('Source frame drift')
        token=(label['value'],crop['image_sha256'])
        if token in seen:continue
        seen.add(token)
        entries.append(dict(weapon_id=label['value'],path=crop['path'],sha256=crop['image_sha256'],
            side='left' if ref['slot_index']<5 else 'right',split='train',map_id=unit['map_id'],round_num=unit['round_num'],
            asset_id=ref['asset_id'],video_ms=ref['video_ms'],slot_index=ref['slot_index'],event_block=ref['event_block'],
            verified=True,label_source='human_video',reviewer=label['reviewer'],
            reference_path=str(reference.resolve()),reference_sha256=sha(reference)))
    if not entries:raise ValueError('No eligible human training templates')
    bank=deepcopy(read(assets));bank.update(broadcast_templates=entries,
        base_assets_sha256=sha(assets),training_reference_sha256=sha(reference),independent_acceptance=False)
    output.mkdir(parents=True);store.atomic_json(output/'assets.json',bank)
    return dict(templates=len(entries),path=str((output/'assets.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('batch','reference','assets','output'):p.add_argument('--'+name,type=Path,required=True)
    print(build(**vars(p.parse_args())))
