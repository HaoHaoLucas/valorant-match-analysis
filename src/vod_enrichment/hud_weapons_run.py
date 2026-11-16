"""Add weapon candidates to frozen assisted HUD outputs without changing resources."""
import argparse
import json
from pathlib import Path
from collections import Counter
import cv2
from .recognition_review import read,sha
from .hud_weapons import WeaponReader,CONFIG
from .hud_information import HudInformation,native_regions
from . import store


def run(predictions,assets,output):
    output=Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    data=read(predictions);layout=Path(__file__).with_name('hud_americas2026.json')
    output.mkdir(parents=True);reader=WeaponReader(assets,sha(layout));units=[]
    for row in data['rows']:
        frame=row['frame']
        if sha(frame['path'])!=frame['sha256']:raise ValueError('Frame drift')
        image=cv2.imread(frame['path']);raw=row['raw'];before=row['observation']
        adapter=HudInformation(layout,[],output/'evidence',asset_id=data['source']['video_id'],round_uid=before['round_uid'])
        for i,slot in enumerate(raw['slots']):
            x,y,w,h=native_regions(adapter.config,raw['layout'],i,image.shape).get('weapon_icon',(0,0,0,0))
            slot['weapon']=reader.read(image[y:y+h,x:x+w],side='left' if i<5 else 'right',phase=raw['layout'],
                card_visible=slot.get('card_status') in ('active_bar_candidate','preround_candidate'),match_date=data['source']['date'])
        after=adapter.observe(image,raw)
        for a,b in zip(before['slots'],after['slots']):
            if any(f['value']!=b['fields'][name]['value'] for name,f in a['fields'].items()
                if name not in ('weapon','weapon_display_state')):raise ValueError('Unrelated HUD values changed')
        row['observation']=after
        for slot in after['slots']:
            if not slot['card']:continue
            units.append(dict(unit_id=f'weapon-{len(units)+1:03}',asset_id=after['asset_id'],video_ms=after['video_ms'],
                slot_index=slot['slot_index'],round_num=frame['round_hint'],map_id=f'video:{after["asset_id"]}:m{frame["map_number"]}',
                split=data['source']['split'],event_block=None,frame=frame,card=slot['card'],fields={'weapon':slot['fields']['weapon']},
                files={c['path']:c['image_sha256'] for c in slot['crops'].values()},prediction_seen=True,annotation_mode='assisted',
                context_labels=dict(round_num=None,phase=None,verified=False),
                labels={'weapon':dict(readable=None,value=None,verified=False,validity='uncertain')},reviewer=None,review_status='pending'))
    data.update(weapon_assets_sha256=sha(assets),weapon_classes_sha256=sha(CONFIG),source_predictions_sha256=sha(predictions))
    store.atomic_json(output/'predictions.json',data)
    classes=read(CONFIG)['classes'];template=Path(__file__).with_name('hud_resource_review.html').read_text(encoding='utf-8-sig')
    template=template.replace("key='hud-resource:'+original.run_receipt_sha256", "key='hud-weapon:'+original.run_receipt_sha256+':'+original.samples[0].unit_id")
    template=template.replace('看图核对 HUD','HUD 枪械核验').replace('数字与技能亮点','显示枪械')
    template=template.replace("activeField='health'","activeField='weapon'")
    template=template.replace('正确就直接确认，错误就改数字。','选项正确就直接确认，错误就改枪械。')
    template=template.replace('护甲位空白就是 0；其他字段看不清可以跳过。预填值仍需你看图确认。','枪械类别已固定。核对侧栏图标，死亡或布局变化整张跳过；Chamber 的枪归技能。')
    template=template.replace('</style>','.panel:has(#ultimate){display:none}</style>')
    packets=[]
    for start in range(0,len(units),30):
        batch=output/f'batch-{start//30+1:03}';batch.mkdir()
        manifest=dict(version='hud-resource-review-1',blind=False,source=data['source'],annotation_mode='assisted',prediction_seen=True,
            samples=units[start:start+30],weapon_classes=classes,run_receipt=str((output/'predictions.json').resolve()),
            run_receipt_sha256=sha(output/'predictions.json'),independent_acceptance=False)
        store.atomic_json(batch/'review-manifest.json',manifest)
        (batch/'review.html').write_text(template.replace('/*MANIFEST*/',json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
        packets.append(dict(path=str((batch/'review.html').resolve()),cards=len(manifest['samples'])))
    all_slots=[s for row in data['rows'] for s in row['observation']['slots']]
    counts=Counter(s['fields']['weapon']['value'] or 'unknown' for s in all_slots)
    store.atomic_json(output/'report.json',dict(slots=len(all_slots),review_cards=len(units),candidate_counts=dict(counts),classes=classes,packets=packets,
        unrelated_fields_changed=False,human_weapon_references=0,independent_acceptance=False,
        threshold_status='uncalibrated_fixed_development_heuristic'))
    return dict(slots=len(all_slots),review_cards=len(units),candidate_counts=dict(counts),packets=len(packets))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','assets','output'):p.add_argument('--'+name,type=Path,required=True)
    print(run(**vars(p.parse_args())))
