"""Prediction-free HUD resource packets. Imports never score or train a reader."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import cv2
from .recognition_review import read,sha
from .hud_information import NativeEvidence,native_regions
from .hud_resource_run import FIELDS
from . import store


def check_allocation(source):
    locked=read(Path(__file__).with_name('recognition_source_splits.json'))['sources']
    if source not in locked or source['split'] not in ('calibration','independent_test'):
        raise ValueError('Exact locked blind source allocation required')
    if source.get('prediction_display_allowed') is not False:raise ValueError('Prediction exposure forbidden')


def prepare(frames,output):
    frames=Path(frames);root=Path(output)
    if root.exists():raise ValueError('Use a new blind packet root')
    receipt=read(frames);source=receipt['source'];check_allocation(source)
    if receipt.get('predictions_run') is not False:raise ValueError('Unexposed source required')
    layout=Path(__file__).with_name('hud_americas2026.json');config=read(layout)
    root.mkdir(parents=True);evidence=NativeEvidence(root/'evidence');units=[]
    for frame in receipt['frames']:
        if sha(frame['path'])!=frame['sha256']:raise ValueError('Source frame drift')
        image=cv2.imread(frame['path'])
        if image is None or image.shape!=(1080,1920,3):raise ValueError('Native frame required')
        for index in range(10):
            crops=evidence.capture(image,native_regions(config,'active',index,image.shape),frame['video_ms'],source['video_id'])
            fields={n:dict(value=None,crop=crops.get(n.split('_visible')[0].split('_resource')[0].split('_display')[0]
                if n.startswith('ability') else 'ultimate' if n.startswith('ultimate') else n),
                unknown_reason='blind_no_prediction') for n in FIELDS}
            units.append(dict(unit_id=f'blind-{len(units)+1:03}',asset_id=source['video_id'],video_ms=frame['video_ms'],
                slot_index=index,map_id=f'video:{source["video_id"]}:m{frame["map_number"]}',
                round_num=frame['round_hint'],event_block=f'video:{source["video_id"]}:m{frame["map_number"]}:hint-r{frame["round_hint"]}',
                split=source['split'],map_name_hint=frame['map_name_hint'],frame=frame,card=crops['card'],fields=fields,
                files={c['path']:c['image_sha256'] for c in crops.values()},prediction_seen=False,annotation_mode='blind',
                context_labels=dict(round_num=None,phase=None,verified=False),
                labels={n:dict(readable=None,value=None,verified=False,validity='uncertain') for n in FIELDS},
                reviewer=None,review_status='pending'))
    template=Path(__file__).with_name('hud_resource_review.html').read_text(encoding='utf-8-sig')
    template=template.replace('看图核对 HUD','HUD 资源盲标').replace('对照左边图片核对右边的值：正确就直接确认，错误就改数字。看不清或没显示，点对应按钮。',
        '本页无模型预测。请按原图填写；先核对整屏回合数。死亡、转场、购买阶段先整张跳过，本批仅核验回合内存活布局。')
    template=template.replace("key='hud-resource:'+original.run_receipt_sha256", "key='hud-resource-blind:'+original.run_receipt_sha256+':'+original.samples[0].unit_id")
    template=template.replace('第 ${s.round_num} 回合 · 视频','采样提示第 ${s.round_num} 回合（请核对整屏） · 视频')
    template=template.replace('预填值仍需你看图确认。','没有预填预测，请按图填写。')
    template=template.replace('<h1 id="title"></h1>', '<h1 id="title"></h1><div class="panel">整屏确认：回合 <input id="blind-round" type="number" min="1" max="99"> <label><input id="blind-active" type="checkbox"> 当前为回合内存活卡片，裁剪对应字段</label></div>')
    template=template.replace('function show(){const s=sample();','function show(){const s=sample();$("blind-round").value=s.context_labels.round_num||"";$("blind-active").checked=s.context_labels.verified===true;')
    template=template.replace('function confirm(){const s=sample(),changes=[];', '''function confirm(){const s=sample(),changes=[];
const round=Number($('blind-round').value);if(!Number.isInteger(round)||round<1||round>99||!$('blind-active').checked){$('message').textContent='请先查看完整比赛画面，确认回合数与存活布局；死亡、购买阶段或转场请整张跳过。';return;}
for(const t of data.samples)if(t.asset_id===s.asset_id&&t.video_ms===s.video_ms)t.context_labels={round_num:round,phase:'active',verified:true};''')
    packets=[]
    for start in range(0,len(units),30):
        directory=root/f'batch-{start//30+1:03}';directory.mkdir()
        manifest=dict(version='hud-resource-review-1',blind=True,source=source,samples=units[start:start+30],
            run_receipt=str(frames.resolve()),run_receipt_sha256=sha(frames),layout_sha256=sha(layout),
            independent_acceptance=False,scope='active_layout_only_human_context_confirmation_required')
        store.atomic_json(directory/'review-manifest.json',manifest)
        (directory/'review.html').write_text(template.replace('/*MANIFEST*/',json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
        packets.append(dict(path=str((directory/'review.html').resolve()),cards=len(manifest['samples'])))
    store.atomic_json(root/'packets.json',dict(packets=packets,source=source,predictions_run=False,cards=len(units)))
    return dict(cards=len(units),packets=len(packets))


def import_reviews(batch,reviewed,output):
    batch=Path(batch);output=Path(output);original=read(batch/'review-manifest.json');incoming=read(reviewed)
    if output.exists():raise ValueError('Use a new import directory')
    blind=original.get('blind') is True
    if blind:check_allocation(original['source'])
    else:
        from .hud_resource_assisted import check_source
        check_source(original['source'])
        if original.get('annotation_mode')!='assisted':raise ValueError('Unknown review mode')
    if {k:v for k,v in original.items() if k!='samples'}!={k:v for k,v in incoming.items() if k!='samples'}:
        raise ValueError('Protected blind metadata changed')
    if sha(original['run_receipt'])!=original['run_receipt_sha256']:raise ValueError('Receipt drift')
    before={s['unit_id']:s for s in original['samples']};rows=incoming['samples'];refs=[]
    if len(rows)!=len(before) or {s['unit_id'] for s in rows}!=set(before):raise ValueError('Inventory mismatch')
    for s in rows:
        old=before[s['unit_id']];editable={'labels','reviewer','review_status','context_labels'}
        if {k:v for k,v in old.items() if k not in editable}!={k:v for k,v in s.items() if k not in editable}:raise ValueError('Protected source changed')
        for path,digest in old['files'].items():
            if sha(path)!=digest:raise ValueError('Evidence drift')
        if sha(s['frame']['path'])!=s['frame']['sha256']:raise ValueError('Frame drift')
        if set(s['labels'])!=set(old['labels']):raise ValueError('Field inventory changed')
        labels={}
        for name,label in s['labels'].items():
            if label.get('verified') is not True:continue
            context=s['context_labels']
            if s['review_status']!='confirmed' or not s['reviewer']:raise ValueError('Human confirmation required')
            if blind and (context.get('verified') is not True or context.get('phase')!='active'
                or type(context.get('round_num')) is not int or not 1<=context['round_num']<=99):raise ValueError('Human context confirmation required')
            if type(label.get('readable')) is not bool:raise ValueError('Readability required')
            value=label.get('value');maximum={'health':100,'armor':50,'credits':9000,'ultimate_points':20,'ultimate_required':20}.get(name)
            if name.endswith('visible_marks'):maximum=20
            if label['readable']:
                if maximum is not None and (type(value) is not int or not 0<=value<=maximum):raise ValueError('Invalid numeric label')
                if name=='ultimate_ready' and type(value) is not bool:raise ValueError('Ready requires bool')
                if name=='weapon':
                    from .hud_weapons import WEAPON_IDS
                    if type(value) is not str or value not in WEAPON_IDS:raise ValueError('Invalid weapon label')
                if name.endswith('_resource'):raise ValueError('Semantic skills require a separately verified configuration')
                if name.endswith('display_state') and value not in ('available','exhausted','cooldown_display','active_display'):raise ValueError('Invalid display state')
            elif value is not None:raise ValueError('Unreadable value must be null')
            if label.get('validity') not in ('applicable','not_displayed','stale_or_transition','uncertain'):raise ValueError('Invalid applicability')
            labels[name]=dict(deepcopy(label),reviewer=s['reviewer'],reviewer_type='human',label_source='human_video',
                crop_sha256=old['fields'][name]['crop']['image_sha256'],prediction_seen=not blind,annotation_mode='blind' if blind else 'assisted')
        if labels:refs.append(dict(asset_id=s['asset_id'],video_ms=s['video_ms'],slot_index=s['slot_index'],
            split=s['split'],event_block=f'{s["map_id"]}:r{s["context_labels"]["round_num"]}' if s['context_labels'].get('verified') is True else None,
            round_hint=s['round_num'],map_id=s['map_id'],labels=labels))
    if not refs:raise ValueError('No human-confirmed labels')
    output.mkdir(parents=True)
    store.atomic_json(output/'field-references.json',dict(version='hud-field-reference-1',references=refs,
        split=original['source']['split'],prediction_seen=not blind,annotation_mode='blind' if blind else 'assisted',
        scoring_status='awaiting_explicit_evaluation',independent_acceptance=False))
    (output/'human-reviews.json').write_bytes(Path(reviewed).read_bytes())
    return dict(cards=len(refs),scored=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='command',required=True)
    a=subs.add_parser('prepare');a.add_argument('--frames',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=subs.add_parser('import-reviews')
    for name in ('batch','reviewed','output'):a.add_argument('--'+name,type=Path,required=True)
    args=vars(p.parse_args());cmd=args.pop('command');print((prepare if cmd=='prepare' else import_reviews)(**args))
