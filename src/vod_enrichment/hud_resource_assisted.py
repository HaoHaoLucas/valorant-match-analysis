"""Authorized assisted resource review, retaining source splits and human drafts."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import cv2
from .recognition_review import read,sha
from . import store


def check_source(source):
    data=read(Path(__file__).with_name('recognition_source_splits.json'))
    override=data.get('hud_resource_review_override',{})
    if (source not in data['sources'] or override.get('prediction_display_allowed') is not True
            or source['source_uid'] not in override.get('source_uids',[])):
        raise ValueError('Assisted HUD source authorization missing')


def predict(frames,output):
    from .hud_full_reader import FullReader
    from .hud_information import HudInformation
    from .valoscribe_backend import DEFAULT_CACHE,lock_data
    output=Path(output);receipt=read(frames);check_source(receipt['source'])
    if output.exists():raise ValueError('Use a new prediction directory')
    output.mkdir(parents=True);layout=Path(__file__).with_name('hud_americas2026.json')
    reader=FullReader(DEFAULT_CACHE/lock_data()['commit'],layout,[],ocr=True,armor_glyphs=True)
    rows=[]
    for frame in receipt['frames']:
        if sha(frame['path'])!=frame['sha256']:raise ValueError('Frame drift')
        image=cv2.imread(frame['path']);raw=reader.read(image,frame['video_ms'],force_ocr=True)
        adapter=HudInformation(layout,[],output/'evidence',asset_id=receipt['source']['video_id'],
            round_uid=f'm{frame["map_number"]}:hint-r{frame["round_hint"]}')
        rows.append(dict(frame=frame,raw=raw,observation=adapter.observe(image,raw)))
        store.atomic_json(output/'partial.json',dict(source=receipt['source'],rows=rows))
        print(Path(frame['path']).name,'predicted',flush=True)
    store.atomic_json(output/'predictions.json',dict(source=receipt['source'],rows=rows,
        frames_receipt_sha256=sha(frames),prediction_seen=True,annotation_mode='assisted',independent_acceptance=False))
    return dict(frames=len(rows))


def refine(predictions,model,output):
    import torch
    from .hud_resource_model import UltimateZeroReader,refine_ultimate
    from .hud_information import HudInformation,native_regions
    torch.set_num_threads(4);data=read(predictions);check_source(data['source'])
    output=Path(output)
    if output.exists():raise ValueError('Use a new refinement directory')
    output.mkdir(parents=True);reader=UltimateZeroReader(model);layout=Path(__file__).with_name('hud_americas2026.json')
    for row in data['rows']:
        frame=row['frame']
        if sha(frame['path'])!=frame['sha256']:raise ValueError('Frame drift')
        image=cv2.imread(frame['path']);raw=row['raw']
        adapter=HudInformation(layout,[],output/'evidence',asset_id=data['source']['video_id'],
            round_uid=f'm{frame["map_number"]}:hint-r{frame["round_hint"]}')
        if raw['layout']=='active':
            for i,slot in enumerate(raw['slots']):
                if slot.get('card_status')!='active_bar_candidate':continue
                x,y,w,h=native_regions(adapter.config,'active',i,image.shape)['ultimate']
                slot['ultimate']=refine_ultimate(slot.get('ultimate',{}),image[y:y+h,x:x+w],reader)
        row['observation']=adapter.observe(image,raw)
    data.update(base_predictions_sha256=sha(predictions),zero_model_sha256=sha(model))
    store.atomic_json(output/'predictions.json',data)
    return dict(frames=len(data['rows']))


def upgrade(packets,predictions):
    packets=Path(packets);data=read(predictions);check_source(data['source'])
    lookup={(r['observation']['video_ms'],s['slot_index']):(r,s) for r in data['rows'] for s in r['observation']['slots']}
    template=Path(__file__).with_name('hud_resource_review.html').read_text(encoding='utf-8-sig')
    template=template.replace("key='hud-resource:'+original.run_receipt_sha256", "key='hud-resource-blind:'+original.run_receipt_sha256+':'+original.samples[0].unit_id")
    template=template.replace('看图核对 HUD','HUD 资源人工核验')
    template=template.replace('看不清或没显示，点对应按钮。','看不清或没显示，点对应按钮。死亡或布局变化请整张跳过。')
    # Keep old draft keys, human edits and exports, while refreshing only machine
    # candidates. A separate browser backup preserves the pre-migration draft.
    script='''
function mergeHuman(saved){const fresh=structuredClone(original);for(let i=0;i<fresh.samples.length;i++){const a=fresh.samples[i],b=saved.samples[i];for(const n of ['labels','reviewer','review_status','context_labels'])if(b[n]!==undefined)a[n]=structuredClone(b[n]);}return fresh;}
if(original.review_revision){
try{const saved=JSON.parse(localStorage.getItem(key));if(same(saved)&&saved.review_revision!==original.review_revision){
localStorage.setItem(key+':before-'+original.review_revision,JSON.stringify({data:saved,ui:JSON.parse(localStorage.getItem(uiKey))}));
data=mergeHuman(saved);for(const s of data.samples)for(const [name,d] of Object.entries(drafts[s.unit_id]||{}))if(d.mode==='skip'&&!s.labels[name]?.verified&&s.fields[name]?.value!=null)delete drafts[s.unit_id][name];
}}catch{}}
'''
    template=template.replace("$('reviewer').value=reviewer;",script+"\n$('reviewer').value=reviewer;")
    template=template.replace('data=v;drafts={};','data=original.review_revision?mergeHuman(v):v;drafts={};')
    count=0
    for directory in sorted(packets.glob('batch-*')):
        path=directory/'review-manifest.json';old=read(path)
        if old['source']!=data['source']:raise ValueError('Source mismatch')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');backup=directory/'backups'/stamp;backup.mkdir(parents=True)
        for name in ('review-manifest.json','review.html'):(backup/name).write_bytes((directory/name).read_bytes())
        new=deepcopy(old);new.update(blind=False,annotation_mode='assisted',prediction_seen=True,
            review_revision='assisted-1:'+sha(predictions)[:12],prediction_receipt=str(Path(predictions).resolve()),prediction_sha256=sha(predictions),
            scope='source_held_out_assisted_human_review',independent_acceptance=False)
        for s in new['samples']:
            row,slot=lookup[(s['video_ms'],s['slot_index'])]
            s.update(prediction_seen=True,annotation_mode='assisted',agent=slot.get('agent'),
                layout_candidate=row['observation']['layout']['value'])
            s['fields']={n:slot['fields'][n] for n in s['fields']}
            s['card']=slot['card'] or s['card']
            for f in s['fields'].values():
                if f.get('crop'):s['files'][f['crop']['path']]=f['crop']['image_sha256']
            # Unsupported/death cards remain blank for manual skip.
            if row['raw']['slots'][s['slot_index']].get('card_status')!='active_bar_candidate':
                for f in s['fields'].values():f.update(value=None,unknown_reason='card_layout_not_supported_for_prefill')
            count+=1
        store.atomic_json(path,new)
        (directory/'review.html').write_text(template.replace('/*MANIFEST*/',json.dumps(new,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    info=read(packets/'packets.json');info.update(predictions_run=True,annotation_mode='assisted',prediction_seen=True)
    store.atomic_json(packets/'packets.json',info)
    return dict(cards=count)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command,names in [('predict',('frames','output')),('refine',('predictions','model','output')),('upgrade',('packets','predictions'))]:
        a=sub.add_parser(command)
        for name in names:a.add_argument('--'+name,type=Path,required=True)
    args=vars(p.parse_args());cmd=args.pop('command');print(globals()[cmd](**args))
