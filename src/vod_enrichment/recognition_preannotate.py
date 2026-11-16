"""Build editable train/dev suggestions; never manufacture human verification."""
import argparse
import json
import math
from pathlib import Path
import cv2
from .recognition_review import read,sha,check_source,DATA
from . import store


def choose_hud_frame(records, requested_ms, sampling_kind):
    alive=[r for r in records if r['state']=='alive']
    low=[r for r in alive if r['health'] is not None and 0<r['health']<=10]
    if sampling_kind=='low_health_alive':
        # A failed low-HP read must not silently jump to a later death.
        return min(low,key=lambda r:r['health']) if low else min(records,key=lambda r:abs(r['video_ms']-requested_ms))
    dead=[r for r in records if r['state']=='dead']
    return dead[0] if dead else min(records,key=lambda r:abs(r['video_ms']-requested_ms))


def generate(batch, mode, candidate=None, templates=None):
    batch=Path(batch);manifest=read(batch/'review-manifest.json')
    for row in manifest['samples']:check_source(row['map_id'],row['split'],row['round_num'])
    path=batch/'preannotations.json'
    data=read(path) if path.exists() else dict(version='recognition-preannotations-1',
        manifest_sha256=sha(batch/'review-manifest.json'),samples={})
    if data['manifest_sha256']!=sha(batch/'review-manifest.json'):raise ValueError('Manifest drift')
    hints={u['sample_id']:u for u in read(batch/'selection-provenance.json')}
    if mode=='avatars':
        from .recognition_suggestions import check_hint
        from .trajectory_stage1_video import _load_detector,_detect,_colour_evidence
        from .recognition_crops import agent_crop
        model=_load_detector(read(candidate))
        bank=read(templates) if templates else None
        data.setdefault('provenance',{})['avatar_model']=dict(candidate_sha256=sha(candidate),
            model_sha256=read(candidate)['model_sha256'])
        if templates:data['provenance']['appearance_guard_sha256']=sha(templates)
        for row in manifest['samples']:
            if row['task']!='agent':continue
            image=cv2.imread(str(batch/row['context_path']));x,y,w,h=row['minimap_box']
            boxes=_detect(model,image[y:y+h,x:x+w],0)
            near=sorted(boxes,key=lambda d:math.dist([(d['box'][0]+d['box'][2])/2+x,
                (d['box'][1]+d['box'][3])/2+y],row['proposal_center_px']))
            values={};sources={};warnings=[];crop=None
            if near:
                a,b,c,d=near[0]['box'];center=[x+(a+c)/2,y+(b+d)/2]
                if math.dist(center,row['proposal_center_px'])<=12:
                    diameter=(c-a+d-b)/2
                    values.update(center_px=center,diameter_px=round(diameter,1),is_player=True)
                    sources['geometry']='circle-center-v2 detector, near sampling proposal'
                    crop=agent_crop(image,center,diameter)
                    pixels=[p for sector in crop['ring'] for p in sector['hsv_pixels']]
                    red=sum(p[0]<=10 or p[0]>=170 for p in pixels)
                    teal=sum(70<=p[0]<=110 for p in pixels)
                    colour='red' if red>=6 and red>=2*max(1,teal) and red>=.2*len(pixels) else (
                        'teal' if teal>=6 and teal>=2*max(1,red) and teal>=.2*len(pixels) else None)
                    if colour:values.update(colour=colour,colour_readable=True);sources['colour']='eight HSV ring sectors, provisional candidate'
                else:warnings.append('检测与采样位置相距较远，请修正圆心')
            hint=hints.get(row['sample_id'],{}).get('sampling_agent')
            if hint:
                if bank:
                    guard=check_hint(crop['texture_rgb'],hint,bank) if crop else dict(accepted=False,score=None)
                    values['agent']=hint if guard['accepted'] else None
                    sources['agent']=dict(sampling_hint=hint,appearance_guard=guard,calibrated=False)
                    if not guard['accepted']:warnings.append('采样提示缺少外观支持，特工留空；请按画面选择 other 或不可辨')
                else:
                    values['agent']=hint;sources['agent']='RIB sampling hint, NOT visual recognition'
            # These are visible editing presets, not model quality judgments.
            values.update(agent_readable=bool(values.get('agent')),occlusion='none',observer_enlarged=False)
            sources['quality']='editable common-case defaults; human must inspect'
            data['samples'][row['sample_id']]=dict(values=values,sources=sources,warnings=warnings)
            store.atomic_json(path,data)
    elif mode=='hud':
        from .recognition_suggestions import propose_boundary
        from .hud_full_reader import FullReader
        from .valoscribe_backend import DEFAULT_CACHE,lock_data
        from .hud_assisted import parse_vlr
        reader=FullReader(DEFAULT_CACHE/lock_data()['commit'],Path(__file__).with_name('hud_americas2026.json'),[],ocr=True)
        data.setdefault('provenance',{})['hud']=dict(layout_sha256=sha(Path(__file__).with_name('hud_americas2026.json')),
            dependency=lock_data(),reader_sha256=sha(Path(__file__).with_name('hud_full_reader.py')))
        specs=read(Path(__file__).with_name('hud_sources.json'))
        cache=DATA/'trajectory/assisted/vlr-cache'
        for row in manifest['samples']:
            if row['task']!='hud_life':continue
            side,n=row['slot_id'].split('-');index=int(n)-1+(5 if side=='right' else 0)
            records=[]
            reader.identity={};reader.last_ocr=-1e12;reader.last_layout=None
            for frame in row['timeline']:
                result=reader.read(cv2.imread(str(batch/frame['context_path'])),frame['video_ms'])
                raw=result.get('slots',[])
                if len(raw)<=index:continue
                raw=raw[index];hp=raw.get('health',{}).get('value');bar=raw.get('health_bar_evidence',{}).get('active_candidate')
                state='alive' if hp is not None and hp>0 and bar is True else (
                    'dead' if raw.get('death_card') is True and hp in (None,0) and bar is False else 'unknown')
                records.append(dict(video_ms=frame['video_ms'],state=state,health=hp,
                    name=raw.get('name',{}).get('value'),agent=raw.get('agent',{}).get('value'),layout=result.get('layout')))
            if not records:continue
            alive=[r for r in records if r['state']=='alive'];dead=[r for r in records if r['state']=='dead']
            low=[r for r in alive if 0<r['health']<=10]
            chosen=choose_hud_frame(records,row['video_ms'],hints.get(row['sample_id'],{}).get('sampling_kind'))
            values=dict(annotation_video_ms=chosen['video_ms'],layout_supported=chosen['layout']=='active',
                readable=chosen['state']!='unknown',life_state=chosen['state'],
                card_state={'alive':'alive_visible','dead':'dead_visible','unknown':'unreadable_or_transition'}[chosen['state']],
                special_state='none_observed')
            if dead and not row.get('cold_start'):
                before=[r for r in alive if r['video_ms']<dead[0]['video_ms']]
                if before:values.update(last_alive_ms=before[-1]['video_ms'],first_dead_ms=dead[0]['video_ms'])
            # Map-specific VLR metadata only, with observed video name as the key.
            mid=row['map_id'];spec=specs['maps'].get(mid)
            if spec is None and mid=='270-m2':spec=dict(specs['maps']['270-m1'],map_number=2,map_name='breeze')
            if spec:
                matchid=spec['vlr_url'].split('/')[3];pin=read(cache/f'{matchid}.json');html=cache/pin['html_path']
                if sha(html)!=pin['sha256']:raise ValueError('VLR cache drift')
                roster=parse_vlr(html.read_text(encoding='utf-8'),spec['map_number'],spec['map_name'])['roster']
                names=[r['name'] for r in records if r['name']]
                if names:
                    name=max(set(names),key=names.count)
                    canonical=specs.get('name_aliases',{}).get(name.casefold(),{}).get('canonical',name)
                    players=[p for p in roster if p['name'].casefold()==canonical.casefold()]
                    if len(players)==1:values.update(player_name=name,team_name=players[0]['team_name'])
            data['samples'][row['sample_id']]=dict(values=values,
                sources=dict(identity='video OCR + cached map-specific VLR roster',
                    life='positive HP/bar or uncalibrated economic-icon proxy',
                    quality='editable readability/special-state defaults; human must inspect'),
                warnings=(['死亡外观候选来自旧规则，需看画面确认'] if chosen['state']=='dead' else [])+
                    (['未读出低血量数字，已停在采样目标附近，请检查画面'] if hints.get(row['sample_id'],{}).get('sampling_kind')=='low_health_alive' and not low else []),timeline=records,
                boundary_proposal=propose_boundary(records) if not row.get('cold_start') else None)
            store.atomic_json(path,data);print(row['sample_id'],flush=True)
    elif mode!='render':raise ValueError(mode)
    template=Path(__file__).with_name('recognition_review.html').read_text(encoding='utf-8')
    manifest['ui']=dict(mode='assisted',preannotations=data,preannotations_sha256=sha(path))
    payload=json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')
    page=batch/'review-assisted.html'
    page.write_text(template.replace('/*MANIFEST*/',payload),encoding='utf-8')
    # Copy the standalone UI script so file:// pages need no local web server.
    (batch/'recognition_review.js').write_bytes(Path(__file__).with_name('recognition_review.js').read_bytes())
    return dict(page=str(page.resolve()),suggestions=len(data['samples']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--mode',choices=['avatars','hud','render'],required=True)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--templates',type=Path,help='Optional train-only appearance guard bank')
    print(generate(**vars(p.parse_args())))
