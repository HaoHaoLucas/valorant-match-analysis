"""Detector-only, failure-stratified source benchmark. Never mutates production."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from . import store, omen_instances as legacy
from .media import frames
from .replay import context
from .storage import cache_root

BENCH=store.ROOT/'validation/omen-detector-recall'
OFFSETS=[-1500,-1000,-500,0,250,500,750,1000,1250,1500]
SEED='omen-detector-recall-2026-10-11'
EXAMPLES={'270-m1-r18-e308','274-m2-r7-e521'}

def select():
    if (BENCH/'manifest.json').exists():
        return legacy.read_current(BENCH/'manifest.json')
    results=legacy.read_current(store.ROOT/'reports/omen-smokes-candidate.json')
    pool=[];coverage=[]
    for rnd in results['rounds']:
        mid,n=rnd['map_id'],rnd['round_num']
        if not rnd['rows']:continue
        ctx=context(mid,n);players={p['player_id']:p for p in ctx['players']}
        folder=store.round_dir(mid,n)
        artifact=legacy.read_current(folder/'omen-cast-tracks.json')
        casts={r['cast_id']:r for r in artifact['casts']}
        palette=legacy.read_current(folder/'omen-flight.json').get('calibration',{}).get('team_to_colour',{})
        cfg=legacy.read_current(store.ROOT/'configs'/(mid+'.json'))
        for row in rnd['rows']:
            colour=palette.get(players[row['player_id']]['team'])
            coverage.append({'map_id':mid,'colour':colour,'has_path':bool(row.get('track_ids'))})
            cast=casts.get(row['cast_id'],{})
            reasons=set(cast.get('reasons',[]))
            if not reasons.intersection({'no_departure_seen','no_stop_seen'}):continue
            if colour not in ('red','teal') or cast.get('cast_video_ms') is None or not cast.get('origin_native_px'):continue
            pool.append({'cast_id':row['cast_id'],'map_id':mid,'round_num':n,'player_id':row['player_id'],
                'player_name':players[row['player_id']]['name'],'colour':colour,
                'cast_video_ms':cast['cast_video_ms'],'origin_native_px':cast['origin_native_px'],
                'reasons':sorted(reasons),'asset_id':cfg['video']['asset_id'],'crop':cfg['minimap']['rect'],
                'exposed_example':row['cast_id'] in EXAMPLES})
    chosen=[]
    strata={}
    for mid in ('270-m1','274-m1','274-m2'):
        for colour in ('red','teal'):
            eligible=[r for r in pool if r['map_id']==mid and r['colour']==colour]
            eligible.sort(key=lambda r:(r['cast_id'] not in EXAMPLES,hashlib.sha256((SEED+r['cast_id']).encode()).hexdigest()))
            quota=4 if (mid,colour)==('274-m1','red') else 6 if (mid,colour)==('274-m2','red') else 5
            assert len(eligible)>=quota,(mid,colour,len(eligible))
            chosen+=eligible[:quota];strata[mid+':'+colour]=len(eligible)
    chosen.sort(key=lambda r:(r['map_id'],r['colour'],r['round_num'],r['cast_id']))
    sources={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('omen_flight.py','attribution_features.py','omen_cast_tracks.py','omen_cast_instances.py')}
    result={'seed':SEED,'selection':'15 red + 15 teal across 3 maps from no_departure/no_stop; Summit has only 4 eligible red, sixth red allocated to Haven; 2 named examples forced, other 28 hash-ranked',
        'strata_pool':strata,'scope':'Failure-enriched sample, not population recall or precision',
        'offsets_ms':OFFSETS,'source_code_sha256':sources,'rows':chosen,'population_colour_coverage':coverage}
    store.atomic_json(BENCH/'manifest.json',result)
    return result

def export():
    manifest=select();out=cache_root(store.ROOT)/'omen-detector-recall'
    out.mkdir(parents=True,exist_ok=True);records=[]
    for index,r in enumerate(manifest['rows']):
        folder=out/r['cast_id'];folder.mkdir(exist_ok=True)
        x,y,w,h=r['crop'];cx,cy=r['origin_native_px'];size=200
        left=min(max(0,round(cx-size/2)),w-size);top=min(max(0,round(cy-size/2)),h-size)
        decoded=list(frames(store.asset_path(r['asset_id']),r['cast_video_ms']-1500,r['cast_video_ms']+1520,None))
        pts=np.array([t for t,_ in decoded])
        images=np.stack([f[y:y+h,x:x+w] for _,f in decoded])
        np.savez_compressed(folder/'native.npz',pts=pts,images=images)
        targets=[r['cast_video_ms']+o for o in OFFSETS]
        chosen=[int(np.argmin(np.abs(pts-t))) for t in targets]
        canvas=np.full((440*2,400*5,3),235,np.uint8)
        context_sheet=np.full((h+24,10*w,3),235,np.uint8)
        sample_rows=[]
        for i,k in enumerate(chosen):
            img=images[k];j,col=divmod(i,5)
            tile=np.full((440,400,3),235,np.uint8)
            tile[40:]=cv2.resize(img[top:top+size,left:left+size],(400,400),interpolation=cv2.INTER_NEAREST)
            cv2.putText(tile,str(i)+' '+str(round((pts[k]-r['cast_video_ms'])/1000,3))+'s',(5,17),0,.5,(0,0,0),1)
            cv2.putText(tile,'ROI '+str(left)+','+str(top)+' PTS '+str(round(pts[k],1)),(5,34),0,.4,(0,0,0),1)
            canvas[j*440:(j+1)*440,col*400:(col+1)*400]=tile
            context_sheet[24:,i*w:(i+1)*w]=img
            cv2.putText(context_sheet,str(i),(i*w+5,18),0,.6,(0,0,0),1)
            cv2.imwrite(str(folder/(str(i)+'.png')),img)
            sample_rows.append({'index':i,'native_index':k,'video_ms':float(pts[k]),'relative_ms':float(pts[k]-r['cast_video_ms'])})
        cv2.imwrite(str(folder/'source.png'),canvas);cv2.imwrite(str(folder/'context.png'),context_sheet)
        records.append({**r,'number':index,'roi_native':[left,top,size,size],'native_frames':len(pts),
            'native_cache':str(folder/'native.npz'),'sheet':str(folder/'source.png'),'samples':sample_rows})
        print(json.dumps({'number':index,'cast_id':r['cast_id'],'colour':r['colour'],'frames':len(pts)}),flush=True)
    result={'manifest_digest':store.digest(manifest),'prediction_overlay':False,
        'native_frames_decoded':sum(r['native_frames'] for r in records),'annotation_sampling':'10 prespecified native frames per cast; no interpolated frames or labels','rows':records}
    store.atomic_json(BENCH/'source-frames.json',result)
    return result


def peak_diagnostics(image, template, colour, center, threshold=.50):
    from .attribution_features import colour_masks
    half=template.shape[0]//2
    yy,xx=np.ogrid[-half:half+1,-half:half+1]
    rr=xx*xx+yy*yy
    ring=(rr>=16)&(rr<64);halo=(rr>=81)&(rr<144)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);v=hsv[:,:,2]
    masks=colour_masks(image)
    scores=cv2.matchTemplate(masks[colour].astype(np.float32),template,cv2.TM_CCOEFF_NORMED)
    raw=scores.copy();peaks=[]
    for _ in range(20):
        _,score,_,xy=cv2.minMaxLoc(scores)
        if score<threshold:break
        x,y=xy;scores[max(0,y-half):y+half+1,max(0,x-half):x+half+1]=-1
        patch=v[y:y+2*half+1,x:x+2*half+1]
        peaks.append({'center':[x+half,y+half],'score':float(score),
            'contrast':float(np.median(patch[ring])-np.median(patch[halo])),
            'halo_dark':float((patch[halo]<120).mean())})
    cx,cy=map(lambda v:int(round(v)),center)
    nearby=[]
    for dy in range(-5,6):
        for dx in range(-5,6):
            if dx*dx+dy*dy>25:continue
            x,y=cx+dx-half,cy+dy-half
            if 0<=y<raw.shape[0] and 0<=x<raw.shape[1]:nearby.append(float(raw[y,x]))
    near=[p for p in peaks if math.dist(center,p['center'])<=5]
    best=max(near,key=lambda p:p['score']) if near else None
    patch=hsv[cy-half:cy+half+1,cx-half:cx+half+1]
    pixels=patch[ring]
    h,s,v=pixels.T
    hue=((h<=10)|(h>=170)) if colour=='red' else ((h>=72)&(h<=100))
    sat=s>=(120 if colour=='red' else 65);value=v>=85
    # Diagnostic only: counterfactual score under broader HSV, not a detector
    # proposal or an independently validated recall result.
    hh,ss,vv=cv2.split(hsv)
    variants={}
    for name,mask in {
        'lower_s_only':(((hh<=10)|(hh>=170)) if colour=='red' else ((hh>=72)&(hh<=100)))&(ss>=30)&(vv>=85),
        'lower_v_only':(((hh<=10)|(hh>=170)) if colour=='red' else ((hh>=72)&(hh<=100)))&(ss>=(120 if colour=='red' else 65))&(vv>=45),
        'wider_h_only':(((hh<=15)|(hh>=165)) if colour=='red' else ((hh>=60)&(hh<=115)))&(ss>=(120 if colour=='red' else 65))&(vv>=85)
    }.items():
        region=mask[max(0,cy-half-5):cy+half+6,max(0,cx-half-5):cx+half+6].astype(np.float32)
        variant_scores=cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
        sy,sx=np.indices(variant_scores.shape)
        within=(sx-5)**2+(sy-5)**2<=25
        variants[name]=float(variant_scores[within].max())
    reasons=[]
    rawmax=max(nearby,default=-1)
    if rawmax<threshold:reasons.append('mask_template_below_0.50')
    elif best is None:reasons.append('nms_or_top20')
    else:
        if best['contrast']<18:reasons.append('contrast_below_18')
        if best['halo_dark']<.55:reasons.append('halo_dark_below_0.55')
    return {'best_raw_score_within_5px':rawmax,'peak':best,'rejection_reasons':reasons,
        'ring_annulus_mask_fraction':float((hue&sat&value).mean()),
        'annulus_hsv_median':[float(x) for x in np.median(pixels,axis=0)],
        'annulus_hue_pass_fraction':float(hue.mean()),'annulus_s_pass_fraction':float(sat.mean()),
        'annulus_v_pass_fraction':float(value.mean()),'counterfactual_raw_score':variants}

def evaluate():
    import time
    from .omen_flight import candidates,load_template
    started=time.monotonic()
    manifest=legacy.read_current(BENCH/'manifest.json')
    source=legacy.read_current(BENCH/'source-frames.json')
    labels=legacy.read_current(BENCH/'annotations.json')
    assert labels['source_digest']==store.digest(source)
    for name,sha in manifest['source_code_sha256'].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==sha,name
    template=load_template();rows=[]
    for label,src in zip(labels['rows'],source['rows']):
        assert label['cast_id']==src['cast_id']
        archive=np.load(src['native_cache'])
        image_rows=archive['images'];checks=[]
        for f in label['frames']:
            image=image_rows[f['native_index']]
            found={str(t):candidates(image,template,t) for t in (.61,.50)}
            hit=lambda candidates,p: any(c['colour']==label['colour'] and math.dist([c['x'],c['y']],p)<=5 for c in candidates)
            p=f['center_native_px']
            checks.append({**f,'detected_061':hit(found['0.61'],p) if p else None,
                'detected_050':hit(found['0.5'],p) if p else None,
                'diagnostic':peak_diagnostics(image,template,label['colour'],p) if p else None,
                'candidates':found})
        rows.append({k:v for k,v in label.items() if k!='frames'}|{'frames':checks})
    def summarize(subset):
        allframes=[f for r in subset for f in r['frames']]
        visible=[f for f in allframes if f['visibility']=='visible']
        n=len(visible)
        return {'casts':len(subset),'labelled_frames':len(allframes),'visibility':dict(Counter(f['visibility'] for f in allframes)),
            'visible_frames':n,'hits_061':sum(f['detected_061'] for f in visible),
            'hits_050':sum(f['detected_050'] for f in visible),
            'recall_061':sum(f['detected_061'] for f in visible)/n if n else None,
            'recall_050':sum(f['detected_050'] for f in visible)/n if n else None,
            'casts_with_any_050_hit':sum(any(f['detected_050'] for f in r['frames']) for r in subset),
            'miss_reasons_050':dict(Counter(code for f in visible if not f['detected_050'] for code in f['diagnostic']['rejection_reasons'])),
            'median_annulus_mask_fraction':float(np.median([f['diagnostic']['ring_annulus_mask_fraction'] for f in visible])) if n else None,
            'counterfactual_score_pass_counts':{key:sum(f['diagnostic']['counterfactual_raw_score'][key]>=.50 for f in visible) for key in ('lower_s_only','lower_v_only','wider_h_only')},
            'original_raw_score_pass_count':sum(f['diagnostic']['best_raw_score_within_5px']>=.50 for f in visible)}
    report={'detector_only':True,'source_code_sha256':manifest['source_code_sha256'],'annotations_digest':store.digest(labels),
        'no_tracking_or_assignment_called':True,'native_frames_exported':source['native_frames_decoded'],
        'evaluation_frames':300,'tolerance_native_px':5,'thresholds':[.61,.50],
        'scope':labels['scope'],'source_selection':manifest['selection'],
        'by_colour':{c:summarize([r for r in rows if r['colour']==c]) for c in ('red','teal')},
        'by_map_colour':{mid+':'+c:summarize([r for r in rows if r['map_id']==mid and r['colour']==c]) for mid in ('270-m1','274-m1','274-m2') for c in ('red','teal')},
        'counterfactual_warning':'Broader HSV scores are only an oracle-location diagnostic. They are not deployed detector recall and have no false-positive validation.',
        'elapsed_seconds':round(time.monotonic()-started,3),'rows':rows}
    store.atomic_json(BENCH/'results.json',report)
    print(json.dumps(report['by_colour']))
    return report



if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--export',action='store_true');g.add_argument('--evaluate',action='store_true')
    g.add_argument('--compare-low-saturation',action='store_true');a=p.parse_args()
    if a.compare_low_saturation:
        from .omen_detector_acceptance import compare_development
        print(json.dumps(compare_development()['selection']))
    elif a.evaluate:evaluate()
    else:
        result=export() if a.export else select()
        print(json.dumps({'casts':len(result['rows'])}))
