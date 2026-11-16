"""Select untouched event windows; explicitly disclose previously exposed rounds."""
import hashlib
import json
import time
from pathlib import Path
from . import store
from .omen_instances import read_current
from .replay import context
from .omen_shape_benchmark import ROOT, PREVIOUS
from . import omen_detector_recall as recall

SEED='omen-hollow-centre-event-validation-2026-10-13'


def select():
    out=ROOT/'validation';out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():return read_current(out/'manifest.json')
    if not (ROOT/'parameter-freeze.json').exists():raise ValueError('Freeze detector before selecting validation')
    old=read_current(PREVIOUS/'holdout/manifest.json')
    excluded=set(old['excluded_cast_ids'])|{r['cast_id'] for r in old['rows']}
    exposed_rounds={tuple(r) for r in old['excluded_rounds']}|{(r['map_id'],r['round_num']) for r in old['rows']}
    metadata=[]
    for mid in ('270-m1','274-m1','274-m2'):
        cfg=read_current(store.ROOT/'configs'/(mid+'.json'))
        for path in sorted((store.ROOT/'maps'/mid).glob('r*/omen-cast-tracks.json')):
            artifact=read_current(path);n=artifact['round_num'];ctx=context(mid,n)
            players={p['player_id']:p for p in ctx['players']}
            palette=read_current(path.with_name('omen-flight.json')).get('calibration',{}).get('team_to_colour',{})
            events={r['cast_id']:r for r in read_current(PREVIOUS/'baseline/omen-smokes-candidate.json')['rounds'] if r['map_id']==mid and r['round_num']==n for r in r['rows']}
            for cast in artifact['casts']:
                row=events.get(cast['cast_id']);pts=cast.get('cast_video_ms');origin=cast.get('origin_native_px')
                if not row or pts is None or origin is None:continue
                player=players[row['player_id']];colour=palette.get(player['team'])
                if colour not in ('red','teal'):continue
                metadata.append({'cast_id':cast['cast_id'],'map_id':mid,'round_num':n,'colour':colour,'cast_video_ms':pts,
                    'origin_native_px':origin,'player_id':row['player_id'],'player_name':player['name'],
                    'asset_id':cfg['video']['asset_id'],'crop':cfg['minimap']['rect'],
                    'previously_exposed_round':(mid,n) in exposed_rounds})
    # Conservative guard: no new 3 s window overlaps a known reviewed cast's
    # broad native search interval (-2 s,+11 s); do not read predicted centres.
    exposed=[r for r in metadata if r['cast_id'] in excluded]
    pool=[r for r in metadata if r['cast_id'] not in excluded and not any(
        x['asset_id']==r['asset_id'] and r['cast_video_ms']+1520>=x['cast_video_ms']-2000
        and r['cast_video_ms']-1500<=x['cast_video_ms']+11000 for x in exposed)]
    chosen=[];counts={}
    for mid in ('270-m1','274-m1','274-m2'):
        for colour in ('red','teal'):
            eligible=[r for r in pool if r['map_id']==mid and r['colour']==colour]
            eligible.sort(key=lambda r:(r['previously_exposed_round'],hashlib.sha256((SEED+r['cast_id']).encode()).hexdigest()))
            counts[mid+':'+colour]=len(eligible);subset=[]
            for row in eligible:
                if any(x['asset_id']==row['asset_id'] and abs(x['cast_video_ms']-row['cast_video_ms'])<3020 for x in chosen+subset):continue
                subset.append(row)
                if len(subset)==2:break
            chosen.extend(subset)
    result={'seed':SEED,'scope':'Unseen event windows, not unseen rounds or independent human validation',
            'exclusion_guard_ms':[-2000,11000],'excluded_cast_ids':sorted(excluded),'strata_pool':counts,
            'required_count':12,'actual_count':len(chosen),'offsets_ms':recall.OFFSETS,
            'parameter_freeze_digest':store.digest(read_current(ROOT/'parameter-freeze.json')),'rows':chosen}
    store.atomic_json(out/'manifest.json',result);return result


def export():
    manifest=select();out=ROOT/'validation'
    if (out/'source-frames.json').exists():raise ValueError('Preserve exported sources')
    old_bench,old_select=recall.BENCH,recall.select
    started=time.monotonic()
    try:
        recall.BENCH=out;recall.select=lambda:manifest
        source=recall.export()
    finally:
        recall.BENCH,recall.select=old_bench,old_select
    store.atomic_json(out/'export-checks.json',{'elapsed_seconds':time.monotonic()-started,'native_frames':source['native_frames_decoded']})
    return source


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--export',action='store_true');args=parser.parse_args()
    result=export() if args.export else select()
    print(json.dumps({'casts':len(result['rows'])}))
