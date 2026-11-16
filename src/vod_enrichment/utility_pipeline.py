"""Resumable utility-only upgrade: native evidence -> visual layer -> ownership.

Existing ultimate numbers and raw replay data are never recognized or rewritten.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2

from .replay import context
from .storage import cache_root
from .store import ROOT, asset_path, atomic_json, digest, round_dir, write_visual, write_attribution, visual_base, reviewed_alignment
from .utility_clock import propose, exclude_unreadable
from .utility_recovery import scan, track, native_boundaries, build_instances
from .utility_temporal import candidate_graph, remap_ultimates, rule_manifest
from . import utility_cache

VERSION='utility-pipeline-3'
PILOT_MAPS=['270-m1','270-m2','274-m1','274-m2']


def previous_evidence(base,directory,root):
    """Consume archived native evidence, never use manual ownership as a prior."""
    candidates=[directory/'attribution.json',*sorted((directory/'attribution-generations').glob('*.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)]
    for path in candidates:
        if not path.exists():continue
        row=json.loads(path.read_text(encoding='utf-8'))
        if row.get('base_digest')==digest(base) and row.get('version')!=VERSION:
            return row
    return None


def code_digest():
    names=['utility_clock.py','utility_recovery.py','utility_temporal.py','utility_pipeline.py',
           'attribution_features.py','smoke_transition.py','utilities.py','alignment.py',
           'utility_cache.py','pipeline.py','vision.py','media.py','replay.py']
    return digest({name:Path(__file__).with_name(name).read_text(encoding='utf-8') for name in names})


def process_round(config,rnd,root=ROOT, *, scan_only=False):
    started=time.monotonic();mid=config['map_id'];n=rnd['round_num'];directory=round_dir(mid,n,root)
    base_path=directory/'automatic.json'
    if not base_path.exists():
        # A held-out map needs an explicit empty utility-only base; this is not a
        # claim that its ultimate OCR has been run.
        from .store import write_automatic
        ctx=context(mid,n)
        write_automatic({'map_id':mid,'round_num':n,'generation':digest([mid,n,config['video'],'utility_only']),
            'source':{'asset_id':config['video']['asset_id'],'role':config['role'],'minimap_registration':config['minimap']},
            'alignment':rnd['segments'],'ultimate_timeline':[],'utility_instances':[],
            'coverage':{'status':'utility_only','action_duration_ms':ctx['action_end_ms'],'ultimate_recognition':'not_requested'}},root)
    base=json.loads(base_path.read_text(encoding='utf-8'))
    alignment=propose(config,rnd,root)
    review=reviewed_alignment(mid,n,root)
    if review:
        alignment.update(segments=review['alignment'],status='reviewed',review_required=False,
                         reason='Explicit reviewed mapping from append-only correction journal')
        alignment['alignment_version']=digest(alignment)
    path=asset_path(config['video']['asset_id'],root);st=path.stat()
    ctx=context(mid,n)
    scan_key=digest({'config':config,'round':rnd,'source':[str(path.resolve()),st.st_size,st.st_mtime_ns],
        'alignment':alignment,'context':ctx,
        'recovery':Path(__file__).with_name('utility_recovery.py').read_text(encoding='utf-8'),
        'appearance':Path(__file__).with_name('attribution_features.py').read_text(encoding='utf-8'),
        'marker':Path(__file__).with_name('smoke_transition.py').read_text(encoding='utf-8'),
        'dependencies':{name:Path(__file__).with_name(name).read_text(encoding='utf-8') for name in
                        ('utilities.py','pipeline.py','media.py','vision.py','attribution.py','utility_temporal.py')}})
    previous=previous_evidence(base,directory,root)
    key=digest([digest(base),scan_key,code_digest(),digest(previous) if previous else None])
    marker=cache_root(root)/'utility-v2'/mid/f'r{n:03d}-complete.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        visual_path=directory/'visual.json';attr_path=directory/'attribution.json'
        if old['fingerprint']==key and visual_path.exists() and attr_path.exists():
            v=json.loads(visual_path.read_text());a=json.loads(attr_path.read_text())
            if v['fingerprint']==key and a['fingerprint']==key:
                return {**old['summary'],'status':'cached'}
    cached=cache_root(root)/'utility-v2'/mid/f'r{n:03d}-{scan_key[:20]}.json'
    scanned=utility_cache.read(cached,scan_key)
    if scanned is None:
        scanned=scan(config,rnd,alignment,ctx,root)
        utility_cache.write(cached,scan_key,scanned)
    if scan_only:return {'map_id':mid,'round':n,'status':'scan_cached','frames':len(scanned['samples'])}
    alignment=exclude_unreadable(alignment,scanned['samples'])
    tracks=track(scanned)
    refine_key=utility_cache.native_fingerprint(scan_key,alignment,tracks)
    refine_file=cached.with_name(f'r{n:03d}-{refine_key[:20]}-native.json')
    refined=utility_cache.unpack_native(tracks,utility_cache.read(refine_file,refine_key))
    if refined is None:
        refined=native_boundaries(tracks,config,rnd,ctx,alignment,root)
        utility_cache.write(refine_file,refine_key,utility_cache.pack_native(tracks,refined))
    items,appearances,aliases=build_instances(tracks,scanned,refined,base,config,alignment)
    # Existing ring-to-disc/native evidence remains useful after clock remapping.
    # Identity is recomputed against the new uncertainty, not copied from it.
    if previous:
        known={u['id']:u for u in items}
        for uid,patch in previous['updates'].items():
            uid=aliases.get(uid,uid)
            if uid not in known:continue
            attr=patch.get('attribution') or {};features=attr.get('features',{})
            prior_transition=features.get('smoke_transition',{})
            if known[uid]['category']!='smoke' or prior_transition.get('status')!='supported':continue
            app=appearances.setdefault(uid,{})
            app.update(accepted=True,colour=prior_transition.get('colour'),evidence=attr.get('evidence',[]),
                       archived_native_transition=prior_transition)
    error=max((s['error_ms'] for s in alignment['segments']),default=1500)
    updates=candidate_graph(items,ctx,appearances,scanned['calibration'],error)
    # Publish established visual instances and genuinely reviewable ambiguous
    # candidates. Raw colour/line proposals without any retained RIB-compatible
    # cast stay in numeric cache and coverage diagnostics instead of flooding the
    # review queue as if they were skills. Unknown identity is still preserved
    # for a supported appearance whose team/cast remains unresolved.
    visible=[];allowed=set()
    for item in items:
        if not item.get('geometry_frames'):
            visible.append(item);continue
        patch=updates.get(item['id']);attr=(patch or {}).get('attribution') or {};app=appearances.get(item['id'],{})
        retained=any(c.get('retained') for c in attr.get('candidates',[]))
        if attr.get('status') in {'inferred','ambiguous','reviewed'} or (attr.get('status')=='unknown' and app.get('accepted') and retained):
            visible.append(item);allowed.add(item['id'])
    items=visible;updates={k:v for k,v in updates.items() if k in allowed}
    item_ids={i['id'] for i in items};aliases={old:new for old,new in aliases.items() if new in item_ids}
    # Explicitly preserve all cast cues (and missing retrieval reports) even on a
    # new map with no original full scan. No caster coordinates are copied.
    existing={u['id'] for u in items}
    for c in ctx['casts']:
        if c['id'] in existing:continue
        from .utility_temporal import inverse_time
        from .alignment import segments_from
        pts=inverse_time(segments_from(alignment['segments']),c['action_ms'])
        if pts is None:continue
        items.append({'id':c['id'],'category':c['category'],'player_id':c['player_id'],'ability_id':c['ability_id'],
            'cast_id':c['id'],'active_intervals':[],'geometry_frames':[],
            'evidence':[{'asset_id':config['video']['asset_id'],'video_ms':pts,'frame_ms':1000/config['video']['fps']}],
            'quality':{'status':'unknown','method':'inferred','score':0,'reason':'Raw RIB cast cue only'}})
    visual={'version':VERSION,'map_id':mid,'round_num':n,'base_digest':digest(base),'fingerprint':key,
        'utility_instances':items,'ultimate_timeline':remap_ultimates(base['ultimate_timeline'],base['alignment'],alignment['segments']),
        'alignment':alignment['segments'],'id_aliases':aliases,
        'source':{'utility_algorithm':VERSION,'alignment_version':alignment['alignment_version'],'ability_rules_version':rule_manifest()['version']},
        'coverage':{'alignment_status':alignment['status'],'alignment_diagnostics':alignment,
            'utility_scan_frames':len(scanned['samples']),'utility_tracks':len(tracks),'recovered_visual_instances':sum(i['id'].startswith('utility-') for i in items),
            'retrieval_requests':scanned['retrieval_requests'],'native_refined_tracks':len(refined),
            'utility_activation':'possible_only_until_appearance_calibration_or_manual_review',
            'review_required':True,'independent_validation':'pending','raw_rib_times_modified':False,'ultimate_numbers_recognized_again':False}}
    write_visual(mid,n,visual,root)
    combined=visual_base(base,directory)
    overlay={'version':VERSION,'map_id':mid,'round_num':n,'base_digest':digest(combined),'fingerprint':key,
             'calibration':scanned['calibration'],'updates':updates}
    write_attribution(mid,n,overlay,root)
    summary={'map_id':mid,'round':n,'status':'processed','frames':len(scanned['samples']), 'tracks':len(tracks),
        'new_visual_ids':visual['coverage']['recovered_visual_instances'],'native_refined_tracks':len(refined),
        'palette':scanned['calibration']['status'],'aliases':len(aliases),
        'inferred':sum(p['attribution']['status']=='inferred' for p in updates.values()),
        'ambiguous':sum(p['attribution']['status']=='ambiguous' for p in updates.values()),
        'possible_active':sum(bool(u.get('possible_active_intervals')) for u in items),
        'active':sum(bool(u.get('active_intervals')) for u in items),'seconds':round(time.monotonic()-started,2)}
    atomic_json(marker,{'fingerprint':key,'summary':summary});return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',nargs='+',default=PILOT_MAPS);p.add_argument('--rounds',type=int,nargs='+')
    p.add_argument('--scan-only',action='store_true');p.add_argument('--heldout-freeze',type=Path)
    p.add_argument('--workers',type=int,default=1,choices=[1,2],help='At most two independent rounds, maps remain serial')
    args=p.parse_args();cv2.setNumThreads(4)
    if any(mid not in PILOT_MAPS for mid in args.maps):
        if not args.heldout_freeze or not args.heldout_freeze.exists():
            p.error('Held-out maps require the frozen algorithm manifest')
        freeze=json.loads(args.heldout_freeze.read_text())
        if freeze.get('code_digest')!=code_digest():p.error('Code differs from held-out freeze')
    atomic_json(ROOT/'validation/utility-lifecycle-rules.json',rule_manifest())
    for mid in args.maps:
        config=json.loads((ROOT/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        rounds=[r for r in config['rounds'] if not args.rounds or r['round_num'] in args.rounds]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(process_round,config,rnd,scan_only=args.scan_only) for rnd in rounds]
            for f in as_completed(futures):print(json.dumps(f.result()),flush=True)


if __name__=='__main__':main()
