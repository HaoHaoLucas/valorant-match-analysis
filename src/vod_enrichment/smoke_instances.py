"""Offline observation grouping, before event matching; no cast-based merges."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import copy
import math
from pathlib import Path
from statistics import median

from . import store
from .schema import SmokePositionCandidate
from .smoke_dataset import read, sha256

VERSION='smoke-instances-1'
PARAMETERS={'max_gap_ms':500,'center_distance_px':5,'endpoint_iou':.55,
            'size_ratio':.65,'possible_gap_ms':5000}
PILOT=('270-m1-r2','270-m1-r3','270-m2-r2','274-m1-r14','274-m2-r16','274-m2-r21')


def code_digest():
    return sha256(Path(__file__))


def position_digest(p):
    return store.digest(SmokePositionCandidate.model_validate(p).model_dump(mode='json'))


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    areas=[max(0,x[2]-x[0])*max(0,x[3]-x[1]) for x in (a,b)]
    return intersection/max(1e-9,sum(areas)-intersection)


def shape_matches(a,b):
    sizes=[[s['box'][2]-s['box'][0],s['box'][3]-s['box'][1]] for s in (a,b)]
    return (iou(a['box'],b['box'])>=PARAMETERS['endpoint_iou'] and
            all(min(x,y)/max(x,y,1e-9)>=PARAMETERS['size_ratio'] for x,y in zip(*sizes)))


def observation_key(samples,center):
    return (samples[0]['video_ms'],samples[-1]['video_ms'],*center)


def nodes_from_artifact(artifact):
    from .smoke_yolo import stationary
    lookup={}
    for track in artifact['tracks']:
        if track['class_name'] not in {'smoke_body','cage_body'}:continue
        for run in stationary(track['samples']):
            center=[median(s['center_native'][k] for s in run) for k in (0,1)]
            lookup.setdefault(observation_key(run,center),[]).append((track,run))
    nodes=[]
    for p in artifact['positions']:
        matches=lookup.get(observation_key(p['samples'],p['center_native']),[])
        if not matches:raise ValueError(f'Missing original observations for {p["id"]}')
        track,run=matches.pop(0)
        nodes.append({'id':p['id'],'position':p,'observations':run,'center':p['center_native'],
                      'track_id':track['id'],'epoch':track['epoch'],'class_name':track['class_name'],
                      'start':run[0]['video_ms'],'end':run[-1]['video_ms'],'segment':run[0]['segment']})
    return sorted(nodes,key=lambda n:(n['start'],n['id']))


def group_nodes(nodes,frames,classes):
    """Join only unique, continuously observed continuations; gaps stay explicit."""
    frames=sorted(frames,key=lambda f:f['video_ms']);times=[f['video_ms'] for f in frames]
    edges=[];possible=[]
    for i,a in enumerate(nodes):
        for j in range(i+1,len(nodes)):
            b=nodes[j];gap=b['start']-a['end']
            if gap>PARAMETERS['possible_gap_ms']:continue
            if a['class_name']!=b['class_name'] or math.dist(a['center'],b['center'])>PARAMETERS['center_distance_px']:continue
            if not shape_matches(a['observations'][-1],b['observations'][0]):continue
            reason=None
            if gap<=0:reason='overlapping_observations'
            elif a['epoch']!=b['epoch'] or a['segment']!=b['segment']:reason='cut_or_segment_change'
            elif gap>PARAMETERS['max_gap_ms']:reason='long_gap_or_reactivation'
            else:
                bridge=frames[bisect_left(times,a['end']):bisect_right(times,b['start'])]
                if (not bridge or bridge[0]['video_ms']>a['end']+.1 or bridge[-1]['video_ms']<b['start']-.1
                        or any(y['video_ms']-x['video_ms']>500 for x,y in zip(bridge,bridge[1:]))):
                    reason='unobserved_gap'
                else:
                    for f in bridge:
                        if not f['valid'] or f['segment']!=a['segment']:
                            reason='invalid_video';break
                        nearby=[h for h in f['hits'] if classes[h['class_id']]==a['class_name']
                                and math.dist(h['center_native'],a['center'])<=5
                                and math.dist(h['center_native'],b['center'])<=5
                                and shape_matches(a['observations'][-1],h)
                                and shape_matches(h,b['observations'][0])]
                        if len(nearby)!=1:
                            reason='missing_or_multiple_detections';break
            if reason:possible.append((i,j,reason))
            else:edges.append((i,j))
    outgoing={i:[b for a,b in edges if a==i] for i in range(len(nodes))}
    incoming={i:[a for a,b in edges if b==i] for i in range(len(nodes))}
    groups=[[i] for i in range(len(nodes))];owner=list(range(len(nodes)));joins=[]
    for i,j in edges:
        if len(outgoing[i])!=1 or len(incoming[j])!=1:
            possible.append((i,j,'competing_continuations'));continue
        left,right=owner[i],owner[j]
        if left==right:continue
        # Prevent transitive drift from joining a chain of different locations.
        if any(math.dist(nodes[a]['center'],nodes[b]['center'])>5 for a in groups[left] for b in groups[right]):
            possible.append((i,j,'center_drift'));continue
        groups[left]+=groups[right]
        for k in groups[right]:owner[k]=left
        groups[right]=[]
        joins.append({'from_position_id':nodes[i]['id'],'to_position_id':nodes[j]['id'],
                      'video_window_ms':[nodes[i]['end'],nodes[j]['start']],
                      'reason':'unique_continuous_native_observations'})
    return [[nodes[i] for i in group] for group in groups if group],joins,[
        {'from_position_id':nodes[i]['id'],'to_position_id':nodes[j]['id'],'reason':reason}
        for i,j,reason in possible if owner[i]!=owner[j]]


def summarize_group(nodes,config):
    from .vision import project
    nodes=sorted(nodes,key=lambda n:(n['start'],n['id']));members=[n['position'] for n in nodes]
    observed={s['video_ms']:s for n in nodes for s in n['observations']}
    observations=sorted(observed.values(),key=lambda s:s['video_ms'])
    center=[median(s['center_native'][k] for s in observations) for k in (0,1)]
    point=project([center],config['minimap']['homography'])
    if point is None:raise ValueError('Invalid instance coordinate projection')
    selected=[observations[0],observations[len(observations)//2],observations[-1]]
    samples=[{k:s[k] for k in ('video_ms','action_ms','alignment_error_ms')}|{
        'point':point[0],'observation_error_ms':1000/config['video']['fps']} for s in selected]
    return {'id':members[0]['id'],'instance_id':'smoke-instance-'+store.digest([p['id'] for p in members])[:20],
            'member_position_ids':[p['id'] for p in members],
            'member_digests':{p['id']:position_digest(p) for p in members},
            'center_native':center,'samples':samples,'observed_frame_count':len(observations),
            'source_video_window_ms':[observations[0]['video_ms'],observations[-1]['video_ms']],
            'center_dispersion_native_px':max(math.dist(center,s['center_native']) for s in observations),
            'detection_confidence':median(s['confidence'] for s in observations),
            'class_name':nodes[0]['class_name'],
            'possible_same_instance_ids':[]}


def read_layer(directory,source_digest):
    value=read(directory/'smoke-instances.json')
    if not value:return {'status':'not_processed'}
    valid=(value.get('version')==VERSION and value.get('source_observations_digest')==source_digest
           and value.get('code_digest')==code_digest())
    return {'status':'available' if valid else 'stale','version':VERSION,
            'artifact_digest':store.digest(value),'groups':value['groups'] if valid else [],
            'possible_relations':value.get('possible_relations',[]) if valid else []}


def matching_positions(payload):
    """Read precomputed groups; source edits/deletes invalidate membership safely."""
    source=payload.get('smoke_positions',[]);by_id={p['id']:p for p in source}
    layer=payload.get('coverage',{}).get('smoke_instances',{})
    if layer.get('status')!='available':return source,{'status':layer.get('status','not_processed'),'conflicts':[]}
    groups=layer.get('groups',[]);seen=set();result=[];conflicts=[]
    flattened=[pid for g in groups for pid in g['member_position_ids']]
    if len(flattened)!=len(set(flattened)):
        return source,{'status':'stale','conflicts':['Duplicate instance membership']}
    for group in groups:
        ids=group['member_position_ids'];members=[by_id[i] for i in ids if i in by_id]
        if (len(members)!=len(ids) or any(position_digest(p)!=group['member_digests'].get(p['id'])
                or p['quality'].get('method')=='manual' or p['association']['status']=='reviewed' for p in members)):
            conflicts.append({'instance_id':group['instance_id'],'member_position_ids':ids,
                              'reason':'观测已修改或删除，原合并关系暂停使用；人工修正已保留。'})
            continue
        if len(ids)==1:
            combined=copy.deepcopy(members[0])
        else:
            combined=copy.deepcopy(members[0])
            combined.update(samples=group['samples'],center_native=group['center_native'],
                center_dispersion_native_px=group['center_dispersion_native_px'],
                detection_confidence=group['detection_confidence'])
            combined['evidence']=list({store.digest(e):e for p in members for e in p['evidence']}.values())
            combined['legacy_ids']=sorted(set(ids[1:]+[v for p in members for v in p.get('legacy_ids',[])]))
            # Match once, at the instance's first observation. Later fragments
            # must not turn later casts into new origins for an existing smoke.
            paths=[p for p in members if p.get('supporting_path_ids') and p['association']['status']=='inferred']
            if paths:
                combined['supporting_path_ids']=sorted({v for p in paths for v in p['supporting_path_ids']})
                candidates=sorted({v for p in paths for v in p['association']['candidate_cast_ids']})
                combined['association']=dict(paths[0]['association'],candidate_cast_ids=candidates,
                    status='inferred' if len(candidates)==1 else 'ambiguous')
            combined['center_basis']='native_edge_refined' if all(p.get('center_basis')=='native_edge_refined' for p in members) else 'box_center_estimate'
        combined.update(instance_id=group['instance_id'],member_position_ids=ids,
            observed_frame_count=group['observed_frame_count'],possible_same_instance_ids=group['possible_same_instance_ids'])
        result.append(combined);seen.update(ids)
    result.extend(p for p in source if p['id'] not in seen)
    result.sort(key=lambda p:(p['samples'][0]['video_ms'],p['id']))
    return result,{'status':'partial_review_conflict' if conflicts else 'available','version':VERSION,'conflicts':conflicts}


def process(key,root=store.ROOT):
    from . import smoke_artifacts
    mid,n=key.rsplit('-r',1);number=int(n);directory=store.round_dir(mid,number,root)
    # Only published development observations. Never open sealed predictions.
    trial=root/'yolo/circle-trial';windows=read(trial/'windows.json')
    if windows and any(w['id']==key for w in windows['windows']):
        reference=read(trial/'reference-freeze.json')
        if (not reference or store.digest(reference['reference'])!=reference.get('reference_sha256')
                or reference['reference'].get('windows_digest')!=store.digest(windows)):
            raise ValueError('Reference window remains sealed')
    artifact=read(directory/'yolo-smoke.json')
    if not artifact:raise ValueError('Published YOLO observations required')
    cfg=read(root/'configs'/f'{mid}.json');base,_=store.load(mid,number,root)
    if artifact['input_digest']!=smoke_artifacts.signature(base,cfg,root):raise ValueError('YOLO observations are stale')
    source_digest=store.digest(artifact);current=read(directory/'smoke-instances.json')
    cache=root/'yolo/cache'/f'{key}-{artifact["fingerprint"]}.json'
    cache_digest=sha256(cache)
    if (current and current.get('source_observations_digest')==source_digest
            and current.get('code_digest')==code_digest() and current.get('cache_sha256')==cache_digest):return current
    frames=read(cache);nodes=nodes_from_artifact(artifact)
    groups,joins,possible=group_nodes(nodes,frames,artifact['model_classes'])
    summaries=[summarize_group(g,cfg) for g in groups]
    owner={p:g for g in summaries for p in g['member_position_ids']}
    for relation in possible:
        a,b=owner[relation['from_position_id']],owner[relation['to_position_id']]
        if b['id'] not in a['possible_same_instance_ids']:a['possible_same_instance_ids'].append(b['id'])
        if a['id'] not in b['possible_same_instance_ids']:b['possible_same_instance_ids'].append(a['id'])
    value={'version':VERSION,'map_id':mid,'round_num':number,'code_digest':code_digest(),
           'source_observations_digest':source_digest,'cache_sha256':cache_digest,'parameters':PARAMETERS,
           'raw_position_count':len(nodes),'instance_count':len(summaries),'groups':summaries,
           'joins':joins,'possible_relations':possible,'acceptance':'development_candidate',
           'grouping_uses_rib_assignments':False}
    with store.locked(directory):
        if store.digest(read(directory/'yolo-smoke.json'))!=source_digest:raise store.ConflictError('Observations changed during grouping')
        store.atomic_json(directory/'smoke-instance-generations'/f'{store.digest(value)}.json',value)
        store.atomic_json(directory/'smoke-instances.json',value)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--rounds',nargs='+',default=PILOT)
    args=parser.parse_args();rows=[]
    for key in args.rounds:
        value=process(key)
        row={'round':key,'raw_positions':value['raw_position_count'],'instances':value['instance_count'],
             'joins':len(value['joins']),'possible_relations':len(value['possible_relations'])}
        rows.append(row);print(row,flush=True)
    store.atomic_json(store.ROOT/'yolo/circle-trial/instance-pilot.json',{'version':VERSION,'rounds':rows,
        'accuracy_evaluated':False,'sealed_predictions_read':False})


if __name__=='__main__':main()
