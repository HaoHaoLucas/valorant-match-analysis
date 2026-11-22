"""CPU-only association of anonymous native tracker paths with frozen compact identities.

Old tracker identity hints are removed. Only paths connected to current compact
machine observations are published for reconstruction; these remain unconfirmed
hypotheses, never human initialization or independently validated trajectories.
"""
from __future__ import annotations
import argparse
import bisect
import math
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

from .agent_names import agent_key
from .trajectory_association_graph import (build_graph, solve_graph, materialize_tracking,
                                            machine_observation_anchors)

IDENTITY_KEYS = frozenset(('player_uid','player_uids','candidate_uid','candidate_uids','seed',
    'anchor','original_tracker_seed','original_player_uid','identity_evidence','identity_source',
    'human_initialization','initialization_anchors','identity_machine_evidence_ids',
    'identity_anchor_evidence_ids','identity_machine_anchor_pts_ms','soft_identity_hints'))


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')


def anonymize_candidates(rows):
    """Remove old identity/seed metadata recursively while keeping native geometry/gates."""
    def scrub(value):
        if isinstance(value,dict):
            return {k:scrub(v) for k,v in value.items() if k not in IDENTITY_KEYS and not k.startswith('identity_')}
        if isinstance(value,list):
            return [scrub(v) for v in value]
        return copy.deepcopy(value)
    result=[]
    for i,raw in enumerate(rows):
        if raw.get('group_id') or raw.get('member_uids'):
            raise ValueError('Grouped candidates require fresh grounded membership; use anonymous no-group tracker input')
        row=scrub(raw)
        row['candidate_id']=row.get('candidate_id',f'candidate-{i}')
        result.append(row)
    if len({r['candidate_id'] for r in result})!=len(result):
        raise ValueError('Duplicate raw candidate_id')
    return result


def declared_invalid_spans(bundle):
    return [dict(span,round_uid=rid) for rid,context in bundle.get('rounds',{}).items()
        for field in ('invalid_views','registration_interruptions') for span in context.get(field,[])]


def apply_native_barriers(candidates, validity, *, invalid_spans=()):
    """Invalid/cut facts split sparse paths even without a candidate at the cut PTS."""
    points={}
    for frame in validity:
        if (frame.get('cut') is True or frame.get('view_valid') is False
                or frame.get('layout_valid') is False or frame.get('registration_valid') is False):
            points.setdefault(frame['round_uid'],set()).add(frame['video_ms'])
    barriers={rid:set(times) for rid,times in points.items()}
    intervals={}
    for span in invalid_spans:
        start=span.get('start_ms',span.get('start_video_ms'))
        end=span.get('end_ms',span.get('end_video_ms'))
        if not isinstance(start,(int,float)) or not math.isfinite(start) or start<0:
            raise ValueError('Invalid declared barrier span start')
        if end is not None and (not isinstance(end,(int,float)) or not math.isfinite(end) or end<=start):
            raise ValueError('Invalid declared barrier span end')
        rid=span['round_uid']
        intervals.setdefault(rid,[]).append((start,end))
        barriers.setdefault(rid,set()).add(start)
        if end is not None:
            barriers[rid].add(end)
    ordered={rid:sorted(times) for rid,times in barriers.items()}
    for row in candidates:
        rid,pts=row['round_uid'],row['video_ms']
        if (pts in points.get(rid,set()) or any(start<=pts and (end is None or pts<end)
                for start,end in intervals.get(rid,[]))):
            row.update(usable_for_position=False,rejection_reason='explicit_native_validity_barrier')
        if ordered.get(rid):
            # Split source tracker queries before build_graph so a sparse 50/150
            # pair cannot occupy one fragment across an unobserved cut at100.
            row['native_source_track_id']=row.get('track_id',row['candidate_id'])
            row['track_id']=str(row['native_source_track_id'])+':validity-segment:'+str(bisect.bisect_right(ordered[rid],pts))
    return barriers


def cut_graph_edges(graph, barriers):
    nodes={n['fragment_id']:n for n in graph['nodes']}
    removed=[]
    kept=[]
    for edge in graph['edges']:
        left,right=nodes[edge['source']],nodes[edge['target']]
        if any(left['end_ms']<=pts<=right['start_ms'] for pts in barriers.get(left['round_uid'],set())):
            removed.append(dict(edge,reason='explicit_native_validity_barrier'))
        else:
            kept.append(edge)
    graph['edges']=kept
    return removed


def grounded_tracking(rows,anchors):
    """No arbitrary solver UID is publishable without same-UID current machine evidence."""
    evidence={}
    for anchor in anchors:
        evidence.setdefault(anchor['evidence_id'],set()).add(anchor['player_uid'])
    kept,rejected=[],[]
    for original in rows:
        row=copy.deepcopy(original)
        ids=row.get('provenance',{}).get('identity_machine_evidence_ids',[])
        valid=[eid for eid in ids if row.get('player_uid') in evidence.get(eid,set())]
        if not valid or set(valid)!=set(ids):
            rejected.append(dict(candidate_id=row.get('candidate_id'),video_ms=row.get('video_ms'),
                player_uid=row.get('player_uid'),reason='no_current_same_uid_machine_path_evidence'))
            continue
        row.update(human_confirmed=False,experimental_only=True)
        row.setdefault('provenance',{}).update(identity_machine_evidence_ids=sorted(set(valid)),
            identity_uncertainty='compact_machine_path_hypothesis',human_confirmed=False,
            probability_calibrated=False)
        kept.append(row)
    return kept,rejected


def states_with_identity(bundle, bindings):
    """Keep frozen HUD life; replace only positional/identity hypotheses explicitly."""
    result = copy.deepcopy(bundle)
    observations = {o['video_ms']: o for o in result['observations']}
    for state in result['states']:
        obs = observations[state['video_ms']]
        by_uid = {}
        for d in obs['detections']:
            b = bindings.get(d['detection_id'], {})
            if b.get('player_uid'):
                by_uid.setdefault(b['player_uid'], []).append(d)
        for player in state['players']:
            player.update(identity_status='unassigned', position=None, detection_ids=[],
                anchor_state_ids=[], obs_status=None if player['life_state']=='dead' else 'unknown', identity_conf=None,
                unknown_reason='compact_identity_unresolved', rule_version=None)
            matches = by_uid.get(player['player_uid'], [])
            if not obs['view_valid'] or player['life_state'] == 'dead' or len(matches) != 1:
                continue
            det = matches[0]
            player.update(identity_status='assigned', detection_ids=[det['detection_id']],
                          rule_version='experimental_compact_identity_candidate')
            if player['life_state'] == 'alive' and det.get('center_plot') is not None:
                player.update(obs_status='observed', position=det['center_plot'], unknown_reason=None)
    return result


def direct_anchor_bundle(bundle,direct,classifications,roster,policy):
    """Anchor only contemporaneous clear raw classification and same-UID direct binding."""
    result=copy.deepcopy(bundle)
    roster_by_uid={p['player_uid']:p for p in roster}
    counts=Counter()
    for state in result['states']:
        for player in state['players']:
            accepted=[]
            for did in player.get('detection_ids',[]):
                bound,raw=direct.get(did,{}),classifications.get(did,{})
                uid=player['player_uid']; probs=raw.get('identity_probabilities',{})
                ordered=sorted(probs.items(),key=lambda pair:pair[1],reverse=True)
                strong=bool(ordered and ordered[0][1]>=policy['score_threshold']
                    and ordered[0][1]-(ordered[1][1] if len(ordered)>1 else 0)>=policy['margin_threshold']
                    and raw.get('readability_probability',0)>=policy['readability_threshold']
                    and raw.get('geometry_eligible') is True
                    and raw.get('video_ms')==state['video_ms'])
                agent=agent_key(ordered[0][0]) if ordered else None
                target=roster_by_uid.get(uid,{})
                team_needed=sum(agent_key(p.get('agent'))==agent for p in roster)>1
                team_valid=(raw.get('team_binding_independent') is True
                    and bool(raw.get('team_binding_evidence_ids')) and raw.get('team_uid')==target.get('team_uid'))
                team_conflict=(raw.get('team_binding_independent') is True
                    and bool(raw.get('team_binding_evidence_ids')) and raw.get('team_uid')!=target.get('team_uid'))
                if (strong and agent==agent_key(target.get('agent')) and bound.get('player_uid')==uid
                        and agent_key(bound.get('strong_agent'))==agent and not team_conflict and (not team_needed or team_valid)):
                    accepted.append(did);counts['raw_direct_detection_ids_kept']+=1
                else:
                    counts['propagated_or_nonclear_detection_ids_excluded']+=1
            player['detection_ids']=accepted
            if not accepted:
                player.update(identity_status='unassigned',position=None,anchor_state_ids=[],
                    obs_status=None if player['life_state']=='dead' else 'unknown',
                    unknown_reason=None if player['life_state']=='dead' else 'not_raw_direct_identity_anchor')
    return result,dict(counts)


def display_reconstruction(reconstruction):
    """Reduce repeated provenance for HTML only; canonical evidence remains untouched."""
    result={k:copy.deepcopy(v) for k,v in reconstruction.items() if k!='frames'}
    result['provenance']={**result.get('provenance',{}),
        'display_only_reduced_provenance':True,'canonical_evidence_file':'reconstruction.json'}
    result['frames']=[]
    for frame in reconstruction['frames']:
        reduced={k:copy.deepcopy(v) for k,v in frame.items() if k!='players'}
        reduced['players']=[]
        for player in frame['players']:
            row={k:copy.deepcopy(v) for k,v in player.items() if k!='provenance'}
            provenance=player.get('provenance',{})
            row['provenance']=dict(canonical_evidence_file='reconstruction.json',frame_id=frame['frame_id'],
                player_uid=player['player_uid'],display_only_reduced_provenance=True,
                method=provenance.get('method'),identity_machine_evidence_count=len(provenance.get('identity_machine_evidence_ids',[])),
                position_evidence_count=len(provenance.get('evidence_ids',[])),human_confirmed=False)
            reduced['players'].append(row)
        result['frames'].append(reduced)
    return result


def run(predictions,tracking,validity,config,out,*,key,compact_frozen=None,direct_bindings=None,classifications=None,top_k=5,time_limit=30.):
    from .trajectory_schema import TrajectoryBundle
    from .trajectory_reconstruction_solver import reconstruct_bundle
    from .trajectory_reconstruction_schema import validate_reconstruction
    from .trajectory_reconstruction_review import review
    from .trajectory_reconstruction import map_image
    paths={name:Path(value).resolve() for name,value in
           [('predictions',predictions),('tracking',tracking),('validity',validity),('config',config)]}
    frozen_path=Path(compact_frozen).resolve() if compact_frozen else paths['predictions'].parent/'frozen.json'
    if not direct_bindings:
        raise ValueError('Final association requires raw --direct-bindings')
    paths['direct_bindings']=Path(direct_bindings).resolve()
    paths['classifications']=Path(classifications).resolve() if classifications else paths['direct_bindings'].parent/'classification.json'
    frozen=read(frozen_path)
    hashes={name:file_sha256(path) for name,path in paths.items()}
    if frozen['predictions_sha256']!=hashes['predictions']:
        raise ValueError('Predictions do not match frozen compact video receipt')
    frozen_config=[digest for path,digest in frozen.get('inputs',{}).items() if Path(path).resolve()==paths['config']]
    if frozen_config != [hashes['config']]:
        raise ValueError('Config does not match frozen compact video inputs')
    hashes['compact_frozen']=file_sha256(frozen_path)
    output=Path(out).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty association directory')
    output.mkdir(parents=True,exist_ok=True)
    bundle=read(paths['predictions'])[key]
    TrajectoryBundle.model_validate(bundle)
    raw=read(paths['tracking']); raw=raw[key] if isinstance(raw,dict) and key in raw else raw
    if not isinstance(raw,list):
        raise ValueError('Tracking must be candidate list or keyed candidate lists')
    cfg=read(paths['config']); source=cfg['sources'][key.split(':',1)[0]]
    roster=source.get('roster') or [dict(player_uid=uid) for uid in sorted({p['player_uid'] for s in bundle['states'] for p in s['players']})]
    anonymous=anonymize_candidates(raw)
    round_ids=set(bundle['rounds'])
    anonymous=[r for r in anonymous if r['round_uid'] in round_ids]
    if not anonymous:
        raise ValueError('No native candidates for selected round')
    valid_rows=read(paths['validity'])
    if isinstance(valid_rows,dict):
        valid_rows=valid_rows.get(key,valid_rows.get('frames',[]))
    valid_rows=[r for r in valid_rows if r['round_uid'] in round_ids]
    if not valid_rows:
        raise ValueError('Native frame validity/PTS timeline is required')
    barriers=apply_native_barriers(anonymous,[*valid_rows,*bundle.get('observations',[])],
        invalid_spans=declared_invalid_spans(bundle))
    # Temporal summaries can clear a strong direct observation. Rebuild from raw
    # direct claims before filtering, never let those summaries suppress anchors.
    direct=read(paths['direct_bindings'])
    anchor_source,anchor_filter=direct_anchor_bundle(states_with_identity(bundle,direct),direct,
        read(paths['classifications']),roster,cfg['identity_policy'])
    TrajectoryBundle.model_validate(anchor_source)
    anchors=machine_observation_anchors(anchor_source,anonymous)
    if any(a['source']!='machine_observation' or a.get('human_confirmed') for a in anchors):
        raise ValueError('Only current compact machine observations may anchor this graph')
    graph=build_graph(anonymous,roster,anchors=anchors)
    removed_edges=cut_graph_edges(graph,barriers)
    assert not any(n['human_anchors'] or n['soft_identity_hints'] for n in graph['nodes'])
    solved=solve_graph(graph,top_k=top_k,time_limit_s=time_limit)
    graph['solver']=solved
    write(output/'graph.json',graph)
    write(output/'new-machine-anchors.json',anchors)
    write(output/'native-barrier-edges.json',removed_edges)
    if not solved['solutions']:
        raise ValueError('No feasible graph solution; graph audit preserved')
    materialized,changes=materialize_tracking(graph,solved['solutions'][0])
    grounded,ungrounded=grounded_tracking(materialized,anchors)
    write(output/'tracking.json',{key:grounded})
    write(output/'ungrounded-assignments.json',ungrounded)
    write(output/'identity-changes.json',changes)
    # Preserve native validity, unknowns and conditional-life semantics using existing schema.
    reconstruction=reconstruct_bundle(bundle,
        timeline_pts_ms=[dict(round_uid=r['round_uid'],video_ms=r['video_ms']) for r in valid_rows],
        tracking_candidates=grounded,config=dict(run_id='compact-machine-association',
            map_uid=key.split(':',1)[0],roster=roster,schema_version='trajectory-reconstruction-2',
            frame_validity=valid_rows,initialization_anchors=[],association_backend='cp_sat'))
    reconstruction=validate_reconstruction(reconstruction)
    write(output/'reconstruction.json',reconstruction)
    display=validate_reconstruction(display_reconstruction(reconstruction))
    write(output/'display-reconstruction.json',display)
    review(display,output/'review.html',video_src=source.get('media_path'),
           map_image_src=map_image(source),registration=source.get('registration'))
    all_players=[p for f in reconstruction['frames'] for p in f['players']]
    backward=[r for r in grounded if r['provenance'].get('identity_machine_anchor_pts_ms')
              and r['video_ms']<min(r['provenance']['identity_machine_anchor_pts_ms'])]
    report=dict(key=key,input_sha256=hashes,input_paths={k:str(v) for k,v in paths.items()},
        compact_frozen=str(frozen_path),raw_candidates=len(raw),anonymous_candidates=len(anonymous),
        new_machine_anchors=len(anchors),anchor_filter=anchor_filter,raw_direct_anchors_only=True,fragments=len(graph['nodes']),temporal_edges=len(graph['edges']),
        collisions=len(graph['conflicts']),collision_kinds=dict(Counter(c['kind'] for c in graph['conflicts'])),
        native_barrier_edge_removals=len(removed_edges),unresolved_anchors=graph['unresolved_anchors'],top_k_requested=top_k,top_k_returned=solved['top_k_returned'],
        solutions=[{k:v for k,v in s.items() if k not in ('assignments','selected_edges')} for s in solved['solutions']],
        materialized_rows=len(materialized),grounded_tracking_rows=len(grounded),ungrounded_rows=len(ungrounded),
        grounded_player_frame_records=len({(r['round_uid'],r['video_ms'],r['player_uid']) for r in grounded}),
        grounded_player_frame_fraction=len({(r['round_uid'],r['video_ms'],r['player_uid']) for r in grounded})/(len(valid_rows)*len(roster)),
        grounded_native_pts=len({r['video_ms'] for r in grounded}),native_frames=len(valid_rows),
        grounded_path_coverage_fraction=len({r['video_ms'] for r in grounded})/len(valid_rows),
        backward_evidence_rows=len(backward),backward_max_ms=max((min(r['provenance']['identity_machine_anchor_pts_ms'])-r['video_ms'] for r in backward),default=0),
        reconstructed_sources=dict(Counter(str(p.get('position_source')) for p in all_players)),
        human_initialization=False,human_confirmed=False,experimental_only=True,calibrated=False,
        training_performed=False,gpu_tracking_performed=False,accuracy_accepted=False,
        limitations=['Solver alternatives are machine hypotheses; grounding is provenance, not accuracy.',
            'Prior-only reconstruction positions are excluded from grounded path coverage.',
            'Old UID hints and tracker seed identity were removed; grouped input requires fresh membership evidence.'])
    for name,path in paths.items():
        if file_sha256(path)!=hashes[name]:
            raise ValueError('Input changed during compact association')
    if file_sha256(frozen_path)!=hashes['compact_frozen']:
        raise ValueError('Compact frozen receipt changed')
    report['source_code_sha256']={name:file_sha256(Path(__file__).with_name(name)) for name in
        ('trajectory_compact_association.py','trajectory_association_graph.py','trajectory_reconstruction_solver.py')}
    write(output/'report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','tracking','validity','config','out','key'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--compact-frozen');p.add_argument('--direct-bindings',required=True);p.add_argument('--classifications');p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--time-limit',type=float,default=30.)
    a=p.parse_args();print(json.dumps(run(a.predictions,a.tracking,a.validity,a.config,a.out,
        key=a.key,compact_frozen=a.compact_frozen,direct_bindings=a.direct_bindings,classifications=a.classifications,top_k=a.top_k,time_limit=a.time_limit)))

if __name__=='__main__':
    main()
