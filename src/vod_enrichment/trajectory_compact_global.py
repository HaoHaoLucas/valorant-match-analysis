"""Associate frozen detector tracklets globally, without synthesizing positions."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from collections import Counter

from .agent_names import agent_key


def solve(graph, directory, *, python=None, time_limit_s=30., top_k=1):
    from .trajectory_association_graph import solve_graph
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    graph_path, solution_path = directory/'graph.json', directory/'solution.json'
    graph_path.write_text(json.dumps(graph), encoding='utf-8')
    if python and Path(python).resolve() != Path(sys.executable).resolve():
        subprocess.run([str(python), '-m', __name__, '--graph', str(graph_path.resolve()),
            '--out', str(solution_path.resolve()), '--time-limit', str(time_limit_s),
            '--top-k', str(top_k)], check=True, cwd=Path(__file__).resolve().parents[2])
        solved = json.loads(solution_path.read_text(encoding='utf-8'))
    else:
        solved = solve_graph(graph, time_limit_s=time_limit_s, top_k=top_k)
        solution_path.write_text(json.dumps(solved), encoding='utf-8')
    if not solved['solutions']:
        raise ValueError('Global association has no feasible solution; audit preserved')
    return solved


def associate(bundle, tracklets, classifications, direct, roster, policy, directory, options):
    from .trajectory_compact_identity import bind_frame_identity
    from .trajectory_compact_association import (
        apply_native_barriers, declared_invalid_spans, cut_graph_edges, grounded_tracking)
    from .trajectory_association_graph import build_graph, materialize_tracking
    uids = {p['player_uid'] for p in roster}
    observations = bundle['observations']
    detections = {d['detection_id']: (o, d) for o in observations for d in o['detections']}
    membership = {}
    for track in tracklets:
        for sample in track['samples']:
            did = sample['detection_id']
            if did in membership:
                raise ValueError('Detection belongs to multiple anonymous tracks')
            membership[did] = track['tracklet_id']
    candidates, anchors = [], []
    for did, (obs, det) in detections.items():
        raw = classifications[did]
        bound = bind_frame_identity(raw, roster, policy)
        allowed = set(uids)
        if bound['strong_agent']:
            allowed &= {p['player_uid'] for p in roster if agent_key(p['agent']) == bound['strong_agent']}
        if raw.get('team_binding_independent') and raw.get('team_binding_evidence_ids'):
            allowed &= {p['player_uid'] for p in roster if p['team_uid'] == raw['team_uid']}
        if not obs['view_valid'] or det.get('center_plot') is None:
            continue
        row = dict(candidate_id=did, detection_id=did, round_uid=obs['round_uid'],
            video_ms=obs['video_ms'], position=det['center_plot'], center_px=det['center_px'],
            track_id=membership.get(did, did), allowed_player_uids=sorted(allowed),
            usable_for_position=bool(allowed) and raw.get('geometry_eligible') is True)
        candidates.append(row)
        uid = direct.get(did, {}).get('player_uid')
        if row['usable_for_position'] and uid and uid == bound['player_uid']:
            anchors.append(dict(source='machine_observation', evidence_id=did, player_uid=uid,
                round_uid=obs['round_uid'], video_ms=obs['video_ms'], candidate_id=did,
                position=det['center_plot'], human_confirmed=False))
    barriers = apply_native_barriers(candidates, observations, invalid_spans=declared_invalid_spans(bundle))
    graph = build_graph(candidates, roster, anchors=anchors,
        max_sample_gap_ms=options.get('max_sample_gap_ms', 250.),
        max_gap_ms=options.get('max_gap_ms', 600.),
        max_step_percent=options.get('max_step_percent', 3.),
        respect_allowed_uids=True)
    removed = cut_graph_edges(graph, barriers)
    solved = solve(graph, directory, python=options.get('solver_python'),
        time_limit_s=options.get('time_limit_s', 30.), top_k=options.get('top_k', 1))
    materialized, _ = materialize_tracking(graph, solved['solutions'][0])
    grounded, rejected = grounded_tracking(materialized, anchors)
    # Path support is made only from original clear detections, never propagated
    # outputs. Repeated pixels cannot corroborate one mistaken classification.
    combined = copy.deepcopy(direct)
    paths = {}
    counts = Counter()
    for row in grounded:
        did, uid = row['detection_id'], row['player_uid']
        evidence = row['provenance']['identity_machine_evidence_ids']
        selected, bins, hashes, frames = [], set(), set(), set()
        for eid in sorted(evidence, key=lambda e: classifications[e]['video_ms']):
            raw = classifications[eid]
            time_bin = math.floor(raw['video_ms']/policy['time_bin_ms'])
            digest, frame = raw.get('native_pixel_sha256'), raw.get('source_frame_sha256')
            if digest and time_bin not in bins and digest not in hashes and (not frame or frame not in frames):
                selected.append(eid); bins.add(time_bin); hashes.add(digest); frames.add(frame)
        supported = (len(bins) >= policy['min_support_bins']
                     and len(hashes) >= policy['min_distinct_crop_hashes'])
        if not supported:
            counts['insufficient_path_support'] += 1
            continue
        if direct.get(did, {}).get('player_uid') not in (None, uid):
            counts['direct_graph_conflict'] += 1
            continue
        combined[did] = dict(player_uid=uid, candidate_uid=uid, identity_status='candidate',
            reason='global_current_visual_path', evidence_ids=selected,
            tracklet_id='global:'+row['provenance']['path_fragment_ids'][0]+':'+uid,
            experimental_only=True, human_confirmed=False, calibrated=False, position_estimation=False)
        key = (uid, tuple(row['provenance']['path_fragment_ids']))
        path = paths.setdefault(key, dict(tracklet_id=combined[did]['tracklet_id'],
            round_uid=row['round_uid'], samples=[], player_uid=uid, evidence_ids=selected))
        path['samples'].append(dict(video_ms=row['video_ms'], detection_id=did, center_px=row['center_px']))
        counts['supported_path_detections'] += 1
    # A fallback direct claim must not create another instance of the same UID.
    # Keep the graph choice only when it is itself a contemporaneous direct claim;
    # otherwise abstain rather than deleting a contradictory direct observation.
    for obs in observations:
        for uid in uids:
            ids = [d['detection_id'] for d in obs['detections'] if combined[d['detection_id']].get('player_uid') == uid]
            if len(ids) > 1:
                raw_ids = [did for did in ids if direct[did].get('player_uid') == uid]
                keep = raw_ids[0] if len(raw_ids) == 1 else None
                for did in ids:
                    if did != keep:
                        combined[did] = dict(combined[did], player_uid=None, candidate_uid=None,
                            identity_status='unassigned', reason='global_same_frame_uid_conflict')
                        counts['collision_assignments_rejected'] += 1
    diagnostic_tracks, bindings = [], []
    for path in paths.values():
        samples = sorted(path['samples'], key=lambda s: s['video_ms'])
        # Only retained assignments may seed diagnostic transfers.
        samples = [s for s in samples if combined[s['detection_id']].get('player_uid') == path['player_uid']]
        if not samples:
            continue
        diagnostic_tracks.append(dict(tracklet_id=path['tracklet_id'], round_uid=path['round_uid'], samples=samples))
        first_evidence = min(classifications[e]['video_ms'] for e in path['evidence_ids'])
        bindings.append(dict(tracklet_id=path['tracklet_id'], player_uid=path['player_uid'],
            evidence_ids=path['evidence_ids'], backward_propagated_count=sum(s['video_ms'] < first_evidence for s in samples)))
    report = dict(backend='cp_sat_current_visual', fragments=len(graph['nodes']), edges=len(graph['edges']),
        conflicts=len(graph['conflicts']), cuts=len(graph['cuts']), barrier_edges_removed=len(removed),
        machine_anchors=len(anchors), grounded_rows=len(grounded), ungrounded_rows=len(rejected),
        solver=[{k:v for k,v in s.items() if k not in ('assignments','selected_edges')} for s in solved['solutions']],
        counts=dict(counts), position_estimation=False, reference_labels_read=False, accuracy_accepted=False)
    Path(directory, 'report.json').write_text(json.dumps(report), encoding='utf-8')
    return dict(bindings=bindings, detection_bindings=combined, diagnostic_tracklets=diagnostic_tracks,
                diagnostics=report)


def main():
    import argparse
    from .trajectory_association_graph import solve_graph
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--time-limit', type=float, default=30.)
    parser.add_argument('--top-k', type=int, default=1)
    args = parser.parse_args()
    graph = json.loads(Path(args.graph).read_text(encoding='utf-8'))
    result = solve_graph(graph, time_limit_s=args.time_limit, top_k=args.top_k)
    Path(args.out).write_text(json.dumps(result), encoding='utf-8')


if __name__ == '__main__':
    main()
