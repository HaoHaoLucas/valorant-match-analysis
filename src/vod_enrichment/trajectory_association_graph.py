"""Anonymous short fragments and selectable temporal edges (development evidence).

Native PTS are never rounded. A selected path is a hypothesis, not a human label.
Only explicitly evidenced groups have capacity greater than one.
"""
from __future__ import annotations

import copy
import math
from collections import defaultdict


def machine_observation_anchors(bundle, candidates, *, max_pts_delta_ms=17., spatial_radius=3.):
    """Explicitly map sparse machine observations to a unique decoded candidate.

    Both original and mapped PTS are retained. Ambiguous crossings are skipped.
    """
    by_round = defaultdict(list)
    for c in candidates:
        if c.get('usable_for_position', True):
            by_round[c['round_uid']].append(c)
    observations = {(o['round_uid'], o['video_ms']): o for o in bundle.get('observations', []) if o.get('view_valid') is True}
    anchors = []
    for state in bundle.get('states', []):
        obs = observations.get((state['round_uid'], state['video_ms']))
        if not obs:
            continue
        detections = {d['detection_id']: d for d in obs.get('detections', [])}
        owners = defaultdict(set)
        for p in state['players']:
            for did in p.get('detection_ids', []):
                owners[did].add(p['player_uid'])
        nearby = [c for c in by_round[state['round_uid']] if abs(c['video_ms']-state['video_ms']) <= max_pts_delta_ms]
        if not nearby:
            continue
        native_pts = min({c['video_ms'] for c in nearby}, key=lambda t: abs(t-state['video_ms']))
        nearby = [c for c in nearby if c['video_ms'] == native_pts]
        for did, members in owners.items():
            d = detections.get(did)
            if len(members) != 1 or not d or not d.get('center_plot'):
                continue
            ranked = sorted((math.dist(c['position'], d['center_plot']), c['candidate_id'], c) for c in nearby)
            if not ranked or ranked[0][0] > spatial_radius or len(ranked) > 1 and ranked[1][0]-ranked[0][0] < .5:
                continue
            candidate = ranked[0][2]
            anchors.append(dict(source='machine_observation', evidence_id=did,
                                player_uid=next(iter(members)), round_uid=state['round_uid'],
                                video_ms=state['video_ms'], native_video_ms=native_pts,
                                native_mapping_delta_ms=native_pts-state['video_ms'],
                                candidate_id=candidate['candidate_id'], position=candidate['position'],
                                human_confirmed=False))
    return anchors


def build_graph(candidates, roster, *, anchors=(), max_fragment_ms=1000.,
                max_gap_ms=2000., max_step_percent=8., collision_percent=.8, max_successors=5,
                max_sample_gap_ms=100., respect_allowed_uids=False):
    uids = sorted(p['player_uid'] if isinstance(p, dict) else p for p in roster)
    if len(uids) != 10 or len(set(uids)) != 10:
        raise ValueError('Graph requires the fixed ten-player roster')
    tracks = defaultdict(list)
    for i, original in enumerate(candidates):
        c = copy.deepcopy(original)
        c.setdefault('candidate_id', f'candidate-{i}')
        xy, t = c.get('position'), c.get('video_ms')
        if (not isinstance(xy, (list, tuple)) or len(xy) != 2 or
                not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 100 for v in xy)
                or not isinstance(t, (int, float)) or not math.isfinite(t)):
            raise ValueError('Graph candidate requires native PTS and finite plot position')
        tracks[c['round_uid'], c.get('track_id', c['candidate_id'])].append(c)
    bound_samples, unresolved_anchors = defaultdict(list), []
    all_samples = [c for ss in tracks.values() for c in ss if c.get('usable_for_position', True)]
    for anchor in anchors:
        if anchor.get('scope') == 'map_identity':
            continue
        if not anchor.get('evidence_id') or anchor.get('player_uid') not in uids:
            raise ValueError('Identity anchor needs roster UID and evidence ID')
        # Exact decoded PTS, or an explicitly recorded native mapping, is required.
        target_pts = anchor.get('native_video_ms', anchor['video_ms'])
        matches = [c for c in all_samples if c['round_uid'] == anchor['round_uid']
                   and abs(c['video_ms']-target_pts) < .001
                   and math.dist(c['position'], anchor['position']) < 2.
                   and (not anchor.get('candidate_id') or c['candidate_id'] == anchor['candidate_id'])]
        if len(matches) == 1:
            bound_samples[matches[0]['candidate_id']].append(copy.deepcopy(anchor))
        else:
            unresolved_anchors.append(dict(evidence_id=anchor['evidence_id'], matching_candidates=len(matches),
                                           reason='ambiguous_or_missing_exact_native_match'))
    nodes, cuts = [], []
    for (rid, tid), samples in sorted(tracks.items()):
        segment = []
        def flush():
            if not segment:
                return
            members = sorted(set(segment[0].get('member_uids', [])))
            group_id = segment[0].get('group_id')
            evidence = sorted({eid for sample in segment for eid in sample.get('group_evidence_ids', [])})
            group = bool(group_id and len(members) > 1 and all(s.get('group_evidence_ids') for s in segment))
            if group_id and not group:
                raise ValueError('Group capacity requires explicit members and group evidence')
            hints = sorted({u for c in segment for u in ([c['player_uid']] if c.get('player_uid') else c.get('candidate_uids', []))})
            node = dict(fragment_id=f'fragment-{len(nodes):06d}', round_uid=rid,
                        source_track_id=tid, start_ms=segment[0]['video_ms'], end_ms=segment[-1]['video_ms'],
                        start_position=segment[0]['position'], end_position=segment[-1]['position'],
                        capacity=len(members) if group else 1, candidate_uids=members if group else uids,
                        soft_identity_hints=hints, samples=copy.deepcopy(segment), human_anchors=[], machine_anchors=[])
            if respect_allowed_uids:
                allowed = set(node['candidate_uids'])
                for sample in segment:
                    allowed &= set(sample.get('allowed_player_uids', uids))
                node['candidate_uids'] = sorted(allowed)
            if group:
                node.update(group_id=group_id, member_uids=members, group_evidence_ids=evidence)
            nodes.append(node)
            segment.clear()
        for c in sorted(samples, key=lambda c: c['video_ms']):
            if not c.get('usable_for_position', True):
                flush()
                cuts.append(dict(round_uid=rid, track_id=tid, video_ms=c['video_ms'], reason='local_gate_rejected'))
                continue
            if segment:
                delta = c['video_ms']-segment[-1]['video_ms']
                reason = ('duplicate_or_gap' if delta <= 0 or delta > max_sample_gap_ms else
                          'motion_discontinuity' if math.dist(c['position'], segment[-1]['position']) > max_step_percent else
                          'short_fragment_boundary' if c['video_ms']-segment[0]['video_ms'] >= max_fragment_ms else None)
                if (c.get('group_id') != segment[-1].get('group_id') or
                        set(c.get('member_uids', [])) != set(segment[-1].get('member_uids', []))):
                    reason = 'group_membership_changed'
                if respect_allowed_uids:
                    prior_allowed = set(uids)
                    for sample in segment:
                        prior_allowed &= set(sample.get('allowed_player_uids', uids))
                    if not prior_allowed & set(c.get('allowed_player_uids', uids)):
                        reason = 'current_visual_identity_conflict_split'
                # A human anchor is local in time. Split before contradictory confirmed UIDs.
                prior_human = {a['player_uid'] for s in segment for a in bound_samples[s['candidate_id']]
                               if a.get('source') == 'human_initialization'}
                local_human = {a['player_uid'] for a in bound_samples[c['candidate_id']] if a.get('source') == 'human_initialization'}
                if prior_human and local_human and prior_human != local_human:
                    reason = 'conflicting_human_anchor_split'
                if reason:
                    flush()
                    cuts.append(dict(round_uid=rid, track_id=tid, video_ms=c['video_ms'], reason=reason))
            segment.append(c)
        flush()
    for node in nodes:
        for s in node['samples']:
            for a in bound_samples[s['candidate_id']]:
                node['human_anchors' if a.get('source') == 'human_initialization' else 'machine_anchors'].append(copy.deepcopy(a))
        bound = {a['player_uid'] for a in node['human_anchors']}
        if len(bound) > node['capacity']:
            raise ValueError('Contradictory anchors require a fragment split')
        if not bound <= set(uids):
            raise ValueError('Anchor UID outside roster')
    edges, conflicts = [], []
    ordered_nodes = sorted(nodes, key=lambda n: (n['round_uid'], n['start_ms']))
    for i, left in enumerate(ordered_nodes):
        possible_edges = []
        for right in ordered_nodes[i+1:]:
            if left['round_uid'] != right['round_uid']:
                break
            if right['start_ms']-left['end_ms'] > max_gap_ms:
                break
            a, b = sorted((left, right), key=lambda n: n['start_ms'])
            overlap = a['end_ms'] >= b['start_ms']
            if overlap:
                conflicts.append(dict(left=a['fragment_id'], right=b['fragment_id'], kind='same_uid_overlap'))
                # A common pixel trace is one resource even if multiple tracker queries follow it.
                samples = {s['video_ms']: s['position'] for s in a['samples']}
                distances = [math.dist(samples[s['video_ms']], s['position']) for s in b['samples'] if s['video_ms'] in samples]
                if distances and sum(d <= collision_percent for d in distances)/len(distances) >= .5 and not (a.get('group_id') or b.get('group_id')):
                    conflicts.append(dict(left=a['fragment_id'], right=b['fragment_id'], kind='shared_pixel_resource'))
            else:
                gap = b['start_ms']-a['end_ms']
                distance = math.dist(a['end_position'], b['start_position'])
                if gap <= max_gap_ms and distance <= max_step_percent + gap*.006:
                    possible_edges.append(dict(source=a['fragment_id'], target=b['fragment_id'],
                                      gap_ms=gap, distance_percent=distance, cost=distance*.15+.1,
                                      evidence='native_fragment_motion', selectable=True))
        for edge in sorted(possible_edges, key=lambda e: (e['cost'], e['gap_ms'], e['target']))[:max_successors]:
            edges.append(dict(edge, edge_id=f'edge-{len(edges):06d}'))
    return dict(schema_version='trajectory-association-graph-1', roster=uids, nodes=nodes, edges=edges,
                conflicts=conflicts, cuts=cuts, unresolved_anchors=unresolved_anchors,
                max_successors=max_successors, probabilities_calibrated=False, accuracy_accepted=False)


def solve_graph(graph, *, top_k=5, time_limit_s=15.):
    """CP-SAT path model; edge variables are choices, not forced pairwise ANDs."""
    import time
    from ortools.sat.python import cp_model
    if top_k < 1 or time_limit_s <= 0:
        raise ValueError('Invalid graph solving budget')
    model = cp_model.CpModel()
    nodes = {n['fragment_id']: n for n in graph['nodes']}
    x = {(fid, uid): model.new_bool_var(f'x_{fid}_{uid}') for fid, n in nodes.items() for uid in n['candidate_uids']}
    y, objective = {}, []
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for fid, n in nodes.items():
        model.add(sum(x[fid, u] for u in n['candidate_uids']) <= n['capacity'])
        for a in n['human_anchors']:
            model.add(x[fid, a['player_uid']] == 1)
        for uid in n['candidate_uids']:
            # Old bindings are weak hints, never hard identities.
            hint_reward = 15 if uid in n['soft_identity_hints'] else 0
            hint_reward += 60*sum(a['player_uid'] == uid for a in n.get('machine_anchors', []))
            objective.append((-100-hint_reward)*x[fid, uid])
    for edge in graph['edges']:
        a, b = edge['source'], edge['target']
        for uid in sorted(set(nodes[a]['candidate_uids']) & set(nodes[b]['candidate_uids'])):
            var = model.new_bool_var(f'y_{edge["edge_id"]}_{uid}')
            y[edge['edge_id'], uid] = var
            model.add(var <= x[a, uid]); model.add(var <= x[b, uid])
            outgoing[a, uid].append(var); incoming[b, uid].append(var)
            objective.append((int(round(10*edge['cost']))-50)*var)
    for fid, uid in x:
        model.add(sum(incoming[fid, uid]) <= x[fid, uid])
        model.add(sum(outgoing[fid, uid]) <= x[fid, uid])
    for c in graph['conflicts']:
        a, b = c['left'], c['right']
        if c['kind'] == 'shared_pixel_resource':
            model.add(sum(x[a, u] for u in nodes[a]['candidate_uids'])+sum(x[b, u] for u in nodes[b]['candidate_uids']) <= 1)
        else:
            for uid in set(nodes[a]['candidate_uids']) & set(nodes[b]['candidate_uids']):
                model.add(x[a, uid]+x[b, uid] <= 1)
    model.minimize(sum(objective))
    # Supply a complete resource-compatible warm start rather than an empty path.
    if not any(n['human_anchors'] for n in nodes.values()):
        blocked_uid, resource_conflict = defaultdict(set), defaultdict(set)
        for c in graph['conflicts']:
            a, b = c['left'], c['right']
            target = resource_conflict if c['kind'] == 'shared_pixel_resource' else blocked_uid
            target[a].add(b); target[b].add(a)
        warm = defaultdict(set)
        for fid, n in sorted(nodes.items(), key=lambda pair: pair[1]['start_ms']):
            if any(warm[other] for other in resource_conflict[fid]):
                continue
            ranked = sorted(n['candidate_uids'], key=lambda u: (-sum(a['player_uid'] == u for a in n.get('machine_anchors', [])), u not in n['soft_identity_hints'], u))
            for uid in ranked:
                if len(warm[fid]) >= n['capacity']:
                    break
                if not any(uid in warm[other] for other in blocked_uid[fid]):
                    warm[fid].add(uid)
        for (fid, uid), var in x.items():
            model.add_hint(var, int(uid in warm[fid]))
        used_in, used_out = set(), set()
        for e in sorted(graph['edges'], key=lambda e: e['cost']):
            for uid in sorted(set(nodes[e['source']]['candidate_uids']) & set(nodes[e['target']]['candidate_uids'])):
                a, b = e['source'], e['target']
                chosen = uid in warm[a] and uid in warm[b] and (a, uid) not in used_out and (b, uid) not in used_in
                model.add_hint(y[e['edge_id'], uid], int(chosen))
                if chosen:
                    used_out.add((a, uid)); used_in.add((b, uid))
    solutions, deadline = [], time.monotonic()+time_limit_s
    for _ in range(top_k):
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        solver.parameters.symmetry_level = 0
        solver.parameters.cp_model_presolve = False
        solver.parameters.max_time_in_seconds = max(.001, deadline-time.monotonic())
        status = solver.solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        values = {k: solver.value(v) for k, v in x.items()}
        chosen_edges = [dict(edge_id=e, player_uid=u) for (e, u), v in y.items() if solver.value(v)]
        solutions.append(dict(assignments={fid: [u for u in n['candidate_uids'] if values[fid, u]] for fid, n in nodes.items()},
                              selected_edges=chosen_edges, objective=solver.objective_value,
                              best_bound=solver.best_objective_bound, status=solver.status_name(status)))
        # Top-K must differ in association, not only a redundant edge toggle.
        if not x or time.monotonic() >= deadline:
            break
        model.add(sum((1-v) if values[k] else v for k, v in x.items()) >= 1)
    return dict(backend='cp_sat', assignment_variables=len(x), temporal_edge_variables=len(y),
                temporal_edges=len(graph['edges']), overlap_constraints=len(graph['conflicts']),
                solutions=solutions, top_k_requested=top_k, top_k_returned=len(solutions),
                probabilities_calibrated=False, accuracy_accepted=False)


def materialize_tracking(graph, solution):
    """Retain native positions while exposing path identity and local uncertainty."""
    edges = {e['edge_id']: e for e in graph['edges']}
    neighbors = defaultdict(list)
    for selected in solution.get('selected_edges', []):
        e, uid = edges[selected['edge_id']], selected['player_uid']
        neighbors[e['source'], uid].append(e['target'])
        neighbors[e['target'], uid].append(e['source'])
    nodes = {n['fragment_id']: n for n in graph['nodes']}
    result, changes = [], []
    for fid, node in nodes.items():
        members = solution['assignments'].get(fid, [])
        if not members:
            continue
        for uid in members:
            visited, pending, anchor_evidence, machine_evidence, machine_pts = set(), [fid], [], [], []
            while pending:
                current = pending.pop()
                if current in visited:
                    continue
                visited.add(current)
                anchor_evidence.extend(a['evidence_id'] for a in nodes[current]['human_anchors'] if a['player_uid'] == uid)
                machine_evidence.extend(a['evidence_id'] for a in nodes[current].get('machine_anchors', []) if a['player_uid'] == uid)
                machine_pts.extend(a['video_ms'] for a in nodes[current].get('machine_anchors', []) if a['player_uid'] == uid)
                pending.extend(neighbors[current, uid])
            for original in node['samples']:
                row = copy.deepcopy(original)
                prior_uid = row.pop('player_uid', None)
                prior_uid = prior_uid or (row['candidate_uids'][0] if len(row.get('candidate_uids', [])) == 1 else None)
                seed = row.pop('anchor', None)
                row.update(player_uid=uid, candidate_id=f'{original["candidate_id"]}:{uid}', track_id=f'graph:{fid}:{uid}')
                if node.get('group_id'):
                    row.update(group_id=node['group_id'], member_uids=members)
                row['provenance'] = {**row.get('provenance', {}), 'association_fragment_id': fid,
                    'identity_method': 'bidirectional_selected_path', 'identity_anchor_evidence_ids': sorted(set(anchor_evidence)),
                    'identity_machine_evidence_ids': sorted(set(machine_evidence)),
                    'identity_machine_anchor_pts_ms': sorted(set(machine_pts)),
                    'identity_human_confirmed_at_this_pts': any(a['player_uid'] == uid and a['video_ms'] == row['video_ms'] for a in node['human_anchors']),
                    'identity_uncertainty': 'propagated_hypothesis' if anchor_evidence else 'machine_only_unconfirmed',
                    'original_tracker_seed': seed, 'original_player_uid': prior_uid, 'path_fragment_ids': sorted(visited)}
                if prior_uid and prior_uid != uid:
                    changes.append(dict(candidate_id=original['candidate_id'], video_ms=row['video_ms'], old_uid=prior_uid,
                                        new_uid=uid, fragment_id=fid, anchor_evidence_ids=sorted(set(anchor_evidence)),
                                        machine_evidence_ids=sorted(set(machine_evidence)), machine_anchor_pts_ms=sorted(set(machine_pts)),
                                        path_fragment_ids=sorted(visited), human_confirmed=False))
                result.append(row)
    return result, changes
