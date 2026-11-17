"""Paired exact-PTS occlusion diagnostics, never a source of identity labels.

Group regions can cover visible reference points without locating individuals.
Detection dropout is an input ablation; it is not pixel masking or a visual test.
"""
from __future__ import annotations

import copy
import math
from collections import Counter

from .trajectory_reconstruction_evaluate import _contains, _quantile, evaluate_reconstruction

SOURCES = ('observed', 'tracked', 'group_shared', 'interpolated', 'extrapolated', 'prior_only')
EVIDENCE_SOURCES = frozenset(('observed', 'tracked', 'group_shared'))


def _point(value):
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and 0 <= v <= 100 for v in value))


def _index(bundle):
    roster = {p['player_uid'] for p in bundle.get('roster', [])}
    if len(roster) != 10 or len(bundle['roster']) != 10:
        raise ValueError('Comparison requires ten unique roster UIDs')
    frames, cells = {}, {}
    for frame in bundle.get('frames', []):
        key = frame['round_uid'], frame['video_ms']
        if key in frames or not math.isfinite(key[1]) or key[1] < 0:
            raise ValueError('Duplicate or invalid exact native frame PTS')
        if len(frame['players']) != 10 or {p['player_uid'] for p in frame['players']} != roster:
            raise ValueError('Every native frame requires ten stable unique roster slots')
        frames[key] = frame
        cells.update({(*key, p['player_uid']): p for p in frame['players']})
    return roster, frames, cells


def _coverage(cells):
    counts = Counter({source: 0 for source in SOURCES})
    for player in cells.values():
        source = player.get('position_source') if _point(player.get('position')) else None
        counts[source if source in SOURCES else 'dead_or_unestimated'] += 1
    total = len(cells)
    evidence = sum(counts[s] for s in EVIDENCE_SOURCES)
    return {'source_counts': dict(counts), 'total_player_slots': total,
            'evidence_slots': evidence, 'evidence_fraction': evidence / total if total else None,
            'position_slots': sum(counts[s] for s in SOURCES),
            'prior_only_excluded_from_evidence': True,
            'evidence_scope': 'observed/tracked/group_shared source labels, not verified accuracy; fixed paired slot denominator'}


def _disputed(ref, map_uid, disputes):
    return any(d.get('map_uid') == map_uid == ref.get('map_uid', map_uid)
               and d.get('round_uid') == ref['round_uid'] and d.get('video_ms') == ref['video_ms']
               and (not d.get('player_uid') or d['player_uid'] == ref['player_uid']) for d in disputes)


def _region_contains(position, player, group):
    uncertainty = player.get('uncertainty') or (group or {}).get('uncertainty')
    result = _contains(position, uncertainty)
    if result is not None:
        return result
    center = player.get('position') or (group or {}).get('position')
    radius = (uncertainty or {}).get('radius_percent')
    return math.dist(position, center) <= radius if radius is not None and _point(center) else None


def _honest_score(bundle, cells, references, disputes, radius):
    errors, short_errors, short_keys, region_hits, region_total = [], [], [], 0, 0
    excluded, missing, disputed, shared = 0, 0, 0, 0
    groups = {g['group_id']: g for g in bundle.get('groups', [])}
    identity_refs = []
    for ref in references:
        if ref.get('map_uid', bundle['map_uid']) != bundle['map_uid']:
            raise ValueError('Reference map must match reconstruction map')
        if _disputed(ref, bundle['map_uid'], disputes):
            disputed += 1
            continue
        identity_refs.append(ref)
        evaluable = (ref.get('position_evaluable', True)
                     and (ref.get('visible') is True or ref.get('truth_source') in ('synthetic_mask', 'external')))
        if not evaluable or not _point(ref.get('position')):
            excluded += 1
            continue
        player = cells.get((ref['round_uid'], ref['video_ms'], ref['player_uid']))
        if player is None or not _point(player.get('position')):
            missing += 1
            continue
        if ref.get('visible') is True:
            contained = _region_contains(ref['position'], player, groups.get(player.get('group_id')))
            if contained is not None:
                region_total += 1
                region_hits += contained
        if player.get('position_source') == 'group_shared':
            shared += 1
            continue
        error = math.dist(player['position'], ref['position'])
        errors.append(error)
        if (ref.get('truth_source') == 'synthetic_mask' and isinstance(ref.get('gap_duration_ms'), (int, float))
                and 0 < ref['gap_duration_ms'] <= 2000):
            short_errors.append(error)
            short_keys.append((ref['round_uid'], ref['video_ms'], ref['player_uid']))
    identity = evaluate_reconstruction(bundle, identity_refs, radius=radius)['identity']
    return {'individual_position': {'scored': len(errors), 'p50_error': _quantile(errors, .5),
                                   'p95_error': _quantile(errors, .95), 'missing': missing,
                                   'unscorable': excluded, 'group_shared_excluded': shared,
                                   'disputed_reference_cells': disputed},
            'visible_reference_region': {'scored': region_total,
                                         'containment_fraction': region_hits / region_total if region_total else None,
                                         'scope': 'visible reference in region; not individual-position error or calibrated coverage'},
            'short_gap': {'scored': len(short_errors), 'scored_exact_cells': sorted(short_keys), 'p95_error': _quantile(short_errors, .95),
                          'scope': 'explicit retained synthetic truth, gap_duration_ms <= 2000 only'},
            'identity': identity}


def _group_precision(bundle, gold):
    groups = {g['group_id']: g for g in bundle.get('groups', [])}
    tp = fp = fn = scored = 0
    for ref in gold:
        if ref.get('gold') is not True and ref.get('truth_source') != 'gold':
            raise ValueError('Group membership scoring requires explicit gold true-member sets')
        if ref.get('map_uid') != bundle['map_uid'] or 'true_member_uids' not in ref:
            raise ValueError('Group gold needs matching map and explicit true_member_uids')
        group = groups.get(ref['group_id'])
        predicted = set()
        if (group and group['round_uid'] == ref['round_uid']
                and group['start_video_ms'] <= ref['video_ms'] <= group['end_video_ms']):
            timeline = group.get('provenance', {}).get('membership_timeline', [])
            current = next((entry for entry in reversed(timeline) if entry['video_ms'] <= ref['video_ms']), group)
            predicted = set(current['member_uids'])
        truth = set(ref['true_member_uids'])
        tp += len(predicted & truth); fp += len(predicted - truth); fn += len(truth - predicted)
        scored += 1
    return {'status': 'evaluated' if scored else 'not_evaluated', 'gold_group_samples': scored,
            'true_positive_relations': tp, 'false_positive_relations': fp, 'false_negative_relations': fn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'scope': 'explicit gold membership only; candidate members excluded from definite predictions'}


def compare_occlusion_reconstruction(before, after, references=(), *, group_references=(),
                                     disputed_references=(), radius=3.0):
    """Compare identical native cells. Default disputed exclusions are empty.

    Explicit disputed keys require map_uid/round_uid/video_ms; player_uid narrows
    the exclusion to that target. Raw legacy metrics always retain every label.
    No PTS tolerance, nearest-merged detection assignment, or implicit gold exists.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Positive finite scoring radius required')
    br, bf, bc = _index(before); ar, af, ac = _index(after)
    if before['map_uid'] != after['map_uid'] or br != ar or bf.keys() != af.keys() or bc.keys() != ac.keys():
        raise ValueError('Comparison requires identical map, exact native timeline and ten player slots')
    refs, gold, disputes = list(references), list(group_references), list(disputed_references)
    for dispute in disputes:
        if not (isinstance(dispute.get('map_uid'), str) and dispute['map_uid']
                and isinstance(dispute.get('round_uid'), str) and dispute['round_uid']
                and isinstance(dispute.get('video_ms'), (int, float))
                and not isinstance(dispute['video_ms'], bool)
                and math.isfinite(dispute['video_ms']) and dispute['video_ms'] >= 0
                and isinstance(dispute.get('reason'), str) and dispute['reason'].strip()):
            raise ValueError('Disputed reference audit requires map, round, exact PTS and reason')
    old = _honest_score(before, bc, refs, disputes, radius)
    new = _honest_score(after, ac, refs, disputes, radius)
    coverage_before, coverage_after = _coverage(bc), _coverage(ac)
    coverage_delta = (coverage_after['evidence_fraction'] - coverage_before['evidence_fraction']
                      if bc else None)
    old_precision, new_precision = old['identity']['precision'], new['identity']['precision']
    old_p95, new_p95 = old['short_gap']['p95_error'], new['short_gap']['p95_error']
    gate = lambda verdict: 'pending' if verdict is None else 'pass' if verdict else 'fail'
    gates = {'evidence_coverage_improved': gate(coverage_delta > 0 if coverage_delta is not None else None),
             'identity_precision_drop_at_most_0_005': gate(new_precision >= old_precision - .005
                  if old_precision is not None and new_precision is not None else None),
             'short_gap_p95_no_worse_than_baseline': gate(new_p95 <= old_p95
                  if old_p95 is not None and new_p95 is not None
                  and old['short_gap']['scored_exact_cells'] == new['short_gap']['scored_exact_cells'] else None)}
    return {'schema_version': 'trajectory-occlusion-evaluation-1', 'exact_pts_identical': True,
            'nearest_pts_matching': False, 'denominators': {'native_frames': len(bf), 'player_slots': len(bc)},
            'coverage': {'before': coverage_before, 'after': coverage_after, 'evidence_fraction_delta': coverage_delta},
            'raw_reference_metrics': {'before': evaluate_reconstruction(before, refs, radius=radius),
                                      'after': evaluate_reconstruction(after, refs, radius=radius)},
            'group_aware_reference_metrics': {'before': old, 'after': new},
            'group_membership': {'before': _group_precision(before, gold), 'after': _group_precision(after, gold)},
            'disputed_references': copy.deepcopy(disputes), 'gates': gates,
            'acceptance_status': 'pending' if 'pending' in gates.values() else 'failed' if 'fail' in gates.values() else 'engineering_gates_passed',
            'independent_accuracy_accepted': False}


def detection_gap_windows(round_uid, start_ms, player_uids, durations_s=(.2, .5, 1., 2.)):
    """Separate controlled scenarios; do not combine overlapping windows."""
    return [{'round_uid': round_uid, 'player_uids': list(player_uids), 'start_ms': start_ms,
             'end_ms': start_ms + duration * 1000, 'gap_duration_ms': duration * 1000}
            for duration in durations_s]


def controlled_detection_dropout(bundle, classifications, bindings, windows):
    """Remove pixels' detection records and corresponding identity caches by ID.

    Returns independent input copies plus separate retained originally visible
    truth. This does not alter source pixels or rerun the detector. Windows use
    round_uid/start_ms/end_ms and optional player_uids (otherwise all detections).
    """
    masked, raw, direct = copy.deepcopy(bundle), copy.deepcopy(classifications), copy.deepcopy(bindings)
    removed, refs = set(), []
    state_ids, readable_states = {}, {}
    for state in bundle.get('states', []):
        for player in state.get('players', []):
            state_ids.update({did: player['player_uid'] for did in player.get('detection_ids', [])})
            if (state.get('view_valid') is not False and player.get('obs_status') == 'observed'
                    and player.get('identity_status') == 'assigned' and player.get('life_state') != 'dead'
                    and len(player.get('detection_ids', [])) == 1):
                for did in player.get('detection_ids', []):
                    readable_states.setdefault(did, []).append(player['player_uid'])
    for obs in masked.get('observations', []):
        kept = []
        for detection in obs.get('detections', []):
            did = detection['detection_id']
            uid = bindings.get(did, {}).get('player_uid') or state_ids.get(did)
            window = next((w for w in windows if w['round_uid'] == obs['round_uid']
                           and w['start_ms'] <= obs['video_ms'] < w['end_ms']
                           and ('player_uids' not in w or uid in w['player_uids'])), None)
            if window is None:
                kept.append(detection)
                continue
            removed.add(did)
            if (uid and readable_states.get(did) == [uid] and obs.get('view_valid') is not False
                    and _point(detection.get('center_plot'))):
                refs.append({'map_uid': bundle.get('map_uid'), 'round_uid': obs['round_uid'],
                             'video_ms': obs['video_ms'], 'player_uid': uid, 'position': detection['center_plot'],
                             'visible': False, 'truth_source': 'synthetic_mask',
                             'gap_duration_ms': window['end_ms'] - window['start_ms'],
                             'reference_scope': 'retained readable development state, not independent human gold'})
        obs['detections'] = kept
    for did in removed:
        raw.pop(did, None); direct.pop(did, None)
    for state in masked.get('states', []):
        for player in state.get('players', []):
            if removed.intersection(player.get('detection_ids', [])):
                player.update(position=None, obs_status='unknown', identity_status='unassigned',
                              identity_candidates=[], detection_ids=[], anchor_state_ids=[], identity_conf=None, rule_version=None,
                              observation_ids=[], group_evidence_ids=[],
                              position_source=None, shared_observation_id=None, group_id=None, last_known=None,
                              provenance={'reason': 'controlled_detection_dropout'},
                              unknown_reason='controlled_detection_dropout')
                for field in ('candidate_uid', 'candidate_uids', 'identity_probabilities', 'identity_ranking'):
                    player.pop(field, None)
    for key in ('classifications', 'raw_classifications', 'identity_bindings', 'direct_bindings'):
        if isinstance(masked.get(key), dict):
            masked[key] = {did: value for did, value in masked[key].items() if did not in removed}
    return {'bundle': masked, 'classifications': raw, 'bindings': direct, 'references': refs,
            'removed_detection_ids': sorted(removed), 'simulation_scope': 'detection_dropout_only',
            'source_pixels_modified': False, 'detector_rerun': False, 'visual_mask_evaluated': False}
