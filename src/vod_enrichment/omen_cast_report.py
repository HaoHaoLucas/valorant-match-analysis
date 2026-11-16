"""Publish shadow results and an explicit, fail-closed rollout ledger."""
import hashlib
import json
import math
from collections import Counter

from . import store, omen_instances as legacy, omen_cast_instances as native
from .attribution_features import inverse_points
from .omen_instance_evaluate import automatic
from .replay import context, REPO


def fixed_regression(root, results=None):
    references = legacy.read_current(root/'reports/omen-center-launch-candidate.json')
    rows = []
    for ref in references['rows']:
        if ref['status'] != 'evaluated':
            continue
        mid, number = ref['map_id'], ref['round_num']
        result = results[(mid,number)] if results is not None else legacy.candidate_for_payload(automatic(mid, number), root)
        cfg = legacy.read_current(root/'configs'/f'{mid}.json')
        dx, dy, _, _ = cfg['minimap']['rect']
        target = [ref['landing_reference'][0]+dx, ref['landing_reference'][1]+dy]
        ids = {m['position_id'] for m in ref['matches']}
        lo, hi = min(ref['source_pts']), max(ref['source_pts'])
        selected = []
        for row in result['rows']:
            if row['center_plot_percent'] is None:
                continue
            error = math.dist(target, inverse_points([row['center_plot_percent']], cfg['minimap'])[0])
            # A native path needs a visual time overlap with the source episode.
            # Neither estimated flight nor estimated smoke duration enters QA.
            episode = bool(ids.intersection(row['observation_ids'])) or any(
                lo <= e['video_ms'] <= hi for e in row['evidence'])
            if error <= 5 and episode:
                selected.append({k: row[k] for k in ('cast_id', 'player_id', 'confidence', 'basis', 'center_plot_percent')})
        owners = {p['player_id'] for p in selected}
        rows.append({'map_id': mid, 'round_num': number, 'reference_id': ref['reference_id'],
            'owner_reference': ref['owner_reference'], 'selected': selected,
            'owner_result': 'unknown' if not owners else 'correct' if owners == {ref['owner_reference']} else 'wrong_or_conflicting'})
    return {'automatic_only': True, 'source_reference_digest': references['source_reference_digest'],
        'matching_tolerance_native_px': 5, 'episode_matching': 'Original matched observation ID or native evidence PTS inside fixed source window',
        'readable_references': len(rows), 'raw_center_hits': references['center_detected'],
        'selected_center_hits': sum(bool(r['selected']) for r in rows),
        'owner_counts': dict(Counter(r['owner_result'] for r in rows)),
        'low_confidence_coverage': sum(any(p['confidence']=='low' for p in r['selected']) for r in rows),
        'rows': rows}


def rollout_decision(compatibility, coverage, regression, source, statuses, engineering, fingerprints, corrected=None):
    reasons=[]
    if not compatibility:reasons.append('compatibility_failed')
    if coverage<=56:reasons.append('unique_stop_path_coverage_not_above_56')
    if (regression['raw_center_hits']<15 or regression['selected_center_hits']<14 or
        regression['owner_counts'].get('correct',0)<14 or regression['owner_counts'].get('wrong_or_conflicting',0)):
        reasons.append('fixed_regression_failed')
    if corrected and (corrected['selected_center_hits']<14 or corrected['owner_counts'].get('correct',0)<14 or corrected['owner_counts'].get('wrong_or_conflicting',0)):
        reasons.append('corrected_regression_failed')
    if not source.get('exhaustive_cast_audit_complete'):reasons.append('independent_cast_audit_incomplete')
    if not source.get('readable_blind_casts',0) or source.get('new_undegraded_wrong_owners')!=0:
        reasons.append('new_high_confidence_errors_not_cleared')
    if statuses.get('available',0)!=72:reasons.append('native_artifacts_incomplete_or_stale')
    if not (engineering.get('passed') and engineering.get('selector_digest')==native.selector_digest()
            and engineering.get('track_fingerprints')==fingerprints):reasons.append('engineering_checks_pending_or_stale')
    return {'enabled':not reasons,'reason_codes':reasons,'approved_fingerprints':fingerprints if not reasons else {},
        'selector_digest':native.selector_digest(),'candidate_version':native.VERSION}


def compare_source(source, results, root):
    checks=[]
    for ref in source.get('rows',[]):
        if ref['status']!='readable_blind' or not ref.get('prediction_hidden'):continue
        result=results[ref['map_id'],ref['round_num']]
        row=next(r for r in result['rows'] if r['cast_id']==ref['cast_id'])
        cfg=legacy.read_current(root/'configs'/f"{ref['map_id']}.json")
        x,y,_,_=cfg['minimap']['rect'];target=[ref['center_native_px'][0]+x,ref['center_native_px'][1]+y]
        error=math.dist(target,inverse_points([row['center_plot_percent']],cfg['minimap'])[0]) if row['center_plot_percent'] else None
        correct=error is not None and error<=5 and row['player_id']==ref['owner_reference']
        checks.append({'cast_id':row['cast_id'],'center_error_px':error,'correct':correct,
            'confidence':row['confidence'],'basis':row['basis'],
            'undegraded_error':bool(row['center_plot_percent'] and not correct and row['confidence'] in ('supported','reviewed'))})
    return {**source,'comparison':checks,'readable_blind_casts':len(checks),
        'new_undegraded_wrong_owners':sum(c['undegraded_error'] for c in checks) if checks else None}


def build(root=store.ROOT):
    before = legacy.read_current(root/'validation/omen-cast-tracks/omen-smokes-before.json')
    old = {r['cast_id']: r for rnd in before['rounds'] for r in rnd['rows']}
    rounds, artifacts, automatic_rows = [], [], []
    fingerprints={};automatic_results={}
    manual_mismatches, reviewed_mismatches, collisions = [], [], []
    for mid in legacy.MAPS:
        cfg = legacy.read_current(root/'configs'/f'{mid}.json')
        for rnd in cfg['rounds']:
            number = rnd['round_num']
            data, history = store.load(mid, number, root)
            payload = context(mid, number) | (data or {}) | {'revision': len(history)}
            result = legacy.candidate_for_payload(payload, root)
            if result.get('track_artifact_status')=='available':fingerprints[f'{mid}:r{number}']=result['track_fingerprint']
            store.atomic_json(store.round_dir(mid, number, root)/'omen-smokes-candidate.json', result)
            rounds.append({'map_id': mid, 'round_num': number, **result})
            artifacts.append(legacy.read_current(store.round_dir(mid, number, root)/'omen-cast-tracks.json'))
            if result['rows']:
                automatic_result=legacy.candidate_for_payload(automatic(mid, number), root)
                automatic_results[mid,number]=automatic_result
                automatic_rows += automatic_result['rows']
            used = {}
            for row in result['rows']:
                original = old[row['cast_id']]
                if original['position_basis']=='manual' and any(original[k] != row[k] for k in
                        ('center_plot_percent', 'player_id', 'confidence', 'revision')):
                    manual_mismatches.append(row['cast_id'])
                if original['confidence']=='reviewed' and any(original[k] != row[k] for k in ('center_plot_percent', 'player_id', 'confidence')):
                    reviewed_mismatches.append(row['cast_id'])
                for tid in row['track_ids']:
                    if tid in used: collisions.append([used[tid],row['cast_id'],tid])
                    used[tid] = row['cast_id']
    rows = [r for rnd in rounds for r in rnd['rows']]
    export = {'version': native.VERSION, 'selection_mode': 'shadow_candidate', 'rounds': rounds,
        'basis_counts': dict(Counter(r['basis'] or 'missing' for r in rows)),
        'counts': dict(Counter(r['status'] for r in rows)), 'holdout_processed': False}
    store.atomic_json(root/'reports/omen-smokes-candidate.json', export)
    baseline = legacy.read_current(root/'validation/omen-cast-tracks/baseline.json')
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    preserved = {'protected_78_files': all(sha(root/p)==v for p,v in baseline['protected'].items()),
                 'raw_4_replays': all(sha(REPO/p)==v for p,v in baseline['raw'].items())}
    regression = fixed_regression(root,automatic_results)
    corrected = fixed_regression(root,{(r['map_id'],r['round_num']):r for r in rounds})
    corrected['automatic_only']=False
    source = legacy.read_current(root/'validation/omen-cast-repair/source-annotations.json')
    source=compare_source(source,automatic_results,root)
    compatibility = not (manual_mismatches or reviewed_mismatches or collisions) and all(preserved.values())
    full = sum(r['basis']=='flight_path' for r in rows)
    automatic_full = sum(r['basis']=='flight_path' for r in automatic_rows)
    unique_stop = sum(len(t['edges'])==1 and t.get('arrival_observation') is not None
        for a in artifacts for t in a.get('tracks', []))
    track_lookup={t['id']:t for a in artifacts for t in a.get('tracks',[])}
    unique_casts={r['cast_id'] for r in automatic_rows if any(
        track_lookup[tid]['end_reason']=='observed_stop' and len(track_lookup[tid]['edges'])==1
        for tid in r.get('track_ids',[]))}
    statuses = Counter(r['track_artifact_status'] for r in rounds if r['rows'])
    engineering=legacy.read_current(root/'validation/omen-cast-repair/engineering-checks.json')
    gate=rollout_decision(compatibility,len(unique_casts),regression,source,statuses,engineering,fingerprints,corrected)
    store.atomic_json(root/'reports/omen-cast-rollout.json', gate)
    report = {'version': native.VERSION, 'maps': dict(Counter(r['map_id'] for r in rounds)),
        'rounds': len(rounds), 'casts': len(rows), 'basis_counts': export['basis_counts'],
        'confidence': dict(Counter(r['confidence'] for r in rows)), 'artifact_status': dict(statuses),
        'diagnostics': dict(Counter(code for r in rows for code in r['diagnostics']['reason_codes'])),
        'full_path_selected': full, 'old_unique_stop_baseline': baseline['old_unique_paths_with_stop'],
        'automatic_full_path_selected': automatic_full,
        'automatic_unique_stop_path_casts':len(unique_casts),
        'automatic_assigned_path_casts':sum(bool(r.get('track_ids')) for r in automatic_rows),
        'automatic_origin_occluded_casts':sum(r.get('diagnostics',{}).get('path_evidence',{}).get('source_occluded',False) for r in automatic_rows),
        'automatic_recovered_casts':sum(r.get('diagnostics',{}).get('path_evidence',{}).get('recovered',False) for r in automatic_rows),
        'automatic_basis_counts': dict(Counter(r['basis'] or 'missing' for r in automatic_rows)),
        'native_candidate_fragments':sum(bool(t.get('edges')) for a in artifacts for t in a.get('tracks',[])),
        'native_candidate_casts':len({e['cast_id'] for a in artifacts for t in a.get('tracks',[]) for e in t.get('edges',[])}),
        'unique_native_stop_fragments': unique_stop,
        'comparison_note': 'Compare automatic selected unique-compatible-cast paths with observed stop to old 56. Strict full paths and fragments are separate counts, never accuracy.',
        'processing_run':legacy.read_current(root/'reports/omen-cast-processing-run.json'),
        'processing': {k: round(sum(a.get('counts', {}).get(k, 0) for a in artifacts),3)
            for k in ('decoded_frames','detection_frames','live_frames','elapsed_seconds')},
        'elapsed_semantics': 'Sum of per-round processing time; two-worker wall time is lower. Retries/source sheets excluded.',
        'manual_positions_checked': sum(r['position_basis']=='manual' for r in old.values()),
        'reviewed_owners_checked': sum(r['confidence']=='reviewed' for r in old.values()),
        'manual_mismatches': manual_mismatches, 'reviewed_mismatches': reviewed_mismatches,
        'track_collisions': collisions, 'preservation': preserved, 'fixed_regression': regression,
        'source_review': source, 'rollout': gate, 'corrected_fixed_regression':corrected,
        'timing_accuracy_ms': None, 'timing_reason': 'Distance model estimates only; observed arrival never activation truth.',
        'new_assignment_uses_historical_model': False, 'legacy_fallback_uses_historical_model': True}
    store.atomic_json(root/'reports/omen-cast-validation.json', report)
    failures = [{k:r[k] for k in ('cast_id','basis','status','confidence','diagnostics','alternatives')}
                for r in rows if r['status']=='missing_position' or r['confidence']=='low']
    store.atomic_json(root/'validation/omen-cast-tracks/failure-ledger.json', {
        'version':native.VERSION,'rollout':gate,'rows': failures,
        'source_audit_pending':[r['cast_id'] for r in source.get('rows',[]) if r['status']=='not_reviewed'],
        'nonblind_preflight':[r['cast_id'] for r in source.get('rows',[]) if r['status']=='nonblind_preflight'],
        'warning':'Source preflight contacts are not exhaustive continuous annotations or independent truth.'})
    return report


if __name__ == '__main__':
    result = build()
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_review','fixed_regression','corrected_fixed_regression','processing_run')}))
    print(json.dumps({k:v for k,v in result['fixed_regression'].items() if k != 'rows'}))
