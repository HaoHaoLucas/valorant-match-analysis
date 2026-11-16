"""Auditable diagnostics: never infer exhaustive ground truth from coverage."""
import hashlib
import json
import math
from collections import Counter

from . import store, omen_instances
from .attribution_features import inverse_points
from .replay import context


def automatic(mid, number):
    directory = store.round_dir(mid, number)
    base = json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
    base = store.skill_base(store.attributed_base(store.visual_base(base, directory), directory), directory)
    base = store.position_base(base, directory)
    return context(mid, number) | base | {'revision': 0}


def build(root=store.ROOT):
    raw = json.loads((root/'reports/omen-center-launch-candidate.json').read_text(encoding='utf-8'))
    rows = []
    for r in raw['rows']:
        if r['status'] != 'evaluated':
            continue
        payload = automatic(r['map_id'], r['round_num'])
        result = omen_instances.for_payload(payload)
        matched_ids = {m['position_id'] for m in r['matches']}
        cfg = omen_instances.read_current(root/'configs'/f"{r['map_id']}.json")
        x, y, _, _ = cfg['minimap']['rect']
        target = [r['landing_reference'][0]+x, r['landing_reference'][1]+y]
        selected = [p for p in result['rows'] if matched_ids.intersection(p['observation_ids'])
                    and p['center_plot_percent'] is not None and math.dist(target,
                        inverse_points([p['center_plot_percent']], cfg['minimap'])[0]) <= 5]
        owners = {p['player_id'] for p in selected}
        rows.append({'map_id': r['map_id'], 'round_num': r['round_num'],
            'owner_reference': r['owner_reference'], 'raw_center_detected': r['center_detected'],
            'selected': [{k: p[k] for k in ('cast_id', 'player_id', 'confidence', 'reason', 'center_plot_percent', 'observation_ids')} for p in selected],
            'owner_result': 'unknown' if not owners else 'correct' if owners == {r['owner_reference']} else 'wrong_or_conflicting'})
    selected_report = {'automatic_only': True, 'reference_digest': raw['source_reference_digest'],
        'scope': 'Selected cast ownership of fragments matching the fixed readable reference episodes; not full-round precision',
        'readable_references': len(rows), 'raw_center_detected': sum(r['raw_center_detected'] for r in rows),
        'owner_counts': dict(Counter(r['owner_result'] for r in rows)),
        'low_confidence_reference_coverage': sum(any(p['confidence']=='low' for p in r['selected']) for r in rows),
        'selected_reference_coverage': sum(bool(r['selected']) for r in rows), 'rows': rows}
    source = json.loads((root/'validation/omen-instance-fix/source-review.json').read_text(encoding='utf-8'))
    source_rows = []
    for rnd in source['rounds']:
        mid, n = rnd['map_id'], rnd['round_num']
        cfg = omen_instances.read_current(root/'configs'/f'{mid}.json')
        data = automatic(mid, n)
        checks = []
        for ref in rnd['references']:
            x, y, _, _ = cfg['minimap']['rect']
            target = [ref['center_native_px'][0]+x, ref['center_native_px'][1]+y]
            pts = ref['evidence']['video_ms']
            matches = []
            for p in data.get('smoke_position_candidates', []):
                if p.get('landing_status') != 'body_supported':
                    continue
                samples = [s for s in p['samples'] if abs(s['video_ms']-pts) <= 2000]
                if not samples:
                    continue
                nearest = min(math.dist(target, inverse_points([s['point']], cfg['minimap'])[0]) for s in samples)
                if nearest <= 7:
                    matches.append({'observation_id': p['id'], 'error_px': nearest})
            checks.append({'reference_id': ref['id'], 'matched': bool(matches), 'matches': matches})
        source_rows.append({'map_id': mid, 'round_num': n, 'review_status': rnd['review_status'], 'checks': checks})
    checks = [c for r in source_rows for c in r['checks']]
    source_report = {'reference_digest': store.digest(source), 'scope': 'Grey centre diagnostic only; ability and owner unresolved',
        'source_rounds': len(source_rows), 'source_frames_reviewed': sum(r['source_frames_reviewed'] for r in source['rounds']),
        'reference_points': len(checks), 'matched': sum(c['matched'] for c in checks),
        'unknown_rounds': sum(not r['checks'] for r in source_rows), 'matching_tolerance_px': 7,
        'time_tolerance_ms': 2000, 'reference_uncertainty_px': 5,
        'omen_instance_recall': None, 'false_positives': None, 'duplicate_instances': None, 'owner_errors': None,
        'reason': 'Source review cannot exhaustively separate Omen from other smoke agents or same-place recasts. No instance metric claimed.',
        'rows': source_rows}
    export = json.loads((root/'reports/omen-smokes.json').read_text(encoding='utf-8'))
    baseline = json.loads((root/'validation/omen-instance-fix/baseline.json').read_text(encoding='utf-8'))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    unchanged = {key: all((root/path).exists() and sha(root/path)==value for path, value in baseline[key].items()) for key in ('journals', 'holdout')}
    unchanged['parameters'] = sha(root/'reports/omen-distance.json') == baseline['parameter_sha256']
    report = {'version': omen_instances.VERSION, 'rounds': len(export['rounds']),
        'maps': dict(Counter(r['map_id'] for r in export['rounds'])),
        'cast_status': export['counts'], 'confidence': dict(Counter(p['confidence'] for r in export['rounds'] for p in r['rows'])),
        'preservation': unchanged, 'journal_count': len(baseline['journals']),
        'raw_regression': {k: raw[k] for k in ('center_detected', 'owner_correct', 'owner_wrong_or_conflicting', 'owner_unknown')},
        'selected_regression': selected_report, 'new_source_review': source_report,
        'estimated_timing_accuracy_ms': None, 'timing_reason': 'Historical mechanism estimate, not measured activation or extinction truth'}
    assert all(unchanged.values()), unchanged
    store.atomic_json(root/'reports/omen-instance-validation.json', report)
    return report


if __name__ == '__main__':
    result = build()
    print(json.dumps({k: v for k, v in result.items() if k not in ('selected_regression', 'new_source_review')}))
    print(json.dumps({k: v for k, v in result['selected_regression'].items() if k != 'rows'}))
    print(json.dumps({k: v for k, v in result['new_source_review'].items() if k != 'rows'}))
