"""Exact-grid pipeline comparisons; differences are not accuracy measurements."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from .store import atomic_json
from .trajectory_reconstruction import read, sha


def compare(baseline_report, variant_report):
    baseline, variant = read(baseline_report), read(variant_report)
    base_by_key = {r['key']: r for r in baseline['bundles']}
    output, unmatched = [], []
    for report in variant['bundles']:
        if report['key'] not in base_by_key:
            unmatched.append(report['key'])
            continue
        left = read(base_by_key[report['key']]['file'])
        right = read(report['file'])
        if len(left['frames']) != len(right['frames']):
            raise ValueError('Comparison requires identical published grids')
        transitions, rejection_reasons = Counter(), Counter()
        distances, rejected_tracks = [], set()
        for a, b in zip(left['frames'], right['frames']):
            if (a['round_uid'], a['video_ms']) != (b['round_uid'], b['video_ms']):
                raise ValueError('Comparison requires exact matching source PTS')
            players = {p['player_uid']: p for p in a['players']}
            for q in b['players']:
                p = players[q['player_uid']]
                if p['life_state'] != q['life_state']:
                    raise ValueError('Comparison cannot silently change life evidence')
                if p['position_source'] != q['position_source']:
                    transitions[f"{p['position_source']}->{q['position_source']}"] += 1
                if p['position'] != q['position'] and p['position'] and q['position']:
                    distances.append(math.dist(p['position'], q['position']))
                for rejection in q.get('provenance', {}).get('tracking_rejections', []):
                    rejection_reasons[rejection['reason']] += 1
                    rejected_tracks.add(rejection.get('track_id'))
        output.append({'key': report['key'], 'frames': len(right['frames']),
            'source_transitions': dict(transitions), 'changed_position_cells': len(distances),
            'mean_change_plot_percent': sum(distances) / len(distances) if distances else None,
            'max_change_plot_percent': max(distances) if distances else None,
            'rejected_track_count_with_uid_mapping': len(rejected_tracks),
            'rejection_relations_by_reason': dict(rejection_reasons),
            'tracking_player_records': report['tracking_player_records'],
            'association_backend': right['provenance']['association']['backend'],
            'association_status': right['provenance']['association']['status']})
    if not output:
        raise ValueError('No common bundles to compare')
    return {'version': 'trajectory-pipeline-comparison-1', 'baseline_run': baseline['run_id'],
            'variant_run': variant['run_id'], 'baseline_report_sha256': sha(baseline_report),
            'variant_report_sha256': sha(variant_report), 'bundles': output,
            'unmatched_variant_keys': unmatched, 'compared_common_keys_only': True,
            'scope': 'Exact native-grid differences; no independent position or identity truth',
            'accuracy_accepted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--variant', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new comparison output path')
    result = compare(args.baseline, args.variant)
    atomic_json(args.output, result)
    print({'bundles': len(result['bundles']), 'accuracy_accepted': False})


if __name__ == '__main__':
    main()
