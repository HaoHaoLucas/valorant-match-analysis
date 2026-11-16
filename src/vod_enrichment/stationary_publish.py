"""Publish freshly sampled stationary smoke without copying archived identity.

This optional post-scan stage leaves the scan cache intact. Inputs are exact
native-evidence fingerprints; identity is recomputed across the entire round.
Manual edits are applied last by the store. Similar overlapping shapes remain
separate candidates until a reviewer resolves their relationship.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .replay import context
from .schema import Utility
from .smoke_stationary import read_stationary_overlay
from .store import (ROOT, ConflictError, _visual_overlay, digest, round_dir,
                    write_visual_attribution)
from .utility_temporal import candidate_graph, RULES

VERSION = 'stationary-publication-1'


def code_digest():
    return digest({name: Path(__file__).with_name(name).read_text(encoding='utf-8')
                   for name in ('stationary_publish.py', 'utility_temporal.py')})


def prepare(automatic, visual, attribution, stationary, ctx):
    """Pure proposal builder; no archived owner or caster coordinates are used."""
    if stationary.get('status') != 'processed':
        raise ValueError('Stationary native evidence is missing or stale')
    current = _visual_overlay(automatic, visual)
    if attribution.get('base_digest') != digest(current):
        raise ConflictError('Refresh stale attribution before stationary recovery')
    result = copy.deepcopy(visual)
    indexed = {u['id']: u for u in result['utility_instances']}
    appearances = {uid: copy.deepcopy((p.get('attribution') or {}).get('features', {}))
                   for uid, p in attribution['updates'].items()}
    recovered = []
    for uid, record in stationary['records'].items():
        if record.get('status') != 'supported' or not record.get('geometry_frames'):
            continue
        if record.get('alignment_version') != digest(current['alignment']):
            raise ConflictError('Reprocess visual observations after a clock review before stationary publication')
        # Never overwrite a new alias target with a different old search prior.
        # Its relationship needs explicit review, not nearest-centre merging.
        if uid in result.get('id_aliases', {}):
            continue
        old = indexed.get(uid, {})
        frames = copy.deepcopy(record['geometry_frames'])
        quality = copy.deepcopy(frames[0]['quality'])
        item = {**copy.deepcopy(old), 'id': uid, 'category': 'smoke',
                'player_id': None, 'ability_id': None, 'cast_id': None,
                'attribution': None, 'geometry_frames': frames,
                'observed_intervals': copy.deepcopy(record['observed_intervals']),
                'possible_active_intervals': copy.deepcopy(record['observed_intervals']),
                'evidence': copy.deepcopy(record['evidence']), 'quality': quality,
                'alignment_version': record['alignment_version'], 'visual_status': 'observed',
                'compatible_ability_ids': [k for k, v in RULES.items() if v.category == 'smoke']}
        # Existing validated automatic activity, if any, has independent
        # provenance; fixed ROI visibility never creates or expands it.
        item.setdefault('activation_state', 'unknown')
        item.setdefault('active_intervals', [])
        item['lifecycle_quality'] = old.get('lifecycle_quality') or {
            **quality, 'reason': 'Native appearance only; actual obstruction remains unknown'}
        events = {e['id']: copy.deepcopy(e) for e in old.get('lifecycle_events', [])}
        events.update({e['id']: copy.deepcopy(e) for e in record['lifecycle_events']})
        item['lifecycle_events'] = list(events.values())
        Utility.model_validate(item)
        indexed[uid] = item
        recovered.append(uid)
        appearances[uid] = {
            'accepted': True, 'colour': record['observed_colour'],
            'evidence': copy.deepcopy(record['evidence']),
            'smoke_transition': copy.deepcopy(record['transition']),
            'fixed_roi_native': {'fingerprint': stationary['fingerprint'],
                                 'samples': len(record['samples']),
                                 'native_refined_samples': record.get('native_refined_samples', 0)},
            'possible_duplicates': copy.deepcopy(record.get('merge_candidates', [])),
            'activation_established': False,
        }
    if not recovered:
        return None
    result['utility_instances'] = list(indexed.values())
    fingerprint = digest({'version': VERSION, 'code': code_digest(),
                          'native': stationary['fingerprint']})
    result.setdefault('source', {})['stationary_recovery_version'] = VERSION
    result.setdefault('coverage', {})['stationary_recovery'] = {
        'fingerprint': fingerprint, 'native_fingerprint': stationary['fingerprint'],
        'recovered_ids': recovered, 'recovered_tracks': len(recovered),
        'active_intervals_created': 0,
        'duplicate_candidates': sum(len(stationary['records'][uid].get('merge_candidates', []))
                                    for uid in recovered),
    }
    # Preserve the exact main-scan input fingerprint. The derived stage has its
    # own key above; replaying the full workflow must not discard a valid native
    # refinement just because a later, compatible layer was published.
    error = max((s.get('error_ms', 1500) for s in current['alignment'] if s.get('kind') == 'live'), default=1500)
    updates = candidate_graph(result['utility_instances'], ctx, appearances, attribution['calibration'], error)
    refined = _visual_overlay(automatic, result)
    owners = {**copy.deepcopy(attribution), 'version': VERSION, 'stationary_fingerprint': fingerprint,
              'base_digest': digest(refined), 'updates': updates}
    return result, owners


def process_round(map_id, round_num, root=ROOT):
    directory = round_dir(map_id, round_num, root)
    read = lambda name: json.loads((directory / name).read_text(encoding='utf-8'))
    automatic, visual, attribution = (read(name) for name in ('automatic.json', 'visual.json', 'attribution.json'))
    stationary = read_stationary_overlay(map_id, round_num, root)
    if stationary['status'] != 'processed':
        return {'map_id': map_id, 'round_num': round_num, 'status': stationary['status']}
    expected = digest({'version': VERSION, 'code': code_digest(), 'native': stationary['fingerprint']})
    prior = visual.get('coverage', {}).get('stationary_recovery', {})
    if (prior.get('fingerprint') == expected and attribution.get('stationary_fingerprint') == expected
            and attribution.get('base_digest') == digest(_visual_overlay(automatic, visual))):
        return {'map_id': map_id, 'round_num': round_num, 'status': 'cached', **prior}
    proposal = prepare(automatic, visual, attribution, stationary, context(map_id, round_num))
    if proposal is None:
        return {'map_id': map_id, 'round_num': round_num, 'status': 'no_supported_recovery'}
    refined, owners = proposal
    # Check source/clock again immediately before optimistic pair publication.
    current = read_stationary_overlay(map_id, round_num, root)
    if current.get('fingerprint') != stationary['fingerprint']:
        raise ConflictError('Stationary evidence changed before publication')
    write_visual_attribution(map_id, round_num, refined, owners,
                             digest(visual), digest(attribution), root)
    resolved = [uid for uid in refined['coverage']['stationary_recovery']['recovered_ids']
                if owners['updates'][uid]['attribution']['status'] == 'inferred']
    return {'map_id': map_id, 'round_num': round_num, 'status': 'processed',
            **refined['coverage']['stationary_recovery'], 'resolved_recovery_ids': resolved}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--maps', nargs='+', default=['270-m1', '270-m2', '274-m1', '274-m2'])
    parser.add_argument('--rounds', nargs='+', type=int)
    args = parser.parse_args()
    for mid in args.maps:
        for path in sorted((ROOT / 'maps' / mid).glob('r*/smoke-stationary.json')):
            n = int(path.parent.name[1:])
            if not args.rounds or n in args.rounds:
                print(json.dumps(process_round(mid, n)), flush=True)


if __name__ == '__main__':
    main()
