"""Verify the published 96-round export against the same API derivation."""
import hashlib
import json
from collections import defaultdict

from src.api.enrichment import _payload
from . import store, omen_instances


def verify():
    root = store.ROOT
    export = omen_instances.read_current(root/'reports/omen-smokes.json')
    baseline = omen_instances.read_current(root/'validation/omen-instance-fix/baseline.json')
    collisions = []
    for rnd in export['rounds']:
        mid, number = rnd['map_id'], rnd['round_num']
        payload = _payload(mid, number)
        result = payload['omen_smokes']
        assert result == {k: v for k, v in rnd.items() if k not in ('map_id', 'round_num')}, (mid, number)
        assert len({r['cast_id'] for r in result['rows']}) == len(result['rows'])
        cfg = omen_instances.read_current(root/'configs'/f'{mid}.json')
        points = {p['id']: p for p in omen_instances.observations(payload, cfg)}
        marker_users = defaultdict(set)
        for row in result['rows']:
            if row['estimate']:
                assert abs(row['estimate']['end_ms']-row['estimate']['start_ms']-15000) < .000001
            else:
                assert row['status'] in ('located', 'missing_position')
            for identifier in row['observation_ids']:
                for alias in [identifier, *points[identifier]['legacy_ids']]:
                    if alias.startswith('smoke-position-'):
                        marker_users[alias].add(row['cast_id'])
        collisions += [{'map_id': mid, 'round_num': number, 'marker': m, 'casts': sorted(ids)}
                       for m, ids in marker_users.items() if len(ids) > 1]
    journal_files = {str(p.relative_to(root)) for p in (root/'maps').rglob('corrections.jsonl')}
    assert journal_files == set(baseline['journals'])
    # Store reads use lock files. These are synchronization state, not holdout data.
    holdout_files = {str(p.relative_to(root)) for p in (root/'maps/272-m1').rglob('*')
                     if p.is_file() and p.name != '.artifact.lock'}
    assert holdout_files == set(baseline['holdout'])
    for key in ('journals', 'holdout'):
        assert all(hashlib.sha256((root/p).read_bytes()).hexdigest() == v for p, v in baseline[key].items()), key
    assert hashlib.sha256((root/'reports/omen-distance.json').read_bytes()).hexdigest() == baseline['parameter_sha256']
    assert not collisions, collisions
    report = {'api_export_equal_rounds': len(export['rounds']), 'unique_cast_ids': True,
        'release_marker_collisions': collisions, 'duration_formula_all_rows': True,
        'journals_count': len(journal_files), 'journal_and_holdout_data_inventory_and_hashes_unchanged': True,
        'parameters_unchanged': True, 'full_instance_accuracy_accepted': False, 'timing_accuracy_accepted': False}
    store.atomic_json(root/'validation/omen-instance-fix/final-checks.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(verify()))
