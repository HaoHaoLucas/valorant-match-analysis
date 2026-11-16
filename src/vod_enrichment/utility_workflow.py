"""Resumable development-map workflow with independent stage fingerprints.

Run the unchanged ultimate observations through the current clock, restore
stationary smoke evidence, publish identity, and refresh replay sidecars. No
source reference or human correction is created by this command.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

from . import skill_events, skill_report, smoke_stationary, stationary_publish, omen_flight, omen_smoke
from . import utility_pipeline, utility_report, utility_lifecycle, omen_report, smoke_timing
from .store import ROOT, atomic_json, round_dir
from . import omen_positions

VERSION = 'utility-workflow-2'


def process_round(config, rnd, root=ROOT, *, scan=True, omen_only=False):
    mid, n = config['map_id'], rnd['round_num']
    regression_legacy = config.get('role') == 'validation' and mid in {'274-m1', '274-m2'}
    if config.get('role') not in {'calibration', 'regression'} and not regression_legacy:
        raise ValueError('Development workflow cannot tune or process a held-out map')
    steps = {}
    if scan and not omen_only:
        steps['utility'] = utility_pipeline.process_round(config, rnd, root)
    else:
        path = round_dir(mid, n, root) / 'visual.json'
        if not path.exists() or json.loads(path.read_text(encoding='utf-8')).get('version') != utility_pipeline.VERSION:
            raise ValueError('Current utility scan required before --postprocess-only')
        steps['utility'] = {'status': 'existing_current_scan'}
    directory = round_dir(mid, n, root)
    ids = [] if omen_only else smoke_stationary.archived_target_ids(directory)
    if ids:
        steps['stationary_scan'] = smoke_stationary.process_round(mid, n, root, ids=ids)
        steps['stationary_publish'] = stationary_publish.process_round(mid, n, root)
    else:
        steps['stationary_scan'] = {'status': 'no_prior_targets'}
    steps['omen_flight'] = omen_flight.process_round(mid, n, root)
    steps['omen_smoke'] = omen_smoke.process_round(mid, n, root)
    steps['skills'] = skill_events.process_round(mid, n, root)
    steps['omen_positions'] = omen_positions.process_round(mid, n, root)
    return {'map_id': mid, 'round_num': n, 'status': 'processed', 'stages': steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps', nargs='+', default=utility_pipeline.PILOT_MAPS)
    parser.add_argument('--rounds', nargs='+', type=int)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=1)
    parser.add_argument('--postprocess-only', action='store_true', help='Require an already completed current utility scan')
    parser.add_argument('--omen-only', action='store_true', help='Use current visual/clock layers; run only Omen flight, footprint and replay publication')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/utility-workflow.json')
    args = parser.parse_args()
    if set(args.maps) - set(utility_pipeline.PILOT_MAPS):
        parser.error('Only the four development/regression maps are allowed; holdout has a separate frozen workflow')
    cv2.setNumThreads(4)
    result = {'version': VERSION, 'maps': args.maps, 'rounds': [], 'errors': [],
              'accuracy_acceptance': 'pending_independent_reference', 'correction_journals_modified': False}
    # Maps remain serial, while at most two independent rounds share decode work.
    for mid in args.maps:
        config = json.loads((ROOT / 'configs' / f'{mid}.json').read_text(encoding='utf-8'))
        rounds = [r for r in config['rounds'] if not args.rounds or r['round_num'] in args.rounds]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(process_round, config, rnd, scan=not args.postprocess_only, omen_only=args.omen_only): rnd['round_num'] for rnd in rounds}
            for future in as_completed(pending):
                try:
                    row = future.result()
                    result['rounds'].append(row)
                except Exception as exc:
                    row = {'map_id': mid, 'round_num': pending[future], 'status': 'error',
                           'error': type(exc).__name__, 'reason': str(exc)}
                    result['errors'].append(row)
                result['rounds'].sort(key=lambda r: (r['map_id'], r['round_num']))
                atomic_json(args.output, result)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    # Reports explicitly separate automatic, corrected, stale, and unknown data.
    atomic_json(ROOT / 'reports/utility-lifecycle-quality.json', utility_report.build(maps=args.maps))
    atomic_json(ROOT / 'reports/ability-alignment-quality.json', skill_report.build(maps=args.maps))
    atomic_json(ROOT / 'reports/lifecycle-reference-readiness.json', utility_lifecycle.audit_references())
    omen_report.write_report(ROOT / 'reports/omen-coverage.json', maps=args.maps)
    smoke_summary = smoke_timing.run(args.maps)
    print(json.dumps({'smoke_completion': smoke_summary}, ensure_ascii=False), flush=True)
    if result['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
