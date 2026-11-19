"""Frozen CoTracker refinement with temporally bracketed visual corroboration.

Consumes existing model estimates; performs no new neural inference. Neither
visibility nor agreement upgrades identity, life state or position provenance.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
from collections import Counter
from pathlib import Path

from . import trajectory_path_fusion as base

POLICY = dict(agreement_plot_units=1.5, min_anchor_span_ms=100.,
              max_anchor_span_ms=1000., max_native_gap_ms=300.,
              max_introduced_join_plot_units=.5)
VARIANTS = ('region-locked', 'supported', 'supported-joined', 'bracketed-only')


def model_supported(row, state, arm):
    # Identity/provenance gates are shared with the frozen selector. Geometry is
    # tested separately: an inferred region is not an immutable observation.
    return base.accepted(row, {**state, 'position_source': 'tracked'}, arm)


def in_region(row, state):
    return state['position_source'] != 'group_shared' or any(
        base.inside(row['position'], p) for p in
        (state.get('uncertainty') or {}).get('regions', []))


def certificates(segment, detector, tracker):
    """Two distinct-time detector agreements must bracket an uninterrupted track.

    Missing tracker samples or contradictory qualified detections break support;
    callers also split on native validity, life, round and window boundaries.
    This is corroboration of machine evidence, not independent identity proof.
    """
    result = {}
    run = []

    def flush():
        anchors = []
        for f, s, t in run:
            k = (f['round_uid'], f['video_ms'], s['player_uid'])
            d = detector.get(k)
            if model_supported(d, s, 'detector'):
                anchors.append((f['video_ms'], d, math.dist(d['position'], t['position'])))
        times = [a[0] for a in anchors]
        for f, s, _ in run:
            pts = f['video_ms']
            # Search bracketing pairs; minimize their span, then discrepancy.
            # An exact-frame detection alone cannot certify a trajectory.
            pairs = []
            right = bisect.bisect_left(times, pts)
            for li in range(bisect.bisect_right(times, pts)-1, -1, -1):
                left = anchors[li]
                if pts-left[0] > POLICY['max_anchor_span_ms']:
                    break
                ri = max(right, bisect.bisect_left(times, left[0]+POLICY['min_anchor_span_ms']))
                if ri >= len(anchors):
                    continue
                end = anchors[ri]
                span = end[0]-left[0]
                if (span <= POLICY['max_anchor_span_ms'] and
                        left[1]['provenance']['evidence_id'] != end[1]['provenance']['evidence_id']):
                    pairs.append((span, left[2]+end[2], li, ri))
            if not pairs:
                continue
            _, _, li, ri = min(pairs)
            chosen = [anchors[li], anchors[ri]]
            result[(f['round_uid'], pts, s['player_uid'])] = dict(
                anchor_pts_ms=[a[0] for a in chosen],
                evidence_ids=[a[1]['provenance']['evidence_id'] for a in chosen],
                agreement_plot_units=[a[2] for a in chosen],
                identity_proven=False)

    for f, s in segment:
        k = f['round_uid'], f['video_ms'], s['player_uid']
        t, d = tracker.get(k), detector.get(k)
        contradicted = (model_supported(d, s, 'detector') and t is not None and
                        math.dist(d['position'], t['position']) > POLICY['agreement_plot_units'])
        if not model_supported(t, s, 'tracker') or contradicted:
            flush()
            run = []
            continue
        run.append((f, s, t))
    flush()
    return result


def expanded_uncertainty(state, position):
    """Retain old regions plus a disconnected uncalibrated hypothesis envelope."""
    uncertainty = copy.deepcopy(state.get('uncertainty') or {})
    x, y = position
    r = POLICY['agreement_plot_units']
    envelope = [[max(0., x-r), max(0., y-r)], [min(100., x+r), max(0., y-r)],
                [min(100., x+r), min(100., y+r)], [max(0., x-r), min(100., y+r)]]
    uncertainty['regions'] = list(uncertainty.get('regions') or []) + [envelope]
    uncertainty.update(basis='original_regions_plus_corroborated_tracker_hypothesis',
                       confidence=None, calibration_id=None, radius_percent=None)
    return uncertainty


def guard_joins(segment, patches):
    """Reject a complete correction run if its entry/exit adds a large step.

    Whole-run rejection avoids creating another splice at an interior frame.
    No baseline coordinate or interpolated blend is invented by this guard.
    """
    kept = dict(patches)
    rejected = 0
    start = 0
    while start < len(segment):
        f, s = segment[start]
        k = f['round_uid'], f['video_ms'], s['player_uid']
        if k not in patches:
            start += 1
            continue
        end = start
        while end+1 < len(segment):
            f, s = segment[end+1]
            if (f['round_uid'], f['video_ms'], s['player_uid']) not in patches:
                break
            end += 1
        bad = False
        for i, j in ((start-1, start), (end, end+1)):
            if i < 0 or j >= len(segment):
                continue
            fa, a = segment[i]
            fb, b = segment[j]
            ka = fa['round_uid'], fa['video_ms'], a['player_uid']
            kb = fb['round_uid'], fb['video_ms'], b['player_uid']
            old = math.dist(a['position'], b['position'])
            new = math.dist(patches.get(ka, a)['position'], patches.get(kb, b)['position'])
            bad |= new-old > POLICY['max_introduced_join_plot_units']
        if bad:
            rejected += 1
            for f, s in segment[start:end+1]:
                kept.pop((f['round_uid'], f['video_ms'], s['player_uid']))
        start = end+1
    return kept, rejected


def optimize(doc, windows, detector, tracker):
    outputs = {v: [] for v in VARIANTS}
    audit = Counter()
    frames = {f['video_ms']: f for f in doc['frames']}
    times = sorted(frames)
    for w in windows:
        if w['round_uid'] != doc['frames'][0]['round_uid']:
            continue
        wanted = set(w['native_pts'])
        lo, hi = bisect.bisect_left(times, min(wanted)), bisect.bisect_right(times, max(wanted))
        selected = [frames[t] for t in times[max(0, lo-1):min(len(times), hi+1)]]
        for roster in doc['roster']:
            uid = roster['player_uid']
            segment = []

            def flush():
                if not segment:
                    return
                native = [(f, s) for f, s in segment if f['video_ms'] in wanted]
                certs = certificates(native, detector, tracker)
                audit['certified_cells'] += len(certs)
                pending = {v: {} for v in VARIANTS}
                for f, s in native:
                    k = f['round_uid'], f['video_ms'], uid
                    row = tracker.get(k)
                    if base.fixed(s) or not model_supported(row, s, 'tracker'):
                        continue
                    if math.dist(row['position'], s['position']) < 1e-9:
                        continue
                    inside, cert = in_region(row, s), certs.get(k)
                    if not inside:
                        audit['outside_region_candidates'] += 1
                        audit['outside_region_supported'] += cert is not None
                    for variant in VARIANTS:
                        allow = inside if variant == 'region-locked' else (inside or cert is not None)
                        if variant == 'bracketed-only':
                            allow = cert is not None
                        if not allow:
                            continue
                        p = dict(round_uid=f['round_uid'], video_ms=f['video_ms'], player_uid=uid,
                                 position=list(row['position']), provenance=dict(
                            method='visually_corroborated_cotracker', variant=variant,
                            selected_arm='tracker', proposal=row['provenance'],
                            window_id=w['window_id'], baseline_position=s['position'],
                            position_source_preserved=s['position_source'],
                            life_state_preserved=s['life_state'],
                            conditional_alive_preserved=s.get('conditional_alive'),
                            certificate=cert, geometry_override=not inside,
                            identity_proven=False, hidden_pixel_position_recovered=False,
                            source_identity_life_unchanged=True))
                        if not inside:
                            p['uncertainty'] = expanded_uncertainty(s, row['position'])
                        pending[variant][k] = p
                pending['supported-joined'], rejected = guard_joins(segment, pending['supported-joined'])
                audit['join_rejected_runs'] += rejected
                for variant in VARIANTS:
                    outputs[variant].extend(pending[variant].values())

            for f in selected:
                s = next(p for p in f['players'] if p['player_uid'] == uid)
                if not base.valid(f, s):
                    flush()
                    segment = []
                    continue
                if segment and (base.scope(f, s) != base.scope(*segment[-1]) or
                                not 0 < f['video_ms']-segment[-1][0]['video_ms'] <= POLICY['max_native_gap_ms']):
                    flush()
                    segment = []
                segment.append((f, s))
            flush()
    return outputs, dict(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('windows', 'detector', 'tracker', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    for name in ('windows', 'detector', 'tracker'):
        parser.add_argument('--'+name+'-sha256', required=True)
    args = parser.parse_args()
    paths = [args.windows, args.detector, args.tracker, Path(__file__), Path(base.__file__)]
    hashes = {str(p.resolve()): base.digest(p) for p in paths}
    for name in ('windows', 'detector', 'tracker'):
        if hashes[str(getattr(args, name).resolve())] != getattr(args, name+'_sha256'):
            raise ValueError('Input hash mismatch: '+name)
    windows = json.loads(args.windows.read_text(encoding='utf-8'))['windows']
    seen = set()
    for w in windows:
        pts = w['native_pts']
        if not pts or any(b <= a for a, b in zip(pts, pts[1:])):
            raise ValueError('Window must contain ordered unique native PTS')
        for t in pts:
            k = w['round_uid'], t
            if k in seen:
                raise ValueError('Overlapping windows')
            seen.add(k)
    detector = base.index_proposals([json.loads(l) for l in args.detector.read_text().splitlines() if l.strip()])
    tracker = base.index_proposals([json.loads(l) for l in args.tracker.read_text().splitlines() if l.strip()])
    with base.staged_output(args.output) as stage:
        write_results(args.output, stage, hashes, windows, detector, tracker)


def write_results(output, stage, hashes, windows, detector, tracker):
    (stage/'policy.json').write_text(json.dumps(POLICY, indent=2))
    policy_hash = base.digest(stage/'policy.json')
    receipt = dict(input_sha256=hashes, policy=POLICY, rounds=[],
                   new_neural_inference=False, reference_inputs=False,
                   scope='Exposed development inputs; existing visual estimates; no prior/null recovery')
    streams = {v: (stage/(v+'.jsonl')).open('x', encoding='utf-8') for v in VARIANTS}
    try:
        for path in sorted({w['baseline'] for w in windows}):
            hashes[str(Path(path).resolve())] = actual = base.digest(Path(path))
            if any(w['baseline_sha256'] != actual for w in windows if w['baseline'] == path):
                raise ValueError('Baseline drift')
            doc = json.loads(Path(path).read_text(encoding='utf-8'))
            outputs, audit = optimize(doc, base.baseline_windows(doc, windows, path), detector, tracker)
            audit.update(round_uid=doc['frames'][0]['round_uid'], changed_cells={v: len(r) for v, r in outputs.items()})
            receipt['rounds'].append(audit)
            for v, rows in outputs.items():
                for row in rows:
                    streams[v].write(json.dumps(row, separators=(',', ':'))+'\n')
            print(json.dumps(audit), flush=True)
    finally:
        for stream in streams.values():
            stream.close()
    for path, expected in hashes.items():
        if base.digest(Path(path)) != expected:
            raise ValueError('Input/module/policy drift: '+path)
    if base.digest(stage/'policy.json') != policy_hash:
        raise ValueError('Policy changed during run')
    hashes[str((output/'policy.json').resolve())] = policy_hash
    receipt['output_sha256'] = {v: base.digest(stage/(v+'.jsonl')) for v in VARIANTS}
    (stage/'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
