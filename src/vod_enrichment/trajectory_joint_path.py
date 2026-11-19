"""Offline region-constrained path selection; emits reversible sparse patches.

No reference labels are consumed. Source categories, identities, life states,
uncertainty regions and timestamps remain properties of the original evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


POLICY = dict(max_window_ms=10000, max_step_ms=300, velocity_scale=12.,
              transition_cap=4., baseline_weight=.03, alternative_weight=.1,
              temporal_weight=1., change_epsilon=1e-7)
EDITABLE = {'group_shared', 'prior_only'}


def point(p):
    return isinstance(p, (list, tuple)) and len(p) == 2 and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in p)


def valid(frame, state):
    flags = {**frame, **frame.get('validity', {})}
    return (all(flags.get(k) is not False for k in ('view_valid', 'layout_valid', 'registration_valid'))
            and not flags.get('cut') and state.get('life_state') != 'dead' and point(state.get('position')))


def reliable(state):
    # Tracking alone does not establish identity; require an explicitly assigned
    # single identity with a named life segment, and never a conditional life.
    return (state.get('position_source') in {'observed', 'tracked'}
            and state.get('identity_status') == 'assigned'
            and state.get('life_state') == 'alive' and state.get('life_segment_id')
            and not state.get('conditional_alive') and not state.get('identity_candidates'))


def project(p, polygon):
    """Nearest point in a simple polygon, accepting either winding."""
    inside = False
    closest = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]:
            inside = not inside
        dx, dy = b[0]-a[0], b[1]-a[1]
        den = dx*dx+dy*dy
        t = max(0., min(1., ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den)) if den else 0.
        closest.append([a[0]+t*dx, a[1]+t*dy])
    return list(p) if inside else min(closest, key=lambda q: math.dist(p, q))


def candidates(state, bridge):
    """Baseline plus individual anchor alternatives and region projections.

    A bridge is only a proposal projected separately onto each original region.
    Disconnected branches are never averaged or replaced by their convex hull.
    """
    baseline = state['position']
    result = [(baseline, 0., 'baseline')]
    if state.get('position_source') not in EDITABLE:
        return result
    anchor = state.get('provenance', {}).get('occlusion_anchor', {})
    regions = (state.get('uncertainty') or {}).get('regions', [])
    polygons = [p for p in regions if len(p) >= 3 and all(point(x) for x in p)]
    # A full-map unknown region is no local evidence and cannot justify a change.
    polygons = [p for p in polygons if max(x[0] for x in p)-min(x[0] for x in p) < 40
                and max(x[1] for x in p)-min(x[1] for x in p) < 40]
    def add(p, preference, kind):
        if not point(p) or any(math.dist(p, q[0]) < 1e-8 for q in result):
            return
        if not polygons or not any(math.dist(project(p, poly), p) < 1e-6 for poly in polygons):
            return
        cost = POLICY['baseline_weight']*min(math.dist(p, baseline)**2, 100.) + preference
        result.append((p, cost, kind))
    for alt in anchor.get('alternatives', []):
        add(alt.get('position'), POLICY['alternative_weight']*max(0., alt.get('preference_cost', 0.)),
            'existing_anchor_alternative')
    for i, poly in enumerate(polygons):
        add(project(bridge, poly), .05, f'entry_exit_projected_region:{i}')
    return result


def select_path(layers, times, temporal_weight=1.):
    """Viterbi on candidate positions with a saturated velocity penalty.

    Saturation prevents a teleport/dash from forcing a fabricated smooth route.
    There is no physical maximum speed or map topology assumption.
    """
    scores = [c[1] for c in layers[0]]
    history = []
    for i in range(1, len(layers)):
        dt = (times[i]-times[i-1])/1000.
        if dt <= 0:
            raise ValueError('timestamps must be strictly increasing')
        new, back = [], []
        for current in layers[i]:
            choices = [s + temporal_weight*min(
                (math.dist(current[0], previous[0])/dt/POLICY['velocity_scale'])**2,
                POLICY['transition_cap']) for s, previous in zip(scores, layers[i-1])]
            j = min(range(len(choices)), key=choices.__getitem__)
            new.append(current[1]+choices[j]); back.append(j)
        history.append(back); scores = new
    index = min(range(len(scores)), key=scores.__getitem__)
    indices = [index]
    for back in reversed(history):
        index = back[index]; indices.append(index)
    return list(reversed(indices))


def optimize(document):
    """Return candidate and no-temporal ablation patches without mutating input."""
    frames = document['frames']
    patches, ablation = [], []
    audit = Counter(frames=len(frames), slots=sum(len(f['players']) for f in frames))
    for uid in [r['player_uid'] for r in document['roster']]:
        rows = [(f, next(p for p in f['players'] if p['player_uid'] == uid)) for f in frames]
        start = None
        for i, (frame, state) in enumerate(rows):
            okay = valid(frame, state)
            if i and okay:
                pf, ps = rows[i-1]
                okay = (valid(pf, ps) and frame['round_uid'] == pf['round_uid']
                        and state.get('life_segment_id') == ps.get('life_segment_id')
                        and state.get('life_state') == ps.get('life_state')
                        and 0 < frame['video_ms']-pf['video_ms'] <= POLICY['max_step_ms'])
            if not okay:
                start = i if valid(frame, state) and reliable(state) else None
                continue
            if reliable(state):
                if start is not None and i > start+1:
                    window = rows[start:i+1]
                    duration = frame['video_ms']-window[0][0]['video_ms']
                    if duration <= POLICY['max_window_ms'] and any(
                            s.get('position_source') in EDITABLE for _, s in window):
                        audit['eligible_windows'] += 1
                        times = [f['video_ms'] for f, _ in window]
                        left, right = window[0][1]['position'], state['position']
                        layers = []
                        for f, s in window:
                            t = (f['video_ms']-times[0])/duration
                            bridge = [(1-t)*a+t*b for a, b in zip(left, right)]
                            layers.append(candidates(s, bridge))
                        audit['multi_candidate_cells'] += sum(len(layer) > 1 for layer in layers)
                        for output, weight in ((patches, POLICY['temporal_weight']), (ablation, 0.)):
                            indices = select_path(layers, times, weight)
                            for (f, s), layer, index in zip(window, layers, indices):
                                position, cost, kind = layer[index]
                                if math.dist(position, s['position']) <= POLICY['change_epsilon']:
                                    continue
                                output.append(dict(round_uid=f['round_uid'], video_ms=f['video_ms'],
                                    player_uid=uid, position=position, provenance=dict(
                                        method='joint_window_region_dp', candidate_kind=kind,
                                        position_source_preserved=s['position_source'],
                                        baseline_position=s['position'], group_id=s.get('group_id'),
                                        entry_video_ms=times[0], exit_video_ms=times[-1],
                                        entry_position=left, exit_position=right,
                                        temporal_weight=weight, unary_cost=cost,
                                        identity_proven=False, hidden_pixel_position_recovered=False,
                                        original_uncertainty_preserved=True)))
                start = i
            elif start is not None and frame['video_ms']-rows[start][0]['video_ms'] > POLICY['max_window_ms']:
                start = None
    audit['changed_cells'] = len(patches)
    audit['ablation_changed_cells'] = len(ablation)
    return patches, ablation, dict(audit)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inputs = sorted(args.input_root.glob('*/*/display-reconstruction.json'))
    if not inputs:
        parser.error('input root contains no display reconstruction files')
    args.output.mkdir(parents=True, exist_ok=True)
    # Fail instead of overwriting a frozen experiment.
    policy_path = args.output/'policy.json'
    if not policy_path.exists():
        with policy_path.open('x', encoding='utf-8') as stream:
            json.dump(POLICY, stream, sort_keys=True, indent=2)
    if json.loads(policy_path.read_text()) != POLICY:
        raise ValueError('existing policy differs')
    manifest = dict(policy=POLICY, policy_sha256=digest(policy_path),
                    module_sha256=digest(Path(__file__)), inputs=[], rounds=[],
                    reference_coordinates_read=False)
    with (args.output/'patches.jsonl').open('x', encoding='utf-8') as out, (
            args.output/'ablation-no-temporal.jsonl').open('x', encoding='utf-8') as abl:
        for path in inputs:
            manifest['inputs'].append(dict(path=str(path.resolve()), sha256=digest(path)))
            document = json.loads(path.read_text(encoding='utf-8'))
            patches, ablation, audit = optimize(document)
            for stream, values in ((out, patches), (abl, ablation)):
                for value in values:
                    stream.write(json.dumps(value, separators=(',', ':'))+'\n')
            audit['round_uid'] = document['frames'][0]['round_uid']
            manifest['rounds'].append(audit)
            print(json.dumps(audit), flush=True)
    manifest['outputs'] = {name: digest(args.output/name) for name in ('patches.jsonl', 'ablation-no-temporal.jsonl')}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest['outputs']))


if __name__ == '__main__':
    main()
