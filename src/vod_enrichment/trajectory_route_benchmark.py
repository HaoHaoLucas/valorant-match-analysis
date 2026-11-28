"""Post-freeze comparison on identical manual centers and original RIB snapshots."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
import math
import re
from pathlib import Path
from statistics import fmean

from .agent_names import agent_key
from .alignment import AmbiguousClockShift, inverse_map_time, map_time, segments_from, same_live_segment, shift_live_clock
from .replay import context, load_replay
from .store import atomic_json
from .trajectory_reconstruction import read, sha
from .trajectory_route_appearance import nonlive_frame, valid
from src.team_analysis.minimap import broadcast_projection_version, rib_to_broadcast_plot


def metrics(distances):
    values = sorted(x for x in distances if x is not None)
    def quantile(q):
        idx = q*(len(values)-1)
        i = int(idx)
        return values[i] + (values[min(i+1, len(values)-1)]-values[i])*(idx-i)
    return dict(total=len(distances), scored=len(values), mean=fmean(values) if values else None,
                p50=quantile(.5) if values else None, p95=quantile(.95) if values else None,
                maximum=max(values, default=None), within_3=sum(x <= 3 for x in values),
                above_10=sum(x > 10 for x in values))


def _bind(roster, players):
    bindings, teams = {}, defaultdict(set)
    for p in roster:
        matches = [q for q in players if q['name'].casefold() == p['name'].casefold()
                   and agent_key(q['agent']) == agent_key(p['agent'])]
        if len(matches) != 1:
            raise ValueError('Replay player name and locked agent must match uniquely')
        bindings[p['player_uid']] = matches[0]['player_id']
        teams[p['team_uid']].add(matches[0]['team'])
    if (len(bindings) != 10 or len(set(bindings.values())) != 10 or len(teams) != 2
            or any(len(side) != 1 for side in teams.values()) or len(set.union(*teams.values())) != 2):
        raise ValueError('Inconsistent replay roster or team bindings')
    return bindings


def interpolated(samples, times, action):
    if action is None:
        return None
    i = bisect_left(times, action)
    if i < len(times) and abs(times[i]-action) < 1.e-6:
        return samples[i][2]
    if not (0 < i < len(samples)):
        return None
    a, b = samples[i-1], samples[i]
    if a[2] is None or b[2] is None or b[0]-a[0] > 1500 or a[1] < b[0]-1.e-6:
        return None
    weight = (action-a[0])/(b[0]-a[0])
    return [v+(w-v)*weight for v, w in zip(a[2], b[2])]


def _distance(a, b):
    return math.dist(a, b) if a is not None and b is not None else None


def _nearest(times, t, tolerance):
    i = bisect_left(times, t)
    choices = [j for j in (i-1, i) if 0 <= j < len(times)]
    best = min(choices, key=lambda j: abs(times[j]-t))
    return best if abs(times[best]-t) <= tolerance else None


def _summary(rows, names):
    return {k: metrics([r[k] for r in rows]) for k in names}


def raw_snapshots(replay, round_num):
    """Retain native snapshots independently of contradictory replay life fields."""
    rnd = next(r for r in replay['rounds'] if r['roundNum'] == round_num)
    readings = defaultdict(dict)
    for event in rnd['events']:
        if event['type'] != 'snapshot':
            continue
        t = event['t'] - rnd['freezetimeEndT']
        if not 0 <= t <= rnd['durationMs'] - rnd['freezetimeEndT']:
            continue
        raw = event['pos']
        xy = rib_to_broadcast_plot(raw['x'], raw['y'], replay['bounds'], replay['map'])
        cells = readings[str(event['actorId'])]
        # A conflicting simultaneous location also blocks interpolation across it.
        cells[t] = xy if all(math.isfinite(v) for v in xy) and cells.get(t, xy) == xy else None
    return {pid: [(t, t+1500, xy) for t, xy in sorted(rows.items())] for pid, rows in readings.items()}


def compare(before, after, ctx, segments, references, shift_ms=0., *, raw=None):
    segments = shift_live_clock(segments, shift_ms)
    frames = after['frames']
    times = [f['video_ms'] for f in frames]
    if ([(f['round_uid'], f['video_ms']) for f in before['frames']]
            != [(f['round_uid'], f['video_ms']) for f in frames] or before['roster'] != after['roster']):
        raise ValueError('Frozen route timeline or roster differs')
    cells = [[{p['player_uid']: p for p in f['players']} for f in b['frames']] for b in (before, after)]
    bindings = _bind(after['roster'], ctx['players'])
    ids = {pid: uid for uid, pid in bindings.items()}
    snap = defaultdict(list)
    for p in ctx['positions']:
        xy = rib_to_broadcast_plot(p['x'], p['y'], ctx['geometry']['bounds'], ctx['map_name'])
        snap[p['player_id']].append((p['action_ms'], p['valid_until_ms'], xy))
    ts = {pid: [p[0] for p in samples] for pid, samples in snap.items()}
    if any(t != sorted(set(t)) for t in ts.values()):
        raise ValueError('RIB snapshots must have increasing per-player times')
    raw_times = {pid: [p[0] for p in points] for pid, points in (raw or {}).items()}
    rows = []
    seen = set()
    for r in references:
        if r['round_uid'] != frames[0]['round_uid'] or not r.get('position_evaluable') or not r.get('visible'):
            continue
        uid, t = r['player_uid'], r['video_ms']
        if (uid, t) in seen:
            raise ValueError('Duplicate named reference at exact native PTS')
        seen.add((uid,t))
        i = _nearest(times, t, .001)
        if i is None:
            raise ValueError('Human reference missing from the native timeline')
        at = map_time(segments, t)
        pid = bindings[uid]
        rp = interpolated(snap[pid], ts.get(pid, []), at[0]) if at else None
        x, y = (c[i][uid] for c in cells)
        rows.append(dict(uid=uid, video_ms=t, reference_id=r.get('reference_id'),
                         before=_distance(x.get('position'), r['position']),
                         after=_distance(y.get('position'), r['position']),
                         rib_linear=_distance(rp, r['position']), source=y.get('position_source'),
                         identity=y['identity_status']))
        if raw is not None:
            raw_xy = interpolated(raw.get(pid, []), raw_times.get(pid, []), at[0]) if at else None
            rows[-1]['rib_raw_linear'] = _distance(raw_xy, r['position'])
    pairs = [r for r in rows if r['after'] is not None and r['rib_linear'] is not None]
    native = []
    for pid, samples in snap.items():
        uid = ids[pid]
        for t, _, xy in samples:
            if t < 0:
                continue
            mapped = inverse_map_time(segments, t)
            target = mapped[0] if mapped else None
            inside = target is not None and times[0]-20 <= target <= times[-1]+20
            i = _nearest(times, target, 20.) if inside else None
            if i is not None and not same_live_segment(segments, times[i], target):
                i = None
            row = dict(uid=uid, action_ms=t, in_clip=inside, video_ms=target,
                       alignment_error_ms=mapped[1] if mapped else None,
                       before=None, after=None, source=None, alternative_uid=None)
            if i is not None and not nonlive_frame(frames[i]):
                estimate = cells[1][i][uid].get('camera_gap_estimate')
                if estimate:
                    row['camera_prior'] = _distance(estimate['position'], xy)
                    row['camera_prior_method'] = estimate['method']
            if i is not None and valid(frames[i]):
                a, b = (c[i][uid] for c in cells)
                row.update(before=_distance(a.get('position'), xy), after=_distance(b.get('position'), xy),
                           source=b.get('position_source'), identity=b['identity_status'])
                if row['after'] is not None and row['after'] > 3:
                    alts = []
                    for other, other_rows in snap.items():
                        if other == pid:
                            continue
                        pos = interpolated(other_rows, ts[other], t)
                        if pos is not None and math.dist(xy, pos) > 3:
                            alts.append((math.dist(b['position'],pos), ids[other]))
                    if alts:
                        distance, alt = min(alts)
                        if distance <= 3 and row['after']-distance > 2:
                            row['alternative_uid'] = alt
            native.append(row)
    runs = []
    for uid in bindings:
        group = []
        for r in [r for r in native if r['uid'] == uid] + [dict(alternative_uid=None)]:
            if group and (r['alternative_uid'] != group[-1]['alternative_uid'] or
                          r['action_ms']-group[-1]['action_ms'] > 1500):
                if len(group) >= 3 and group[-1]['action_ms']-group[0]['action_ms'] >= 1800:
                    runs.append(dict(uid=uid, alternative=group[0]['alternative_uid'],
                                     start=group[0]['action_ms'], end=group[-1]['action_ms'],
                                     n=len(group), sources=sorted({v['source'] for v in group})))
                group = []
            if r['alternative_uid']:
                group.append(r)
    result = dict(human_all=_summary(rows, ('before','after','rib_linear')),
                human_paired=_summary(pairs, ('before','after','rib_linear')), human_cells=rows,
                native_all=_summary(native, ('before','after')),
                native_in_clip=_summary([r for r in native if r['in_clip']], ('before','after')),
                native_cells=native, suspected_identity_runs=runs, alignment_shift_ms=shift_ms)
    camera = [r for r in native if 'camera_prior' in r]
    if camera:
        result['native_camera_priors'] = _summary(camera, ('camera_prior',))
    if raw is not None:
        raw_pairs = [r for r in rows if r['after'] is not None and r['rib_raw_linear'] is not None]
        result['human_raw_all'] = _summary(rows, ('after', 'rib_raw_linear'))
        result['human_raw_paired'] = _summary(raw_pairs, ('after', 'rib_raw_linear'))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'run', 'alignment', 'replay-repo', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--native-clock', type=Path)
    args = parser.parse_args(argv)
    receipt = read(args.run/'receipt.json')
    if (sha(args.run/'routes.json') != receipt['routes_sha256']
            or sha(args.before) != receipt['inputs']['reconstruction_sha256']):
        raise ValueError('Route export or input no longer matches its freeze receipt')
    before, after = read(args.before), read(args.run/'routes.json')
    round_uid = after['frames'][0]['round_uid']
    if 'round_uid' in receipt['inputs']:
        from .trajectory_route_export import select_round
        before = select_round(before, round_uid)
    suffix = re.search(r'(?:^|-)r(\d+)$', round_uid)
    if receipt['round_uid'] != round_uid or (suffix and int(suffix.group(1)) != args.round):
        raise ValueError('The frozen export belongs to a different round')
    ctx = context(after['map_uid'], args.round, args.replay_repo)
    cfg = read(args.alignment)
    if cfg['map_id'] != after['map_uid']:
        raise ValueError('Alignment belongs to a different map')
    rnd = next(r for r in cfg['rounds'] if r['round_num'] == args.round)
    spans = segments_from(rnd['segments'])
    refs = read(args.references) if args.references else []
    shifts = {'configured': 0.}
    if args.native_clock:
        clock = read(args.native_clock).get(str(args.round)) or {}
        if (clock.get('status') == 'candidate'
                and abs(clock['old_anchor_video_ms'] - rnd['anchor_video_ms']) < .01
                and abs(clock['shift_ms']) <= 2000 and len(clock.get('edges', ())) >= 2
                and clock.get('tick_fit_spread_ms', float('inf')) <= 40
                and abs(clock['anchor_video_ms']-rnd['anchor_video_ms']-clock['shift_ms']) < .01):
            shifts['hud_tick_candidate'] = clock['shift_ms']
    catalog, replay = load_replay(after['map_uid'], args.replay_repo)
    raw = raw_snapshots(replay, args.round)
    result = {}
    for label, shift in shifts.items():
        try:
            result[label] = compare(before, after, ctx, spans, refs, shift, raw=raw)
        except AmbiguousClockShift as exc:
            result[label] = dict(status="unavailable", alignment_shift_ms=shift, reason=str(exc))
    result['freeze'] = dict(projection=broadcast_projection_version(replay['map']), routes_sha256=receipt['routes_sha256'], alignment_sha256=sha(args.alignment),
                            references_sha256=sha(args.references) if args.references else None,
                            native_clock_sha256=sha(args.native_clock) if args.native_clock else None,
                            replay_sha256=sha(args.replay_repo/'exports'/'vct_2026'/catalog['rel_path']),
                            round_num=args.round, comparison_is_independent_accuracy_acceptance=False)
    atomic_json(args.output, result)


if __name__ == '__main__':
    main()
