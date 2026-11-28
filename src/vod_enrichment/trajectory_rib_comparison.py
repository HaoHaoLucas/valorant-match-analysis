"""Read-only whole-round comparison of frozen video positions with RIB snapshots.

RIB disagreements are diagnostics, not frame-level ground truth. Player bindings
are fixed by name and agent; no positional reassignment or alignment fit is used.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .agent_names import agent_key
from .alignment import AmbiguousClockShift, inverse_map_time, nonlive_frame, segments_from, same_live_segment, shift_live_clock
from src.team_analysis.minimap import broadcast_projection_version, rib_to_broadcast_plot


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def fixed_bindings(roster, replay):
    result = {}
    for p in roster:
        matches = [str(pid) for pid, q in replay['roster'].items()
                   if p.get('name', '').casefold() == q['name'].casefold()
                   and agent_key(p.get('agent')) == agent_key(replay['agents'].get(str(pid)))]
        if len(matches) != 1:
            raise ValueError('Name/agent binding must be unique: '+p['player_uid'])
        result[p['player_uid']] = matches[0]
    if len(roster) != 10 or len(result) != 10 or len(set(result.values())) != 10:
        raise ValueError('Ten unique fixed player bindings required')
    teams = defaultdict(set)
    for p in roster:
        teams[p['team_uid']].add(replay['roster'][result[p['player_uid']]]['team'])
    if len(teams) != 2 or any(len(t) != 1 for t in teams.values()) or set.union(*teams.values()) != {'A', 'B'}:
        raise ValueError('Inconsistent fixed team bindings')
    return result


def quantile(values, q):
    if not values:
        return None
    s = sorted(values)
    x = (len(s)-1)*q
    lo = int(x)
    return s[lo]+(s[min(lo+1, len(s)-1)]-s[lo])*(x-lo)


def metrics(rows, side):
    values = [r[side+'_error'] for r in rows if r[side+'_error'] is not None]
    return dict(reference_snapshots=len(rows), scored=len(values), missing=len(rows)-len(values),
                mean=sum(values)/len(values) if values else None, median=quantile(values, .5),
                p95=quantile(values, .95), maximum=max(values, default=None),
                within3=sum(x <= 3 for x in values),
                within3_all_reference_fraction=sum(x <= 3 for x in values)/len(rows) if rows else None)


def nearest_index(times, target, tolerance=20.):
    i = bisect.bisect_left(times, target)
    choices = [j for j in (i-1, i) if 0 <= j < len(times)]
    if not choices:
        return None
    j = min(choices, key=lambda j: abs(times[j]-target))
    return j if abs(times[j]-target) <= tolerance else None


def valid_position(frame, state):
    flags = {**frame, **frame.get('validity', {})}
    p = state.get('position')
    return (all(flags.get(k) is True for k in ('view_valid', 'layout_valid', 'registration_valid'))
            and not flags.get('cut') and not nonlive_frame(frame) and state.get('life_state') != 'dead'
            and isinstance(p, (list, tuple)) and len(p) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 100 for x in p))


def replay_index(replay, rnd):
    freeze = rnd['freezetimeEndT']
    life = defaultdict(list)
    for pid, states in rnd.get('playerStates', {}).items():
        for s in states:
            if isinstance(s.get('alive'), bool):
                life[str(pid)].append((s['t']-freeze, 0, s['alive']))
    for event in rnd['events']:
        if event['type'] == 'kill':
            life[str(event['targetId'])].append((event['t']-freeze, 1, False))
    life_times = {}
    deaths = {}
    for pid, rows in life.items():
        rows.sort()
        life_times[pid] = [r[0] for r in rows]
        deaths[pid] = [r[0] for r in rows if not r[2]]

    def alive(pid, action, end=None):
        rows = life[pid]
        i = bisect.bisect_right(life_times.get(pid, ()), action)
        if end is not None:
            dead = deaths.get(pid, ())
            if bisect.bisect_right(dead, end) > bisect.bisect_right(dead, action):
                return False
        return rows[i-1][2] if i else True

    snapshots = defaultdict(list)
    for event in rnd['events']:
        action = event['t']-freeze
        if event['type'] != 'snapshot' or not 0 <= action <= rnd['durationMs']-freeze:
            continue
        pid = str(event['actorId'])
        if alive(pid, action):
            xy = event['pos']
            snapshots[pid].append((action, list(rib_to_broadcast_plot(xy['x'], xy['y'], replay['bounds'], replay['map']))))
    for pid, rows in snapshots.items():
        if len({t for t, p in rows}) != len(rows):
            raise ValueError('Duplicate RIB player snapshot time: '+pid)
        rows.sort()
    return snapshots, alive


def interpolated_snapshot(rows, action, alive_between):
    """Only for alternative-identity diagnostics; never the primary reference."""
    ts = [r[0] for r in rows]
    i = bisect.bisect_left(ts, action)
    if i < len(rows) and abs(ts[i]-action) < 1e-6:
        return rows[i][1]
    if i == 0 or i == len(rows) or ts[i]-ts[i-1] > 1500 or not alive_between(ts[i-1], ts[i]):
        return None
    a, b = rows[i-1], rows[i]
    alpha = (action-a[0])/(b[0]-a[0])
    return [a[1][j]*(1-alpha)+b[1][j]*alpha for j in (0, 1)]


def suspicion_runs(rows):
    runs = []
    groups = defaultdict(list)
    for row in rows:
        groups[row['player_uid']].append(row)
    for uid, values in groups.items():
        run = []

        def flush():
            if len(run) >= 3 and run[-1]['action_ms']-run[0]['action_ms'] >= 1800:
                runs.append(dict(player_uid=uid, alternative_rib_id=run[0]['alternative_rib_id'],
                    start_action_ms=run[0]['action_ms'], end_action_ms=run[-1]['action_ms'],
                    snapshot_count=len(run), median_own_distance=quantile([r['after_error'] for r in run], .5),
                    median_alternative_distance=quantile([r['alternative_distance'] for r in run], .5),
                    status='suspected_only_requires_video_review'))

        for row in sorted(values, key=lambda r: r['action_ms']):
            if not row.get('suspected_identity_conflict'):
                flush()
                run = []
                continue
            if run and (row['alternative_rib_id'] != run[-1]['alternative_rib_id'] or row['action_ms']-run[-1]['action_ms'] > 1500):
                flush()
                run = []
            run.append(row)
        flush()
    return runs


def compare(before, after, replay, rnd, alignment, shift_ms=0.):
    bindings = fixed_bindings(before['roster'], replay)
    if before['roster'] != after['roster']:
        raise ValueError('Candidate roster changed')
    frames, other = before['frames'], after['frames']
    if [(f['round_uid'], f['video_ms']) for f in frames] != [(f['round_uid'], f['video_ms']) for f in other]:
        raise ValueError('Candidate native timeline changed')
    times = [f['video_ms'] for f in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Strictly ordered native timeline required')
    spans = shift_live_clock(segments_from(alignment['segments']), shift_ms)
    snapshots, alive = replay_index(replay, rnd)
    rows = []
    for uid, pid in bindings.items():
        for action, reference in snapshots.get(pid, []):
            mapped = inverse_map_time(spans, action)
            target = mapped[0] if mapped else None
            i = nearest_index(times, target) if target is not None else None
            if i is not None and not same_live_segment(spans, times[i], target):
                i = None
            row = dict(player_uid=uid, rib_player_id=pid, action_ms=action,
                       target_video_ms=target, video_ms=times[i] if i is not None else None,
                       alignment_error_ms=mapped[1] if mapped else None, rib_position=reference,
                       before_error=None, after_error=None, missing_reason=None)
            if i is None:
                row['missing_reason'] = 'outside_native_video_or_unmapped_time'
                rows.append(row)
                continue
            for side, fs in [('before', frames), ('after', other)]:
                state = next(p for p in fs[i]['players'] if p['player_uid'] == uid)
                row[side+'_source'] = state.get('position_source')
                row[side+'_position'] = state.get('position')
                row[side+'_life'] = state.get('life_state')
                row[side+'_identity'] = state.get('identity_status')
                if valid_position(fs[i], state):
                    row[side+'_error'] = math.dist(state['position'], reference)
                else:
                    row[side+'_missing_reason'] = 'invalid_view_dead_or_null'
            if row['after_error'] is not None:
                alternatives = []
                for other_pid, ss in snapshots.items():
                    if other_pid == pid:
                        continue
                    p = interpolated_snapshot(ss, action, lambda start, end: alive(other_pid, start, end))
                    if p is not None:
                        alternatives.append((math.dist(row['after_position'], p), other_pid, math.dist(reference, p)))
                if alternatives:
                    dist, alt, separation = min(alternatives)
                    row.update(alternative_rib_id=alt, alternative_distance=dist,
                        suspected_identity_conflict=(row['after_source'] != 'prior_only' and dist < 3 and
                            row['after_error'] > 3 and row['after_error']-dist > 2 and separation > 3))
            rows.append(row)
    summary = dict(before=metrics(rows, 'before'), after=metrics(rows, 'after'),
        per_player=[dict(player_uid=uid, rib_player_id=pid,
                    name=replay['roster'][pid]['name'], before=metrics([r for r in rows if r['player_uid'] == uid], 'before'),
                    after=metrics([r for r in rows if r['player_uid'] == uid], 'after')) for uid, pid in bindings.items()],
        per_source=[dict(source=source, before=metrics([r for r in rows if (r.get('after_source') or 'unavailable') == source], 'before'),
                    after=metrics([r for r in rows if (r.get('after_source') or 'unavailable') == source], 'after'))
                    for source in sorted({r.get('after_source') or 'unavailable' for r in rows})],
        suspected_identity_runs=suspicion_runs(rows))
    return dict(summary=summary, rows=rows, bindings=bindings)


def validate_scope(before, after, replay, config, round_num, replay_path):
    video = config['video']
    map_uid = config['map_id']
    video_map = f"video-{video['video_id']}-{replay['map'].lower()}"
    if config.get('map_name') and config['map_name'].casefold() != replay['map'].casefold():
        raise ValueError('Alignment map name disagrees with the replay')
    # Canonical harvested replays carry their series and map number in their path.
    series = re.match(r'^(\d+)_', replay_path.parent.name)
    map_number = re.fullmatch(r'm(\d+)_(.+)\.json', replay_path.name, re.IGNORECASE)
    if series and map_number and f'{series[1]}-m{map_number[1]}' != map_uid:
        raise ValueError('Alignment map ID disagrees with the replay path')
    if before['map_uid'] != after['map_uid'] or before['map_uid'] not in {map_uid, video_map}:
        raise ValueError('Candidate map does not match the alignment')
    expected_rounds = {f'{uid}-r{round_num:03}' for uid in (map_uid, video_map)}
    for bundle in (before, after):
        if bundle['asset_id'] != video['asset_id']:
            raise ValueError('Candidate video asset does not match the alignment')
        round_ids = {f['round_uid'] for f in bundle['frames']}
        if len(round_ids) != 1 or not round_ids.issubset(expected_rounds):
            raise ValueError('Candidate frames do not belong to the selected map and round')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'after', 'replay', 'alignment', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--round', required=True, type=int)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rib-comparison-', dir=args.output.parent) as tmp:
        stage = Path(tmp) / 'round'
        stage.mkdir()
        summary = write_comparison(args, stage)
        stage.rename(args.output)
    print(json.dumps(summary), flush=True)


def write_comparison(args, stage):
    hashes = {str(path.resolve()): digest(path) for path in
              (args.before, args.after, args.replay, args.alignment, Path(__file__),
               Path(__file__).with_name('alignment.py'), Path(__file__).parents[1]/'team_analysis/minimap.py')}
    # Freeze all inputs before opening RIB references. Never modify predictions.
    (stage/'input-freeze.json').write_text(json.dumps(hashes, indent=2))
    load = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))
    before, after, replay, config = load(args.before), load(args.after), load(args.replay)['replayData'], load(args.alignment)
    validate_scope(before, after, replay, config, args.round, args.replay)
    rnd = next(r for r in replay['rounds'] if r['roundNum'] == args.round)
    alignment = next(r for r in config['rounds'] if r['round_num'] == args.round)
    primary = compare(before, after, replay, rnd, alignment)
    primary.update(map_id=config['map_id'], round_num=args.round,
        action_duration_ms=rnd['durationMs']-rnd['freezetimeEndT'],
        alignment_status=alignment.get('alignment_status'), projection=broadcast_projection_version(replay['map']),
        registration=config.get('minimap'), frame_count=len(before['frames']),
        native_video_range=[before['frames'][0]['video_ms'], before['frames'][-1]['video_ms']],
        scope='Fixed roster and existing coarse alignment; RIB snapshot disagreements, not validated frame accuracy',
        alignment_fitted_to_positions=False, prediction_changes=False)
    (stage/'comparison.json').write_text(json.dumps(primary, indent=2), encoding='utf-8')
    sensitivity = []
    for shift in range(-1500, 1501, 250):
        try:
            result = compare(before, after, replay, rnd, alignment, shift)
        except AmbiguousClockShift as exc:
            sensitivity.append(dict(shift_ms=shift, status='unavailable', reason=str(exc)))
        else:
            sensitivity.append(dict(shift_ms=shift, **result['summary']))
    (stage/'time-sensitivity.json').write_text(json.dumps(sensitivity, indent=2), encoding='utf-8')
    for path, h in hashes.items():
        if digest(path) != h:
            raise ValueError('Input changed during comparison: '+path)
    receipt = dict(inputs_sha256=hashes, outputs_sha256={name: digest(stage/name) for name in
                   ('input-freeze.json', 'comparison.json', 'time-sensitivity.json')},
                   predictions_modified=False, positional_identity_matching=False,
                   alignment_optimized_for_error=False)
    (stage/'receipt.json').write_text(json.dumps(receipt, indent=2))
    return primary['summary']


if __name__ == '__main__':
    main()
