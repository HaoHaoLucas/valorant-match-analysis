"""Sampling-aware continuity metrics and pre-solver video diagnostics."""
from collections import Counter, defaultdict

from .trajectory_route_appearance import valid


MAX_INTERVAL_MS = 350


def input_quality(raw):
    """Audit native detector inputs before adding any derived observations."""
    states = Counter()
    by_player = defaultdict(Counter)
    registration = Counter()
    valid_samples = {}
    previous = None
    epoch = 0
    for frame in raw['frames']:
        t = frame['video_ms']
        if previous is not None and t <= previous:
            raise ValueError('Expected increasing native timestamps')
        if previous is not None and t - previous > MAX_INTERVAL_MS:
            epoch += 1
        previous = t
        flag = frame.get('validity', {}).get('registration_valid')
        registration['unknown' if flag is None else 'valid' if flag else 'invalid'] += 1
        if not valid(frame):
            epoch += 1
            continue
        valid_samples[t] = epoch
        for player in frame['players']:
            states[player['life_state']] += 1
            by_player[player['player_uid']][player['life_state']] += 1

    samples = empty = 0
    runs = []
    start = last = previous = None
    for batch in raw['observations']:
        t = batch['video_ms']
        if previous is not None and t <= previous:
            raise ValueError('Expected increasing detector timestamps')
        previous = t
        usable = t in valid_samples and batch.get('view_valid') and not batch.get('cut')
        samples += int(bool(usable))
        if not usable or batch['detections']:
            start = None
            continue
        empty += 1
        if start is None or valid_samples[t] != valid_samples[last] or t - last > MAX_INTERVAL_MS:
            start = t
            runs.append(dict(start_ms=t, count=0))
        last = t
        runs[-1]['count'] += 1
        runs[-1].update(end_ms=t, span_ms=t-start)

    warnings = []
    if not valid_samples:
        warnings.append('no_valid_view')
    if not registration['valid']:
        warnings.append('registration_unverified' if registration['unknown'] else 'registration_failed')
    if valid_samples and not states['alive']:
        warnings.append('no_confirmed_alive')
    if not samples:
        warnings.append('no_valid_detection_samples')
    elif samples == empty:
        warnings.append('all_detections_empty')
    elif any(r['count'] >= 3 for r in runs):
        warnings.append('consecutive_empty_detections')
    return dict(native_frames=len(raw['frames']), valid_frames=len(valid_samples),
                registration_frames=dict(registration), life_counts=dict(states),
                player_life_counts={uid: dict(c) for uid, c in by_player.items()},
                valid_detection_samples=samples, empty_detection_samples=empty,
                empty_runs=runs, warnings=warnings)


def _summarize(sequence):
    first = sequence[0]
    # Durations only credit intervals with the same verdict on both ends.
    result = dict(uid=first['uid'], start_ms=first['video_ms'], end_ms=sequence[-1]['video_ms'],
                  samples=len(sequence), assigned_transitions=0, switches=0, fragments=0,
                  longest_wrong_ms=0, longest_correct_ms=0, recovery_ms=[], unresolved_losses=0,
                  post_occlusion_ms=[], unresolved_occlusions=0)
    last_uid = last_status = None
    had_assignment = had_correct = False
    loss = exit_at = None
    for sample in sequence:
        t, uid, status = sample['video_ms'], sample['assigned_uid'], sample['status']
        if uid is not None:
            if last_uid is not None:
                result['assigned_transitions'] += 1
                result['switches'] += int(uid != last_uid)
            elif had_assignment:
                result['fragments'] += 1
            had_assignment = True
        if status != last_status:
            since = t
        if status in ('correct', 'wrong'):
            key = f'longest_{status}_ms'
            result[key] = max(result[key], t-since)
        if sample['after_occlusion']:
            if exit_at is not None:
                result['unresolved_occlusions'] += 1
            exit_at = t
        if status == 'correct':
            had_correct = True
            if loss is not None:
                result['recovery_ms'].append(t-loss)
                loss = None
            if exit_at is not None:
                result['post_occlusion_ms'].append(t-exit_at)
                exit_at = None
        elif had_correct and loss is None:
            loss = t
        last_uid, last_status = uid, status
    result['unresolved_losses'] = int(loss is not None)
    result['unresolved_occlusions'] += int(exit_at is not None)
    return result


def identity_continuity(rows, frames):
    """Compare consecutive independent reviews only inside a live continuous view."""
    reviews = {r['video_ms']: r['named_reviews'] for r in rows}
    sequences = []
    active = {}
    known_life = {}
    previous = None
    excluded = 0
    for frame in sorted(frames, key=lambda f: f['video_ms']):
        t = frame['video_ms']
        if not valid(frame):
            active.clear()
            known_life.clear()
            excluded += len(reviews.get(t, ()))
            continue
        if previous is not None and t - previous > MAX_INTERVAL_MS:
            active.clear()
        previous = t
        dead = set()
        for p in frame['players']:
            uid, life = p['player_uid'], p.get('life_segment_id')
            if p['life_state'] == 'dead':
                dead.add(uid)
            if uid in dead or (life is not None and known_life.get(uid, life) != life):
                active.pop(uid, None)
            if life is not None:
                known_life[uid] = life
        if t not in reviews:
            continue
        current = {}
        for sample in reviews[t]:
            uid = sample['uid']
            if uid in dead:
                excluded += 1
                continue
            seq = active.get(uid)
            if not seq or t - seq[-1]['video_ms'] > MAX_INTERVAL_MS:
                seq = []
                sequences.append(seq)
            seq.append(sample)
            current[uid] = seq
        active = current

    details = [_summarize(seq) for seq in sequences]
    out = dict(max_interval_ms=MAX_INTERVAL_MS, excluded_nonlive=excluded, sequences=details)
    for k in ('samples', 'assigned_transitions', 'switches', 'fragments', 'unresolved_losses',
              'unresolved_occlusions'):
        out[k] = sum(d[k] for d in details)
    for k in ('longest_wrong_ms', 'longest_correct_ms'):
        out[k] = max((d[k] for d in details), default=None)
    for k in ('recovery_ms', 'post_occlusion_ms'):
        out[k] = [delay for d in details for delay in d[k]]
    return out
