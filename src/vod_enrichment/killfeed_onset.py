"""Date confirmed eliminations from the native entry animation of the killfeed.

This is a separate clock observation. The original OCR / life evidence is
never rewritten. No replay events, routes or player positions are inputs.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import isfinite
from pathlib import Path

from .alignment import nonlive_frame
from .media import frames
from .trajectory_reconstruction import sha
from .trajectory_route_killfeed import _DEFAULT_STRIP, _strip_rect


# A displayed banner lasts about five seconds. Allow a second of margin,
# but do not read an entire long round into memory to retrace a late OCR hit.
_LOOKBACK_MS = 6000
_MAX_STEP_MS = 55
_ROWS = tuple(round(23 + row * 39.1) for row in range(6))


def _strips(path, start, stop, rect, size, decode_threads):
    """Use the same 16:9 HUD layout and native PTS as the name reader."""
    import cv2

    x, y, w, h = rect
    previous = float('-inf')
    for t, image in frames(path, start, stop, fps=None, decode_threads=decode_threads):
        height, width = image.shape[:2]
        if (width, height) != size or abs(width / height - 16 / 9) > .025:
            raise ValueError('Unexpected killfeed video dimensions')
        if not isfinite(t) or t <= previous:
            raise ValueError('Invalid decoded killfeed timeline')
        previous = t
        crop = image[round(height * y / 1080):round(height * (y + h) / 1080),
                     round(width * x / 1920):round(width * (x + w) / 1920)]
        if crop.size:
            yield t, cv2.resize(crop, (450, 240))


def _appearance(strip):
    """Normalize local contrast separately on the two sides of each banner."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ink = gray - cv2.GaussianBlur(gray, (9, 9), 2)
    rows = np.stack([ink[y - 10:y + 11, 70:428] for y in _ROWS])

    def normalize(patch):
        values = patch.reshape(len(_ROWS), -1)
        return values / np.maximum(1, np.linalg.norm(values, axis=1, keepdims=True))

    # The weapon and attacker on the left, victim name and portrait on the
    # right. Two eliminations by one attacker can share the whole left side.
    return normalize(rows[:, :, :230]), normalize(rows[:, :, 230:])


def _entry(strip, row, color):
    """Before text is revealed a flat plate spans *both* sides in attacker color."""
    import cv2

    y = _ROWS[row]
    mean, std = cv2.meanStdDev(strip[y - 9:y + 10, 65:420])
    red_minus_green = mean[2, 0] - mean[1, 0]
    # A full-screen ability or POV transition can be equally uniformly
    # tinted. A real entry has an edge at the right end of the plate.
    outside = cv2.mean(strip[y - 9:y + 10, 435:445])
    contrast = max(abs(outside[i] - mean[i, 0]) for i in range(3))
    if (std.max() < 18 and contrast > 25
            and (red_minus_green if color == 'teal' else -red_minus_green) > 45):
        return mean


def _matching_row(appearance, template, row):
    """Backwards through time the banner can only stay put or move down."""
    import numpy as np

    left, right = appearance
    scores = np.minimum(left @ template[0], right @ template[1])
    hits = np.flatnonzero(scores >= .55)
    if len(hits) > 1:
        return 'ambiguous'
    return int(hits[0]) if len(hits) and hits[0] >= row else None


def _trace(event, index, native, times, images, barriers):
    first, confirmation = event['readings'][:2]
    t, u = first['video_ms'], confirmation['video_ms']
    row, color = first['row'], first['color']
    result = dict(player_uid=event['player_uid'], original_ms=event['video_ms'],
                  first_read_ms=t, event_indices=[index], onset_ms=None, previous_ms=None,
                  first_matched_ms=None, onset_row=None, bridged_ms=[], row_changes=[])

    def finish(reason):
        return dict(result, reason=reason)

    if (event.get('source') != 'named_opponent_killfeed' or event.get('victim_status_badge')
            or color not in ('red', 'teal') or not 0 <= confirmation['row'] <= row < len(_ROWS)
            or u <= t or event['video_ms'] > t
            or any(r['player_uid'] != event['player_uid'] or r['color'] != color
                   or r.get('victim_status_badge') or r.get('replay_label_score') is not None
                   for r in (first, confirmation))):
        return finish('inconsistent_readings')
    start = bisect_left(times, t)
    end = bisect_left(times, u)
    if (start == len(times) or times[start] != t or t not in images or u not in images
            or end == len(times) or times[end] != u):
        return finish('missing_read_frame')
    if bisect_right(barriers, u) != bisect_left(barriers, t):
        return finish('nonlive_reading')
    if any(times[k] not in images or times[k] - times[k - 1] > _MAX_STEP_MS
           for k in range(start + 1, end + 1)):
        return finish('interrupted_confirmation')
    template = tuple(side[row] for side in _appearance(images[t]))
    if _matching_row(_appearance(images[u]), template, 0) != confirmation['row']:
        return finish('unconfirmed_appearance')

    def contiguous(i):
        # Check both timelines. A decoded frame without its original native
        # metadata (or vice versa) cannot be used to certify adjacency.
        return (i >= 0 and times[i] in images and times[i + 1] - times[i] <= _MAX_STEP_MS
                and bisect_left(barriers, times[i]) == bisect_right(barriers, times[i + 1]))

    i = start - 1
    result['first_matched_ms'] = t
    while contiguous(i):
        stamp = times[i]
        plate = _entry(images[stamp], row, color)
        if plate is not None:
            last = stamp
            while contiguous(i - 1):
                previous = _entry(images[times[i - 1]], row, color)
                if previous is None or abs(previous - plate).max() > 20:
                    break
                i -= 1
            if not contiguous(i - 1) or times[i] - times[0] <= 850:
                return finish('truncated_entry')
            if last - times[i] > 300:
                return finish('sustained_color')
            result.update(onset_ms=times[i], previous_ms=times[i - 1], onset_row=row)
            return finish(None)

        hit = _matching_row(_appearance(images[stamp]), template, row)
        if hit == 'ambiguous':
            return finish('ambiguous_row')
        if hit is None:
            # POV changes can drop all HUD for exactly one decoded frame. A
            # missing PTS, replay or second unreadable frame is a hard stop.
            if native[i].get('view_valid') is not False or not contiguous(i - 1):
                return finish('lost_banner')
            hit = _matching_row(_appearance(images[times[i - 1]]), template, row)
            if hit != row:
                return finish('lost_banner')
            result['bridged_ms'].append(stamp)
            i -= 1
        if hit != row:
            result['row_changes'].append(dict(video_ms=times[i + 1], from_row=hit, to_row=row))
        row = hit
        result['first_matched_ms'] = times[i]
        i -= 1
    return finish('interrupted_track')


def _group(traces):
    # Deduplicate only when two complete backwards paths terminate at the
    # same physical banner entrance. Repeated names alone prove nothing.
    groups = defaultdict(list)
    episodes = []
    for trace in traces:
        if trace['reason']:
            episodes.append(trace)
        else:
            groups[trace['onset_ms'], trace['onset_row']].append(trace)
    for group in groups.values():
        if len({e['player_uid'] for e in group}) != 1:
            episodes.extend(dict(e, reason='conflicting_identities') for e in group)
            continue
        # A later path must include the same row movements and interruptions
        # up to every earlier read. Never borrow an unrelated earlier OCR hit.
        episode = max(group, key=lambda e: e['first_read_ms']).copy()
        if not all(
                e['first_matched_ms'] == episode['first_matched_ms']
                and e['row_changes'] == [m for m in episode['row_changes']
                                         if m['video_ms'] <= e['first_read_ms']]
                and e['bridged_ms'] == [t for t in episode['bridged_ms'] if t <= e['first_read_ms']]
                for e in group):
            episodes.extend(dict(e, reason='conflicting_paths') for e in group)
            continue
        episode.update(original_ms=min(e['original_ms'] for e in group),
                       first_read_ms=min(e['first_read_ms'] for e in group),
                       event_indices=sorted(e['event_indices'][0] for e in group))
        episode['last_read_ms'] = max(e['first_read_ms'] for e in group)
        episodes.append(episode)
    return sorted(episodes, key=lambda e: e['first_read_ms'])


def banner_episodes(bundle, source, *, decode_threads=1):
    """Return a partition of the raw feed's event indices with native evidence.

    A trusted episode has reason=None and an adjacent pair of original video
    timestamps (previous_ms, onset_ms). The first matching full image and the
    first named OCR read are separate observations. An unverified onset never
    silently falls back to the OCR timestamp. Input dictionaries are read-only.
    """
    feed = bundle['killfeed_evidence']
    events = feed['events']
    if not events:
        return []
    path = Path(source['media_path'])
    digest = source.get('media_sha256')
    if not digest or digest != bundle.get('provenance', {}).get('media_sha256') or digest != sha(path):
        raise ValueError('Killfeed media does not match the source and raw observations')
    if (feed.get('status') != 'scanned' or not feed.get('asset_id') or feed['asset_id'] != bundle.get('asset_id')
            or not feed.get('round_uid') or not feed['round_uid'].startswith(source['map_id'] + '-r')
            or bundle.get('map_uid') != source['map_id']):
        raise ValueError('Expected a confirmed killfeed from the same asset and map')
    size = tuple(source['registration']['native_size'])
    rect = _strip_rect(feed.get('killfeed_layout'))
    if rect is None or rect != _strip_rect(source.get('killfeed_layout', {'rect': _DEFAULT_STRIP})):
        raise ValueError('Events require a matching killfeed layout')
    native = bundle['frames']
    times = [f['video_ms'] for f in native]
    if not times or any(f.get('round_uid') != feed['round_uid'] for f in native):
        raise ValueError('Events require native frames from the same round')
    native_pts = set(times)
    if any(not isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Native frame timestamps must be finite and strictly increasing')
    for event in events:
        reads = event.get('readings', ())
        if (len(reads) < 2 or not isfinite(event['video_ms'])
                or any(not isfinite(r['video_ms']) or type(r['row']) is not int for r in reads[:2])):
            raise ValueError('Expected two timestamped OCR readings for each event')
    replays = bundle.get('broadcast_replay_intervals_ms', ())
    if any(not isfinite(a) or not isfinite(b) or b <= a for a, b in replays):
        raise ValueError('Invalid broadcast replay interval')
    barriers = sorted({t for t, f in zip(times, native)
                       if nonlive_frame(f) or any(a <= t < b for a, b in replays)}
                      | {a for a, _ in replays})
    pending = sorted((e['readings'][0]['video_ms'], i) for i, e in enumerate(events))
    traces = []
    # Coalesce neighboring queries while bounding the number of decoded images.
    while pending:
        first = pending[0][0]
        n = bisect_right(pending, (first + _LOOKBACK_MS, len(events)))
        batch, pending = pending[:n], pending[n:]
        last = max(events[i]['readings'][1]['video_ms'] for _, i in batch)
        start = max(0, first - _LOOKBACK_MS)
        images = dict(_strips(path, start, last + .001, rect, size, decode_threads))
        # A missing metadata row matters even when the two remaining PTS
        # happen to be within the normal frame-gap allowance.
        cuts = sorted(set(barriers) | {t for t in images if t <= times[-1] and t not in native_pts})
        traces.extend(_trace(events[i], i, native, times, images, cuts) for _, i in batch)
    return _group(traces)
