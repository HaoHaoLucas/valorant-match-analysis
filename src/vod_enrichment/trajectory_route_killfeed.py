"""Read opponent elimination banners from the native broadcast HUD."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache, partial
from importlib.util import find_spec
import hashlib
import json
from pathlib import Path
import re
import unicodedata


from .alignment import nonlive_frame, segments_from
from .media import frames
from .trajectory_route_appearance import valid


# Coordinates refer to a 1920 x 1080 reference frame; the canonical strip is
# resampled so that all recognition stages use the same banner geometry.
_DEFAULT_STRIP = (1470, 90, 450, 240)
_ROW_CENTERS = tuple(round(23 + row * 39.1) for row in range(6))


def _strip_rect(layout):
    if layout is None:
        return None
    if not isinstance(layout, dict) or set(layout) != {'rect'}:
        raise ValueError("killfeed_layout must be null or an object with a rect")
    rect = layout['rect']
    if (not isinstance(rect, (list, tuple)) or len(rect) != 4
            or any(type(n) is not int for n in rect)):
        raise ValueError("killfeed_layout.rect must contain four integer coordinates")
    x, y, width, height = rect
    if min(x, y) < 0 or min(width, height) < 1 or x + width > 1920 or y + height > 1080:
        raise ValueError("killfeed_layout.rect must fit the 1920 x 1080 reference frame")
    return tuple(rect)


def _normalized(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', value).casefold() if c.isalnum())


def _aliases(data=None):
    if data is None:
        data = Path(__file__).with_name('hud_sources.json').read_bytes()
    entries = json.loads(data)['name_aliases']
    return {_normalized(alias): _normalized(spec['canonical']) for alias, spec in entries.items()}


def _roster_names(roster, aliases):
    if aliases is None:
        aliases = _aliases()
    for player in roster:
        name = _normalized(player.get('name') or '')
        canonical = aliases.get(name, name)
        names = {canonical} | {a for a, target in aliases.items() if target == canonical}
        for spelling in names:
            if spelling:
                yield spelling, player['player_uid']


def _victim(text, roster, aliases=None):
    label = _normalized(text)
    candidates = {uid for name, uid in _roster_names(roster, aliases)
                  if label.endswith(name) and 2 <= len(label) - len(name) <= 6}
    return next(iter(candidates)) if len(candidates) == 1 else None


def _ocr_spellings(name):
    # Only use these shapes to request an optical reread of the original pixels.
    for i, char in enumerate(name):
        other = {'o': '0', '0': 'o', 'f': '1', '1': 'f'}.get(char)
        if other is not None:
            yield name[:i] + other + name[i+1:]
        if i and char == name[i-1]:
            yield name[:i] + name[i+1:]


def _reread_victim(text, crop, roster, aliases, recognizer):
    import cv2
    import numpy as np

    label = _normalized(text)
    parts = text.split(maxsplit=1)
    visible_tag = _normalized(parts[0]) if len(parts) == 2 else None
    candidates = set()
    for name, uid in _roster_names(roster, aliases):
        if label.endswith(name) and 2 <= len(label) - len(name) <= 6:
            return None  # An ambiguous exact reading must stay unresolved.
        for spelling in _ocr_spellings(name):
            tag = label[:-len(spelling)]
            if (label.endswith(spelling) and 2 <= len(tag) <= 6
                    and (visible_tag is None or visible_tag == tag)):
                candidates.add((tag, name, uid))
    if len(candidates) != 1:
        return None
    tag, name, uid = candidates.pop()

    ink = crop.min(axis=2)

    def mask(pixels, level):
        return cv2.cvtColor((pixels >= level).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)

    # Read the full label at different contrasts. When there is a clear word
    # gap, also read both sides separately so the team tag cannot bias the name.
    variants = [cv2.resize(crop, None, fx=2, fy=2),
                cv2.resize(crop, None, fx=1, fy=2, interpolation=cv2.INTER_CUBIC)]
    variants.extend(mask(ink, level) for level in (135, 145, 155, 170))
    whole_count = len(variants)
    columns = np.flatnonzero(ink[4:-4].max(axis=0) >= 160)
    gaps = [(b-a, (a+b+1)//2) for a, b in zip(columns, columns[1:])
            if a >= 12 and b <= crop.shape[1]-12 and b-a >= 4]
    if gaps:
        _, split = max(gaps)
        variants.extend([crop[:, :split], crop[:, split:], mask(ink[:, split:], 152)])
    reads, _ = recognizer.text_rec(variants)
    tagged_reads = list(reads[:whole_count])
    if gaps:
        prefix, tag_score = reads[whole_count]
        if _normalized(prefix) == tag and tag_score >= .80:
            tagged_reads.extend((f'{prefix} {reading}', score)
                                for reading, score in reads[whole_count+1:])

    witnesses = []
    for reading, score in tagged_reads:
        if score < .84:
            continue
        matched = _victim(reading, roster, aliases)
        if matched is not None and matched != uid:
            return None
        words = reading.split(maxsplit=1)
        if (matched == uid and _normalized(reading) == tag + name
                and (len(words) == 1 or _normalized(words[0]) == tag)):
            witnesses.append((reading, score))
    if witnesses:
        reading, score = max(witnesses, key=lambda match: match[1])
        return uid, dict(text=reading, ocr_score=round(float(score), 4))


@lru_cache(maxsize=1)
def _ring_kernels():
    import numpy as np
    y, x = np.ogrid[-23:24, -23:24]
    radius = np.hypot(x, y)
    # The white victim-status ring crosses the upper and lower banner borders.
    rings = []
    for r in (18, 19, 20, 21):
        ring = (abs(radius-r) <= 1.15).astype(np.float32)
        rings.append(ring / ring.sum())
    return rings


def _ability_badge(strip, y, boundary):
    import cv2
    import numpy as np
    x = boundary
    band = strip[max(0, y-28):y+29, x-14:x+59]
    cy = min(28, y)
    if len(band) < cy+4:
        return False
    white = (band.min(axis=2) >= 177).astype(np.float32)
    for ring in _ring_kernels():
        coverage = cv2.filter2D(white, -1, ring, borderType=cv2.BORDER_CONSTANT)
        if coverage[cy-4:cy+4, 22:52].max() >= .67:
            return True
    return False


def _canonical_strip(image, strip_rect):
    """Return the same six-row image for OCR and native onset tracking."""
    import cv2
    h, w = image.shape[:2]
    if abs(w / h - 16 / 9) > .025:
        return
    x, y, width, height = strip_rect
    strip = image[round(h * y/1080):round(h * (y + height)/1080),
                  round(w * x/1920):round(w * (x + width)/1920)]
    if not strip.size:
        return
    if strip.shape[:2] != (240, 450):
        return cv2.resize(strip, (450, 240))
    return strip


def _banner_parts(image, strip_rect=_DEFAULT_STRIP):
    import numpy as np
    strip = _canonical_strip(image, strip_rect)
    if strip is None:
        return
    for row, y in enumerate(_ROW_CENTERS):
        band = strip[y-12:y+13].astype(np.int16)
        # Red and teal on the two sides distinguish kills from same-team banners.
        contrast = np.median(band[:, :, 2] - band[:, :, 1], axis=0)
        marker = np.median(contrast[330:360])
        if abs(marker) < 25:
            continue
        polarity = 1 if marker > 0 else -1
        signed = contrast * polarity
        opposing = np.flatnonzero(np.convolve((signed[:359] < -23).astype(int), np.ones(12, int), 'valid') == 12)
        if not len(opposing):
            continue
        boundary = int(opposing[-1]) + 12
        if not 180 <= boundary <= 330 or np.mean(signed[boundary+5:360] > 18) < .72:
            continue
        # A portrait at the left edge of a same-team banner can carry the
        # opposite hue. Require support across the attacker's banner as well.
        if np.count_nonzero(signed[boundary-80:boundary] < -23) < 44:
            continue
        yield (row, strip[y-11:y+12, boundary+2:365], polarity,
               _ability_badge(strip, y, boundary), strip[y-13:y+14, 377:423])


def _banner_crops(image):
    for row, crop, sign, badge, _ in _banner_parts(image):
        yield row, crop, sign, badge


def _banner_signature(crop, portrait, sign):
    import cv2
    import numpy as np

    def normalize(pixels):
        v = pixels.astype(np.float32).ravel()
        v -= v.mean()
        return v / max(float(np.linalg.norm(v)), 1e-6)

    # The victim name is right-aligned and its white strokes survive a change
    # of background. Keep width as well as normalized lettering and portrait.
    ink = crop[2:-2].min(axis=2).astype(np.float32)
    ink = np.maximum(0, ink - np.percentile(ink, 35) - 8)
    columns = np.flatnonzero(ink.max(axis=0) > max(18, ink.max() * .35))
    if len(columns) < 6:
        return None
    canvas = np.zeros((ink.shape[0], 165), np.float32)
    w = min(canvas.shape[1], ink.shape[1])
    canvas[:, -w:] = ink[:, -w:]
    return (sign, int(columns[-1] - columns[0] + 1),
            normalize(cv2.GaussianBlur(canvas, (3, 3), .6)),
            normalize(cv2.resize(portrait, (24, 16))))


def _same_banner(a, b):
    return (a is not None and b is not None and a[0] == b[0]
            and abs(a[1] - b[1]) <= max(5, a[1] * .09)
            and float(a[2] @ b[2]) >= .86 and float(a[3] @ b[3]) >= .80)


def _unique_row(rows, last_row, anchors, rivals, other_rows=()):
    matches = []
    for row, sig in rows.items():
        if abs(row - last_row) > 1 or not all(_same_banner(a, sig) for a in anchors):
            continue
        if row in other_rows or any(all(_same_banner(a, sig) for a in pair) for pair in rivals):
            return None
        matches.append(row)
    return matches[0] if len(matches) == 1 else None



def _events(readings, replay_barriers=()):
    # Two independent OCR readings of a persisted name. Scrolling can change row.
    events = []
    by_uid = defaultdict(list)
    for reading in readings:
        by_uid[reading['player_uid']].append(reading)
    for uid, rows in by_uid.items():
        run = []
        for item in rows + [None]:
            if run and (item is None or item['video_ms'] - run[-1]['video_ms'] > 850
                        or bisect_right(replay_barriers, item['video_ms'])
                        != bisect_right(replay_barriers, run[-1]['video_ms'])):
                if len(run) >= 2 and run[-1]['video_ms'] - run[0]['video_ms'] >= 120:
                    special = next((r for r in run if r.get('victim_status_badge')), None)
                    confirmation = next(r for r in run if r['video_ms'] - run[0]['video_ms'] >= 120)
                    events.append(dict(player_uid=uid, video_ms=run[0]['video_ms'],
                                       last_seen_ms=run[-1]['video_ms'], source='named_opponent_killfeed',
                                       victim_status_badge=bool(special), readings=[run[0], confirmation],
                                       badge_reading=special))
                run = []
            if item is not None and (not run or item['video_ms'] > run[-1]['video_ms']):
                run.append(item)
    return sorted(events, key=lambda e: e['video_ms'])


def _replay_label(image, recognizer):
    """Read the large broadcast replay graphic in the lower right corner."""
    height, width = image.shape[:2]
    corner = image[round(.85 * height):, round(.74 * width):]
    tokens, _ = recognizer(corner, use_cls=False)
    for box, text, confidence in tokens or ():
        if text.strip().upper() == 'REPLAY' and confidence >= .90:
            ys = [point[1] for point in box]
            if max(ys) - min(ys) >= .035 * height:
                return float(confidence)
    return None


def _split_replay_banners(events, readings):
    live, replays = [], []
    for event in events:
        witnesses = {r['video_ms']: r['replay_label_score'] for r in readings
                     if r.get('replay_label_score') is not None and r['player_uid'] == event['player_uid']
                     and r['color'] == event['readings'][0]['color']
                     and event['video_ms'] <= r['video_ms'] <= event['last_seen_ms']}
        if witnesses and max(witnesses) - min(witnesses) >= 120:
            replays.append(dict(event, replay_label_readings=[
                dict(video_ms=t, score=s) for t, s in sorted(witnesses.items())]))
        else:
            live.append(event)
    return live, replays


def _read_frame(t, image, roster, recognizer, samples=None, badge_samples=None, aliases=None, **geometry):
    crops = list(_banner_parts(image, **geometry))
    if samples is not None:
        samples[t] = {row: _banner_signature(crop, face, sign)
                      for row, crop, sign, badge, face in crops if not badge}
    if badge_samples is not None:
        badges = {row: _banner_signature(crop, face, sign)
                  for row, crop, sign, badge, face in crops if badge}
        if badges:
            badge_samples[t] = badges
    if not crops:
        return []
    labels, _ = recognizer.text_rec([crop for _, crop, _, _, _ in crops])
    readings = []
    for (row, crop, sign, badge, _), (text, confidence) in zip(crops, labels):
        uid = _victim(text, roster, aliases)
        correction = None
        if not uid and not badge and confidence >= .84 and crop is not None:
            correction = _reread_victim(text, crop, roster, aliases, recognizer)
            if correction:
                uid, witness = correction
        if (uid and confidence >= .84) or (
                not uid and confidence >= .90 and not badge and 3 <= len(_normalized(text)) <= 32):
            reading = dict(player_uid=uid, video_ms=t, row=row, text=text,
                           color='red' if sign > 0 else 'teal', victim_status_badge=badge,
                           ocr_score=round(float(confidence), 4))
            if correction:
                reading['ocr_reread'] = witness
            readings.append(reading)
    if readings:
        score = _replay_label(image, recognizer)
        if score is not None:
            for reading in readings:
                reading['replay_label_score'] = score
    return readings


def _read_key(reading):
    return (reading['player_uid'] or _normalized(reading['text']), reading['color'])


def _unresolved_aliases(readings, samples, native, replay_barriers, bound_events=(), badge_samples=None):
    """Require repeated OCR and continuity of the victim banner itself."""
    barriers = sorted(set(replay_barriers) | {
        f['video_ms'] for i, f in enumerate(native)
        if not valid(f) or (i and f['video_ms'] - native[i - 1]['video_ms'] > 300)
    })
    first = native[0]['video_ms']
    last = native[-1]['video_ms']
    known = [r for e in bound_events for r in readings
             if r['player_uid'] == e['player_uid'] and r['color'] == e['readings'][0]['color']
             and e['video_ms'] <= r['video_ms'] <= e['last_seen_ms']]
    known.extend(r for r in readings if r.get('replay_label_score') is not None)
    badge_samples = badge_samples or {}
    runs = defaultdict(list)

    def same_banner(a, b, a_samples=samples):
        return (abs(a['row'] - b['row']) <= 1
                and bisect_right(barriers, a['video_ms']) == bisect_right(barriers, b['video_ms'])
                and _same_banner(a_samples.get(a['video_ms'], {}).get(a['row']),
                                 samples.get(b['video_ms'], {}).get(b['row'])))

    for row in sorted(readings, key=lambda r: r['video_ms']):
        t = row['video_ms']
        # Retain the original unknown as review evidence until a repeated
        # named event or a matching special/replay banner accounts for it.
        if row.get('ocr_reread') and row['ocr_score'] >= .90:
            row = dict(row, player_uid=None)
        if (row['player_uid'] or row['victim_status_badge'] or t - first <= 850
                or row.get('replay_label_score') is not None):
            continue
        groups = runs[_read_key(row)]
        run = next((g for g in reversed(groups)
                    if 0 < t - g[-1]['video_ms'] <= 350 and same_banner(g[-1], row)), None)
        if run is None:
            groups.append([row])
        else:
            run.append(row)

    unresolved = []
    for (label, color), groups in runs.items():
        for run in groups:
            start, end = run[0]['video_ms'], run[-1]['video_ms']
            if end - start < 120 or start > last:
                continue
            run_rows = {r['video_ms']: r['row'] for r in run}
            if any(same_banner(k, r) for k in known for r in run
                   if abs(k['video_ms'] - r['video_ms']) <= 850
                   and run_rows.get(k['video_ms'], k['row']) == k['row']):
                continue
            if any(same_banner(dict(video_ms=t, row=row), r, badge_samples)
                   for t, rows in badge_samples.items() if start - 350 <= t <= end + 350
                   for row in rows for r in run
                   if abs(t - r['video_ms']) <= 350 and run_rows.get(t, row) == row):
                continue
            unresolved.append(dict(text=run[0]['text'], normalized_text=label, color=color,
                                   video_ms=start, last_seen_ms=end, readings=run))
    return sorted(unresolved, key=lambda r: r['video_ms'])


def _live_action_clock(image, recognizer, round_uid):
    # The centered scoreboard clock remains visible in live overview cameras.
    # Limit OCR to the scoreboard so time-like strings elsewhere cannot qualify.
    height, width = image.shape[:2]
    clock = image[:round(.09 * height), round(.46 * width):round(.54 * width)]
    tokens, _ = recognizer(clock, use_cls=False)
    labels = {label.upper().replace(" ", "") for _, label, confidence in tokens or () if confidence >= .90}
    round_number = re.search(r"-r(\d+)$", round_uid)
    if not round_number or f"ROUND{int(round_number[1])}" not in labels:
        return False
    for label in labels:
        clock = re.fullmatch(r"([01]):([0-5][0-9])", label)
        if clock and 0 < 60 * int(clock[1]) + int(clock[2]) <= 100:
            return True
    return False


def _confirmation_stop(last, clock_segments):
    """End the post-window read at the first break in live video coverage."""
    cursor = last['video_ms']
    deadline = cursor + 300
    if not clock_segments:
        return deadline
    number = re.search(r"-r(\d+)$", last.get('round_uid', ''))
    if not number:
        # A clock was supplied but cannot be bound to this round.
        return cursor
    rows = clock_segments.get(str(int(number[1])))
    if rows is None:
        return deadline
    # A later live span cannot confirm across even a sub-frame pause or gap.
    # Adjacent live spans can split a continuous video at a clock-fit knot.
    for span in segments_from(rows):
        if span.video_end_ms <= cursor:
            continue
        if span.kind != 'live' or span.video_start_ms > cursor:
            break
        cursor = span.video_end_ms
        if cursor >= deadline:
            return deadline
    return cursor


def _scan_readings(native, path, roster, recognizer, samples=None, read_frames=None,
                   replay_intervals=(), badge_samples=None, aliases=None, *,
                   clock_segments=None, **geometry):
    read_frames = read_frames or frames
    times = [f['video_ms'] for f in native]
    readings = []
    read = partial(_read_frame, roster=roster, recognizer=recognizer, samples=samples, **geometry)
    if aliases is not None:
        read = partial(read, aliases=aliases)
    if badge_samples is not None:
        read = partial(read, badge_samples=badge_samples)
    for t, image in read_frames(path, times[0], times[-1]+.001, fps=4):
        i = bisect_left(times, t)
        j = min((k for k in (i-1, i) if 0 <= k < len(times)), key=lambda k: abs(times[k]-t))
        native_frame = native[j]
        if (abs(times[j]-t) > 50 or nonlive_frame(native_frame)
                or native_frame.get('validity', {}).get('cut')
                or any(a <= t < b for a, b in replay_intervals)):
            continue
        if valid(native_frame):
            readings.extend(read(t, image))
            continue
        # Repeated named banners and a live action clock can establish
        # a casualty independently of coordinate registration.
        rows = read(t, image)
        if (any(r['player_uid'] for r in rows)
                and not any(r.get('replay_label_score') is not None for r in rows)
                and _live_action_clock(image, recognizer, native_frame.get('round_uid', ''))):
            readings.extend(dict(r, live_without_minimap=True) for r in rows if r['player_uid'])
    if valid(native[-1]):
        # A round can close on the first frame of its final elimination banner.
        # Post-window frames may confirm only names already visible on that frame.
        stop = _confirmation_stop(native[-1], clock_segments)
        if stop <= times[-1]:
            return readings
        visible = set()
        for t, image in read_frames(path, times[-1], stop, fps=8):
            if t >= stop:
                break
            inside = abs(t-times[-1]) <= .001
            if not inside and not visible:
                break
            if any(a <= t and b > times[-1] for a, b in replay_intervals):
                break
            rows = read(t, image)
            if not inside and any(r.get('replay_label_score') is not None for r in rows):
                break
            names = {_read_key(r) for r in rows}
            if inside:
                visible = names
            else:
                visible.intersection_update(names)
            readings.extend(r for r in rows if _read_key(r) in visible)
    return readings


def _native_onset(path, left, last, last_row, anchors, rivals, read_frames=None, **geometry):
    read_frames = read_frames or frames
    # Decode the fraction of a second between the earliest sparse match and
    # the preceding sample. Keep timestamps on the native presentation clock.
    fine = []
    for t, image in read_frames(path, left, last, fps=None):
        rows = {row: _banner_signature(crop, face, sign)
                for row, crop, sign, badge, face in _banner_parts(image, **geometry) if not badge}
        fine.append((t, rows))
    for t, rows in reversed(fine):
        row = _unique_row(rows, last_row, anchors, rivals)
        if row is None or last - t > 55:
            break
        last, last_row = t, row
    return last, last_row


def _recover_onsets(events, samples, readings, native, path, read_frames=None, **geometry):
    """Date a confirmed victim banner by following its image back to first appearance."""
    if not events:
        return
    named = defaultdict(list)
    for reading in readings:
        named[reading["video_ms"]].append((reading["row"], reading["player_uid"]))
    times = sorted(samples)
    native_times = [f['video_ms'] for f in native]
    # Never carry identity across missing/invalid broadcast frames. Post-round
    # reads may confirm the final banner, but cannot introduce an earlier victim.
    barriers = [t for i, (t, f) in enumerate(zip(native_times, native))
                if not valid(f) or (i and t - native_times[i - 1] > 300)]
    pairs = []
    for e in events:
        a, b = e['readings'][:2]
        first = samples.get(a['video_ms'], {}).get(a['row'])
        second = samples.get(b['video_ms'], {}).get(b['row'])
        uninterrupted = bisect_right(barriers, a['video_ms']) == bisect_right(barriers, b['video_ms'])
        pairs.append((first, second) if uninterrupted and _same_banner(first, second) else None)
    previous_end = {}
    for event, anchors in zip(events, pairs):
        uid, start = event['player_uid'], event['video_ms']
        # Keep distinct deaths of a revived player separate under apply()'s
        # repeated-banner rule, and preserve scan()'s initial-round exclusion.
        floor = max(native_times[0] + 850.001, start - 3500,
                    previous_end.get(uid, float('-inf')) + 1800)
        previous_end[uid] = max(previous_end.get(uid, start), event['last_seen_ms'])
        if not anchors or event.get('victim_status_badge'):
            continue
        cut = bisect_right(barriers, start)
        if cut:
            floor = max(floor, barriers[cut - 1] + .001)
        rivals = [pair for other, pair in zip(events, pairs)
                  if pair and other['player_uid'] != uid and pair[0][0] == anchors[0][0]]
        last_row = event['readings'][0]['row']
        last = start
        support = []
        for i in range(bisect_left(times, start) - 1, bisect_left(times, floor) - 1, -1):
            t = times[i]
            if last - t > 300:
                break
            other_rows = {row for row, player in named[t] if player != uid}
            row = _unique_row(samples[t], last_row, anchors, rivals, other_rows)
            if row is None:
                break
            support.append(dict(video_ms=t, row=row))
            last, last_row = t, row
        if len(support) < 3:
            continue
        j = bisect_left(times, last)
        left = max(floor, last - 300, times[j - 1] + .002 if j else floor)
        last, last_row = _native_onset(path, left, last, last_row, anchors, rivals, read_frames, **geometry)
        event['banner_onset'] = dict(video_ms=last, row=last_row, first_named_ms=start,
                                     matched_samples=list(reversed(support)))
        event['video_ms'] = last
    events.sort(key=lambda e: e['video_ms'])


def scan(bundle, source, *, decode_threads=0):
    rect = _strip_rect(source.get('killfeed_layout', {'rect': _DEFAULT_STRIP}))
    if rect is None:
        return dict(status='layout_disabled', events=[], killfeed_layout=None)
    layout = {'rect': list(rect)}
    if find_spec('rapidocr_onnxruntime') is None:
        return dict(status='ocr_unavailable', events=[], killfeed_layout=layout)
    geometry = {'strip_rect': rect} if rect != _DEFAULT_STRIP else {}
    from rapidocr_onnxruntime import RapidOCR
    from importlib.metadata import version
    from .trajectory_reconstruction import sha
    native = bundle['frames']
    recognizer = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    samples, badge_samples = {}, {}
    path = Path(source['media_path'])
    read_frames = partial(frames, decode_threads=decode_threads) if decode_threads else frames
    replay_intervals = bundle.get('broadcast_replay_intervals_ms', ())
    # Pin a single registry snapshot to this scan and reload it on a retry.
    registry = Path(__file__).with_name('hud_sources.json').read_bytes()
    readings = _scan_readings(native, path, bundle['roster'], recognizer, samples, read_frames,
                              replay_intervals, badge_samples, _aliases(registry),
                              clock_segments=source.get('clock_segments'), **geometry)
    module = Path(find_spec('rapidocr_onnxruntime').origin).parent
    replay_barriers = sorted({a for a, _ in replay_intervals}
                             | {f['video_ms'] for f in native
                                if nonlive_frame(f) or f.get('validity', {}).get('cut')})
    named = [r for r in readings if r['player_uid']]
    events = [e for e in _events(named, replay_barriers)
              if e['video_ms'] - native[0]['video_ms'] > 850]
    events, replays = _split_replay_banners(events, named)
    unresolved = _unresolved_aliases(readings, samples, native, replay_barriers, events, badge_samples)
    _recover_onsets(events, samples, named, native, path, read_frames, **geometry)
    return dict(status='alias_review_required' if unresolved else 'scanned',
                killfeed_layout=layout, unresolved_aliases=unresolved, alias_sha256=hashlib.sha256(registry).hexdigest(),
                asset_id=bundle['asset_id'], round_uid=native[0]['round_uid'],
                engine_version=version('rapidocr-onnxruntime'),
                recognizer_sha256=sha(module/'models/ch_PP-OCRv4_rec_infer.onnx'), events=[e for e in events if not e['victim_status_badge']],
                special_banners=[e for e in events if e['victim_status_badge']], replay_banners=replays)


def fresh_return_witnesses(native, states, start, stop, *, kill_ms):
    """Distinguish a restored living card from the previous life lingering on air.

    Invalid video cannot establish that a card went away. Once a new life has
    independent support, early readings cannot turn it back into a stale card.
    Return native indices so life clipping and relocation share one decision.
    """
    eps = 1e-6
    onset = native[start]["video_ms"] if kill_ms is None else kill_ms
    # A validated living -> gray -> living card transition is more specific
    # than a generic positive HP run. Both the life latch and the relocation
    # must use its native onset, even if a slower reader spoke first.
    if kill_ms is not None:
        for i in range(start, stop):
            p = states[i]
            if (p.get("verified_return_from_kill_ms") == kill_ms
                    and p["life_state"] == "alive" and valid(native[i])
                    and not native[i].get("cut")):
                return [i]
    initial_segment = states[start].get("life_segment_id")
    previous = early = hidden = None
    stale = separated = False
    witnesses = []
    for i in range(start, stop):
        f, p = native[i], states[i]
        t = f["video_ms"]
        if not valid(f) or f.get("cut"):
            previous = early = hidden = None
            witnesses.clear()
            continue
        if previous is not None and t - previous > 350 + eps:
            early = hidden = None
            witnesses.clear()
        previous = t
        segment = p.get("life_segment_id")
        if (initial_segment and segment and initial_segment != segment):
            separated = True
        if p["life_state"] != "alive":
            witnesses.clear()
            early = None
            if hidden is None:
                hidden = t
            # Two missed 5 Hz samples can be caused by an unreadable name.
            if p["life_state"] == "dead" or t - hidden >= 600 - eps:
                separated = True
            continue
        hidden = None
        if p.get("life_observed_at_ms") != t:
            continue
        if t - onset < 1000 - eps:
            if early is not None and t - early <= 350 + eps:
                stale = True
            early = t
            continue
        if stale and not separated:
            continue
        if witnesses and t - native[witnesses[-1]]["video_ms"] > 350 + eps:
            witnesses.clear()
        witnesses.append(i)
        if t - native[witnesses[0]]["video_ms"] >= 600 - eps:
            return witnesses
    return []


def _active_again(native, states, start, stop, *, fresh_return=False, kill_ms=None):
    if fresh_return:
        indices = fresh_return_witnesses(native, states, start, stop, kill_ms=kill_ms)
        return indices[0] if indices else stop
    # Preserve the original positive-HUD policy for legacy, unpinned inputs.
    t0 = last_valid = native[start]['video_ms']
    first = None
    for i in range(start + 1, stop):
        t = native[i]['video_ms']
        if t - last_valid > 1000:
            first = None
        if not valid(native[i]):
            first = None
            continue
        last_valid = t
        if states[i]['life_state'] != 'alive' or t - t0 < 1000:
            first = None
        elif first is None:
            first = i
        elif t - native[first]['video_ms'] >= 600:
            return first
    return stop


def distinct_victim_kills(events):
    """Yield the first reading of each kill banner for a single victim."""
    last_seen = float('-inf')
    for event in sorted(events, key=lambda e: e['video_ms']):
        onset = event['video_ms']
        duplicate = onset - last_seen < 1800
        last_seen = max(last_seen, event.get('last_seen_ms', onset))
        if not duplicate:
            yield event


def has_sage_teammate(roster, member):
    """A player cannot receive their own resurrection."""
    team = member.get("team_uid")
    return bool(team) and any(
        s.get("team_uid") == team and s["player_uid"] != member["player_uid"]
        and (s.get("agent") or "").casefold() == "sage"
        for s in roster
    )


def apply(routes, evidence, *, fresh_return=False):
    """Clip displayed routes against repeated victim readings within one round."""
    events = evidence['events']
    if not events:
        return
    native = routes['frames']
    if (evidence['asset_id'] != routes['asset_id']
            or any(f['round_uid'] != evidence['round_uid'] for f in native)):
        raise ValueError('Killfeed belongs to a different video or round')
    times = [f['video_ms'] for f in native]
    by_uid = defaultdict(list)
    for event in events:
        by_uid[event['player_uid']].append(event)
    sage_teams = {p['team_uid'] for p in routes['roster'] if (p.get('agent') or '').casefold() == 'sage'}
    for p in routes['roster']:
        uid = p['player_uid']
        if uid not in by_uid:
            continue
        states = [next(x for x in f['players'] if x['player_uid'] == uid) for f in native]
        may_return = (
            not p.get("agent")
            or (has_sage_teammate(routes["roster"], p) if fresh_return
                else p["team_uid"] in sage_teams)
            or p["agent"].casefold() in {"phoenix", "clove", "kayo", "kay/o"}
        )
        ordered = list(distinct_victim_kills(by_uid[uid]))
        for n, event in enumerate(ordered):
            start = bisect_left(times, event['video_ms'] - .001)
            if start >= len(times):
                continue
            limit = len(times)
            if fresh_return and may_return and n + 1 < len(ordered):
                limit = bisect_left(times, ordered[n + 1]['video_ms'] - .001)
            stop = (_active_again(native, states, start, limit, fresh_return=fresh_return,
                                  kill_ms=event['video_ms']) if may_return else limit)
            for i in range(start, stop):
                state = states[i]
                if state.get('life_source') == 'named_opponent_killfeed':
                    continue
                prior = state['life_state']
                state.clear()
                state.update(player_uid=uid, life_state='dead', life_segment_id=None, life_before_feed=prior,
                             life_source='named_opponent_killfeed', killfeed_video_ms=event['video_ms'],
                             method='named_opponent_killfeed', position=None, position_source=None,
                             identity_status='assigned', identity_candidates=[], observation_ids=[],
                             conditional_alive=False, uncertainty=None, break_before=True)
            if stop < limit:
                states[stop]['break_before'] = True
