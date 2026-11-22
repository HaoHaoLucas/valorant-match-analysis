"""Locate an obscured carrier using the named HUD card and the broadcast minimap spike glyph."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .hud_candidates import card_rect, health_bar_evidence
from .rings import name_visible
from .trajectory_reconstruction import sha
from .trajectory_reconstruction_review import _inverse
from .trajectory_routes import _estimate


GLYPH = Path(__file__).parent / 'templates' / 'hud_americas2026' / 'spike.png'
LAYOUT = Path(__file__).with_name('hud_americas2026.json')


@lru_cache(maxsize=32)
def _glyph(width):
    original = cv2.imread(str(GLYPH), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(original > 80)
    symbol = original[ys.min():ys.max()+1, xs.min():xs.max()+1]
    padded = cv2.copyMakeBorder(symbol, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(padded, (width, round(width*padded.shape[0]/padded.shape[1])),
                      interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=32)
def _symbol_regions(width):
    icon = _glyph(width)
    outline = np.zeros_like(icon)
    ys, xs = np.nonzero(icon > 120)
    hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
    cv2.fillConvexPoly(outline, hull, 1)
    interior = cv2.erode(outline, np.ones((3, 3), np.uint8)).astype(bool)
    return icon > 160, interior & (icon < 80)


def _holder(hud, source, layout):
    ranked = []
    for slot in range(10):
        x, y, w, h = card_rect(layout, slot)
        side = 'left' if slot < 5 else 'right'
        card = hud[y:y+h, x:x+w]
        strip = hud[y-7:y+31, :35] if slot < 5 else cv2.flip(hud[y-7:y+31, -35:], 1)
        dark = 255 - cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        score = max(cv2.minMaxLoc(cv2.matchTemplate(dark, _glyph(width), cv2.TM_CCOEFF_NORMED))[1]
                    for width in (19, 21, 23, 25))
        ranked.append((score, slot, side, card))
    ranked.sort(key=lambda r: -r[0])
    score, slot, side, card = ranked[0]
    if (score < .72 or score-ranked[1][0] < .16
            or not name_visible(hud, source['name_templates'][slot])
            or not health_bar_evidence(card, side, True)['active_candidate']):
        return None
    return source['roster'][slot]['player_uid'], score


def _minimap_glyph(roi, diameter):
    blue, green, red = roi.transpose(2, 0, 1).astype(np.int16)
    yellow = np.clip(np.minimum(red, green)-blue, 0, 255).astype(np.uint8)
    yellow[(np.abs(red-green) > 65) | (green < 110)] = 0
    candidates = []
    for scale in (.76, .87, .98):
        icon = _glyph(round(scale*diameter))
        h, w = icon.shape
        if min(h, w) < 4 or h > roi.shape[0] or w > roi.shape[1]:
            continue
        scores = cv2.matchTemplate(yellow, icon, cv2.TM_CCOEFF_NORMED)
        peaks = (scores == cv2.dilate(scores, np.ones((13, 13), np.uint8))) & (scores > .45)
        for y, x in zip(*np.nonzero(peaks)):
            ink, holes = _symbol_regions(w)
            chip = yellow[y:y+h, x:x+w]
            bright = np.median(chip[ink])
            if (holes.any() and bright >= 55
                    and np.percentile(chip[holes], 35) <= bright-30):
                candidates.append((float(scores[y, x]), (float(x+w/2), float(y+h/2))))
    if not candidates:
        return None
    score, xy = max(candidates)
    if any(s >= score-.10 and math.dist(xy, point) > .8*diameter for s, point in candidates):
        return None
    return xy, score


def _measure(bundle, source, observations, carrier_cards=None):
    import av
    roster = source.get('roster', [])
    templates = source.get('name_templates') or []
    geometry = source.get('registration') or {}
    diameter = source.get('avatar_diameter_px')
    if (not isinstance(roster,list) or len(roster) != 10 or not all(isinstance(p,dict) for p in roster)
            or not isinstance(templates,list) or len(templates) != 10 or not all(isinstance(p,dict) for p in templates)
            or not diameter or diameter < 8
            or not geometry.get('rect') or not geometry.get('homography')):
        return []
    identities = {p.get('player_uid') for p in roster}
    if len(identities) != 10 or None in identities or identities != {p['player_uid'] for p in bundle['roster']}:
        return []
    layout = json.loads(LAYOUT.read_bytes())
    for slot, template in enumerate(templates):
        x, y, w, h = card_rect(layout, slot)
        rect = template.get('rect', [])
        if (len(rect) != 4 or not template.get('white_pixels')
                or not (x <= rect[0] < rect[0]+rect[2] <= x+w and y <= rect[1] < rect[1]+rect[3] <= y+h)):
            return []
    frames = {f['video_ms']: f for f in bundle['frames'] if visual.valid(f)}
    samples = {o['video_ms']: o for o in observations if o['video_ms'] in frames and
               o.get('view_valid') and not o.get('cut') and o.get('detections')}
    if not samples:
        return []
    x, y, w, h = geometry['rect']
    inverse = _inverse(geometry['homography'])
    readings = []
    with av.open(str(source['media_path'])) as movie:
        st = movie.streams.video[0]
        full_rect = (0, 0, st.width, st.height)
    for t, image in visual._crops_at(source['media_path'], full_rect, samples):
        hud = cv2.resize(image, (1920, 1080)) if image.shape[:2] != (1080, 1920) else image
        holder = _holder(hud, source, layout)
        if not holder:
            continue
        uid, hud_score = holder
        state = next(p for p in frames[t]['players'] if p['player_uid'] == uid)
        if state['life_state'] == 'dead':
            continue
        if carrier_cards is not None and state['life_state'] == 'alive':
            carrier_cards[t] = (uid, state.get('life_segment_id'))
        found = _minimap_glyph(image[y:y+h, x:x+w], diameter)
        if not found:
            continue
        xy, score = found
        centers = [r['center_px'] for r in samples[t]['detections'] if r.get('center_px')]
        if not any(math.dist(xy, c) <= 1.4*diameter for c in centers):
            continue
        delta = None
        if score > .58 and visual.named_root(state):
            px, py = visual.project(inverse, state['position'])
            delta = [(px-x-xy[0])/diameter, (py-y-xy[1])/diameter]
        readings.append(dict(t=t, uid=uid, xy=xy, score=score, hud_score=hud_score, delta=delta,
                             life_segment=state.get('life_segment_id')))
    return readings


def _offset(readings):
    controls = [r for r in readings if r['delta'] is not None and math.hypot(*r['delta']) <= 1.05]
    if len(controls) < 5 or controls[-1]['t'] - controls[0]['t'] < 2000:
        return None
    values = np.array([r['delta'] for r in controls])
    center = np.median(values, axis=0)
    if np.percentile(np.linalg.norm(values-center, axis=1), 80) > .18:
        return None
    return center.tolist()


def _isolated_teammate_conflicts(frames, times, uid, team, start, stop):
    """Resolve a single contradictory portrait between two named carrier estimates."""
    fixed = 0
    for i in range(bisect_right(times, start), bisect_left(times, stop)):
        if times[i+1]-times[i-1] > 50 or not all(visual.valid(f) for f in frames[i-1:i+2]):
            continue
        a, p, b = (next(s for s in f['players'] if s['player_uid'] == uid) for f in frames[i-1:i+2])
        if (p.get('position_source') not in ('observed', 'tracked') or p.get('position') is None
                or (p.get('provenance') or {}).get('human_confirmed') or p.get('verified_displacement')
                or p.get('life_state') != 'alive' or not p.get('life_segment_id')
                or not all(q.get('method') == 'named_carrier_minimap_marker' and q.get('support')
                           and q.get('life_segment_id') == p['life_segment_id'] for q in (a, b))):
            continue
        # The disputed center must duplicate a teammate and be unreachable from either neighbor.
        if (math.dist(a['position'], b['position']) > 0.8
                or min(math.dist(q['position'], p['position']) for q in (a, b)) < 5
                or not any(q['player_uid'] in team and q.get('position') is not None
                           and q.get('life_state') == 'alive' and q.get('position_source') in
                           ('observed', 'tracked', 'interpolated') and math.dist(q['position'], p['position']) < 0.6
                           for q in frames[i]['players'])):
            continue
        anchors = {v['video_ms']: v for q in (a, b) for v in q['support'] if v.get('source') == 'named_carrier_spike'}
        if not anchors or not min(anchors) <= times[i] <= max(anchors):
            continue
        w = (times[i]-times[i-1])/(times[i+1]-times[i-1])
        xy = [(1-w)*x+w*y for x, y in zip(a['position'], b['position'])]
        radius = max(q['uncertainty']['radius_percent'] for q in (a, b)) + 0.1
        _estimate(p, xy, 'interpolated', 'named_carrier_minimap_marker', radius,
                  [anchors[t] for t in sorted(anchors)], assigned=True)
        fixed += 1
    return fixed


def apply(routes, bundle, source, observations, surface):
    carrier_cards = {}
    readings = _measure(bundle, source, observations, carrier_cards)
    offset = _offset(readings)
    if offset is None:
        return None
    rect, matrix = source['registration']['rect'], source['registration']['homography']
    d = source['avatar_diameter_px']
    frames = routes['frames']
    times = [f['video_ms'] for f in frames]
    runs = []
    last = None
    for row in readings:
        t = row['t']
        pixel = [rect[i]+row['xy'][i]+offset[i]*d for i in (0, 1)]
        xy = visual.project(matrix, pixel)
        radius = max(math.dist(xy, visual.project(matrix, (pixel[0]+dx, pixel[1]+dy)))
                     for dx, dy in ((.45*d, 0), (0, .45*d)))
        if not all(0 < v < 100 for v in xy) or surface and surface.distance_at(xy) > .75:
            continue
        if (not last or row['uid'] != last['uid'] or row['life_segment'] != last['life_segment']
                or t-last['t'] > 610
                or math.dist(xy, last['position']) > 1+.014*(t-last['t'])
                or not all(visual.valid(f) for f in frames[bisect_left(times, last['t']):bisect_right(times, t)])):
            runs.append([])
        last = dict(row, position=xy, radius=radius)
        runs[-1].append(last)
    qualified = [run for run in runs if len(run) >= 4 and run[-1]['t']-run[0]['t'] >= 600
                 and sum(r['score'] > .58 for r in run) >= 2]
    # A briefly hidden glyph can still have an uninterrupted, named carrier on the HUD.
    # Only join two independently established tracks with a physically plausible gap.
    card_times = sorted(carrier_cards)
    glyph_times = [r['t'] for r in readings]
    tracks = []
    for run in qualified:
        if tracks:
            a, b = tracks[-1][-1], run[0]
            lo, hi = a['t'], b['t']
            if (610 < hi-lo <= 1050 and a['uid'] == b['uid'] and a['life_segment'] == b['life_segment']
                    and bisect_right(glyph_times, lo) == bisect_left(glyph_times, hi)
                    and math.dist(a['position'], b['position']) <= .5 + .0075*(hi-lo)):
                witness = card_times[bisect_left(card_times, lo):bisect_right(card_times, hi)]
                if (witness and witness[0] == lo and witness[-1] == hi
                        and all(carrier_cards[t] == (a['uid'], a['life_segment']) for t in witness)
                        and all(t-s <= 235 for s, t in zip(witness, witness[1:]))
                        and all(visual.valid(f) for f in frames[bisect_left(times, lo):bisect_right(times, hi)])):
                    tracks[-1].extend(run)
                    continue
        tracks.append(list(run))
    changes = []
    for run in tracks:
        uid = run[0]['uid']
        count = 0
        for a, b in zip(run, run[1:]):
            lo, hi = a['t'], b['t']
            for i in range(bisect_left(times, lo), bisect_left(times, hi)+int(b is run[-1])):
                state = next(p for p in frames[i]['players'] if p['player_uid'] == uid)
                if (state.get('life_state') != 'alive' or (state.get('provenance') or {}).get('human_confirmed')
                        or state.get('position_source') not in (None, 'prior_only', 'extrapolated', 'interpolated', 'group_shared')
                        or state.get('observation_ids') or state.get('shared_observation_id')):
                    continue
                frac = (times[i]-lo)/(hi-lo)
                xy = [(1-frac)*v+frac*w for v, w in zip(a['position'], b['position'])]
                if ((state.get('position') is not None and math.dist(xy, state['position']) < 1)
                        or surface and surface.distance_at(xy) > .75):
                    continue
                measured = times[i] in (lo, hi)
                support = [dict(video_ms=r['t'], source='named_carrier_spike', minimap_px=r['xy'])
                           for r in (a, b) if not measured or times[i] == r['t']]
                radius = max(a['radius'], b['radius']) + (0 if measured else min(times[i]-lo, hi-times[i])*.007)
                _estimate(state, xy, 'tracked' if measured else 'interpolated', 'named_carrier_minimap_marker',
                          radius, support, assigned=True)
                count += 1
        if count:
            team_id = next((p.get('team_uid') for p in bundle.get('roster', []) if p['player_uid'] == uid), None)
            peers = {p['player_uid'] for p in bundle.get('roster', []) if team_id and p.get('team_uid') == team_id} - {uid}
            report = dict(player_uid=uid, start_ms=run[0]['t'], end_ms=run[-1]['t'], frames=count)
            if peers:
                fixed = _isolated_teammate_conflicts(frames, times, uid, peers, run[0]['t'], run[-1]['t'])
                if fixed:
                    report.update(isolated_conflicts=fixed, frames=count+fixed)
            changes.append(report)
    if changes:
        return dict(spans=changes, offset_in_diameters=offset, glyph_sha256=sha(GLYPH),
                    hud_layout_sha256=sha(LAYOUT))
    return None
