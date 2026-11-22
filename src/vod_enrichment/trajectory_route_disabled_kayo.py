"""Anchor a disabled KAY/O to the minimap marker witnessed under the named purple HUD bar."""
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from functools import cache
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .hud_candidates import card_rect
from .rings import name_visible
from .trajectory_route_visible_gaps import _visible_cuts
from .trajectory_reconstruction_review import _inverse
from .trajectory_routes import _estimate


LAYOUT = Path(__file__).with_name('hud_americas2026.json')


def _purple_bar(card, slot):
    if card.shape[:2] != (90, 320):
        return False
    normalized = card if slot < 5 else cv2.flip(card, 1)
    hue, sat, val = cv2.split(cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV))
    purple = (hue >= 124) & (hue <= 146) & (sat > 130) & (val > 140)
    strip = purple[37:44, 60:310]
    columns = np.flatnonzero(strip.sum(axis=0) >= 4)
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    run = max(runs, key=len)
    if len(run) < 24 or run[0] > 16:
        return False
    xs = 60 + run
    return strip[:, run].mean() - (purple[32:35, xs].mean()+purple[46:49, xs].mean())/2 > .45


def _marker(image, center, diameter):
    # Compare a dense team-colored core with its own surrounding annulus. A
    # normal portrait, thin death cross or flat patch lacks this local shape.
    x, y = (round(v) for v in center)
    radius = math.ceil(1.35*diameter)
    crop = image[y-radius:y+radius+1, x-radius:x+radius+1]
    if crop.shape[:2] != (2*radius+1, 2*radius+1):
        return None
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    vivid = (sat > 110) & (val > 42)
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    best = None
    stride = max(1, round(diameter/8))
    for color, hues in [('red', (hue <= 12) | (hue >= 166)), ('teal', (hue >= 76) & (hue <= 100))]:
        mask = vivid & hues
        if mask.sum() < .25*diameter**2:
            continue
        for dx in range(-round(diameter*.55), round(diameter*.55)+1, stride):
            for dy in range(-round(diameter*.55), round(diameter*.55)+1, stride):
                if math.hypot(dx, dy) > .55*diameter:
                    continue
                dist = (xx-dx)**2 + (yy-dy)**2
                core = dist <= (.38*diameter)**2
                ring = (dist >= (.62*diameter)**2) & (dist <= (.8*diameter)**2)
                inside = mask[core].mean()
                contrast = inside-mask[ring].mean()
                if inside < .68 or contrast < .22:
                    continue
                score = inside+contrast-.08*math.hypot(dx,dy)/diameter
                if best is None or score > best[0]:
                    best = score, (x+dx, y+dy), color
    return best


def _slots(bundle, source, layout):
    roster = source.get('roster') or []
    templates = source.get('name_templates') or []
    if len(roster) != 10 or len(templates) != 10:
        return {}
    names = {p['player_uid'] for p in bundle['roster']
             if (p.get('agent') or '').lower().replace('/', '') == 'kayo'}
    result = {}
    for slot, p in enumerate(roster):
        uid = p.get('player_uid')
        template = templates[slot] or {}
        rect = template.get('rect') or []
        x,y,w,h = card_rect(layout, slot)
        if (uid in names and len(rect) == 4 and template.get('white_pixels')
                and x <= rect[0] < rect[0]+rect[2] <= x+w and y <= rect[1] < rect[1]+rect[3] <= y+h):
            result[uid] = slot
    return result


def _candidates(bundle, observations, slots, visible_cuts=None):
    times = {o['video_ms'] for o in observations if o.get('view_valid') and not o.get('cut')}
    recent = defaultdict(lambda: deque(maxlen=3))
    todo = defaultdict(list)
    anchors = {}
    epoch = 0
    verified = None
    for index,frame in enumerate(bundle['frames']):
        if not visual.valid(frame):
            if recent and frame.get('validity',{}).get('cut') and visible_cuts is not None:
                if verified is None:
                    verified = visible_cuts()
                if index in verified:
                    continue
            recent.clear()
            anchors.clear()
            epoch += 1
            continue
        t = frame['video_ms']
        for p in frame['players']:
            uid = p['player_uid']
            if uid not in slots:
                continue
            history = recent[uid]
            if (p.get('life_state') == 'dead' or (history and history[-1][1] and p.get('life_segment_id')
                                                 and history[-1][1] != p['life_segment_id'])):
                history.clear()
                anchors.pop(uid,None)
            if uid in anchors and t in times and t-anchors[uid][0] <= 20000:
                todo[t].append((uid, anchors[uid]))
            if visual.named_root(p):
                history.append((t,p.get('life_segment_id'),p['position'],p['observation_ids'][0],epoch))
                if (len(history) >= 2 and t-history[-2][0] <= 650
                        and math.dist(p['position'],history[-2][2]) < 2):
                    anchors[uid] = history[-1]
    return todo


def apply(routes, bundle, source, observations, surface):
    layout = json.loads(LAYOUT.read_bytes())
    slots = _slots(bundle, source, layout)
    geometry = source.get('registration') or {}
    diameter = source.get('avatar_diameter_px')
    if not slots or not diameter or diameter < 8 or not geometry.get('homography') or not geometry.get('rect'):
        return []
    @cache
    def visible_cuts():
        return _visible_cuts(bundle['frames'],source)

    todo = _candidates(bundle, observations, slots, visible_cuts)
    if not todo:
        return []
    import av
    with av.open(str(source['media_path'])) as movie:
        stream = movie.streams.video[0]
        rect = (0, 0, stream.width, stream.height)
    matrix = geometry['homography']
    inverse = _inverse(matrix)
    spans = []
    last = {}
    for t, image in visual._crops_at(source['media_path'], rect, todo):
        hud = cv2.resize(image,(1920,1080)) if image.shape[:2] != (1080,1920) else image
        for uid, anchor in todo[t]:
            slot = slots[uid]
            x,y,w,h = card_rect(layout,slot)
            if not _purple_bar(hud[y:y+h,x:x+w],slot) or not name_visible(hud,source['name_templates'][slot]):
                last.pop(uid, None)
                continue
            span = last.get(uid)
            if (span and t-span['points'][-1][0] <= 450 and span['root'][4] == anchor[4]
                    and span['root'][1] == anchor[1]):
                anchor = span['root']
            found = _marker(image,visual.project(inverse,anchor[2]),diameter)
            if not found:
                last.pop(uid, None)
                continue
            _, pixel, color = found
            xy = visual.project(matrix,pixel)
            if surface and surface.distance_at(xy) > .75:
                last.pop(uid,None)
                continue
            if (not span or span['anchor'] != anchor[3] or span['color'] != color
                    or t-span['points'][-1][0] > 450 or math.dist(span['points'][0][1],xy) > 1.5):
                if t-anchor[0] > 2200:
                    last.pop(uid,None)
                    continue
                radius = max(math.dist(xy,visual.project(matrix,(pixel[0]+dx,pixel[1]+dy)))
                             for dx,dy in ((.5*diameter,0),(0,.5*diameter)))
                span = dict(uid=uid, anchor=anchor[3], root=anchor, color=color,
                            radius=radius, points=[])
                spans.append(span)
                last[uid] = span
            span['points'].append((t,xy))
    # The bar can switch several frames after the icon changes. Work backwards
    # from a confirmed phase only while the same colored marker stays visible.
    for span in spans:
        points = span['points']
        if len(points) < 4 or points[-1][0]-points[0][0] < 550:
            continue
        first, site = points[0]
        span['bar_start'] = first
        uid = span['uid']
        anchor = span['root']
        slot = slots[uid]
        before = [t for t in todo if max(first-900,anchor[0]) < t < first
                  and any(u == uid and a[4] == anchor[4] for u,a in todo[t])]
        prefix = []
        for t,image in visual._crops_at(source['media_path'],rect,before):
            hud = cv2.resize(image,(1920,1080)) if image.shape[:2] != (1080,1920) else image
            found = _marker(image,visual.project(inverse,anchor[2]),diameter)
            if found and found[2] == span['color'] and name_visible(hud,source['name_templates'][slot]):
                xy = visual.project(matrix,found[1])
                if math.dist(xy,site) <= 1 and (not surface or surface.distance_at(xy) <= .75):
                    if prefix and t-prefix[-1][0] > 300:
                        prefix.clear()
                    prefix.append((t,xy))
                    continue
            prefix.clear()
        if prefix and first-prefix[-1][0] <= 300:
            span['points'] = prefix+points
    return _place(routes, spans, visible_cuts)


def _place(routes, spans, visible_cuts):
    frames = routes['frames']
    times = [f['video_ms'] for f in frames]
    changes = []
    for span in spans:
        points = span['points']
        if len(points) < 4 or points[-1][0]-points[0][0] < 550:
            continue
        uid = span['uid']
        count = 0
        conflicts = []
        xy = np.median([q[1] for q in points],axis=0).tolist()
        for a,b in zip(points,points[1:]):
            i,j = bisect_left(times,a[0]),bisect_right(times,b[0])
            if b is not points[-1]:
                j -= 1
            if any(not visual.valid(frames[k]) and k not in visible_cuts()
                   for k in range(i,bisect_right(times,b[0]))):
                continue
            for frame in frames[i:j]:
                state = next(s for s in frame['players'] if s['player_uid'] == uid)
                if (not visual.valid(frame) or state.get('method') in ('outside_round','broadcast_replay')
                        or state.get('life_state') == 'dead'
                        or state.get('shared_observation_id') or state.get('verified_displacement')
                        or (state.get('provenance') or {}).get('human_confirmed')):
                    continue
                t = frame['video_ms']
                direct = t in (a[0], b[0])
                if state.get('observation_ids') or state.get('position_source') == 'observed':
                    # A named, incapacitated player remains at the stationary
                    # icon. Require a real measurement and the active HUD on
                    # both sides before releasing a contradictory assignment.
                    if (not visual.named_root(state) or not direct
                            or t-span['bar_start'] < 600 or points[-1][0]-t < 600
                            or math.dist(xy,state['position']) <= 5):
                        continue
                    conflicts.append(dict(video_ms=t,observation_ids=list(state['observation_ids']),
                                          original_position=list(state['position'])))
                supports = [dict(video_ms=q[0],source='named_disabled_marker',anchor_observation=span['anchor'],
                                 purple_bar_start_ms=span['bar_start'])
                            for q in (a,b) if not direct or q[0] == t]
                _estimate(state,xy,'tracked' if direct else 'interpolated','disabled_kayo_minimap_marker',
                          span['radius'] + max(math.dist(xy,a[1]),math.dist(xy,b[1])),
                          supports,assigned=True)
                count += 1
        if count:
            changes.append(dict(player_uid=uid,start_ms=points[0][0],end_ms=points[-1][0],frames=count,
                                conflicting_assignments=conflicts))
    return changes
