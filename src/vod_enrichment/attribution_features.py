"""Native-pixel appearance and roster-bound colour evidence for utility ownership."""
from __future__ import annotations

import cv2
import numpy as np
from src.team_analysis.minimap import rib_to_broadcast_plot
from .rings import name_visible


def colour_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return {'teal': (h >= 72) & (h <= 100) & (s >= 65) & (v >= 85),
            'red': ((h <= 10) | (h >= 170)) & (s >= 120) & (v >= 85)}


def inverse_points(points, config):
    matrix = np.linalg.inv(np.asarray(config['homography'], dtype=float))
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def player_pixels(ctx, at, config):
    # Existing RIB transform is used only for player-marker exclusion, never utility geometry.
    positions = [p for p in ctx['positions'] if p['action_ms'] <= at < p['valid_until_ms']]
    points = [rib_to_broadcast_plot(p['x'], p['y'], ctx['geometry']['bounds'], ctx['map_name']) for p in positions]
    if not points:
        return []
    xy = inverse_points(points, config)
    teams = {p['player_id']: p['team'] for p in ctx['players']}
    return [(float(x), float(y), teams[p['player_id']]) for (x, y), p in zip(xy, positions)]


def colour_votes(frame, config, ctx, at):
    votes = {'hud': {'A': [], 'B': []}, 'minimap': {'A': [], 'B': []}}
    teams = {p['player_id']: p['team'] for p in ctx['players']}
    for slot, binding in enumerate(config['slots']):
        if not name_visible(frame, binding['name_template']):
            continue
        side, index = divmod(slot, 5)
        x, y = (75 if side == 0 else 1595), 588 + index * 106
        masks = colour_masks(frame[y:y+7, x:x+250])
        counts = sorted(((int(m.sum()), colour) for colour, m in masks.items()), reverse=True)
        if counts[0][0] >= 50 and counts[0][0] > 3 * max(1, counts[1][0]):
            votes['hud'][teams[binding['player_id']]].append(counts[0][1])
    for x, y, team in player_pixels(ctx, at, config['minimap']):
        x, y = int(round(x)), int(round(y))
        if x < 16 or y < 16 or x+16 >= frame.shape[1] or y+16 >= frame.shape[0]:
            continue
        masks = colour_masks(frame[y-16:y+17, x-16:x+17])
        counts = sorted(((int(m.sum()), colour) for colour, m in masks.items()), reverse=True)
        if counts[0][0] >= 20 and counts[0][0] > 3 * max(1, counts[1][0]):
            votes['minimap'][team].append(counts[0][1])
    return votes


def resolve_colours(samples):
    """HUD establishes roster identity; minimap markers independently check the palette."""
    result = {}; detail = {}
    for team in ('A', 'B'):
        sources = {}
        for source in ('hud', 'minimap'):
            values = [v for sample in samples for v in sample['votes'][source][team]]
            counts = {colour: values.count(colour) for colour in ('red', 'teal')}
            best = max(counts, key=counts.get)
            sources[source] = {**counts, 'best': best, 'agreement': counts[best]/max(1, len(values))}
        detail[team] = sources
        if (sum(sources['hud'][c] for c in ('red','teal')) >= 6
                and sum(sources['minimap'][c] for c in ('red','teal')) >= 3
                and sources['hud']['agreement'] >= .85 and sources['minimap']['agreement'] >= .75
                and sources['hud']['best'] == sources['minimap']['best']):
            result[team] = sources['hud']['best']
    if len(result) != 2 or len(set(result.values())) != 2:
        result = {}
    return {'status': 'calibrated' if result else 'unknown', 'team_to_colour': result, 'votes': detail,
            'method': 'named HUD health bars cross-checked against RIB player minimap markers'}


def prepare_features(frame, map_config, player_xy):
    x, y, w, h = map_config['rect']
    roi = frame[y:y+h, x:x+w]
    masks = colour_masks(roi)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    player_mask = np.zeros((h,w), np.uint8)
    for px, py, _ in player_xy:
        cv2.circle(player_mask, (round(px-x), round(py-y)), 13, 1, -1)
    return {'masks': masks, 'gray': gray, 'player_mask': player_mask}


def shape_features(frame, geometry, map_config, player_xy, static_edges, prepared=None):
    x, y, w, h = map_config['rect']
    data = prepared if prepared is not None else prepare_features(frame, map_config, player_xy)
    masks, gray, player_mask = data['masks'], data['gray'], data['player_mask']
    if geometry['kind'] == 'circle':
        center = geometry['center']; radius = geometry['radius']
        native = inverse_points([center, [center[0]+radius, center[1]]], map_config)
        cx, cy = native[0] - [x,y]; r = float(np.linalg.norm(native[1]-native[0]))
        if cx-r*1.3 < 0 or cy-r*1.3 < 0 or cx+r*1.3 >= w or cy+r*1.3 >= h:
            return {'accepted': False, 'reason': 'circle clipped by minimap crop'}
        yy, xx = np.ogrid[:h,:w]; dist = np.sqrt((xx-cx)**2+(yy-cy)**2)
        core = dist <= .65*r; rim = (dist >= .75*r) & (dist <= 1.15*r)
        outer = (dist >= 1.15*r) & (dist <= 1.3*r)
        colours = {k: float(mask[rim].mean()) for k, mask in masks.items()}
        inner_std = float(gray[core].std())
        contrast = float(np.median(gray[outer])-np.median(gray[core]))
        angles = np.arange(72)*2*np.pi/72
        values = []
        for scale in (.78, 1.18):
            xs=np.clip(np.rint(cx+scale*r*np.cos(angles)).astype(int),0,w-1)
            ys=np.clip(np.rint(cy+scale*r*np.sin(angles)).astype(int),0,h-1)
            values.append(gray[ys,xs].astype(float))
        support = float((values[1]-values[0] > 8).mean())
        static_fraction = float(static_edges[rim].mean())
        portrait_overlap = float(player_mask[core].mean())
        coloured = max(colours.values()) >= .20
        accepted = (10 <= r <= 28 and inner_std <= 30 and portrait_overlap < .15
                    and static_fraction < .28 and ((contrast >= 10 and support >= .55) or coloured))
        return {'accepted': bool(accepted), 'kind': 'circle', 'colours': colours,
                'dark_disc': bool(contrast >= 10 and support >= .55), 'core_std': inner_std,
                'radial_contrast': contrast, 'radial_support': support,
                'portrait_overlap': portrait_overlap, 'static_outline_fraction': static_fraction,
                'reason': 'native circular utility appearance' if accepted else 'portrait/static edge/weak circular appearance'}
    native = inverse_points(geometry['points'], map_config)-[x,y]
    stroke = np.zeros((h,w), np.uint8)
    cv2.polylines(stroke, [np.rint(native).astype(np.int32)], False, 1, 4)
    visible = (stroke > 0) & (player_mask == 0)
    if int(visible.sum()) < 80:
        return {'accepted': False, 'reason': 'line hidden by player markers'}
    colours = {k: float(mask[visible].mean()) for k, mask in masks.items()}
    length = float(np.linalg.norm(np.diff(native, axis=0),axis=1).sum())
    accepted = length >= 45 and max(colours.values()) >= .40
    return {'accepted': bool(accepted), 'kind': 'line', 'colours': colours, 'length_px': length,
            'reason': 'native team-coloured continuous stroke' if accepted else 'uncoloured/static/background stroke'}


def overview_edges(map_name, map_config, repo):
    image = cv2.imread(str(repo/'web/public/minimaps'/f'{map_name}.png'), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError('Canonical minimap missing')
    w,h=map_config['rect'][2:]
    colour=cv2.resize(image[:,:,:3],(w,h),interpolation=cv2.INTER_AREA)
    edges=cv2.Canny(cv2.cvtColor(colour,cv2.COLOR_BGR2GRAY),80,150)>0
    return cv2.dilate(edges.astype(np.uint8),np.ones((3,3),np.uint8))>0
