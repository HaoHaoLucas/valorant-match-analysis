"""Score exported route coordinates against a reviewed native minimap region."""
import math
from collections import Counter
from pathlib import Path

from .player_icon_circle_v2 import _match_center
from .trajectory_adaptive_schedule import pixel_transform
from .trajectory_continuity import identity_continuity
from .trajectory_reconstruction import read, sha


def _numbers(values, count):
    return (isinstance(values, (list, tuple)) and len(values) == count
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in values))


def _inside(xy, box):
    return box[0] <= xy[0] < box[2] and box[1] <= xy[1] < box[3]


def _center_box(xy):
    # The existing assignment helper consumes boxes and uses only their centers.
    return {'box': [*xy, *xy]}


def _metrics(rows):
    counts = Counter()
    named = Counter()
    for row in rows:
        counts.update(row['geometry'])
        named.update(row['identity'])
    complete = [r for r in rows if r['whole_chip_inventory']]
    full_hits = sum(r['geometry']['matched'] for r in complete)
    extras = sum(r['geometry']['unmatched_unmasked'] for r in complete)
    counts['recall'] = counts['matched'] / counts['targets'] if counts['targets'] else None
    counts['alive_only_recall'] = counts['alive_only_matched'] / counts['targets'] if counts['targets'] else None
    counts['complete_inventory_frames'] = len(complete)
    counts['confirmed_extra'] = extras if complete else None
    counts['complete_inventory_precision'] = full_hits / (full_hits + extras) if full_hits + extras else None
    counts['partial_inventory_unresolved'] = counts['unmatched_unmasked'] - extras
    assigned = named['correct'] + named['wrong']
    named['assigned_accuracy'] = named['correct'] / assigned if assigned else None
    named['correct_fraction'] = named['correct'] / named['named_targets'] if named['named_targets'] else None
    return {'geometry': dict(counts), 'identity': dict(named)}


def _score_frame(frame, ref, project, registration_rect, roster):
    x0, y0, w, h = registration_rect
    roi = ref['roi_px']
    if (not _numbers(roi, 4) or not (0 <= roi[0] < roi[2] <= w and 0 <= roi[1] < roi[3] <= h)
            or not isinstance(ref.get('whole_chip_inventory'), bool)):
        raise ValueError('Specify an in-bounds xyxy ROI and its inventory completeness')
    ignore = ref.get('ignore_boxes', [])
    if any(not _numbers(b, 4) or not (b[0] < b[2] and b[1] < b[3]) for b in ignore):
        raise ValueError('Invalid unreadable xyxy box')
    targets = ref['targets']
    centers = [t['minimap_xy'] for t in targets]
    if any(not _numbers(p, 2) or not _inside(p, roi) for p in centers):
        raise ValueError('Every scored center must lie in its native minimap ROI')
    names = {}
    for i, target in enumerate(targets):
        uid = target.get('player_uid')
        evidence = target.get('independent_uid_evidence')
        if 'after_occlusion' in target and (uid is None or not isinstance(target['after_occlusion'], bool)):
            raise ValueError('after_occlusion needs a named target and a boolean')
        if uid is not None or evidence is not None:
            if uid not in roster or uid in names.values() or not isinstance(evidence, str) or not evidence.strip():
                raise ValueError('Named target needs a distinct roster UID and independent identity evidence')
            names[i] = uid

    outputs = []
    player_ids = [p['player_uid'] for p in frame['players']]
    if len(player_ids) != len(roster) or set(player_ids) != roster:
        raise ValueError('Expected one route slot per roster UID at the reviewed PTS')
    for p in frame['players']:
        if p['life_state'] == 'dead' or p['position'] is None:
            continue
        if not _numbers(p['position'], 2):
            raise ValueError('Invalid route coordinate')
        x, y = project(p['position'])
        xy = (x - x0, y - y0)
        if _inside(xy, roi):
            outputs.append((p, xy))
    target_boxes = [_center_box(xy) for xy in centers]
    match = _match_center([_center_box(xy) for _, xy in outputs], target_boxes, limit=4)
    alive_only = [_center_box(xy) for p, xy in outputs if p['life_state'] == 'alive']
    alive_match = _match_center(alive_only, target_boxes, limit=4)
    pairs = {m['target_index']: m['prediction_index'] for m in match['matches']}
    matched = set(pairs.values())
    ignored = {i for i, (_, xy) in enumerate(outputs) if i not in matched and any(_inside(xy, b) for b in ignore)}
    identity = dict(named_targets=len(names), correct=0, wrong=0, unassigned=0, missing=0, ambiguous_geometry=0)
    named_reviews = []
    for target_index, uid in names.items():
        assigned = None
        status = 'missing'
        if target_index in pairs:
            i = pairs[target_index]
            player, xy = outputs[i]
            if (any(j != i and math.dist(q, centers[target_index]) <= 4 for j, (_, q) in enumerate(outputs))
                    or any(k != target_index and math.dist(xy, c) <= 4 for k, c in enumerate(centers))):
                status = 'ambiguous_geometry'
            elif player['identity_status'] != 'assigned' or player.get('position_source') == 'group_shared':
                status = 'unassigned'
            else:
                assigned = player['player_uid']
                status = 'correct' if assigned == uid else 'wrong'
        identity[status] += 1
        named_reviews.append(dict(video_ms=frame['video_ms'], uid=uid, assigned_uid=assigned, status=status,
                                  after_occlusion=targets[target_index].get('after_occlusion', False)))

    return dict(video_ms=frame['video_ms'], roi_px=roi, whole_chip_inventory=ref['whole_chip_inventory'],
                geometry=dict(targets=len(centers), outputs=len(outputs), matched=len(pairs),
                              alive_only_outputs=len(alive_only), alive_only_matched=alive_match['tp'],
                              missed=len(centers)-len(pairs), masked=len(ignored),
                              unmatched_unmasked=len(outputs)-len(pairs)-len(ignored)),
                identity=identity, named_reviews=named_reviews, matches=[dict(target_index=j, output_uid=outputs[i][0]['player_uid'],
                    life_state=outputs[i][0]['life_state'], distance_px=math.dist(centers[j], outputs[i][1]))
                    for j,i in sorted(pairs.items())])


def evaluate(run, config, reference):
    """Read frozen single-round V2 predictions and their original source registration."""
    from .trajectory_route_export import _native_round_number
    run = Path(run)
    receipt = read(run / 'receipt.json')
    hashes = dict(routes_sha256=sha(run / 'routes.json'), config_sha256=sha(config))
    if receipt.get('pipeline') != 'v2' or any(receipt.get(k) != v for k, v in hashes.items()):
        raise ValueError('V2 route/config freeze receipt mismatch')
    routes = read(run / 'routes.json')
    packet = read(reference)
    mid, rid = routes['map_uid'], receipt['round_uid']
    if (packet.get('map_uid') != mid or packet.get('round_uid') != rid or not receipt.get('media_sha256')
            or packet.get('media_sha256') != receipt['media_sha256']):
        raise ValueError('References belong to a different map, round or source media')
    if routes.get('coordinate_space') != 'plot_percent' or routes.get('schema_version') != 'trajectory-routes-v2':
        raise ValueError('Expected registered V2 route coordinates')
    frames = {f['video_ms']: f for f in routes['frames']}
    if len(frames) != len(routes['frames']) or any(f['round_uid'] != rid for f in frames.values()):
        raise ValueError('Expected unique native PTS in one frozen round')
    references = packet['frames']
    times = [f['video_ms'] for f in references]
    if not times or len(set(times)) != len(times) or any(not _numbers([t], 1) or t not in frames for t in times):
        raise ValueError('Review requires unique exact native PTS in the route timeline')
    roster = {p['player_uid'] for p in routes['roster']}
    source = read(config)['sources'][mid]
    layout = source.get('round_layouts', {}).get(str(_native_round_number(mid, rid)), {})
    registration = {**source, **layout}['registration']
    project = pixel_transform(registration)
    rows = [_score_frame(frames[f['video_ms']], f, project, registration['rect'], roster) for f in references]
    return dict(map_uid=mid, round_uid=rid, radius_px=4, media_sha256=receipt['media_sha256'],
                **hashes, reference_sha256=sha(reference), frames=rows,
                continuity=identity_continuity(rows, routes['frames']), **_metrics(rows))
