"""Experimental visible-center constraints for existing overlap hypotheses.

Only group_shared estimates are refined. Neither membership nor identity is
created here. Separate circle anchors remain alternative regions, never their
average. Empty intersections leave the original estimate and an explicit conflict.
"""
from __future__ import annotations

import bisect
import copy
import math
from collections import Counter, defaultdict

from .trajectory_compact_identity import bind_frame_identity, _policy
from .trajectory_occlusion_recovery import _identity_scope_lookup
from .trajectory_reconstruction_schema import validate_complete_reconstruction


def _point(p):
    return isinstance(p, (list, tuple)) and len(p) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p)


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _area(poly):
    return abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(poly, poly[1:]+poly[:1])))/2


def _clip(subject, boundary):
    """Convex polygon intersection; boundaries are counterclockwise."""
    result = subject
    for a, b in zip(boundary, boundary[1:]+boundary[:1]):
        previous, result = result, []
        if not previous:
            break
        s = previous[-1]
        ds = _cross(a, b, s)
        for e in previous:
            de = _cross(a, b, e)
            if (de >= 0) != (ds >= 0):
                t = ds/(ds-de)
                result.append([s[0]+t*(e[0]-s[0]), s[1]+t*(e[1]-s[1])])
            if de >= 0:
                result.append(e)
            s, ds = e, de
    return result if len(result) >= 3 and _area(result) > 1e-9 else []


def _disk(center, radius, n=24):
    # Circumscribed polygon: do not silently cut away the circle's boundary.
    r = radius/math.cos(math.pi/n)
    return [[center[0]+r*math.cos(i*2*math.pi/n), center[1]+r*math.sin(i*2*math.pi/n)] for i in range(n)]


def _project(point, poly):
    if all(_cross(a, b, point) >= -1e-9 for a, b in zip(poly, poly[1:]+poly[:1])):
        return list(point)
    candidates = []
    for a, b in zip(poly, poly[1:]+poly[:1]):
        d = [b[0]-a[0], b[1]-a[1]]
        norm = sum(v*v for v in d)
        t = max(0., min(1., sum((point[i]-a[i])*d[i] for i in (0, 1))/norm)) if norm else 0.
        candidates.append([a[i]+t*d[i] for i in (0, 1)])
    return min(candidates, key=lambda p: math.dist(point, p))


def _valid(row):
    flags = {**row, **row.get('validity', {})}
    return not flags.get('cut') and all(flags.get(k) is not False for k in (
        'view_valid', 'layout_valid', 'registration_valid'))


def refine_overlap_anchors(reconstruction, bundle, classifications, direct, group_audit, *,
                           registration, native_samples=(), policy=None,
                           avatar_diameter_px=18., center_error_px=2., context_ms=2000.):
    """Refine a frozen v3 sidecar without rerunning classification/association.

    Inputs must be from the same frozen round (the runner verifies SHA receipts).
    Native tracker hints supply geometry only, with independent-direction gates.
    Current raw classifications supply same-scope, repeated identity evidence.
    Ground truth is not an input. The result never promotes a hidden estimate.
    """
    for value in (avatar_diameter_px, center_error_px, context_ms):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite anchor geometry/time parameters required')
    if context_ms > 2000:
        raise ValueError('Boundary support horizon cannot exceed 2 seconds')
    h, rect = registration.get('homography'), registration.get('rect')
    if not h or len(h) != 3 or any(len(row) != 3 for row in h) or not rect or len(rect) != 4:
        raise ValueError('Registered native-to-plot transform required')
    if not all(math.isfinite(v) for row in h for v in row) or not all(math.isfinite(v) for v in rect):
        raise ValueError('Finite registration required')

    def to_plot(point):
        x, y = point[0]+rect[0], point[1]+rect[1]
        z = h[2][0]*x+h[2][1]*y+h[2][2]
        if abs(z) < 1e-9:
            raise ValueError('Singular local projection')
        return [(h[i][0]*x+h[i][1]*y+h[i][2])/z for i in (0, 1)]

    result = copy.deepcopy(reconstruction)
    policy = _policy(policy)
    roster = result['roster']
    scope = _identity_scope_lookup(result['frames'], bundle)
    frames = {(f['round_uid'], f['video_ms']): f for f in result['frames']}
    raw_by_id, geometries, anchors = {}, {}, defaultdict(list)
    for obs in bundle.get('observations', []):
        if not _valid(obs):
            continue
        for det in obs.get('detections', []):
            if not _point(det.get('center_px')) or not _point(det.get('center_plot')):
                continue
            did, rid, pts = det['detection_id'], obs['round_uid'], obs['video_ms']
            raw = classifications.get(did, {})
            uid = bind_frame_identity(raw, roster, policy)['player_uid']
            if did in direct and direct[did].get('player_uid') != uid:
                uid = None
            row = dict(id=did, round_uid=rid, video_ms=pts, px=det['center_px'],
                       position=det['center_plot'], uid=uid, kind='detector',
                       hash=raw.get('native_pixel_sha256'), score=det.get('detector_score', 0.))
            raw_by_id[did] = row
            if isinstance(row['score'], (int, float)) and row['score'] >= .75:
                geometries[did] = row
            if uid and row['hash']:
                anchors[rid, uid].append(row)
    # A simultaneous duplicate UID is not independent identity support.
    collisions = Counter((r['round_uid'], r['video_ms'], r['uid']) for r in raw_by_id.values() if r['uid'])
    for key, rows in anchors.items():
        anchors[key] = sorted((r for r in rows if collisions[r['round_uid'], r['video_ms'], r['uid']] == 1), key=lambda r: r['video_ms'])
    for sample in native_samples:
        if (not _valid(sample) or sample.get('usable_for_position') is not True
                or sample.get('visible') is not True
                or sample.get('provenance', {}).get('independent_direction_agreement') is not True
                or not _point(sample.get('center_px')) or not _point(sample.get('position'))):
            continue
        geometries[sample['candidate_id']] = dict(id=sample['candidate_id'],
            round_uid=sample['round_uid'], video_ms=sample['video_ms'], px=sample['center_px'],
            position=sample['position'], kind='bidirectional_tracker', uid=None)
    anchor_times = {key: [r['video_ms'] for r in rows] for key, rows in anchors.items()}
    support_cache = {}

    def support(rid, uid, pts):
        epoch = scope(rid, uid, pts)
        if epoch is None:
            return []
        cache_key = rid, uid, pts
        if cache_key in support_cache:
            return support_cache[cache_key]
        rows, times = anchors.get((rid, uid), []), anchor_times.get((rid, uid), [])
        lo, hi = bisect.bisect_left(times, pts-context_ms), bisect.bisect_right(times, pts+context_ms)
        nearby = [r for r in rows[lo:hi] if scope(rid, uid, r['video_ms']) == epoch]
        corroborated = []
        for row in nearby:
            bins, hashes = set(), set()
            for other in nearby:
                time_bin = math.floor(other['video_ms']/policy['time_bin_ms'])
                if abs(other['video_ms']-row['video_ms']) <= context_ms and time_bin not in bins and other['hash'] not in hashes:
                    bins.add(time_bin); hashes.add(other['hash'])
            if len(bins) >= policy['min_support_bins'] and len(hashes) >= policy['min_distinct_crop_hashes']:
                corroborated.append(row)
        left = [r for r in corroborated if r['video_ms'] < pts]
        right = [r for r in corroborated if r['video_ms'] > pts]
        selected = ([left[-1]] if left else []) + ([right[0]] if right else [])
        support_cache[cache_key] = selected
        return selected

    motion = reconstruction.get('provenance', {}).get('gap_parameters', {})
    speed, noise = motion.get('max_speed_percent_s', 18.), motion.get('observation_std_percent', .65)
    if any(not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in (speed, noise)):
        raise ValueError('Finite positive motion parameters required')
    # A fitted residual standard deviation is not a localization-error bound.
    # In particular, a boundary one video frame away must not collapse the
    # region to that residual. Propagate detector error through registration
    # and add a conservative three-residual margin (not calibrated probability).
    boundary_margins = {row['id']: 3*noise + max(math.dist(to_plot(p), to_plot(row['px']))
        for p in _disk(row['px'], center_error_px)) for rows in anchors.values() for row in rows}
    bounds = [[0., 0.], [100., 0.], [100., 100.], [0., 100.]]
    counters, cases = Counter(), []
    for episode in group_audit['episodes']:
        rid, gid = episode['round_uid'], episode['group_id']
        for sample in episode['frames']:
            pts = sample['video_ms']; frame = frames.get((rid, pts))
            if frame is None or not _valid(frame) or sample.get('estimated'):
                continue
            centers = [geometries[eid] for eid in sample['detection_ids'] if eid in geometries
                       and geometries[eid]['round_uid'] == rid and abs(geometries[eid]['video_ms']-pts) <= .001]
            # Detector centers win over duplicate tracker samples. Distinct real
            # detections remain alternatives; no clustering/averaging their centers.
            centers.sort(key=lambda r: (r['kind'] != 'detector', r['id']))
            unique = []
            for row in centers:
                if row['kind'] != 'detector' and any(math.dist(row['px'], r['px']) < avatar_diameter_px/3 for r in unique):
                    continue
                unique.append(row)
            centers = unique
            for player in frame['players']:
                if player.get('group_id') != gid or player.get('position_source') != 'group_shared':
                    continue
                uid = player['player_uid']
                if uid not in sample['member_uids'] or scope(rid, uid, pts) is None or player['life_state'] == 'dead':
                    continue
                counters['eligible'] += 1
                temporal = support(rid, uid, pts)
                metadata = dict(applied=False, geometry_anchor_ids=[c['id'] for c in centers],
                    boundary_evidence_ids=[r['id'] for r in temporal],
                    boundary_pts_ms=[r['video_ms'] for r in temporal],
                    boundary_positions=[r['position'] for r in temporal],
                    boundary_error_margins=[boundary_margins[r['id']] for r in temporal],
                    identity_proven=False, hidden_pixel_position_recovered=False,
                    uncertainty_calibrated=False)
                player['provenance']['occlusion_anchor'] = metadata
                if not centers:
                    counters['no_reliable_center'] += 1; metadata['status'] = 'no_reliable_center'; continue
                alternatives = []
                for center in centers:
                    poly = [to_plot(p) for p in _disk(center['px'], avatar_diameter_px+center_error_px)]
                    # Reflected registrations reverse polygon orientation.
                    if sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(poly, poly[1:]+poly[:1])) < 0:
                        poly.reverse()
                    poly = _clip(poly, bounds)
                    for row in temporal:
                        radius = speed*abs(pts-row['video_ms'])/1000+boundary_margins[row['id']]
                        poly = _clip(poly, _disk(row['position'], radius))
                        if not poly:
                            break
                    if not poly:
                        continue
                    if len(temporal) == 2:
                        a, b = temporal; fraction = (pts-a['video_ms'])/(b['video_ms']-a['video_ms'])
                        preferred = [a['position'][i]+fraction*(b['position'][i]-a['position'][i]) for i in (0, 1)]
                    else:
                        preferred = temporal[0]['position'] if temporal else center['position']
                    point = _project(preferred, poly)
                    alternatives.append(dict(anchor_id=center['id'], anchor_kind=center['kind'],
                        anchor_position=center['position'], position=point, region=poly,
                        preference_cost=math.dist(point, preferred)))
                if not alternatives:
                    counters['constraint_conflict'] += 1
                    metadata['status'] = 'constraint_conflict_original_retained'
                    continue
                choice = min(range(len(alternatives)), key=lambda i: (alternatives[i]['preference_cost'], i))
                old = dict(position=copy.deepcopy(player['position']), uncertainty=copy.deepcopy(player['uncertainty']))
                player['position'] = alternatives[choice]['position']
                player['uncertainty'] = dict(regions=[a['region'] for a in alternatives],
                    radius_percent=None, basis='visible_center_and_same_scope_reachability_uncalibrated',
                    confidence=None, calibration_id=None)
                metadata.update(applied=True, status='constrained' if temporal else 'geometry_only',
                    alternatives=alternatives, chosen_alternative=choice,
                    alternative_choice_is_identity_proof=False, before=old)
                counters['applied'] += 1
                counters['two_sided' if len(temporal) == 2 else 'one_sided' if temporal else 'geometry_only'] += 1
                counters['multiple_alternatives'] += len(alternatives) > 1
                shift = math.dist(old['position'], player['position'])
                counters['position_changed'] += shift > 1e-9
                cases.append(dict(frame_id=frame['frame_id'], round_uid=rid, video_ms=pts,
                    player_uid=uid, group_id=gid, shift=shift, before=old['position'], after=player['position'],
                    alternatives=len(alternatives), boundary_count=len(temporal)))
                result['revisions'].append(dict(revision_id=f"center-anchor:{frame['frame_id']}:{uid}",
                    player_uid=uid, frame_id=frame['frame_id'], before_source='group_shared', after_source='group_shared',
                    reason='visible_center_and_temporal_region_constraint',
                    evidence_ids=metadata['boundary_evidence_ids'],
                    provenance=dict(before=old['position'], after=player['position'], human_confirmed=False)))
    result['provenance'].update(occlusion_anchor_refinement=dict(
        method='visible-centers-with-member-boundary-regions-1', avatar_diameter_px=avatar_diameter_px,
        center_error_px=center_error_px, context_ms=context_ms,
        motion_speed_percent_s=speed, measurement_error_percent=noise,
        boundary_error_policy='three_fitted_residuals_plus_registered_detector_error_uncalibrated',
        membership_changed=False, individual_observations_changed=False, default_policy_switched=False))
    return validate_complete_reconstruction(result), dict(counts=dict(counters), changes=cases,
        accuracy_accepted=False, default_policy_switched=False)
