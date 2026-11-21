"""Experimental compact identity evidence and conservative offline track attribution.

Scores are raw model outputs, not calibrated confidence or human labels. Temporal
attribution assumes an unambiguous tracklet supplied by the position tracker; it
never repairs crossings, creates missing players, or establishes life state.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

DEFAULT_POLICY = dict(score_threshold=.9, margin_threshold=.2, readability_threshold=.8,
                      time_bin_ms=1000, min_support_bins=2, min_distinct_crop_hashes=2)


def _policy(policy):
    result = dict(DEFAULT_POLICY, **(policy or {}))
    if set(result) != set(DEFAULT_POLICY):
        raise ValueError('Unknown identity policy field')
    for key in ('score_threshold', 'margin_threshold', 'readability_threshold'):
        if not math.isfinite(result[key]) or not 0 <= result[key] <= 1:
            raise ValueError('Identity gates must be finite within [0,1]')
    if not math.isfinite(result['time_bin_ms']) or result['time_bin_ms'] <= 0:
        raise ValueError('Positive finite time_bin_ms required')
    for key in ('min_support_bins', 'min_distinct_crop_hashes'):
        if type(result[key]) is not int or result[key] < 2:
            raise ValueError('At least two temporal and distinct-pixel observations required')
    return result


def independent_readings(readings, policy):
    """Select distinct time bins, crops and (when known) source frames."""
    bins = defaultdict(list)
    greedy = []
    crops, frames = set(), set()
    for eid, pts, crop, frame in readings:
        if not crop:
            continue
        bucket = math.floor(pts / policy['time_bin_ms'])
        row = (eid, crop, frame)
        bins[bucket].append(row)
        if (not greedy or greedy[-1][0] != bucket) and crop not in crops and (not frame or frame not in frames):
            greedy.append((bucket, eid))
            crops.add(crop)
            frames.add(frame)
    target = max(policy['min_support_bins'], policy['min_distinct_crop_hashes'])
    selected = [eid for _, eid in greedy]
    if len(selected) >= target or len(bins) < target:
        return selected
    # Greedy may consume the only crop available to a later bin. Search only
    # for the required number of independent witnesses after a failed fast path.
    groups = list(bins.values())
    if len({crop for group in groups for _, crop, _ in group}) < target:
        return selected

    def search(start, chosen, crops, frames):
        if len(chosen) == target:
            return chosen
        for i in range(start, len(groups) - (target - len(chosen)) + 1):
            tried = set()
            for eid, crop, frame in groups[i]:
                if (crop, frame) in tried or crop in crops or (frame and frame in frames):
                    continue
                tried.add((crop, frame))
                result = search(i + 1, [*chosen, eid], crops | {crop}, frames | {frame})
                if result:
                    return result
        return None

    return search(0, [], set(), set()) or selected


def native_square_crop(frame_bgr, center_px, *, avatar_diameter_px, margin=1.1,
                       measurement_id, padding_bgr=(127, 127, 127)):
    """Copy source pixels around measured circle center; never derive scale from a box.

    Diameter must come from an explicit avatar-rim measurement. Padding is recorded
    and makes geometry ineligible for identity binding until separately reviewed.
    """
    frame = np.asarray(frame_bgr)
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('uint8 BGR frame required')
    if not measurement_id or len(center_px) != 2 or not all(math.isfinite(v) for v in (*center_px, avatar_diameter_px, margin)):
        raise ValueError('Finite center and explicit measured avatar diameter required')
    if avatar_diameter_px <= 0 or margin < 1:
        raise ValueError('Positive measured diameter and margin >=1 required')
    if len(padding_bgr) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in padding_bgr):
        raise ValueError('Three uint8 padding channels required')
    height, width = frame.shape[:2]
    cx, cy = map(float, center_px)
    if not 0 <= cx < width or not 0 <= cy < height:
        raise ValueError('Center outside source frame')
    side = max(1, math.ceil(avatar_diameter_px * margin))
    left, top = math.floor(cx-side/2+.5), math.floor(cy-side/2+.5)
    right, bottom = left+side, top+side
    x1, y1, x2, y2 = max(0,left), max(0,top), min(width,right), min(height,bottom)
    padding = [max(0,-left), max(0,-top), max(0,right-width), max(0,bottom-height)]
    crop = np.full((side,side,3), padding_bgr, dtype=np.uint8)
    crop[y1-top:y2-top,x1-left:x2-left] = frame[y1:y2,x1:x2]
    return crop, dict(center_px=[cx,cy], avatar_diameter_px=avatar_diameter_px,
        margin=margin, measurement_id=measurement_id, source_box_xyxy=[left,top,right,bottom],
        source_intersection_xyxy=[x1,y1,x2,y2], padding_ltrb=padding,
        native_size_px=[side,side], actual_center_px=[left+side/2,top+side/2],
        resampling='none', geometry_eligible=not any(padding),
        geometry_status='explicit_measured_rim_candidate_not_human_gold',
        detector_box_used_for_scale=False, human_confirmed=False)


class CompactIdentity:
    """Pinned bundle adapter: native uint8 BGR squares -> exact shared RGB128 contract."""
    def __init__(self, checkpoint, expected_sha256, device='cpu'):
        if (not isinstance(expected_sha256,str) or len(expected_sha256)!=64
                or any(c not in '0123456789abcdef' for c in expected_sha256)):
            raise ValueError('Explicit lowercase checkpoint SHA256 required')
        from .agent_identity_bundle_train import load_package
        self.predictor = load_package(checkpoint,expected_sha256=expected_sha256,device=device)
        self.classes = tuple(self.predictor.classes)
        self.metadata = self.predictor.metadata
        self.checkpoint_sha256 = expected_sha256
        self.device = device

    def predict_batch(self, crops_bgr):
        import torch
        from PIL import Image
        from .agent_identity_bundle_loader import compact_square_rgb128_v1, pixel_sha256
        images, hashes = [], []
        for crop in crops_bgr:
            crop = np.asarray(crop)
            if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3 or crop.shape[0] != crop.shape[1]:
                raise ValueError('Native uint8 BGR square required')
            rgb = Image.fromarray(crop[:,:,::-1].copy())
            hashes.append(pixel_sha256(rgb))
            standard = compact_square_rgb128_v1(rgb)
            images.append(torch.from_numpy(np.asarray(standard).transpose(2,0,1).copy()).float()/255)
        if not images:
            return []
        with torch.inference_mode():
            out = self.predictor.model(torch.stack(images).to(self.device))
            logits = out['identity_logits'].cpu()
            probabilities = logits.softmax(-1)
            readability_logits = out['readability_logits'].cpu().reshape(-1)
        result = []
        for logit, prob, readable_logit, digest in zip(logits, probabilities, readability_logits, hashes):
            order = prob.argsort(descending=True)
            top, second = int(order[0]), int(order[1])
            result.append(dict(candidate_agent=self.classes[top],score=float(prob[top]),
                margin=float(prob[top]-prob[second]),
                identity_probabilities=dict(zip(self.classes,prob.tolist())),
                identity_logits=dict(zip(self.classes,logit.tolist())),
                readability_probability=float(readable_logit.sigmoid()), readability_logit=float(readable_logit),
                native_pixel_sha256=digest, class_order=list(self.classes),
                checkpoint_sha256=self.checkpoint_sha256, experimental_only=True,
                human_confirmed=False, calibrated=False, active_enabled=False))
        return result

    def scores(self, crop_bgr):
        return self.predict_batch([crop_bgr])[0]['identity_probabilities']


def _field(record, name, default=None):
    return record.get(name,default) if isinstance(record,dict) else getattr(record,name,default)


def _players(roster):
    players = [dict(player_uid=_field(r,'player_uid'),agent=_field(r,'agent'),
                    team_uid=_field(r,'team_uid')) for r in roster]
    if any(not p['player_uid'] or not p['agent'] for p in players) or len({p['player_uid'] for p in players})!=len(players):
        raise ValueError('Roster requires unique nonempty player_uid and agent')
    return players


def bind_frame_identity(classification, roster, policy=None):
    """Resolve a single machine candidate; mirror agents require independent team evidence.

    A supplied candidate_uid is checked against semantic roster binding and never
    acts as independent team evidence. Scores are re-derived from raw probabilities.
    """
    policy = _policy(policy)
    players = _players(roster)
    result = dict(player_uid=None,candidate_uid=None,candidate_agent=None,reason='missing_classification',
        score=None,margin=None,experimental_only=True,human_confirmed=False,calibrated=False,
        identity_status='unassigned', strong_agent=None,team_binding_evidence_ids=[])
    if not classification:
        return result
    probs = classification.get('identity_probabilities', {})
    if not isinstance(probs,dict) or not probs:
        return dict(result,reason='missing_raw_class_scores')
    if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1 for v in probs.values()):
        raise ValueError('Finite [0,1] identity probabilities required')
    ordered = sorted(probs.items(),key=lambda x:(-x[1],x[0]))
    agent,score = ordered[0]; margin = score-(ordered[1][1] if len(ordered)>1 else 0)
    result.update(candidate_agent=agent,score=score,margin=margin,
        unsupported_roster_agents=sorted({p['agent'] for p in players}-set(probs)))
    if classification.get('view_valid') is False or classification.get('invalid_view') is True:
        return dict(result,reason='invalid_view')
    if classification.get('geometry_eligible') is False:
        return dict(result,reason='geometry_ineligible')
    readable = classification.get('readability_probability')
    if not isinstance(readable,(int,float)) or isinstance(readable,bool) or not math.isfinite(readable) or not 0<=readable<=1:
        return dict(result,reason='readability_missing_or_invalid')
    if readable < policy['readability_threshold']:
        return dict(result,reason='readability_abstained')
    if score < policy['score_threshold'] or margin < policy['margin_threshold']:
        return dict(result,reason='score_or_margin_abstained')
    if agent in ('unknown','non_player'):
        return dict(result,strong_agent=agent,reason='non_player_or_unknown_masked')
    result['strong_agent'] = agent
    candidates = [p for p in players if p['agent']==agent]
    if not candidates:
        return dict(result,reason='agent_not_in_roster')
    team = classification.get('team_uid')
    evidence = classification.get('team_binding_evidence_ids', [])
    independent_team = (classification.get('team_binding_independent') is True and team is not None
        and isinstance(evidence,(list,tuple)) and bool(evidence) and all(isinstance(v,str) and v for v in evidence))
    if independent_team:
        result['team_binding_evidence_ids'] = list(evidence)
        candidates = [p for p in candidates if p['team_uid']==team]
        if not candidates:
            return dict(result,reason='independent_team_roster_conflict')
    elif len(candidates)>1:
        return dict(result,reason='mirror_agent_without_independent_team_binding')
    if len(candidates)!=1:
        return dict(result,reason='roster_binding_ambiguous')
    uid = candidates[0]['player_uid']
    claimed = classification.get('candidate_uid', classification.get('player_uid'))
    if claimed is not None and claimed!=uid:
        return dict(result,reason='candidate_uid_roster_mismatch')
    return dict(result,player_uid=uid,candidate_uid=uid,reason='compact_machine_roster_candidate',
                identity_status='candidate',team_uid=candidates[0]['team_uid'])


def aggregate_tracklet_identity(tracklets, classifications, roster, *, observation_pts=None, policy=None):
    """Offline backward attribution only within noncontradictory existing tracklets.

    Every high-confidence contradictory agent/UID blocks the entire track even if
    it occurs in a thinned-out bin. Support requires distinct time bins AND native
    crop hashes. Duplicate observations never supply temporal corroboration.
    """
    policy = _policy(policy)
    players = _players(roster)
    observation_pts = observation_pts or {}
    bindings, detection_bindings, seen = [], {}, set()
    if len({t.get('tracklet_id') for t in tracklets}) != len(tracklets):
        raise ValueError('Duplicate tracklet ID')
    for track in tracklets:
        samples = track.get('samples',[])
        if not track.get('tracklet_id') or not samples:
            raise ValueError('Nonempty named tracklet required')
        evidence, strong_agents, strong_uids = [], set(), set()
        times = []
        for sample in samples:
            did = sample['detection_id']
            if did in seen:
                raise ValueError('Detection belongs to more than one tracklet')
            seen.add(did)
            pts = observation_pts.get(did,sample.get('video_ms'))
            if not isinstance(pts,(int,float)) or isinstance(pts,bool) or not math.isfinite(pts) or pts<0:
                raise ValueError('Finite native observation PTS required')
            if did in observation_pts and sample.get('video_ms') is not None and pts!=sample['video_ms']:
                raise ValueError('Observation PTS disagrees with track sample')
            times.append(pts)
            raw = classifications.get(did)
            candidate = bind_frame_identity(raw,players,policy)
            row = dict(candidate,detection_id=did,video_ms=pts,
                native_pixel_sha256=(raw or {}).get('native_pixel_sha256'),
                frame_sha256=(raw or {}).get('source_frame_sha256'))
            evidence.append(row)
            if row['strong_agent']:
                strong_agents.add(row['strong_agent'])
            if row['player_uid']:
                strong_uids.add(row['player_uid'])
        if times!=sorted(times) or len(set(times))!=len(times):
            raise ValueError('Track samples require strictly increasing unique PTS')
        chosen = set(independent_readings(((r['detection_id'], r['video_ms'], r['native_pixel_sha256'], r['frame_sha256'])
                                          for r in evidence if r['player_uid']), policy))
        selected = [r for r in evidence if r['detection_id'] in chosen]
        conflict = len(strong_agents)>1 or len(strong_uids)>1
        uid = next(iter(strong_uids)) if len(strong_uids)==1 else None
        sufficient = len(selected) >= max(policy['min_support_bins'], policy['min_distinct_crop_hashes'])
        reason = ('strong_identity_conflict' if conflict else 'temporally_supported_machine_candidate' if uid and sufficient
                  else 'insufficient_distinct_temporal_support' if uid else 'identity_evidence_unresolved')
        if conflict or not sufficient:
            uid = None
        bound = dict(tracklet_id=track['tracklet_id'],asset_id=track.get('asset_id'),round_uid=track.get('round_uid'),player_uid=uid,candidate_uid=uid,
            identity_status='candidate' if uid else 'unassigned',reason=reason,
            candidate_agents=sorted(strong_agents),candidate_uids=sorted(strong_uids),
            evidence_ids=[r['detection_id'] for r in selected] if uid else [],
            evidence_time_range_ms=[min(r['video_ms'] for r in selected),max(r['video_ms'] for r in selected)] if uid else None,
            track_time_range_ms=[min(times),max(times)],duration_ms=max(times)-min(times),
            sample_count=len(samples),raw_candidate_count=sum(bool(r['player_uid']) for r in evidence),
            distinct_support_bins=len(selected),distinct_crop_hashes=len(selected),
            supported_sample_fraction=len(selected)/len(samples),
            backward_propagated_count=sum(pts<min(r['video_ms'] for r in selected) for pts in times) if uid else 0,
            evidence=evidence,experimental_only=True,human_confirmed=False,calibrated=False,
            identity_source='compact_model_temporal_candidate',active_enabled=False)
        bindings.append(bound)
    # Simultaneous tracklets cannot independently claim the same roster player.
    by_uid = defaultdict(list)
    for binding in bindings:
        if binding['player_uid']:
            by_uid[(binding['asset_id'],binding['round_uid'],binding['player_uid'])].append(binding)
    for same_uid in by_uid.values():
        conflicts = set()
        for i,a in enumerate(same_uid):
            for b in same_uid[i+1:]:
                if max(a['track_time_range_ms'][0],b['track_time_range_ms'][0])<=min(a['track_time_range_ms'][1],b['track_time_range_ms'][1]):
                    conflicts.update((a['tracklet_id'],b['tracklet_id']))
        for binding in same_uid:
            if binding['tracklet_id'] in conflicts:
                binding.update(player_uid=None,candidate_uid=None,identity_status='unassigned',reason='overlapping_track_uid_conflict')
    for binding, track in zip(bindings,tracklets):
        for sample in track['samples']:
            detection_bindings[sample['detection_id']] = dict(tracklet_id=binding['tracklet_id'],
                player_uid=binding['player_uid'],candidate_uid=binding['candidate_uid'],
                identity_status=binding['identity_status'],reason=binding['reason'],
                evidence_ids=binding['evidence_ids'],experimental_only=True,human_confirmed=False,calibrated=False)
    return dict(bindings=bindings,detection_bindings=detection_bindings,policy=policy,
        diagnostics=dict(tracks=len(bindings),candidate_tracks=sum(b['player_uid'] is not None for b in bindings),
            assigned_detection_candidates=sum(v['player_uid'] is not None for v in detection_bindings.values()),
            reasons=dict(Counter(b['reason'] for b in bindings)),
            frame_reasons=dict(Counter(r['reason'] for b in bindings for r in b['evidence'])),
            raw_candidate_agents=dict(Counter(str(r['candidate_agent']) for b in bindings for r in b['evidence']))),
        experimental_only=True,human_confirmed=False,calibrated=False,active_enabled=False)
