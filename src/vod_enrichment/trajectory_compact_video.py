"""Frozen full-clip compact identity replay using pinned native center/HUD evidence.

The classifier sees decoded source pixels, never reference identities or replay
positions. Cached centers, layout and HUD color bindings remain separate inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import time

from .agent_identity_bundle_loader import file_sha256
from .trajectory_compact_identity import (
    CompactIdentity, native_square_crop, bind_frame_identity, aggregate_tracklet_identity,
)
from .trajectory_stage1_video import _colour_evidence


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def reject_duplicate_uids(observations, bindings):
    result = copy.deepcopy(bindings)
    for obs in observations:
        counts = Counter(result.get(d['detection_id'], {}).get('player_uid') for d in obs['detections'])
        for det in obs['detections']:
            row = result.get(det['detection_id'])
            if row and row.get('player_uid') and (not obs['view_valid'] or counts[row['player_uid']] > 1):
                row.update(player_uid=None, candidate_uid=None, identity_status='unassigned',
                           reason='invalid_view' if not obs['view_valid'] else 'same_frame_uid_collision')
    return result


def states_with_identity(bundle, bindings):
    """Keep frozen HUD life; replace only positional/identity hypotheses explicitly."""
    result = copy.deepcopy(bundle)
    observations = {o['video_ms']: o for o in result['observations']}
    for state in result['states']:
        obs = observations[state['video_ms']]
        by_uid = {}
        for d in obs['detections']:
            b = bindings.get(d['detection_id'], {})
            if b.get('player_uid'):
                by_uid.setdefault(b['player_uid'], []).append(d)
        for player in state['players']:
            player.update(identity_status='unassigned', position=None, detection_ids=[],
                anchor_state_ids=[], obs_status=None if player['life_state']=='dead' else 'unknown', identity_conf=None,
                unknown_reason='compact_identity_unresolved', rule_version=None)
            matches = by_uid.get(player['player_uid'], [])
            if not obs['view_valid'] or player['life_state'] == 'dead' or len(matches) != 1:
                continue
            det = matches[0]
            player.update(identity_status='assigned', detection_ids=[det['detection_id']],
                          rule_version='experimental_compact_identity_candidate')
            if player['life_state'] == 'alive' and det.get('center_plot') is not None:
                player.update(obs_status='observed', position=det['center_plot'], unknown_reason=None)
    return result


def apply_team_color(pred, color, obs, teams):
    """A visual color never implies an organization without named HUD evidence."""
    for field in ('team_uid', 'team_binding_independent', 'team_binding_evidence_ids',
                  'team_binding_provenance'):
        pred.pop(field, None)
    pred['color_evidence'] = color
    label = color.get('label')
    team = teams.get(label) if label in ('red', 'teal') else None
    if (isinstance(team, dict) and team.get('team_uid') and team.get('evidence')
            and all(e.get('identity_verified') is True for e in team['evidence'])):
        opposite = [v for k,v in teams.items() if k != label and isinstance(v,dict)]
        if not any(v.get('team_uid') == team['team_uid'] for v in opposite):
            pred.update(team_uid=team['team_uid'], team_binding_independent=True,
                team_binding_evidence_ids=[f'hud:{obs["round_uid"]}:{obs["video_ms"]}:{e["slot_index"]}' for e in team['evidence']],
                team_binding_provenance=team)
    return pred


def classify_frame(model, roi, obs, detail, source, policy, team_color_model=None):
    crops, geometry, colors = [], [], []
    for det in obs['detections']:
        crop, meta = native_square_crop(roi, det['center_px'],
            avatar_diameter_px=source['avatar_diameter_px'], margin=source['crop_margin'],
            measurement_id=source['measurement_id'])
        crops.append(crop); geometry.append(meta); colors.append(_colour_evidence(crop, ring=True))
    predictions = model.predict_batch(crops)
    if team_color_model is not None:
        learned = team_color_model.predict_batch(crops)
        if len(learned) != len(crops):
            raise ValueError('Team color predictions do not match crop count')
        colors = [dict(row, label=row['color'], method='learned_team_color',
                       rule_comparison=rule) for row,rule in zip(learned,colors)]
    frame_hash = hashlib.sha256(roi.tobytes()).hexdigest()
    rows, direct = {}, {}
    teams = detail.get('team_bindings', {})
    for det, pred, meta, color in zip(obs['detections'], predictions, geometry, colors):
        did = det['detection_id']
        pred.pop('identity_logits', None)
        pred.update(video_ms=obs['video_ms'], detection_id=did, source_frame_sha256=frame_hash,
                    source_pixel_hash_contract='native_minimap_bgr_bytes', geometry=meta,
                    geometry_eligible=meta['geometry_eligible'] and obs['view_valid'],
                    center_px=det['center_px'], color_evidence=color)
        apply_team_color(pred, color, obs, teams)
        rows[did] = pred
        direct[did] = bind_frame_identity(pred, source['roster'], policy)
    return rows, direct


def temporal_at_diagnostic(obs, tracklets, track_bindings, direct, *, max_gap_ms=250, radius_px=8):
    """Transfer a stable path identity only through a unique bracketing spatial match."""
    by_track = {b['tracklet_id']: b for b in track_bindings}
    result = copy.deepcopy(direct)
    for det in obs['detections']:
        t, compatible = obs['video_ms'], []
        if not obs['view_valid']:
            continue
        for track in tracklets:
            binding = by_track[track['tracklet_id']]
            if not binding.get('player_uid') or track['round_uid'] != obs['round_uid']:
                continue
            samples = track['samples']
            before = next((s for s in reversed(samples) if s['video_ms'] <= t), None)
            after = next((s for s in samples if s['video_ms'] >= t), None)
            if not before or not after or after['video_ms']-before['video_ms'] > max_gap_ms:
                continue
            dt = after['video_ms']-before['video_ms']
            alpha = (t-before['video_ms'])/dt if dt else 0
            xy = [a*(1-alpha)+b*alpha for a,b in zip(before['center_px'], after['center_px'])]
            if math.dist(xy, det['center_px']) <= radius_px:
                compatible.append(binding)
        if len(compatible) != 1:
            continue
        binding = compatible[0]; raw = direct[det['detection_id']]
        if raw.get('player_uid') and raw['player_uid'] != binding['player_uid']:
            result[det['detection_id']] = dict(raw, player_uid=None, reason='diagnostic_path_identity_conflict')
        elif not raw.get('player_uid') and not raw.get('strong_agent'):
            result[det['detection_id']] = dict(raw, player_uid=binding['player_uid'],
                reason='stable_bracketing_track_candidate', tracklet_id=binding['tracklet_id'],
                evidence_ids=binding['evidence_ids'], position_estimation=False)
    return reject_duplicate_uids([obs], result)


def run(config_path, output, *, device='cuda'):
    import cv2
    import torch
    from .media import frames, nearest_frame
    torch.set_num_threads(4)
    started = time.monotonic()
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty experiment directory')
    output.mkdir(parents=True, exist_ok=True)
    config = read(config_path)
    inputs = {str(config_path): file_sha256(config_path)}
    model = CompactIdentity(config['checkpoint'], config['checkpoint_sha256'], device)
    inputs[config['checkpoint']] = config['checkpoint_sha256']
    team_color_model = None
    if config.get('team_color_checkpoint'):
        from .agent_team_color import TeamColor
        team_color_model = TeamColor(config['team_color_checkpoint'],
            config['team_color_checkpoint_sha256'], device=device)
        inputs[config['team_color_checkpoint']] = config['team_color_checkpoint_sha256']
    baseline = read(config['baseline_predictions'])
    inputs[config['baseline_predictions']] = file_sha256(config['baseline_predictions'])
    policy = config['identity_policy']
    updated, rounds, all_diagnostics = {}, [], []
    for entry in config['clips']:
        key, source = entry['key'], config['sources'][entry['map_id']]
        evidence_path = Path(entry['evidence'])
        if file_sha256(evidence_path) != entry['evidence_sha256']:
            raise ValueError('Frozen center/HUD evidence hash mismatch')
        inputs[str(evidence_path)] = entry['evidence_sha256']
        evidence = read(evidence_path)
        if evidence['model_candidate']['model_sha256'] != config['center_model_sha256']:
            raise ValueError('Unexpected center model')
        media_path = source['media_path']
        if media_path not in inputs:
            inputs[media_path] = file_sha256(media_path)
            if inputs[media_path] != source['media_sha256']:
                raise ValueError('Original video changed')
        directory = output / entry['map_id'] / evidence['round_uid']
        (directory/'frames').mkdir(parents=True)
        bundle = baseline[key]
        context = next(iter(bundle['rounds'].values()))
        observations = evidence['observations']
        details = {d['video_ms']: d for d in evidence['evidence']}
        classifications, direct, previews = {}, {}, []
        count = 0
        for index, (pts, full) in enumerate(frames(Path(media_path), context['video_start_ms'], context['video_end_ms'], fps=evidence['fps'])):
            if index >= len(observations) or abs(pts-observations[index]['video_ms']) > .001:
                raise ValueError('Decoded native PTS differ from frozen observations')
            obs = observations[index]; x,y,w,h = obs['roi_px']; roi = full[y:y+h,x:x+w]
            rows, bindings = classify_frame(model, roi, obs, details[pts], source, policy, team_color_model)
            classifications.update(rows); direct.update(bindings)
            image_path = directory/'frames'/f'{index:05d}.png'
            if not cv2.imwrite(str(image_path), roi):
                raise OSError('Preview write failed')
            previews.append(dict(video_ms=pts, image=str(image_path.relative_to(output)).replace('\\','/'),
                                 observations=obs['detections'], view_valid=obs['view_valid']))
            count += 1
        if count != len(observations):
            raise ValueError('Not all full-clip observations were decoded')
        direct = reject_duplicate_uids(observations, direct)
        # Reuse anonymous geometry tracks identically across classifier comparisons.
        tracklets = copy.deepcopy(evidence['tracklets'])
        for track in tracklets:
            track.update(player_uid=None, identity_status='unassigned')
            track.pop('identity_evidence', None); track.pop('identity_source', None)
        temporal = aggregate_tracklet_identity(tracklets, classifications, source['roster'], policy=policy)
        combined = copy.deepcopy(direct)
        for did, binding in temporal['detection_bindings'].items():
            if binding['player_uid']:
                combined[did] = dict(binding, reason='temporally_supported_compact_candidate')
            elif binding['reason'] in ('strong_identity_conflict','overlapping_track_uid_conflict'):
                combined[did] = dict(binding)
        combined = reject_duplicate_uids(observations, combined)
        updated[key] = states_with_identity(bundle, combined)
        from .trajectory_schema import TrajectoryBundle
        TrajectoryBundle.model_validate(updated[key])
        diagnostic_rows = []
        for diagnostic in evidence.get('diagnostics', []):
            obs, detail = diagnostic['observation'], diagnostic['evidence']
            pts = diagnostic['actual_video_ms']
            native = nearest_frame(Path(media_path), pts, context['video_start_ms'],context['video_end_ms'],max_delta_ms=1)
            if native is None or abs(native[0]-pts)>.001:
                raise ValueError('Diagnostic exact native frame unavailable')
            x,y,w,h = obs['roi_px']; roi = native[1][y:y+h,x:x+w]
            classified, bound = classify_frame(model,roi,obs,detail,source,policy,team_color_model)
            bound = reject_duplicate_uids([obs],bound)
            propagated = temporal_at_diagnostic(obs,tracklets,temporal['bindings'],bound)
            diagnostic_rows.append(dict(map_id=entry['map_id'],round_uid=obs['round_uid'],video_ms=pts,
                observation=obs,classifications=classified,direct_bindings=bound,temporal_bindings=propagated,
                old_assignments=diagnostic['assignments']))
        all_diagnostics.extend(diagnostic_rows)
        old_count = sum(p['identity_status']=='assigned' for s in bundle['states'] for p in s['players'])
        summary = dict(key=key,frames=count,duration_ms=context['video_end_ms']-context['video_start_ms'],
            detections=len(classifications), old_assigned_player_records=old_count,
            direct_assigned_detections=sum(bool(b['player_uid']) for b in direct.values()),
            temporal_assigned_detections=sum(bool(b['player_uid']) for b in combined.values()),
            final_assigned_player_records=sum(p['identity_status']=='assigned' for s in updated[key]['states'] for p in s['players']),
            final_observed_player_records=sum(p['obs_status']=='observed' for s in updated[key]['states'] for p in s['players']),
            raw_strong_agent=sum(bool(bind_frame_identity(r,source['roster'],policy)['strong_agent']) for r in classifications.values()),
            temporal_tracks=temporal['diagnostics'],
            raw_reasons=dict(Counter(b['reason'] for b in direct.values())),
            backward_propagated=sum(b['backward_propagated_count'] for b in temporal['bindings'] if b['player_uid']),
            diagnostic_frames=len(diagnostic_rows), accuracy_accepted=False)
        write(directory/'classification.json',classifications)
        write(directory/'temporal.json',temporal)
        write(directory/'direct-bindings.json',direct)
        write(directory/'combined-bindings.json',combined)
        write(directory/'diagnostics.json',diagnostic_rows)
        write(directory/'preview.json',dict(frames=previews,roster=source['roster'],bindings=combined,classifications=classifications))
        write(directory/'summary.json',summary)
        rounds.append(summary); write(output/'progress.json',rounds)
        print(json.dumps(summary),flush=True)
    write(output/'predictions.json',updated)
    write(output/'diagnostic-predictions.json',all_diagnostics)
    for path,digest in inputs.items():
        if file_sha256(path)!=digest:
            raise ValueError('Input changed during full-clip replay: '+path)
    code_paths = [Path(__file__),Path(__file__).with_name('trajectory_compact_identity.py')]
    if team_color_model is not None:
        code_paths.append(Path(__file__).with_name('agent_team_color.py'))
    frozen=dict(version='compact-full-video-1',inputs=inputs,
        predictions_sha256=file_sha256(output/'predictions.json'),
        diagnostics_sha256=file_sha256(output/'diagnostic-predictions.json'),
        source_code_sha256={p.name:file_sha256(p) for p in code_paths},
        color_method='learned_team_color' if team_color_model is not None else 'legacy_rule',
        policy=policy,rounds=rounds,seconds=time.monotonic()-started,
        reference_labels_read=False,baseline_machine_predictions_read_for_comparison=True,
        life_source='unchanged_frozen_video_HUD',training_performed=False,active_enabled=False,accuracy_accepted=False)
    write(output/'frozen.json',frozen)
    return frozen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args();run(args.config,args.out,device=args.device)


if __name__=='__main__':
    main()
