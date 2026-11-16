"""Summarize bounded development windows without inventing trajectory ground truth."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .trajectory_point_tracking import file_sha256


def summarize(root):
    root = Path(root)
    selection = json.loads((root/'selection.json').read_text(encoding='utf-8'))
    predictions = json.loads(Path(selection['predictions']).read_text(encoding='utf-8'))
    report = {'schema_version':'trajectory-hard-windows-development-1',
        'development_only':True,'accuracy_accepted':False,'ground_truth_available':False,
        'position_accuracy':None,'identity_switch_rate':None,'occlusion_recovery_accuracy':None,
        'source_plan_sha256':file_sha256(selection['source_plan']),
        'selection_sha256':file_sha256(root/'selection.json'),
        'query_source':'machine_candidate','visibility_is_life_state':False,
        'selection_note':selection.get('selection_note','Original human-selected challenge intervals; 1s subwindows chosen by midpoint, prediction-exposed development use.'),
        'windows':[]}
    candidates = {}; gated_candidates = {}; panels = []
    endpoint_distance_limit_px = 20.0
    report['candidate_gate'] = {'endpoint_distance_limit_px':endpoint_distance_limit_px,
        'threshold_basis':'Conservative native-crop icon-scale development guard (20px), not an accuracy threshold.',
        'scope':'Entire directional track; rejection triggers detector fallback and needs redetection; no group position is invented.'}
    for chosen in selection['windows']:
        folder = root/chosen['label']
        result = json.loads((folder/'report.json').read_text(encoding='utf-8'))
        raw = json.loads((folder/'candidates.json').read_text(encoding='utf-8'))
        exported = json.loads((folder/'cli-tracking.json').read_text(encoding='utf-8'))
        for key, values in exported.items(): candidates.setdefault(key, []).extend(values)
        bundle = predictions[chosen['bundle']]
        observations = {o['obs_id']:o for o in bundle['observations']}
        diagnostics = {}; rejected_tracks = {}
        for direction, endpoint_id in [('forward',raw['reverse_anchor_observation_id']),('backward',raw['anchor_observation_id'])]:
            endpoint = observations[endpoint_id]
            end_xy = np.asarray(raw[direction][-1]['xy'])
            detector_xy = np.asarray([d['center_px'] for d in endpoint['detections']])
            distances = np.linalg.norm(end_xy[:,None]-detector_xy[None,:],axis=-1)
            nearest = distances.argmin(axis=1)
            best = distances.min(axis=1)
            counts = np.bincount(nearest, minlength=len(detector_xy))
            for j, query_id in enumerate(raw[direction][0]['query_ids']):
                reasons = []
                if counts[nearest[j]] > 1:
                    reasons.append('endpoint_many_to_one_machine_detection_conflict')
                if best[j] > endpoint_distance_limit_px:
                    reasons.append('endpoint_machine_detection_distance_exceeds_icon_scale')
                if reasons:
                    rejected_tracks[f'tapnextpp:{direction}:{query_id}'] = dict(
                        rejection_reasons=reasons, endpoint_nearest_machine_detection_distance_px=float(best[j]),
                        endpoint_detection_id=endpoint['detections'][int(nearest[j])]['detection_id'],
                        tracks_nearest_to_endpoint_detection=int(counts[nearest[j]]),
                        endpoint_distance_limit_px=endpoint_distance_limit_px,
                        endpoint_observation_id=endpoint_id,
                        requires_redetection=True, identity_members_confirmed=False)
            sorted_dist = np.sort(distances,axis=1)
            margin = sorted_dist[:,1]-sorted_dist[:,0] if distances.shape[1]>1 else np.full(len(best),np.nan)
            diagnostics[direction] = {
                'endpoint_nearest_machine_detection_distance_px_mean':float(best.mean()),
                'endpoint_nearest_machine_detection_distance_px_max':float(best.max()),
                'many_to_one_nearest_collisions':int(len(nearest)-len(set(nearest.tolist()))),
                'nearest_detection_margin_under_3px_count':int(np.sum(margin<3)),
                'is_accuracy_metric':False,'is_identity_assignment':False}
        diagnostics['caveat']='Nearest detection distances permit many-to-one matches and cannot establish player identity or natural occlusion accuracy.'
        pts = result['native_pts_ms']
        anchor_pts_valid = True
        for rows in exported.values():
            for row in rows:
                assert row['video_ms'] in pts
                anchor = row['anchor']
                obs = next(o for o in bundle['observations'] if any(d['detection_id']==anchor['detection_id'] for d in o['detections']))
                anchor_pts_valid &= anchor['video_ms'] == obs['video_ms']
        assert anchor_pts_valid
        rejected_row_count = 0
        for key, rows in exported.items():
            for row in rows:
                gated = dict(row)
                trigger = rejected_tracks.get(row['track_id'])
                gated['usable_for_position'] = trigger is None
                gated['rejection_reason'] = ';'.join(trigger['rejection_reasons']) if trigger else None
                gated['provenance'] = dict(row['provenance'],
                    development_position_gate='endpoint_machine_consistency_v1',
                    position_gate_is_accuracy_acceptance=False,
                    requires_redetection=trigger is not None,
                    position_gate_trigger=trigger)
                gated_candidates.setdefault(key, []).append(gated)
                rejected_row_count += int(trigger is not None)
        report['windows'].append(dict(chosen,status=result['status'],frames=result['frames'],
            query_count=result['query_count'],native_pts_valid=True,exact_original_anchor_pts_valid=anchor_pts_valid,
            inference_seconds_by_direction=result['inference_seconds_by_direction'],
            rejected_directional_tracks=len(rejected_tracks),
            total_directional_tracks=sum(len(raw[d][0]['query_ids']) for d in ['forward','backward']),
            rejected_candidate_rows=rejected_row_count,
            rejected_tracks=rejected_tracks,
            diagnostics=diagnostics,canary_diagnostics=result['development_diagnostics'],
            candidates_sha256=file_sha256(folder/'cli-tracking.json')))
        panel=[]
        for name in ['forward-first-overlay.png','forward-mid-overlay.png','forward-last-overlay.png','backward-mid-overlay.png']:
            image=cv2.imread(str(folder/name));panel.append(image)
        strip=np.concatenate(panel,axis=1)
        cv2.putText(strip,chosen['label'],(5,35),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
        panels.append(strip)
    output=root/'cli-tracking-native-pts.json'
    output.write_text(json.dumps(candidates,indent=2),encoding='utf-8')
    gated_output = root/'cli-tracking-native-pts-gated.json'
    gated_output.write_text(json.dumps(gated_candidates,indent=2),encoding='utf-8')
    report.update(gated_cli_tracking_path=str(gated_output.resolve()),
        gated_cli_tracking_sha256=file_sha256(gated_output),
        rejected_directional_tracks=sum(w['rejected_directional_tracks'] for w in report['windows']),
        rejected_candidate_rows=sum(w['rejected_candidate_rows'] for w in report['windows']))
    report.update(cli_tracking_path=str(output.resolve()),cli_tracking_sha256=file_sha256(output),
        candidate_rows=sum(len(r) for r in candidates.values()),
        total_unique_frames=sum(w['frames'] for w in report['windows']))
    report['controlled_mask_sensitivity'] = []
    for mask_dir in sorted(root.glob('controlled-mask-*')):
        mask_path = mask_dir/'report.json'
        if not mask_path.is_file():
            continue
        mask = json.loads(mask_path.read_text(encoding='utf-8'))
        report['controlled_mask_sensitivity'].append({k:mask[k] for k in [
            'mask_size_px','diagnostics','masked_frames_with_other_clean_estimates',
            'ground_truth_available','reference','clean_candidates_sha256']})
    cv2.imwrite(str(root/'all-window-overlays.png'),np.concatenate(panels,axis=0))
    (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['candidate_rows','total_unique_frames','cli_tracking_path']}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    summarize(parser.parse_args().root)
