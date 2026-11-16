"""CPU scheduling and explicit GPU execution of independent detector reanchors."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .trajectory_point_tracking import file_sha256


def schedule(root):
    root=Path(root)
    report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    selection=json.loads((root/'selection.json').read_text(encoding='utf-8'))
    predictions=json.loads(Path(selection['predictions']).read_text(encoding='utf-8'))
    predictions_hash=file_sha256(selection['predictions'])
    task_root=root/'recovery-tasks'
    task_root.mkdir(exist_ok=True)
    paths=[]
    for window in report['windows']:
        if not window['rejected_directional_tracks']:
            continue
        original=json.loads((root/window['label']/'report.json').read_text(encoding='utf-8'))
        # A real detector observation strictly after the failed window, never its
        # predicted endpoint. Keep identities as unconfirmed machine proposals.
        observations=predictions[window['bundle']]['observations']
        valid=[o for o in observations if o.get('view_valid') and len(o.get('detections',[]))>=3]
        duration_ms = round(original['fps'])*1000/original['fps']
        possible=[o for o in valid if o['video_ms']>original['native_pts_ms'][-1]+.001
            and any(abs(end['video_ms']-(o['video_ms']+duration_ms))<.01 for end in valid)]
        if not possible:
            raise ValueError(f'No independent detector reanchor and endpoint in {window["label"]}')
        anchor=min(possible,key=lambda o:o['video_ms'])
        payload=dict(schema_version='trajectory-detector-recovery-task-1',
            source_report_sha256=file_sha256(root/'report.json'),
            predictions_path=selection['predictions'],predictions_sha256=predictions_hash,
            bundle=window['bundle'],round_uid=anchor['round_uid'],
            trigger_tracks=window['rejected_tracks'],
            anchor_observation_id=anchor['obs_id'],anchor_video_ms=anchor['video_ms'],
            anchor_detection_ids=[d['detection_id'] for d in anchor['detections']],
            query_source='independent_machine_detection',player_binding_confirmed=False,
            identity_status='ambiguous',accuracy_accepted=False,development_only=True,
            selection_rule='first valid real independent detector observation strictly after failed window; never forward prediction endpoint',
            seconds=1.0,config_path='exports/vod_enrichment/trajectory/stage1/configs/six-rounds-closure-final-20261109.json',
            checkpoint=original['model']['checkpoint'],checkpoint_sha256=original['model']['checkpoint_sha256'],
            source_root='exports/vod_enrichment/dependencies/point_tracking/tapnet')
        uid=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:20]
        folder=task_root/uid;folder.mkdir(exist_ok=True)
        output=folder/'canary'
        command=[sys.executable,'-m','src.vod_enrichment.trajectory_tracking_canary',
            '--predictions',payload['predictions_path'],'--config',payload['config_path'],
            '--bundle',payload['bundle'],'--observation-id',payload['anchor_observation_id'],
            '--min-detections','3','--checkpoint',payload['checkpoint'],
            '--expected-sha256',payload['checkpoint_sha256'],'--source-root',payload['source_root'],
            '--seconds','1','--output',str(output.resolve())]
        task=dict(payload,task_uid=uid,label=window['label'],command=command,output=str(output.resolve()))
        path=folder/'task.json'; serialized=json.dumps(task,ensure_ascii=False,indent=2)
        if path.exists() and path.read_text(encoding='utf-8')!=serialized:
            raise ValueError('Recovery task changed unexpectedly')
        path.write_text(serialized,encoding='utf-8')
        paths.append(dict(task_uid=uid,label=window['label'],task_path=str(path.resolve()),
            task_sha256=file_sha256(path),status='completed' if (folder/'receipt.json').exists() else 'pending'))
    manifest=dict(schema_version='trajectory-detector-recovery-schedule-1',development_only=True,
        gpu_execution_requested=False,tasks=paths)
    (task_root/'schedule.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return task_root, manifest


def execute(task_root,manifest):
    manifest['gpu_execution_requested']=True
    for entry in manifest['tasks']:
        path=Path(entry['task_path'])
        if file_sha256(path)!=entry['task_sha256']:
            raise ValueError('Recovery task hash mismatch')
        task=json.loads(path.read_text(encoding='utf-8'))
        if file_sha256(task_root.parent/'report.json')!=task['source_report_sha256']:
            raise ValueError('Recovery source failure report hash mismatch')
        if file_sha256(task['predictions_path'])!=task['predictions_sha256']:
            raise ValueError('Recovery predictions hash mismatch')
        receipt_path=path.parent/'receipt.json'
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
            if file_sha256(Path(task['output'])/'report.json')!=receipt['report_sha256']:
                raise ValueError('Completed recovery report changed')
            continue
        subprocess.run(task['command'],check=True)
        receipt=dict(task_sha256=entry['task_sha256'],status='completed_development_reanchor',
            report_sha256=file_sha256(Path(task['output'])/'report.json'),
            cli_tracking_sha256=file_sha256(Path(task['output'])/'cli-tracking.json'),
            player_binding_confirmed=False,accuracy_accepted=False)
        receipt_path.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        entry['status']='completed'
        (task_root/'schedule.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Reapply the same rejection guards to recovery output. A successful model
    # invocation does not establish that reanchoring recovered a reliable track.
    source_selection=json.loads((task_root.parent/'selection.json').read_text(encoding='utf-8'))
    windows=[]
    for entry in manifest['tasks']:
        task=json.loads(Path(entry['task_path']).read_text(encoding='utf-8'))
        windows.append(dict(label=f'{entry["task_uid"]}/canary',
            original_label=entry['label'],bundle=task['bundle'],
            observation_id=task['anchor_observation_id'],
            video_ms=task['anchor_video_ms'],seconds=task['seconds'],
            query_source='independent_machine_detection',player_binding_confirmed=False))
    selection=dict(source_plan=source_selection['source_plan'],
        predictions=source_selection['predictions'],windows=windows,
        selection_note='Automatic independent detector reanchor after rejected development windows; no human identity confirmation.')
    (task_root/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    from .trajectory_tracking_windows import summarize
    summarize(task_root)
    recovered_report=json.loads((task_root/'report.json').read_text(encoding='utf-8'))
    original_report=json.loads((task_root.parent/'report.json').read_text(encoding='utf-8'))
    original_windows={w['label']:w for w in original_report['windows']}
    comparisons=[]
    for window in recovered_report['windows']:
        original=original_windows[window['original_label']]
        comparisons.append(dict(label=window['original_label'],
            original_rejected_tracks=original['rejected_directional_tracks'],
            reanchored_rejected_tracks=window['rejected_directional_tracks'],
            original_rejected_rows=original['rejected_candidate_rows'],
            reanchored_rejected_rows=window['rejected_candidate_rows'],
            original_forward_machine_queries=original['query_count'],
            reanchored_forward_machine_queries=window['query_count'],
            independent_anchor_observation_id=window['observation_id'],
            quality_guard_passed=window['rejected_directional_tracks']==0,
            player_binding_confirmed=False,identity_recovery_accepted=False,
            position_accuracy=None,natural_occlusion_recovery_accuracy=None))
    comparison=dict(development_only=True,accuracy_accepted=False,windows=comparisons,
        caveat='Different independent detector query sets and later frames; fewer rejected tracks do not establish recovered identities, complete player coverage or position accuracy.')
    (task_root/'comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
    (task_root/'schedule.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--execute-recovery',action='store_true',help='Explicitly run pending real reanchors; requires exclusive GPU scheduling')
    args=parser.parse_args()
    task_root,manifest=schedule(args.root)
    if args.execute_recovery:
        execute(task_root,manifest)
    print(json.dumps(manifest,indent=2))
