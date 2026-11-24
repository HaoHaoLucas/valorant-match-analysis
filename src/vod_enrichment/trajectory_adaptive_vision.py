"""Resumable native-PTS supplemental detections from a frozen adaptive schedule.

Inputs contain predictions/configuration only. All raw candidates are retained;
this runner neither edits trajectories nor reads evaluation references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from .media_digest import media_sha256
from .trajectory_compact_video import read, write, classify_frame, reject_duplicate_uids
from .trajectory_point_tracking import file_sha256
from .trajectory_visual_trials import transform


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    write(temporary, value)
    temporary.replace(path)


def sampled_pts(window):
    native = window['native_pts']
    selected = window['detection_native_pts']
    if not selected or selected != sorted(set(selected)):
        raise ValueError('Detection PTS must be nonempty, unique and ordered')
    if any(t not in set(native) for t in selected):
        raise ValueError('Detection PTS must be actual native timeline members')
    return selected


def resume_valid(path, receipt_path, signature):
    if not path.exists() or not receipt_path.exists():
        return False
    receipt = read(receipt_path)
    if receipt['input_signature'] != signature:
        raise ValueError('Existing window inputs changed; use fresh output')
    if receipt['output_sha256'] != file_sha256(path):
        raise ValueError('Existing window output changed')
    return True


def run(manifest, output, *, current_run):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    m = read(manifest)
    config = read(m['config'])
    if file_sha256(m['config']) != m['config_sha256']:
        raise ValueError('Config drift')
    # Capture the complete package before model loading, not after inference.
    sources = {str(p): file_sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    source_capture = output / 'source-capture'
    source_capture.mkdir(exist_ok=True)
    for name, sha in sources.items():
        p = Path(name)
        target = source_capture / p.name
        if target.exists() and file_sha256(target) != sha:
            raise ValueError('Captured source changed; use fresh output')
        target.write_bytes(p.read_bytes())
        if file_sha256(target) != sha:
            raise ValueError('Source changed during capture')
    inputs = {str(Path(manifest).resolve()): file_sha256(manifest), m['config']: m['config_sha256']}
    for name, key in [('checkpoint', 'checkpoint_sha256'), ('team_color_checkpoint', 'team_color_checkpoint_sha256')]:
        if file_sha256(config[name]) != config[key]:
            raise ValueError('Checkpoint drift')
        inputs[config[name]] = config[key]
    evidence_by_round = {}
    for window in m['windows']:
        sampled_pts(window)
        uid = window['round_uid']
        clip = next(c for c in config['clips'] if uid in c['key'])
        evidence_by_round[uid] = clip['evidence']
        for name, expected in [(window['baseline'], window['baseline_sha256']), (clip['evidence'], clip['evidence_sha256'])]:
            if name not in inputs:
                inputs[name] = file_sha256(name)
            if inputs[name] != expected:
                raise ValueError('Baseline/evidence drift')
        mapping = str(Path(current_run) / window['map_uid'] / uid / 'round-team-mapping.json')
        inputs[mapping] = file_sha256(mapping)
        candidate = read(clip['evidence'])['model_candidate']
        if candidate['model_sha256'] != config['center_model_sha256']:
            raise ValueError('Unexpected center detector')
        inputs[candidate['weights']] = file_sha256(candidate['weights'])
        if inputs[candidate['weights']] != candidate['model_sha256']:
            raise ValueError('Center detector drift')
    for source in config['sources'].values():
        inputs[source['media_path']] = media_sha256(source['media_path'])
        if inputs[source['media_path']] != source['media_sha256']:
            raise ValueError('Media drift')
    launch = dict(schema_version=1, inputs=inputs, sources=sources, gold_opened=False,
                  policy='all_scheduler_windows_all_raw_candidates_native_pts_v1')
    launch_path = output / 'launch-receipt.json'
    if launch_path.exists() and read(launch_path) != launch:
        raise ValueError('Launch inputs/source changed; use fresh output')
    atomic_write(launch_path, launch)
    print(json.dumps({'launch_captured': True, 'windows': len(m['windows']),
                      'frames': sum(len(sampled_pts(w)) for w in m['windows'])}), flush=True)
    import torch
    from .media import frames
    from .trajectory_stage1_video import _load_detector, _detect
    from .trajectory_compact_identity import CompactIdentity
    from .agent_team_color import TeamColor
    from .trajectory_round_team_mapping import mapped_detail
    torch.set_num_threads(4)
    model = CompactIdentity(config['checkpoint'], config['checkpoint_sha256'], 'cuda')
    color = TeamColor(config['team_color_checkpoint'], config['team_color_checkpoint_sha256'], device='cuda')
    detector = None
    completed = []
    for window in m['windows']:
        signature = digest(dict(window=window, launch=launch))
        path = output / (window['window_id'] + '-dense-evidence.json')
        receipt_path = path.with_suffix('.receipt.json')
        if resume_valid(path, receipt_path, signature):
            completed.append(read(receipt_path)); continue
        started = time.time()
        uid = window['round_uid']; source = config['sources'][window['map_uid']]
        mapping = read(Path(current_run) / window['map_uid'] / uid / 'round-team-mapping.json')
        if detector is None:
            detector = _load_detector(read(evidence_by_round[uid])['model_candidate'])
        baseline = read(window['baseline'])
        bf = {round(f['video_ms'], 3): f for f in baseline['frames']}
        selected = sampled_pts(window); wanted = {round(t, 3) for t in selected}
        x,y,w,h = source['registration']['rect']
        rows = []; actual = []
        for t,full in frames(Path(source['media_path']), selected[0], selected[-1]+.002, fps=None):
            if round(t,3) not in wanted:
                continue
            actual.append(t)
            frame = bf[round(t,3)]
            roi = full[y:y+h,x:x+w]
            obs = dict(round_uid=uid, video_ms=t, view_valid=frame.get('view_valid') is True, detections=[])
            if obs['view_valid']:
                for j,d in enumerate(_detect(detector,roi,0)):
                    a,b,c,d2 = d['box']; center = [(a+c)/2,(b+d2)/2]
                    obs['detections'].append(dict(detection_id=f'adaptive:{uid}:{t:.6f}:{j}',center_px=center,
                        center_plot=transform(center,source['registration']),detector_score=d['score']))
                detail = mapped_detail(obs,{},mapping)
                classified,bindings = classify_frame(model,roi,obs,detail,source,config['identity_policy'],color)
                bindings = reject_duplicate_uids([obs],bindings)
            else:
                classified,bindings = {},{}
            rows.append(dict(round_uid=uid,video_ms=t,observation=obs,classifications=classified,bindings=bindings))
        if len(actual)!=len(selected) or any(abs(t-s)>.001 for t,s in zip(actual,selected)):
            raise ValueError('Decoded native PTS mismatch')
        atomic_write(path,rows)
        receipt = dict(window_id=window['window_id'],input_signature=signature,output=str(path.resolve()),
            output_sha256=file_sha256(path),native_pts=actual,frames=len(rows),
            detections=sum(len(r['observation']['detections']) for r in rows),
            bound=sum(bool(b.get('player_uid')) for r in rows for b in r['bindings'].values()),
            elapsed_s=time.time()-started,gold_opened=False)
        atomic_write(receipt_path,receipt); completed.append(receipt)
        atomic_write(output/'progress.json',dict(windows=completed))
        print(json.dumps(receipt),flush=True)
    if any(file_sha256(p)!=sha for p,sha in sources.items()):
        raise ValueError('Source modified during inference')
    atomic_write(output/'summary.json',dict(windows=completed,launch_sha256=file_sha256(launch_path),
        frames=sum(r['frames'] for r in completed),detections=sum(r['detections'] for r in completed),gold_opened=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--current-run',required=True)
    args=parser.parse_args(); run(args.manifest,args.output,current_run=args.current_run)


if __name__=='__main__':
    main()
