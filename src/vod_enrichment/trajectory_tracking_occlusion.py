"""Controlled masking diagnostic against exposed clean model estimates, never GT."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .trajectory_point_tracking import PointQuery, TapNextPPAdapter, file_sha256


def run(args):
    import torch
    root, out = Path(args.canary_dir), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    clean_report = json.loads((root/'report.json').read_text())
    clean = json.loads((root/'candidates.json').read_text())
    bundle = json.loads(Path(args.predictions).read_text(encoding='utf-8'))[clean['bundle_key']]
    obs = next(o for o in bundle['observations'] if o['obs_id'] == clean['anchor_observation_id'])
    queries = [PointQuery(d['detection_id'], tuple(d['center_px'])) for d in obs['detections']]
    xy = np.asarray([r['xy'] for r in clean['forward']])
    # Pick the moving point with the largest clean-model displacement; exposure is explicit.
    target = int(np.argmax(np.linalg.norm(xy[-1]-xy[0], axis=1)))
    count = len(xy)
    begin, end = count//3, 2*count//3
    import av
    native_pts = clean_report.get('native_pts_ms')
    if native_pts is None or len(native_pts) != count:
        raise ValueError('Controlled mask requires clean native PyAV frames/PTS; rerun the canary')
    x, y, w, h = map(int, clean['roi_px'])
    frames, masks, collateral = [], [], []
    with av.open(clean_report['media_path']) as container:
        stream = container.streams.video[0]
        container.seek(int(native_pts[0]/1000/stream.time_base), stream=stream, backward=True)
        for decoded in container.decode(stream):
            pts = float(decoded.pts*stream.time_base)*1000
            if pts < native_pts[0]-.001:
                continue
            if pts > native_pts[-1]+.001:
                break
            if len(frames) >= count or pts != native_pts[len(frames)]:
                raise RuntimeError('Mask and clean native PTS differ')
            frames.append(decoded.to_ndarray(format='bgr24')[y:y+h, x:x+w].copy())
    if len(frames) != count:
        raise RuntimeError('Cannot decode controlled clip')
    for i, crop in enumerate(frames):
        geometry = None
        covered = []
        if begin <= i < end:
            cx, cy = np.rint(xy[i, target]).astype(int)
            radius = args.mask_size//2
            left, top = max(0,cx-radius), max(0,cy-radius)
            right, bottom = min(w,cx+radius+1), min(h,cy+radius+1)
            crop[top:bottom, left:right] = 127
            geometry = [int(left),int(top),int(right-left),int(bottom-top)]
            covered = [j for j, p in enumerate(xy[i]) if j != target and left <= p[0] < right and top <= p[1] < bottom]
        masks.append(geometry)
        collateral.append(covered)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = TapNextPPAdapter(clean_report['model']['checkpoint'], source_root=args.source_root,
        expected_sha256=clean_report['model']['checkpoint_sha256'])
    loaded = time.perf_counter()
    records = []
    for i, frame in enumerate(frames):
        r = model.start(frame, queries) if i == 0 else model.step(frame, frame_index=i)
        records.append(r.to_dict())
        records[-1].update(video_ms=native_pts[i], query_source='machine_candidate', development_only=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-loaded
    masked_xy = np.asarray([r['xy'] for r in records])[:,target]
    differences = np.linalg.norm(masked_xy-xy[:,target],axis=1)
    visible = np.asarray([r['visible'][target] for r in records])
    sections = {'before_mask':slice(0,begin),'mask_active':slice(begin,end),'after_mask':slice(end,count)}
    diagnostics = {name:{'difference_from_clean_estimate_px_mean':float(differences[s].mean()),
        'difference_from_clean_estimate_px_max':float(differences[s].max()),
        'visibility_rate':float(visible[s].mean())} for name,s in sections.items()}
    for label, i in [('before',begin-1),('masked', (begin+end)//2),('after',end),('last',count-1)]:
        overlay = frames[i].copy()
        cv2.circle(overlay,tuple(np.rint(xy[i,target]).astype(int)),7,(255,255,0),1)
        cv2.circle(overlay,tuple(np.rint(masked_xy[i]).astype(int)),4,(0,255,0) if visible[i] else (0,0,255),1)
        cv2.putText(overlay,'synthetic mask / clean estimate exposed',(3,15),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
        cv2.imwrite(str(out/f'{label}-overlay.png'),overlay)
    report = {'schema_version':'trajectory-controlled-mask-development-1',
        'development_only':True,'accuracy_accepted':False,'real_occlusion_ground_truth':False,
        'reference':'exposed clean TAPNext++ estimates, not human truth',
        'query_source':'machine_candidate','selection':'largest clean-model displacement',
        'target_query_index':target,'query_id':queries[target].query_id,
        'clean_candidates_sha256':file_sha256(root/'candidates.json'),
        'mask_frame_range_inclusive_exclusive':[begin,end], 'mask_rgb':[127,127,127],
        'mask_size_px':args.mask_size,'mask_geometry_per_frame':masks,
        'native_pts_ms':native_pts,'frame_decoder':'PyAV bgr24',
        'other_clean_estimates_inside_mask_per_frame':collateral,
        'masked_frames_with_other_clean_estimates':sum(bool(c) for c in collateral),
        'position_accuracy':None,'identity_switch_rate':None,'ground_truth_available':False,
        'native_frame_count':count,'diagnostics':diagnostics,
        'load_seconds':loaded-started,'inference_seconds':elapsed,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'caveat':'Mask centres use clean predictions and may hide adjacent icons; this tests controlled perturbation only.'}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'masked-estimates.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canary-dir',required=True)
    p.add_argument('--predictions',required=True)
    p.add_argument('--source-root',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--mask-size',type=int,default=29)
    args=p.parse_args()
    if args.mask_size<3 or args.mask_size>99:
        p.error('--mask-size must be between 3 and 99')
    run(args)
