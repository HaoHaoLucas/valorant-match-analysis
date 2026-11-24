"""Full-media visual quality search. Unbound proposals never become human anchors."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time

import numpy as np

from .media_digest import media_sha256


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sampled_crops(media, rect, *, fps=1, start_ms=0, end_ms=None):
    """Decode actual media; select native frames and retain their source PTS.

    ffmpeg decodes sequentially, converts only selected minimap crops to BGR.
    showinfo is before crop so timestamps are native selected frame timestamps.
    """
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError('fps must be positive')
    x, y, w, h = map(int, rect)
    if min(w, h) <= 0 or min(x, y) < 0:
        raise ValueError('Invalid native pixel rectangle')
    exe = os.environ.get('TRAJECTORY_FFMPEG') or shutil.which('ffmpeg')
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, '-hide_banner', '-nostdin', '-threads', '4']
    accelerator = os.environ.get('TRAJECTORY_HWACCEL')
    if accelerator:
        if accelerator != 'cuda':
            raise ValueError('Only explicit cuda hardware decode is supported')
        cmd += ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
    if start_ms:
        cmd += ['-ss', str(start_ms / 1000)]
    cmd += ['-i', str(media)]
    if end_ms is not None:
        cmd += ['-t', str((end_ms-start_ms)/1000)]
    filt = f"select='isnan(prev_selected_t)+gte(t*{fps},floor(prev_selected_t*{fps})+1)',showinfo,crop={w}:{h}:{x}:{y}:exact=1"
    if accelerator:
        filt = filt.replace(',showinfo', ',hwdownload,format=nv12,showinfo')
    cmd += ['-an', '-sn', '-vf', filt, '-fps_mode', 'vfr', '-pix_fmt', 'bgr24', '-f', 'rawvideo', 'pipe:1']
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    timestamps = queue.Queue()
    errors = []
    def drain():
        for line in iter(process.stderr.readline, b''):
            text = line.decode('utf-8', errors='replace')
            match = re.search(r'\bn:\s*\d+.*?pts_time:([\d.e+\-]+)', text)
            if match:
                timestamps.put(float(match.group(1))*1000 + start_ms)
            errors.append(text)
            if len(errors) > 30:
                del errors[0]
        timestamps.put(None)
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        while True:
            data = bytearray()
            required = w*h*3
            while len(data) < required:
                part = process.stdout.read(required-len(data))
                if not part:
                    break
                data.extend(part)
            if not data:
                break
            if len(data) != required:
                raise RuntimeError('Truncated decoded BGR frame')
            pts = timestamps.get(timeout=60)
            if pts is None:
                raise RuntimeError('Missing native PTS')
            yield pts, np.frombuffer(data, np.uint8).reshape(h, w, 3)
        if process.wait() != 0:
            raise RuntimeError('ffmpeg failed: '+''.join(errors))
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        reader.join(timeout=5)


def visual_candidates(crop):
    """Cheap colour-component proposals, explicitly not a player detector.

    Red/cyan broadcast icon regions can include abilities and other clutter;
    no count, roster or identity is inferred from component counts.
    """
    import cv2
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = (((hue < 15) | (hue > 165) | ((hue > 70) & (hue < 110))) &
            (sat > 100) & (val > 90)).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (7 <= w <= 35 and 7 <= h <= 35 and 25 <= area <= 700 and .5 <= w/h <= 2):
            continue
        cx, cy = centers[i]
        x1, y1 = max(0, int(cx)-15), max(0, int(cy)-15)
        x2, y2 = min(crop.shape[1], int(cx)+16), min(crop.shape[0], int(cy)+16)
        icon = crop[y1:y2, x1:x2]
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        score = math.log1p(sharp)*contrast/64
        out.append(dict(center_crop_px=[float(cx), float(cy)],
                        bounds=[x1, y1, x2, y2], quality=dict(sharpness=sharp,
                        contrast=contrast, isolation=None, score=score)))
    return out


def scan_identity_anchors(source, output_dir, *, coarse_fps=1, dense_fps=5,
                          per_uid=5, start_ms=None, end_ms=None, max_candidates=300,
                          dense_windows=12):
    """Write immutable scan ledger/crops and unbound human confirmation proposals."""
    import cv2
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    (output/'crops').mkdir()
    (output/'frames').mkdir()
    media = Path(source['media_path']).resolve()
    rect = source['registration']['rect']
    matrix = np.asarray(source['registration']['homography'], dtype=float)
    media_hash = media_sha256(media)
    if source.get('media_sha256') and source['media_sha256'] != media_hash:
        raise ValueError('Media hash mismatch')
    started = time.monotonic()
    best, frame_scores, counts = [], [], {'coarse': 0, 'dense': 0}
    ledger = (output/'scan-ledger.jsonl').open('x', encoding='utf-8')
    def process(pts, crop, phase):
        counts[phase] += 1
        proposals = visual_candidates(crop)
        ledger.write(json.dumps(dict(video_ms=pts, phase=phase,
                        component_proposals=len(proposals)))+'\n')
        if counts[phase] % 100 == 0:
            ledger.flush()
            print(json.dumps(dict(phase=phase, samples=counts[phase], video_ms=pts,
                  candidate_count=len(best), elapsed_s=time.monotonic()-started)), flush=True)
        if not proposals:
            return
        frame_scores.append((max(p['quality']['score'] for p in proposals), pts)) if phase == 'coarse' else None
        for p in proposals:
            # Spatial/temporal thinning keeps separate moments and image regions.
            center = p['center_crop_px']
            near = [j for j, q in enumerate(best) if abs(q['video_ms']-pts)<2000 and
                    math.dist(q['center_crop_px'], center)<25]
            if near and best[near[0]]['quality']['score'] >= p['quality']['score']:
                continue
            if near:
                best.pop(near[0])
            if len(best) >= max_candidates and p['quality']['score'] <= min(q['quality']['score'] for q in best):
                continue
            cid = hashlib.sha256(f'{media_hash}:{pts}:{center}'.encode()).hexdigest()[:24]
            frame_file = output/'frames'/f'{pts:.3f}.png'
            cv2.imwrite(str(frame_file), crop)
            x1, y1, x2, y2 = p.pop('bounds')
            crop_file = output/'crops'/f'{cid}.png'
            cv2.imwrite(str(crop_file), crop[y1:y2, x1:x2])
            v = matrix @ [center[0]+rect[0], center[1]+rect[1], 1]
            xy = (v[:2]/v[2]).tolist()
            if not np.isfinite(xy).all() or not all(0 <= a <= 100 for a in xy):
                continue
            round_uid = next((k for k, r in source.get('rounds', {}).items()
                if r.get('video_start_ms', float('inf')) <= pts < r.get('video_end_ms', -1)), None)
            best.append(dict(**p, candidate_id=cid, video_ms=pts, round_uid=round_uid,
                 position=xy, crop_path=str(crop_file), crop_sha256=sha256(crop_file),
                 frame_path=str(frame_file), frame_coordinate_space='native_minimap_crop',
                 player_uid=None, suggested_player_uid=None,
                 identity_source='unbound_machine_candidate', verified=False,
                 candidate_method='color_component_quality_only', phase=phase,
                 view_valid=None, training_allowed=False))
            best.sort(key=lambda q: -q['quality']['score'])
            del best[max_candidates:]
    try:
        for pts, crop in sampled_crops(media, rect, fps=coarse_fps,
                start_ms=start_ms or 0, end_ms=end_ms):
            process(pts, crop, 'coarse')
        chosen = []
        for _, pts in sorted(frame_scores, reverse=True):
            if all(abs(pts-q)>5000 for q in chosen):
                chosen.append(pts)
            if len(chosen) >= dense_windows:
                break
        for pts in sorted(chosen):
            lo = max(start_ms or 0, pts-1000)
            hi = min(end_ms if end_ms is not None else float('inf'), pts+1000)
            for t, crop in sampled_crops(media, rect, fps=dense_fps, start_ms=lo, end_ms=hi):
                process(t, crop, 'dense')
    finally:
        ledger.close()
    roster = source.get('roster', [])
    uids = [p['player_uid'] if isinstance(p, dict) else p for p in roster]
    result = dict(schema_version='identity-anchor-set-1', version='trajectory-anchor-candidates-1',
        map_uid=source.get('map_uid', source.get('map_id')), source_uid=source.get('source_uid'),
        media_path=str(media), media_sha256=media_hash, roster=roster,
        rounds=source.get('rounds', {}), scan=dict(scope='full_video' if start_ms is None and end_ms is None else 'interval',
        start_ms=start_ms or 0, end_ms=end_ms, coarse_fps=coarse_fps, dense_fps=dense_fps,
        decoded_samples=counts, dense_window_centers_ms=chosen, elapsed_s=time.monotonic()-started),
        candidates=best, by_player={u: [] for u in uids},
        unbound_candidate_ids=[p['candidate_id'] for p in best], requested_per_uid=per_uid,
        status='awaiting_human_identity_and_view_confirmation',
        limitations=['Colour components include clutter; quality is not identity confidence',
          'No per-UID top five without confirmed identity evidence',
          'Full-video decoding does not establish full-map layout validity'],
        code_sha256=sha256(__file__))
    (output/'anchor-set.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def gate_anchor_layout(raw_path, source, output_dir, *, map_name='split', confirmed_intervals=(), limit=300):
    """Partition saved quality frames by static layout AND confirmed map time.

    Nonmatching maps are retained in a separate audit partition. Matching map
    geometry outside confirmed time is a proposal needing human confirmation.
    """
    import cv2
    from .smoke_layout import template, check
    cv2.setNumThreads(2)
    raw_path = Path(raw_path).resolve()
    raw = json.loads(raw_path.read_text(encoding='utf-8-sig'))
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    (output/'crops').mkdir()
    reference = template(map_name, source['registration'])
    matrix = np.asarray(source['registration']['homography'])
    rect = source['registration']['rect']
    partitions = {'confirmed_map':[], 'template_match_map_time_unconfirmed':[], 'unknown_map':[]}
    frames = []
    for path in sorted((raw_path.parent/'frames').glob('*.png')):
        pts = float(path.stem)
        crop = cv2.imread(str(path))
        layout = check(crop, reference)
        interval = next((r for r in confirmed_intervals if r['start_ms'] <= pts < r['end_ms']), None)
        key = ('confirmed_map' if interval else 'template_match_map_time_unconfirmed') if layout['coordinate_transform_valid'] else 'unknown_map'
        frames.append(dict(video_ms=pts, frame_path=str(path), frame_sha256=sha256(path),
                           partition=key, layout_check=layout, confirmed_interval=interval))
        if len(frames)%100==0:
            print(json.dumps(dict(layout_frames=len(frames), last_video_ms=pts)), flush=True)
        for proposal in visual_candidates(crop):
            center = proposal['center_crop_px']
            xy = matrix @ [center[0]+rect[0], center[1]+rect[1], 1]
            xy = (xy[:2]/xy[2]).tolist()
            if not np.isfinite(xy).all() or not all(0 <= a <= 100 for a in xy):
                continue
            cid = hashlib.sha256(f"{raw['media_sha256']}:{pts}:{center}".encode()).hexdigest()[:24]
            x1,y1,x2,y2 = proposal.pop('bounds')
            crop_path = output/'crops'/f'{cid}.png'
            cv2.imwrite(str(crop_path), crop[y1:y2,x1:x2])
            partitions[key].append(dict(**proposal, candidate_id=cid, video_ms=pts,
                round_uid=interval.get('round_uid') if interval else None,
                position=xy if layout['coordinate_transform_valid'] else None,
                crop_path=str(crop_path), crop_sha256=sha256(crop_path),
                frame_path=str(path), frame_sha256=frames[-1]['frame_sha256'],
                frame_coordinate_space='native_minimap_crop', crop_domain='minimap_avatar',
                player_uid=None, suggested_player_uid=None, verified=False, training_allowed=False,
                identity_source='unbound_machine_candidate', candidate_method='color_component_quality_only',
                view_valid=bool(layout['coordinate_transform_valid']), map_time_confirmed=interval is not None,
                layout_check=layout, map_partition=key))
    selected = {}
    for key, candidates in partitions.items():
        keep=[]
        for c in sorted(candidates, key=lambda q:-q['quality']['score']):
            if any(abs(c['video_ms']-q['video_ms'])<2000 and math.dist(c['center_crop_px'],q['center_crop_px'])<25 for q in keep):
                continue
            keep.append(c)
            if len(keep)>=limit:
                break
        selected[key]=keep
    proposals=[]
    for frame in sorted((f for f in frames if f['partition']=='template_match_map_time_unconfirmed'), key=lambda f:f['video_ms']):
        pts=frame['video_ms']
        if not proposals or pts-proposals[-1]['end_ms']>1100:
            proposals.append(dict(proposal_id=f'map-time-{len(proposals):04d}', map_name=map_name,
                start_ms=pts, end_ms=pts, support_video_ms=[pts], verified=False,
                label_source='machine_layout_proposal', coverage='sample_points_only',
                between_sample_validity='unknown', requires_human_confirmation=True))
        else:
            proposals[-1]['end_ms']=pts
            proposals[-1]['support_video_ms'].append(pts)
    ledger=[json.loads(line) for line in (raw_path.parent/'scan-ledger.jsonl').read_text(encoding='utf-8').splitlines() if line]
    coarse_pts=[r['video_ms'] for r in ledger if r['phase']=='coarse']
    result = dict(raw, scan=dict(raw['scan'], completed=True,
        coarse_observed_min_ms=min(coarse_pts) if coarse_pts else None,
        coarse_observed_max_ms=max(coarse_pts) if coarse_pts else None,
        ledger_sha256=sha256(raw_path.parent/'scan-ledger.jsonl')),
        candidates=selected['confirmed_map'],
        unbound_candidate_ids=[c['candidate_id'] for c in selected['confirmed_map']],
        partitions=selected, layout_audit=dict(frame_count=len(frames),
            partition_frame_counts={k:sum(f['partition']==k for f in frames) for k in selected},
            confirmed_intervals=list(confirmed_intervals), raw_anchor_set_sha256=sha256(raw_path)),
        map_interval_proposals=proposals,
        status='layout_gated_identity_confirmation_pending', postprocess_code_sha256=sha256(__file__))
    (output/'anchor-set.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (output/'layout-audit.json').write_text(json.dumps(frames, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--map', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--start-ms', type=float)
    p.add_argument('--end-ms', type=float)
    a = p.parse_args()
    config = json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    source = dict(config['sources'][a.map], map_uid=a.map)
    scan_identity_anchors(source, a.output, start_ms=a.start_ms, end_ms=a.end_ms)
