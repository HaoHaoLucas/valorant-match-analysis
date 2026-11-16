"""Small exact-renderer truth fixture, not a natural-video accuracy benchmark.

Truth is generated before masking and is never inferred from tracker estimates.
The bundle supplies 5 Hz visible samples; PNGs and references cover native 60 Hz.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .store import atomic_json
from .trajectory_reconstruction_solver import reconstruct_bundle
from .trajectory_reconstruction_schema import validate_complete_reconstruction
from .trajectory_reconstruction_evaluate import evaluate_reconstruction


def generate(output, *, frames=121, fps=60, size=256):
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new synthetic output directory')
    if frames < 3 or fps <= 0 or size < 64:
        raise ValueError('Invalid synthetic geometry')
    (output / 'frames').mkdir(parents=True)
    roster = [{'player_uid': f'synthetic-p{i}'} for i in range(10)]
    source = {'mode': 'video_only', 'asset_id': 'synthetic-renderer', 'map_uid': 'synthetic',
              'roster': roster, 'rounds': {'synthetic-r1': {'video_start_ms': 0,
              'video_end_ms': frames * 1000 / fps}}, 'observations': [], 'states': []}
    yy, xx = np.mgrid[:size, :size]
    references, timeline = [], []
    colors = [(40 + i * 19, 220 - i * 14, 70 + i * 13) for i in range(10)]
    for index in range(frames):
        t = index / (frames - 1)
        pts = index * 1000 / fps
        timeline.append(pts)
        positions = [[20 + 60*t, 50 + 12*math.sin(2*math.pi*t)],
                     [80 - 60*t, 50 - 12*math.sin(2*math.pi*t)]]
        positions += [[12 + (i % 4)*24 + 3*math.sin(2*math.pi*t + i),
                       15 + (i//4)*65 + 3*math.cos(2*math.pi*t+i)] for i in range(8)]
        pixels = np.zeros((size, size, 3), dtype=np.uint8) + 24
        for i, pos in enumerate(positions):
            cx, cy = [v / 100 * (size - 1) for v in pos]
            pixels[(xx-cx)**2+(yy-cy)**2 <= 5**2] = colors[i]
        # Fixed opaque rectangle: true positions remain known under its pixels.
        mask_active = .35 <= t <= .65
        if mask_active:
            pixels[int(.36*size):int(.64*size), int(.34*size):int(.66*size)] = 95
        Image.fromarray(pixels).save(output / 'frames' / f'{index:05d}.png')
        players, detections = [], []
        for i, pos in enumerate(positions):
            uid = roster[i]['player_uid']
            visible = not (mask_active and 34 <= pos[0] <= 66 and 36 <= pos[1] <= 64)
            references.append({'round_uid': 'synthetic-r1', 'video_ms': pts,
                'player_uid': uid, 'position': pos, 'visible': visible,
                'truth_source': 'external', 'reference_kind': 'synthetic_renderer_exact',
                'life_state': 'alive', 'independent_natural_video_reference': False})
            did = f'synthetic:{index}:{i}'
            players.append({'player_uid': uid, 'life_state': 'alive', 'life_segment_id': 'life1',
                'position': pos if visible else None,
                'identity_status': 'assigned', 'obs_status': 'observed' if visible else 'unknown',
                'detection_ids': [did] if visible else []})
            if visible:
                detections.append({'detection_id': did, 'center_plot': pos,
                    'provenance': {'source': 'synthetic_renderer_exact'}})
        if index % 12 == 0 or index == frames - 1:
            source['states'].append({'round_uid': 'synthetic-r1', 'video_ms': pts,
                                    'view_valid': True, 'players': players})
            source['observations'].append({'round_uid': 'synthetic-r1', 'video_ms': pts,
                                          'view_valid': True, 'detections': detections})
    atomic_json(output / 'source-visible-5hz.json', source)
    atomic_json(output / 'truth-native-60hz.json', references)
    sidecar = validate_complete_reconstruction(reconstruct_bundle(source, timeline_pts_ms=timeline))
    atomic_json(output / 'baseline-reconstruction.json', sidecar)
    score = evaluate_reconstruction(sidecar, references)
    score.update(reference_kind='synthetic_renderer_exact',
                 scope='Exact synthetic renderer truth; interpolation baseline only; no natural-video accuracy claim',
                 training_performed=False, tracker_inference_performed=False)
    atomic_json(output / 'baseline-evaluation.json', score)
    atomic_json(output / 'manifest.json', {'version': 'trajectory-synthetic-renderer-1',
        'frames': frames, 'fps': fps, 'size': size, 'truth_before_mask': True,
        'native_timeline_ms': timeline, 'mask': {'interval_fraction': [.35, .65],
        'rectangle_percent': [34, 36, 66, 64]}, 'accuracy_accepted': False,
        'scope': 'Known analytical ten-player trajectories with crossing and opaque rectangle'})
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = generate(args.output)
    print(result['position'])


if __name__ == '__main__':
    main()
