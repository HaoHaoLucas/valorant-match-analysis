"""Source contact sheets for locating independent in-game range readouts.

This is evidence triage, not a range detector or a source of lifecycle labels.
Only the first development match may supply physical calibration references.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .alignment import segments_from
from .media import frames
from .replay import load_replay
from .storage import cache_root
from .store import ROOT, asset_path, atomic_json, digest, load
from .utility_temporal import inverse_time


def run(root=ROOT):
    mid = '270-m1'
    directory = cache_root(root).parent / 'qa/omen-range'
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads((root / 'configs' / f'{mid}.json').read_text(encoding='utf-8'))
    video = asset_path(config['video']['asset_id'], root)
    _, replay = load_replay(mid)
    index = directory / 'cast-index.json'
    rows = []
    for rnd in replay['rounds']:
        data, _ = load(mid, rnd['roundNum'], root)
        alignment = segments_from(data['alignment'])
        for i, event in enumerate(rnd['events']):
            if event['type'] != 'ability' or event.get('ability') != 'dark-cover':
                continue
            action = event['t'] - rnd['freezetimeEndT']
            rows.append({'round': rnd['roundNum'], 'cast_id': f"{mid}-r{rnd['roundNum']}-e{i}",
                         'player_id': str(event['actorId']), 'action_ms': action,
                         'video_ms': inverse_time(alignment, action), 'alignment_version': digest(data['alignment'])})
    atomic_json(index, rows)
    result = []
    for i, row in enumerate(rows):
        meta = directory / f'frame-{i:03d}.json'
        thumbnail = directory / f'frame-{i:03d}.jpg'
        st = video.stat()
        key = digest([row, st.st_size, st.st_mtime_ns, 'native-precast-triage-1'])
        if meta.exists() and thumbnail.exists():
            previous = json.loads(meta.read_text(encoding='utf-8'))
            if previous.get('fingerprint') == key:
                result.append(previous)
                continue
        record = {'index': i, **row, 'fingerprint': key, 'status': 'unmapped', 'native_pts_ms': None}
        if row['video_ms'] is not None:
            nominal = max(0, row['video_ms'] - 500)
            decoded = next(frames(video, nominal, nominal + 100, None), None)
            if decoded:
                pts, frame = decoded
                im = cv2.resize(frame, (480, 270))
                cv2.putText(im, f"{i} R{row['round']} P{row['player_id']} {pts:.1f}", (4, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 255), 1)
                cv2.imwrite(str(thumbnail), im)
                record.update(status='source_frame_for_review', native_pts_ms=pts)
        atomic_json(meta, record); result.append(record)
        if (i+1) % 25 == 0:
            print(json.dumps({'review_frames': i+1, 'total': len(rows)}), flush=True)
    for start in range(0, len(rows), 24):
        canvas = np.zeros((1620, 1920, 3), np.uint8)
        for j, row in enumerate(result[start:start+24]):
            if row['native_pts_ms'] is not None:
                im = cv2.imread(str(directory / f"frame-{row['index']:03d}.jpg"))
                canvas[j//4*270:(j//4+1)*270, j%4*480:(j%4+1)*480] = im
        cv2.imwrite(str(directory / f'sheet-{start:03d}.jpg'), canvas)
    atomic_json(directory / 'review-index.json', {'source_asset_id': config['video']['asset_id'],
        'rows': result, 'note': 'Native PTS frames for manual range-readout search. No values inferred from thumbnails.'})
    return {'cues': len(rows), 'frames': sum(r['native_pts_ms'] is not None for r in result), 'directory': str(directory)}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run()))
