"""Source-only, full-round contact sheets. Does not read detector predictions."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .media import frames
from .store import ROOT, asset_path, atomic_json

SAMPLE = {'270-m1': [1, 10, 19, 28], '274-m1': [1, 8, 14, 21], '274-m2': [1, 8, 16, 23]}


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'selection': SAMPLE, 'predictions_hidden': True, 'sample_rate_hz': 1,
                'scope': 'entire_configured_live_segments', 'sheets': []}
    for mid, numbers in SAMPLE.items():
        config = json.loads((ROOT/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        x, y, w, h = config['minimap']['rect']
        for n in numbers:
            rnd = next(r for r in config['rounds'] if r['round_num'] == n)
            tiles, timestamps = [], []
            for seg in rnd['segments']:
                if seg['kind'] != 'live':
                    continue
                for pts, frame in frames(asset_path(config['video']['asset_id']), seg['video_start_ms'], seg['video_end_ms'], 1):
                    tile = np.full((228, 208, 3), 235, np.uint8)
                    tile[20:] = cv2.resize(frame[y:y+h, x:x+w], (208, 208))
                    cv2.putText(tile, f'{len(timestamps):03d} PTS {pts/1000:.2f}', (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .36, (0, 0, 0), 1)
                    tiles.append(tile); timestamps.append(pts)
            for start in range(0, len(tiles), 60):
                part = tiles[start:start+60]
                sheet = np.full((228*((len(part)+5)//6), 208*6, 3), 235, np.uint8)
                for i, tile in enumerate(part):
                    a, b = divmod(i, 6); sheet[a*228:(a+1)*228, b*208:(b+1)*208] = tile
                path = output/f'{mid}-r{n:03d}-p{start//60}.jpg'
                cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
                manifest['sheets'].append({'map_id': mid, 'round_num': n, 'path': str(path),
                    'asset_id': config['video']['asset_id'], 'crop': [x, y, w, h],
                    'start_index': start, 'source_pts': timestamps[start:start+60]})
            print(json.dumps({'map': mid, 'round': n, 'source_frames': len(tiles)}), flush=True)
    atomic_json(output/'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)
