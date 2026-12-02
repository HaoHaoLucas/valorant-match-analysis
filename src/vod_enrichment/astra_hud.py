"""Detect visible Astra Nebula icon availability transitions in Americas 2026 footage."""
from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path

import cv2
import numpy as np

from . import media
from .hud_candidates import CONFIG, HudReader
from .hud_resources import ResourceStability
from .store import atomic_json
from .valoscribe_backend import DEFAULT_CACHE, lock_data


def icon_reading(card, side):
    # The three icons run left-to-right on BOTH cards. The marks below are stars.
    start = 79 if side == 'left' else 157
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    peaks = []
    for x in (start, start + 42, start + 84):
        patch = gray[52:66, x-6:x+7]
        peaks.append(round(float(np.percentile(patch, 80)), 1))
    x = start + 84
    background = float(np.median(gray[52:66, x+10:x+16]))
    peak = peaks[-1]
    state = None
    if max(peaks[:2]) >= 95 and peak - background >= 40:
        if peak >= 211:
            state = 'bright'
        elif peak <= 192:
            state = 'dim'
    return dict(state=state, icon_p80=peak, neighbors_p80=peaks[:2],
                background=round(background, 1))


def scene_signature(frame):
    scene = cv2.resize(frame[180:900, 480:1440], (96, 72), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([scene], [0, 1, 2], None, [8, 8, 8], [0, 256]*3)
    return cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)


def local_icon_drop(before, after):
    """Require selective dimming under both additive and multiplicative changes."""
    controls = np.asarray(before['neighbors_p80'])
    current = np.asarray(after['neighbors_p80'])
    drop = before['icon_p80'] - after['icon_p80']
    excess_drop = drop - max(0., float(np.median(controls - current)))
    # Compare only visible controls; an already dark neighbor gives an unstable ratio.
    visible = controls >= 95
    if not visible.any():
        return False
    neighbor_ratio = np.median(current[visible] / controls[visible])
    target_ratio = after['icon_p80'] / before['icon_p80']
    return excess_drop >= 25 and min(1., neighbor_ratio) - target_ratio >= .10


def read_cards(reader, frame):
    found = {}
    for slot in reader.read(frame)['slots']:
        if slot['agent']['value'] != 'astra':
            continue
        i = slot['screen_slot']
        x, y, w, h = slot['card_rect_px']
        card = frame[y:y+h, x:x+w]
        reading = dict(state=None, reason=slot['card_status'])
        if slot['card_status'] == 'active_bar_candidate':
            reading = icon_reading(card, slot['screen_side'])
            reading['reason'] = 'icon' if reading['state'] else 'icon_unreadable'
        found[i] = (reading, card.copy())
    return found


def run(video, dependency, output, start, end, fps=2):
    if not (0 <= start < end and math.isfinite(end) and 2 <= fps <= 60):
        raise ValueError('Expected a finite increasing interval and 2 <= fps <= 60')
    info = media.probe(video)
    if info['width'] * 9 != info['height'] * 16 or info['height'] < 1080:
        raise ValueError('Requires a 16:9 broadcast at 1080p or higher')
    if end * 1000 > info['duration_ms'] + 1:
        raise ValueError('Interval extends beyond media')
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / 'frames'
    evidence.mkdir()
    reader = HudReader(dependency, CONFIG)
    tracker = ResourceStability(['nebula'], max_gap_ms=1000/fps+50)
    history = deque(maxlen=4)
    previous_scene = None
    events, observations = [], []
    for pts, raw in media.frames(video, start*1000, end*1000, fps, decode_threads=4):
        pts = round(pts, 3)
        frame = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_AREA)
        signature = scene_signature(frame)
        cut = previous_scene is not None and cv2.compareHist(
            previous_scene, signature, cv2.HISTCMP_BHATTACHARYYA) > .69
        previous_scene = signature
        cards = read_cards(reader, frame)
        history.append((pts, cards))
        observations.append(dict(video_ms=pts, scene_cut=cut,
                                 slots={i: value for i, (value, _) in cards.items()}))
        for slot in range(10):
            reading = cards[slot][0] if slot in cards else {}
            result = tracker.observe((slot, 'nebula'), pts, None if cut else reading.get('state'), 'active', cut=cut)
            change = (result or {}).get('change')
            if not change or (change['before'], change['after']) != ('bright', 'dim'):
                continue
            lo, hi = change['time_interval_ms']
            samples = {t: found[slot] for t, found in history if slot in found}
            if lo not in samples or hi not in samples:
                continue
            before, after = samples[lo][0], samples[hi][0]
            if not local_icon_drop(before, after):
                continue
            paths = []
            for t in (lo, hi, pts):
                path = evidence / f'{t:.3f}-slot{slot}.png'
                if not cv2.imwrite(str(path), samples[t][1]):
                    raise OSError(f'Cannot write {path}')
                paths.append(dict(video_ms=t, card_path=path.relative_to(output).as_posix()))
            events.append(dict(type='availability_drop_candidate', source='video_hud', agent='astra',
                               ability_id='nebula', screen_slot=slot, screen_side='left' if slot<5 else 'right',
                               before='bright', after='dim', video_interval_ms=[lo, hi],
                               player_uid=None, cast_count=None, evidence_frames=paths))
        if len(observations) % 240 == 0:
            print(f'{pts/1000:.1f}s: {len(events)} candidates', flush=True)
    if not observations:
        raise ValueError('No video frames in interval')
    atomic_json(output/'observations.json', dict(missing_slot_state='unknown', cut_state='unknown', frames=observations))
    atomic_json(output/'candidates.json', dict(schema='astra-hud-v1', source='video_hud', video=video.name,
                size_bytes=video.stat().st_size, interval_s=[start,end], sample_fps=fps,
                normalized_size=[1920,1080], sampled_frames=len(observations), events=events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path, help='New evidence directory')
    parser.add_argument('--start', type=float, required=True, help='Inclusive source PTS in seconds')
    parser.add_argument('--end', type=float, required=True, help='Exclusive source PTS in seconds')
    parser.add_argument('--fps', type=float, default=2)
    parser.add_argument('--dependency', type=Path, default=DEFAULT_CACHE / lock_data()['commit'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.video, args.dependency, args.output, args.start, args.end, args.fps)


if __name__ == '__main__':
    main()
