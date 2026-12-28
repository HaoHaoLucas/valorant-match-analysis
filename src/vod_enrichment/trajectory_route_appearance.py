"""Round-local minimap portrait search using native pixels and named observations."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from .alignment import nonlive_frame as nonlive_frame, valid_minimap_frame as valid
from .trajectory_reconstruction_review import _inverse
from .trajectory_replay_pixels import active as replay_pixels


def named_root(state):
    return (state.get('position') is not None and state.get('life_state') != 'dead'
            and state.get('identity_status') == 'assigned'
            and state.get('position_source') == 'observed' and bool(state.get('observation_ids')))


def project(matrix, point):
    x, y = point
    a, b, c = (row[0] * x + row[1] * y + row[2] for row in matrix)
    if abs(c) < 1e-10:
        raise ValueError('Point at infinity in minimap registration')
    return a / c, b / c


def _crops_at(path, rect, timestamps):
    """Decode only requested PTS to BGR. Match to within one microsecond."""
    if not timestamps:
        return
    if (pixels := replay_pixels(path)) is not None:
        yield from pixels.crops(rect, timestamps)
        return
    import av

    start, end = min(timestamps), max(timestamps)
    wanted = {round(t, 3): t for t in timestamps}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        container.seek(max(0, int(start / (1000 * stream.time_base))), stream=stream, backward=True)
        for decoded in container.decode(stream):
            if decoded.pts is None:
                continue
            pts = float(decoded.pts * stream.time_base) * 1000
            if pts > end + .001:
                break
            time = wanted.pop(round(pts, 3), None)
            if time is not None:
                full = decoded.to_ndarray(format='bgr24')
                if rect is None:
                    yield time, full
                    continue
                x, y, w, h = rect
                if x < 0 or y < 0 or x + w > full.shape[1] or y + h > full.shape[0]:
                    raise ValueError('Registered minimap exceeds native video bounds')
                yield time, np.ascontiguousarray(full[y:y+h, x:x+w])
    if wanted:
        raise ValueError(f'{len(wanted)} requested native PTS missing from source video')


def seed_centers(frames, registration, diameter):
    """Limit correlated seeds and exclude centers claimed by multiple players."""
    inverse = _inverse(registration['homography'])
    x, y, w, h = registration['rect']
    seeds = defaultdict(list)
    for f in frames:
        if not valid(f):
            continue
        roots = [p for p in f['players'] if named_root(p)]
        owners = Counter(i for p in roots for i in set(p['observation_ids']))
        centers = [(p, project(inverse, p['position'])) for p in roots]
        for p, center in centers:
            uid = p['player_uid']
            if (seeds[uid] and f['video_ms'] - seeds[uid][-1][0] < 350
                    or any(owners[i] != 1 for i in p['observation_ids'])
                    or any(math.dist(center, other) < .9 * diameter for q, other in centers if q is not p)):
                continue
            cx, cy = round(center[0] - x), round(center[1] - y)
            if diameter/2 <= cx < w-diameter/2 and diameter/2 <= cy < h-diameter/2:
                seeds[uid].append((f['video_ms'], cx, cy, p['observation_ids'][0]))
    by_time = defaultdict(list)
    for uid, values in seeds.items():
        for i in np.linspace(0, len(values)-1, min(48, len(values)), dtype=int):
            t, cx, cy, evidence = values[i]
            by_time[t].append((uid, cx, cy, evidence))
    return by_time


def _unit_vector(patch, disk):
    # Retain chroma differences between the two teams as well as portrait texture.
    vector = patch[disk].astype(np.float32).ravel()
    vector -= vector.mean()
    return vector / max(float(np.linalg.norm(vector)), 1e-6)


@dataclass
class Portrait:
    uid: str
    feature: np.ndarray
    inner_gray: np.ndarray
    roots: tuple[str, ...]


def _portraits(samples, disk, radius):
    bank = []
    for uid, entries in samples.items():
        vectors = np.stack([_unit_vector(patch, disk) for patch, _ in entries])
        agreement = vectors @ vectors.T
        # A nonconstant normalized patch agrees exactly with itself. Float32
        # dot products on different CPU kernels can round its diagonal in
        # opposite directions and choose opposite members of a two-image pair.
        np.fill_diagonal(agreement, np.any(vectors != 0, axis=1).astype(agreement.dtype))
        remaining = np.ones(len(entries), dtype=bool)
        # Different stable appearances include the observed-player border and spike.
        # Every exemplar must have support from other time-separated real readings.
        for _ in range(3):
            members = (agreement >= .78) & remaining[np.newaxis, :]
            support = (agreement * members).sum(axis=1)
            if not remaining.any():
                break
            peak = support[remaining].max()
            # Samples arrive in source order. Keep that order for arithmetic
            # ties while allowing a materially better exemplar to win.
            tied = remaining & np.isclose(support, peak, rtol=2e-6, atol=2e-6)
            best = int(np.flatnonzero(tied)[0])
            cluster = np.flatnonzero(members[best])
            if not remaining[best] or len(cluster) < 2:
                break
            patch, _ = entries[best]
            inner = max(2, round(radius * .68))
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            core = gray[radius-inner:radius+inner+1, radius-inner:radius+inner+1].copy()
            if float(core.std()) >= 6:
                bank.append(Portrait(uid, vectors[best], core,
                                     tuple(entries[i][1] for i in [best, *[j for j in cluster if j != best]])))
            remaining[cluster] = False
    return bank


def _patch(image, cx, cy, radius):
    if not (radius <= cx < image.shape[1]-radius and radius <= cy < image.shape[0]-radius):
        return None
    return image[cy-radius:cy+radius+1, cx-radius:cx+radius+1]


def _peaks(gray, portrait, radius):
    response = cv2.matchTemplate(gray, portrait.inner_gray, cv2.TM_CCOEFF_NORMED)
    inner = portrait.inner_gray.shape[0] // 2
    for _ in range(4):
        _, best, _, (x, y) = cv2.minMaxLoc(response)
        if best < .55:
            break
        yield x + inner, y + inner
        response[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1] = -1


def match_frame(roi, bank, features, disk, radius, registration):
    """Both location uniqueness and competition with other identities matter."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    points = sorted({p for exemplar in bank for p in _peaks(gray, exemplar, radius)})
    candidates = defaultdict(list)
    x0, y0, _, _ = registration['rect']
    for cx, cy in points:
        patch = _patch(roi, cx, cy, radius)
        if patch is None:
            continue
        scores = features @ _unit_vector(patch, disk)
        winner = int(scores.argmax())
        uid = bank[winner].uid
        rival = max((s for s, e in zip(scores, bank) if e.uid != uid), default=0.)
        score = float(scores[winner])
        if score >= .74:
            candidates[uid].append((score, float(score-rival), cx, cy, winner))
    selected = {}
    for uid, choices in candidates.items():
        score, identity_margin, cx, cy, exemplar = max(choices)
        second = max((s for s, _, x, y, _ in choices if math.hypot(cx-x, cy-y) > radius), default=0.)
        if score - second < .065 or identity_margin < .065:
            continue
        position = project(registration['homography'], (cx+x0, cy+y0))
        if all(0 <= v <= 100 for v in position):
            selected[uid] = dict(position=list(position), center_px=[cx, cy],
                                 similarity=round(score, 5), identity_margin=round(identity_margin, 5),
                                 location_margin=round(score-second, 5), exemplar=exemplar)
    # A merged icon may pass two nearly shifted searches. Never claim it twice.
    return {uid: p for uid, p in selected.items() if not any(
        other != uid and math.dist(p['center_px'], q['center_px']) <= radius
        for other, q in selected.items())}


def search(bundle, source, *, sample_hz=12, timestamps=None, excluded_seeds=()):
    frames = bundle['frames']
    registration = source['registration']
    diameter = float(source['avatar_diameter_px'])
    if not (math.isfinite(diameter) and 4 <= diameter <= min(registration['rect'][2:]) / 2):
        raise ValueError('Measured native avatar diameter required')
    radius = round(diameter/2)
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = xx*xx + yy*yy <= radius*radius
    seeds = seed_centers(frames, registration, diameter)
    if excluded_seeds:
        # Keep the original sampling schedule for all other players.
        seeds = {t: [entry for entry in entries if entry[3] not in excluded_seeds]
                 for t, entries in seeds.items()}
        seeds = {t: entries for t, entries in seeds.items() if entries}
    path = Path(source['media_path'])
    samples = defaultdict(list)
    for t, roi in _crops_at(path, registration['rect'], seeds):
        for uid, cx, cy, evidence in seeds[t]:
            patch = _patch(roi, cx, cy, radius)
            if patch is not None:
                samples[uid].append((patch.copy(), evidence))
    bank = _portraits(samples, disk, radius)
    result = dict(exemplars=[dict(uid=e.uid, seed_observation=e.roots[0], support=list(e.roots))
                             for e in bank], frames=[])
    if not bank:
        return result
    if not (0 < sample_hz <= 120):
        raise ValueError('Invalid visual search frequency')
    features = np.stack([e.feature for e in bank])
    selected = []
    for f in frames:
        if timestamps is not None and f['video_ms'] not in timestamps:
            continue
        if valid(f) and (not selected or f['video_ms']-selected[-1] >= 1000/sample_hz-.001):
            selected.append(f['video_ms'])
    for t, roi in _crops_at(path, registration['rect'], selected):
        result['frames'].append(dict(video_ms=t, matches=match_frame(
            roi, bank, features, disk, radius, registration)))
    return result
