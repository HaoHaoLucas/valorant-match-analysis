"""Same-round portrait evidence for a disputed last-team-slot estimate.

All fitting uses the broadcast and frozen detections. No position labels.
The caller owns the media-to-asset binding, as with the archived detector.
"""

from collections import defaultdict
from math import dist

import cv2
import numpy as np
from .trajectory_visual_trials import transform
from .trajectory_replay_pixels import active as replay_pixels


# Measurements are on patches resampled to an 18 px avatar diameter.
def crop_reader(media, stamps, rect, scale):
    """Read target presentation times from a local video with a single decoder."""
    from pathlib import Path

    if not media or not stamps or not Path(media).is_file():
        return {}
    wanted = sorted(set(stamps))
    x, y, w, h = rect
    if min(x, y) < 0 or min(w, h) <= 0 or scale <= 0:
        return {}
    output = {}
    if (pixels := replay_pixels(media)) is not None:
        for stamp in wanted:
            if (match := pixels.nearest(rect, stamp)) is not None:
                t, patch = match
                if scale != 1:
                    patch = cv2.resize(patch, None, fx=scale, fy=scale)
                output[stamp] = (t, patch)
        return output
    import av

    with av.open(str(media)) as c:
        st = c.streams.video[0]
        st.thread_count = 2
        c.seek(max(0, int((wanted[0] - 100) / 1000 / st.time_base)), stream=st)
        previous = None
        j = 0

        def save(stamp, sample):
            t, frame = sample
            if abs(t - stamp) > 8.4 or x + w > frame.width or y + h > frame.height:
                return
            patch = frame.to_ndarray(format="bgr24")[y : y + h, x : x + w].copy()
            if scale != 1:
                patch = cv2.resize(patch, None, fx=scale, fy=scale)
            output[stamp] = (t, patch)

        for frame in c.decode(st):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base) * 1000
            if previous and t <= previous[0]:
                return {}
            while j < len(wanted) and wanted[j] <= t:
                target = wanted[j]
                nearer = (
                    previous
                    if previous and target - previous[0] <= t - target
                    else (t, frame)
                )
                save(target, nearer)
                j += 1
            if j == len(wanted):
                break
            previous = (t, frame)
        if previous:
            for stamp in wanted[j:]:
                save(stamp, previous)
    return output


def native_point(xy, reg, scale):
    return tuple(v * scale - 0.5 for v in transform(xy, reg, inverse=True))


def plot_point(xy, reg, scale):
    return transform([(v + 0.5) / scale for v in xy], reg)


def _patch(img, xy, side=21):
    x, y = xy
    pad = side // 2
    if not (pad <= x < img.shape[1] - pad and pad <= y < img.shape[0] - pad):
        return None
    return cv2.getRectSubPix(img, (side, side), (float(x), float(y)))


def _team_masks(patch):
    b, g, r = cv2.split(patch.astype(np.int16))
    return (
        (g - r > 55) & (b - r > 30) & (g > 150),
        (r - g > 45) & (r - b > 20) & (r > 125),
    )


def _rim_masks(patch):
    dy, dx = np.mgrid[-10:11, -10:11]
    radii = dx**2 + dy**2
    band = (radii > 6**2) & (radii <= 11**2)
    return tuple(band & m for m in _team_masks(patch))


def rim(patch):
    """Veto either bright team-colour rim, including mirror portraits."""
    return (
        (999, 999) if patch is None else tuple(int(m.sum()) for m in _rim_masks(patch))
    )


def distinct_arc(patch, side, offset):
    """Require an extended arc in the area outside the other portrait."""
    if patch is None:
        return False
    mask = _rim_masks(patch)
    dy, dx = np.mgrid[-10:11, -10:11]
    visible = (dx - offset[0]) ** 2 + (dy - offset[1]) ** 2 > 10**2
    rows, cols = np.nonzero(mask[side] & visible)
    if len(rows) < max(15, 1.5 * np.count_nonzero(mask[1 - side] & visible)):
        return False
    radii = dx**2 + dy**2
    interior = (radii <= 6**2) & visible
    band = (radii > 6**2) & (radii <= 11**2) & visible
    if np.count_nonzero(interior) < 6:
        return False
    if (
        len(rows) / np.count_nonzero(band)
        < _team_masks(patch)[side][interior].mean() + 0.05
    ):
        return False
    # A small solid block or a narrow line can satisfy a colour count.
    if np.ptp(rows) < 7 or np.ptp(cols) < 7:
        return False
    sectors = ((np.arctan2(rows - 10, cols - 10) + np.pi) * 4 / np.pi).astype(int) % 8
    return np.count_nonzero(np.bincount(sectors) >= 3) >= 3


def old_rims(weak, crops, scale):
    result = []
    for t, d in weak:
        if t not in crops or abs(t - crops[t][0]) > 1:
            return None
        result.append(
            rim(_patch(crops[t][1], [v * scale - 0.5 for v in d["center_px"]]))
        )
    return result


def direct_refs(timeline, who, rect, diameter, start, stop):
    """Use only high-confidence, unshared same-round assignments as seeds."""
    fs, times, index, teams, obs, ticks, _ = timeline
    peers = {u for u in teams if teams[u] == teams[who]}
    pool = defaultdict(list)
    for t in ticks:
        o = obs[t]
        if (
            not start <= t <= stop
            or o.get("cut")
            or not o.get("view_valid")
            or list(o.get("roi_px", ())) != list(rect)
        ):
            continue
        dets = o["detections"]
        for v in dets:
            scores = v.get("visual_identity_scores", {})
            u = max(scores, key=scores.get, default=None)
            if (
                u not in peers
                or scores[u] < 0.95
                or scores[u] - max((v for k, v in scores.items() if k != u), default=0)
                < 0.04
                or v.get("detector_score", 0) < 0.85
                or v.get("visual_team_uid") != teams[u]
                or not v.get("center_px")
                or v.get("shared_uids")
                or v.get("mirror_candidate")
                or u in v.get("suppressed_uids", ())
            ):
                continue
            p = next(x for x in fs[index[t]]["players"] if x["player_uid"] == u)
            if (
                p.get("method") != "v2_track_assignment"
                or p.get("identity_status") != "assigned"
                or p.get("life_state") != "alive"
                or p.get("identity_conflict")
                or p.get("verified_displacement")
                or p.get("observation_ids") != [v["detection_id"]]
            ):
                continue
            if any(
                w is not v
                and w.get("detector_score", 0) > 0.45
                and w.get("center_px")
                and dist(v["center_px"], w["center_px"]) < 1.15 * diameter
                for w in dets
            ):
                continue
            pool[u].append((t, v))
    if any(len(pool[u]) < 5 for u in peers):
        return {}
    return {
        u: [
            vs[i]
            for i in np.linspace(0, len(vs) - 1, min(len(vs), 20)).round().astype(int)
        ]
        for u, vs in pool.items()
    }


def templates(refs, images, calibration, scale, rec):
    """Align native portrait pixels from before the merge, with an independent team rim."""
    seed = {}
    support = {}
    for who, rows in refs.items():
        native, ids = [], []
        for t, v in rows:
            if t not in images or abs(t - images[t][0]) > 1:
                continue
            crop = _patch(images[t][1], [x * scale - 0.5 for x in v["center_px"]], 25)
            if crop is not None:
                native.append(crop)
                ids.append(v["detection_id"])
        if len(native) < 5:
            return {}, {}, {}
        seed[who] = np.median(np.stack(native), axis=0).astype(np.uint8)[2:23, 2:23]
        support[who] = ids
    signs = [rim(p) for p in seed.values()]
    if not signs:
        return {}, {}, {}
    side = int(np.argmax(np.median(signs, axis=0)))
    if any(v[side] < 15 or v[side] < 1.5 * v[1 - side] for v in signs):
        return {}, {}, {}
    accepted = defaultdict(dict)
    for stamp in calibration:
        if stamp not in images:
            continue
        t, img = images[stamp]
        for u, base in seed.items():
            scores = cv2.matchTemplate(img, base[4:17, 4:17], cv2.TM_CCOEFF_NORMED)
            value, pt = cv2.minMaxLoc(scores)[1::2]
            if value < 0.65:
                continue
            x, y = pt[0] + 6, pt[1] + 6
            crop = _patch(img, (x, y))
            if crop is None:
                continue
            colour = rim(crop)
            if colour[side] < 22 or colour[side] <= colour[1 - side]:
                continue
            # A single recognisable isolated mark is insufficient if the team is not present.
            accepted[t][u] = (x, y, float(value), crop)
    templates, hits = {}, defaultdict(list)
    for t, row in sorted(accepted.items()):
        if len(row) < 3:
            continue
        for u, (x, y, s, crop) in row.items():
            if any(v != u and dist((x, y), p[:2]) < 10 for v, p in row.items()):
                continue
            hits[u].append((t, x, y, s, crop))
    for u in seed:
        rows = hits[u]
        if len(rows) < 5 or rows[-1][0] - rows[0][0] < 600:
            return {}, {}, {}
        templates[u] = np.median(np.stack([v[4] for v in rows]), axis=0).astype(
            np.uint8
        )
    rec["team_rim"] = "teal" if side == 0 else "red"
    rec["reference_counts"] = {u: len(v) for u, v in support.items()}
    rec["calibration_hits"] = {u: len(v) for u, v in hits.items()}
    rec["reference_ids"] = support
    return templates, hits, support


def _cover(img, peer, pos):
    """A local template fit may refine a foreground centre by at most three pixels."""
    x, y = map(round, pos)
    patch = _patch(img, (x, y))
    if patch is None:
        return None
    score, pt = cv2.minMaxLoc(
        cv2.matchTemplate(patch, peer[3:18, 3:18], cv2.TM_CCOEFF_NORMED)
    )[1::2]
    return x + pt[0] - 3, y + pt[1] - 3, float(score)


def partial_match(img, bank, candidate, covers):
    """Search every point around the occupied pair and compare all same-team identities."""
    fit = [_cover(img, bank[u], xy) for u, xy in covers]
    if any(p is None for p in fit):
        return None
    front = max(range(2), key=lambda i: fit[i][2])
    if not all(np.isfinite(estimate[2]) for estimate in fit) or fit[front][2] < 0.55:
        return None
    discs = [tuple(map(round, p)) for u, p in covers]
    discs[front] = fit[front][:2]
    guess = [round((a + b) / 2) for a, b in zip(*discs)]
    if _patch(img, guess, 43) is None:
        return None
    dy, dx = np.mgrid[-8:9, -8:9]
    disk = dx * dx + dy * dy <= 8.5**2
    dx, dy = dx[disk][None, :], dy[disk][None, :]
    gy, gx = np.mgrid[-12:13, -12:13]
    gx, gy = gx.reshape(-1, 1) + guess[0], gy.reshape(-1, 1) + guess[1]
    x, y = gx + dx, gy + dy
    pixels = img[y, x].astype(np.float32)
    visible = np.ones_like(x, bool)
    for cx, cy in discs:
        visible &= (x - cx) ** 2 + (y - cy) ** 2 >= 9.5**2
    count = visible.sum(axis=1)
    results = {}
    for u, template in bank.items():
        dif = np.abs(pixels - template[10 + dy, 10 + dx])
        loss = (np.sum(np.minimum(dif, 95).mean(axis=2) * visible, axis=1) + 8 * 30) / (
            count + 8
        )
        loss[count < 25] = 999
        i = int(np.argmin(loss))
        results[u] = (float(loss[i]), int(gx[i, 0]), int(gy[i, 0]), int(count[i]))
    score, px, py, n = results[candidate]
    other = min(s[0] for u, s in results.items() if u != candidate)
    if score > 27 or other - score < 5 or not 25 <= n <= 165:
        return None
    return dict(
        xy_px=[px, py],
        visible_pixels=n,
        loss=round(score, 3),
        margin=round(other - score, 3),
        foreground_score=round(fit[front][2], 3),
    )
