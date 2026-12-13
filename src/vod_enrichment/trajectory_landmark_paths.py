"""Resolve recurring red map symbols only with a continuous, unused portrait path."""

from collections import Counter
from itertools import pairwise
from math import dist
from statistics import median

import cv2
import numpy as np

from .trajectory_carrier_visual import confirmed, ncc
from .trajectory_covered_visual import eligible, registered_crops, registered_square
from .trajectory_edge_sites import reaches_surface
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_v2 import SPEED


def _blocks(s, u, refs, D):
    """Screen repeated, isolated measurements. Merge only overlapping dependencies."""
    seen = [
        (t, p["position"], p["observation_ids"])
        for t in s.times
        if (p := s.player(t, u)).get("observation_ids") and p.get("position")
    ]
    edges = [
        i
        for i, (a, b) in enumerate(pairwise(seen), 1)
        if 0 < b[0] - a[0] <= 15000 and dist(a[1], b[1]) > 2.75 * D
    ]
    if len(edges) < 2:
        return
    spans = {}
    for i, t in enumerate(s.times):
        p = s.player(t, u)
        for k in refs:
            for oid in p.get(k, ()):
                spans.setdefault(oid, [i, i])[1] = i
    groups = []
    for i, j in pairwise(edges):
        r = seen[i:j]
        if len(r) < 8 or not 500 <= r[-1][0] - r[0][0] <= 8000:
            continue
        c = [median(xy[k] for _, xy, _ in r) for k in (0, 1)]
        if any(
            len(oids) != 1
            or dist(xy, c) > 0.30 * D
            or s.owners[oids[0]] != [u]
            or oids[0] not in s.dets
            or not _allowed(s, u, oids[0])
            or s.dets[oids[0]][0] != t
            or not _ordinary(s.dets[oids[0]][1])
            or dist(s.dets[oids[0]][1]["center_plot"], xy) > 0.35
            for t, xy, oids in r
        ):
            continue
        lo = min(spans[z[0]][0] for _, _, z in r)
        hi = max(spans[z[0]][1] for _, _, z in r)
        if groups and lo <= groups[-1][1]:
            groups[-1][0] = min(groups[-1][0], lo)
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append((c, r))
        else:
            groups.append([lo, hi, [(c, r)]])
    for lo, hi, sites in groups:
        times = s.times[lo : hi + 1]
        if 1000 <= times[-1] - times[0] <= 12000 and s.continuous(times, u):
            yield times, sites


def _chip(im, xy, p):
    """Canonical 16 px disk. Compare only the central half diameter."""
    x, y = [q * im.shape[1] / 100 - 0.5 for q in xy]
    if min(x, y, im.shape[1] - 1 - x, im.shape[0] - 1 - y) < 0.45 * p:
        return None
    a = np.arange(-6, 7, dtype=np.float32) * (p / 16)
    return cv2.remap(im, *np.meshgrid(x + a, y + a), cv2.INTER_LINEAR).astype("f")


_Y, _X = np.mgrid[-6:7, -6:7]
_MASK = _Y * _Y + _X * _X <= 16


def _red_disk(patch):
    if patch is None:
        return False
    core = patch[_MASK]
    lum = core.mean(axis=1)
    return bool(
        np.median(core[:, 2] - core[:, 1]) >= 40
        and lum.std() <= 19
        and np.percentile(lum, 90) <= 115
    )


def _texture(patch):
    if patch is None:
        return False
    lum = patch[_MASK].mean(axis=1)
    return lum.std() >= 22 and np.percentile(lum, 90) >= 118


def _match(patch, sample):
    return max(
        ncc(patch[_MASK], np.roll(sample, (i, j), (0, 1))[_MASK])
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    )


def _return(s, u, end, pos, D, roots, refs, surface):
    """If short on raw identity votes, require a continuous measured return."""
    anchors = []
    k = s.index[end]
    for t in s.ot:
        if t <= end:
            continue
        if t - end > 3500 or not s.continuous(s.times[k : s.index[t] + 1], u):
            break
        q = s.player(t, u)
        if (
            not q.get("observation_ids")
            or not q.get("position")
            or not reaches_surface(q["position"], surface)
            or dist(q["position"], pos) > 0.5 * D
            or any(roots.intersection(q.get(f, ())) for f in refs)
        ):
            break
        if _root(s, t, u) and (d := confirmed(s, t, u, 0.8)):
            anchors.append(d["detection_id"])
            if len(anchors) == 3:
                return anchors
    return []


def _support(s, u, ticks, imgs, sites, D, surface, used):
    rows, seeds = [], []
    for t in ticks:
        for d in s.obs[t]["detections"]:
            oid = d["detection_id"]
            if d.get("named_pov_evidence", {}).get("player_uid") == u:
                return [], []
            if (
                oid in used
                or not _ordinary(d)
                or not _allowed(s, u, oid)
                or d.get("detector_score", 0) < 0.85
                or d.get("visual_team_uid") != s.teams[u]
            ):
                continue
            pos = d["center_plot"]
            if (
                not reaches_surface(pos, surface)
                or any(dist(pos, c) < 2 * D for c, _ in sites)
                or any(
                    v != u
                    and (p := s.player(t, v)).get("position")
                    and p.get("life_state") != "dead"
                    and dist(pos, p["position"]) < 0.60 * D
                    for v in s.teams
                )
            ):
                continue
            patch = _chip(imgs[t][1], pos, s.src["avatar_diameter_px"])
            rival = max(
                (x for v, x in d.get("visual_identity_scores", {}).items() if v != u),
                default=0,
            )
            if not _texture(patch) or rival >= 0.85:
                continue
            score = _score(d, u)
            rows.append((t, pos, oid, score, rival, patch))
            if score >= 0.55 and score - rival >= 0.30:
                seeds.append(rows[-1])
    if not seeds:
        return [], []
    sample = max(seeds, key=lambda row: row[3])[5]
    hits = []
    for t, pos, oid, score, rival, patch in rows:
        corr = _match(patch, sample)
        if corr >= 0.50:
            hits.append((t, pos, oid, score, rival, corr))
    if len({r[0] for r in hits}) != len(hits) or not {r[2] for r in seeds} <= {
        r[2] for r in hits
    }:
        return [], []
    return hits, seeds


def landmark_repairs(s, routes, surface, references, *, read=None):
    src = s.src
    stats, offers = Counter(), []
    if (
        not src
        or src.get("minimap_team_uid") is not None
        or not registered_square(src.get("registration"))
    ):
        return offers, {}
    D = 100 * src["avatar_diameter_px"] / src["registration"]["rect"][2]
    used = None
    for u in s.teams:
        if not eligible(s.raw, routes, src, surface, team=s.teams[u]):
            continue
        for times, sites in _blocks(s, u, references, D):
            stats["screened"] += 1
            ticks = [t for t in s.ot if times[0] <= t <= times[-1]]
            if len(ticks) < 8:
                continue
            imgs = registered_crops(src, src.get("media_path"), ticks, 1, read)
            if not imgs or any(t not in imgs for _, r in sites for t, _, _ in r):
                stats["unavailable"] += 1
                continue
            fractions = [
                sum(
                    _red_disk(_chip(imgs[t][1], xy, src["avatar_diameter_px"]))
                    for t, xy, _ in r
                )
                / len(r)
                for _, r in sites
            ]
            if min(fractions) < 0.80:
                stats["not_red_disk"] += 1
                continue
            if used is None:
                used = {
                    oid
                    for f in s.frames
                    for z in f["players"]
                    for k in references
                    for oid in z.get(k, ())
                }
            hits, seeds = _support(s, u, ticks, imgs, sites, D, surface, used)
            if (
                len(hits) < 0.90 * len(ticks)
                or not hits
                or hits[0][0] - times[0] > 220
                or times[-1] - hits[-1][0] > 220
                or median(x[5] for x in hits) < 0.65
                or sum(rival > max(score, 0.70) for _, _, _, score, rival, _ in hits)
                > 0.10 * len(hits)
                or any(
                    t2 - t1 > 200 or dist(x1, x2) > SPEED * (t2 - t1)
                    for (t1, x1, *_), (t2, x2, *_) in pairwise(hits)
                )
            ):
                stats["no_complete_track"] += 1
                continue
            roots = {z[0] for _, r in sites for t, xy, z in r}
            extra = []
            if len(seeds) < 4 or seeds[-1][0] - seeds[0][0] < 300:
                extra = _return(
                    s, u, times[-1], hits[-1][1], D, roots, references, surface
                )
                if not extra:
                    stats["unconfirmed_identity"] += 1
                    continue
            path = [(t, pos, [oid]) for t, pos, oid, *_ in hits]
            stamps = [x[0] for x in path]
            points = [
                (t, *_sample(path, stamps, max(stamps[0], min(t, stamps[-1]))))
                for t in times
            ]
            if not all(reaches_surface(xy, surface) for _, xy, _ in points):
                continue
            offers.append(
                dict(
                    kind="landmark_portrait_bracket",
                    evidence="red_disk_free_portrait",
                    uid=u,
                    points=points,
                    start=times[0],
                    end=times[-1],
                    opening=False,
                    radius=D,
                    centers=[c for c, _ in sites],
                    disk_ratios=fractions,
                    exposure_ms=[stamps[0], stamps[-1]],
                    rejected_roots=sorted(roots),
                    anchors=[r[2] for r in seeds] + extra,
                    supported_ticks=len(hits),
                    total_ticks=len(ticks),
                    witnesses=hits,
                )
            )
    return offers, dict(stats)
