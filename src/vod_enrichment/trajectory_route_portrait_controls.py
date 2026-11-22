"""Test whether a portrait exemplar is reproducible at its training site with the player elsewhere."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import math

import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse


def _locations(bundle, registration, wanted):
    inverse = _inverse(registration["homography"])
    x, y = registration["rect"][:2]
    named, roots = defaultdict(list), {}
    for frame in bundle["frames"]:
        if not visual.valid(frame):
            continue
        owners = Counter(
            o for p in frame["players"] for o in set(p.get("observation_ids") or ())
        )
        t = frame["video_ms"]
        for p in frame["players"]:
            if not visual.named_root(p) or not all(
                owners[o] == 1 for o in p["observation_ids"]
            ):
                continue
            uid = p["player_uid"]
            a, b = visual.project(inverse, p["position"])
            center = (round(a - x), round(b - y))
            named[uid].append((t, center))
            for key in p["observation_ids"]:
                if wanted.get(key) == uid:
                    roots[key] = (t, center, uid)
    return named, roots


def _controls(readings, t, center, diameter):
    choices = []
    for tt, xy in readings:
        if abs(tt - t) < 1000 or math.dist(center, xy) <= 2.5 * diameter:
            continue
        if not choices or tt - choices[-1][0] >= 350:
            choices.append((tt, xy))
    return [
        choices[k]
        for k in np.linspace(0, len(choices) - 1, min(30, len(choices)), dtype=int)
    ]


def _repeat(positive, negatives, disk):
    feature = visual._unit_vector(positive, disk)
    pixels = positive[disk].astype(np.int16)
    hits = []
    for t, xy, patch in negatives:
        if hits and t - hits[-1]["video_ms"] < 750:
            continue
        similarity = float(feature @ visual._unit_vector(patch, disk))
        if similarity >= 0.78 and float(np.abs(pixels - patch[disk]).mean()) < 40.0:
            hits.append(
                dict(video_ms=t, elsewhere_px=list(xy), similarity=round(similarity, 5))
            )
    return hits


def _audit(bundle, source, wanted):
    reg = source["registration"]
    diameter = source["avatar_diameter_px"]
    radius = round(diameter / 2)
    named, roots = _locations(bundle, reg, wanted)
    staged = defaultdict(list)
    negative = {}
    readings = defaultdict(dict)
    for key, (t, center, uid) in roots.items():
        refs = _controls(named[uid], t, center, diameter)
        if len(refs) < 3:
            continue
        negative[key] = refs
        for tt in [t, *[v[0] for v in refs]]:
            staged[tt].append((key, center))
    for tt, roi in visual._crops_at(source["media_path"], reg["rect"], staged):
        for key, (x, y) in staged[tt]:
            patch = visual._patch(roi, x, y, radius)
            if patch is not None:
                readings[key][tt] = patch.copy()
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = xx * xx + yy * yy <= (0.88 * radius) ** 2
    tested, failures = set(), {}
    for key, refs in negative.items():
        t, center, uid = roots[key]
        patches = readings[key]
        if t not in patches:
            continue
        samples = [(tt, xy, patches[tt]) for tt, xy in refs if tt in patches]
        if len(samples) < 3:
            continue
        tested.add(key)
        hits = _repeat(patches[t], samples, disk)
        if len(hits) >= 3:
            failures[key] = dict(
                player_uid=uid,
                round_uid=bundle["frames"][0]["round_uid"],
                seed_ms=t,
                center_px=list(center),
                negative_observations=hits,
            )
    return tested, failures


def filter_evidence(bundle, source, evidence, peers=()):
    """Keep raw detector observations; remove non-identifying templates and all their derived matches."""
    examples = evidence.get("exemplars", [])
    # The representative actually used by the matcher and its independent support
    # must both fail. A lone background-looking view never vetoes a template.
    groups = [
        list(dict.fromkeys([e["seed_observation"], *e["support"]]))[:4]
        for e in examples
    ]
    wanted = {
        s: e["uid"]
        for group, e in zip(groups, examples)
        if len(group) >= 2
        for s in group
    }
    tested, failures = set(), {}
    if wanted:
        for doc in (bundle, *peers):
            checked, misses = _audit(doc, source, wanted)
            tested.update(checked)
            failures.update(misses)
    rejected = {
        i
        for i, group in enumerate(groups)
        if len(group) >= 2
        and all(s in failures for s in group)
        and len({(failures[s]["round_uid"], failures[s]["seed_ms"]) for s in group})
        >= 2
    }
    audit = dict(
        tested_seeds=len(tested),
        tested_exemplars=sum(
            len(g) >= 2 and all(s in tested for s in g) for g in groups
        ),
        rejected=[
            dict(
                original_exemplar=i,
                player_uid=examples[i]["uid"],
                seeds=[dict(observation_id=s, **failures[s]) for s in groups[i]],
            )
            for i in sorted(rejected)
        ],
        removed_matches=0,
    )
    if not rejected:
        return evidence, audit
    retained = [i for i in range(len(examples)) if i not in rejected]
    remap = {old: new for new, old in enumerate(retained)}
    rows = []
    for row in evidence["frames"]:
        matches = {}
        for uid, m in row["matches"].items():
            if m["exemplar"] in rejected:
                audit["removed_matches"] += 1
            else:
                matches[uid] = dict(m, exemplar=remap[m["exemplar"]])
        rows.append(dict(row, matches=matches))
    return dict(evidence, exemplars=[examples[i] for i in retained], frames=rows), audit


def _flash_control(pixels, ring, reference, outer):
    """Fit the flash on surrounding pixels, then test the unseen center of the disc."""
    if ring is None or outer is None:
        return
    x = outer - outer.mean(axis=0)
    y = ring - ring.mean(axis=0)
    variance = float(np.mean(x * x))
    if variance < 64:
        return
    gain = float(np.mean(x * y) / variance)
    offset = (ring - gain * outer).mean(axis=0)
    if not 0.35 <= gain <= 0.85 or offset.min() < 15 or np.ptp(offset) > 40:
        return
    ring_error = float(np.abs(ring - (gain * outer + offset)).mean())
    center_error = float(np.abs(pixels - (gain * reference + offset)).mean())
    if ring_error > 5 or center_error > 5:
        return
    a = pixels - pixels.mean(axis=0)
    b = reference - reference.mean(axis=0)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm <= 0 or np.sum(a * b) / norm < 0.8:
        return
    return dict(
        gain=round(gain, 3),
        ring_error=round(ring_error, 3),
        center_error=round(center_error, 3),
    )


def filter_static_matches(bundle, source, evidence, observations):
    """Test stationary appearance matches against native frames where the player is elsewhere."""
    diameter = source.get("avatar_diameter_px")
    geometry = source.get("registration") or {}
    if not diameter or not geometry.get("homography") or not geometry.get("rect"):
        return evidence, []
    probes = {
        o["video_ms"]: o
        for o in observations
        if o.get("view_valid")
        and not o.get("cut")
        and len(o.get("detections", ())) >= 2
    }
    if not probes:
        return evidence, []
    times = sorted(probes)
    groups = defaultdict(list)
    for row in evidence.get("frames", ()):
        t = row["video_ms"]
        near = times[bisect_left(times, t - 440) : bisect_right(times, t + 440)]
        if len(near) < 2:
            continue
        for uid, match in row["matches"].items():
            xy = match.get("center_px")
            if not xy or any(
                math.dist(xy, d["center_px"]) <= 0.75 * diameter
                for s in near
                for d in probes[s]["detections"]
                if d.get("center_px")
            ):
                continue
            groups[uid, tuple(map(round, xy))].append(t)
    groups = {
        key: ts for key, ts in groups.items() if len(ts) >= 3 and ts[-1] - ts[0] >= 150
    }
    if not groups:
        return evidence, []
    named, _ = _locations(bundle, geometry, {})
    controls = {}
    needed = defaultdict(set)
    for (uid, xy), positives in groups.items():
        negatives = [
            (t, center)
            for t, center in _controls(named[uid], positives[0], xy, diameter)
            if t in probes
            and all(
                math.dist(xy, d["center_px"]) > 1.25 * diameter
                for d in probes[t]["detections"]
                if d.get("center_px")
            )
        ]
        if len(negatives) < 3:
            continue
        controls[uid, xy] = negatives
        for t in positives:
            needed[t].add(xy)
        for t, _ in negatives:
            needed[t].add(xy)
    if not controls:
        return evidence, []
    radius = round(diameter / 2)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = xx * xx + yy * yy <= (0.88 * radius) ** 2
    outer_radius = round(1.65 * radius)
    oy, ox = np.ogrid[
        -outer_radius : outer_radius + 1, -outer_radius : outer_radius + 1
    ]
    distance = np.hypot(ox, oy)
    ring_mask = (distance >= 1.1 * radius) & (distance <= 1.65 * radius)
    patches = {}
    for t, roi in visual._crops_at(source["media_path"], geometry["rect"], needed):
        for xy in needed[t]:
            patch = visual._patch(roi, *xy, radius)
            if patch is not None:
                pixels = patch[disk].astype(np.int16)
                context = visual._patch(roi, *xy, outer_radius)
                ring = (
                    context[ring_mask].astype(np.float32)
                    if context is not None
                    else None
                )
                patches[t, xy] = (pixels, visual._unit_vector(patch, disk), ring)
    released = {}
    for (uid, xy), negatives in controls.items():
        for t in groups[uid, xy]:
            if (t, xy) not in patches:
                continue
            pixels, feature, _ = patches[t, xy]
            witnesses = []
            for nt, center in negatives:
                if (
                    (nt, xy) not in patches
                    or abs(t - nt) < 1000
                    or witnesses
                    and nt - witnesses[-1]["video_ms"] < 750
                ):
                    continue
                other, vector, _ = patches[nt, xy]
                similarity = float(feature @ vector)
                error = float(np.abs(pixels - other).mean())
                if similarity >= 0.90 and error <= 10:
                    witnesses.append(
                        dict(
                            video_ms=nt,
                            elsewhere_px=list(center),
                            similarity=round(similarity, 4),
                            pixel_difference=round(error, 3),
                        )
                    )
                    if len(witnesses) == 3:
                        break
            if len(witnesses) == 3:
                released[t, uid] = dict(
                    video_ms=t,
                    player_uid=uid,
                    center_px=list(xy),
                    negative_observations=witnesses,
                )
    if not released:
        return evidence, []
    # An exposure correction can extend a proven stationary feature through a flash.
    # It cannot establish that a previously unseen location is a static feature.
    proven = defaultdict(list)
    for (at, player), report in released.items():
        proven[player].append((at, report["center_px"]))
    for (uid, xy), negatives in controls.items():
        fixed = [
            at for at, center in proven[uid] if math.dist(center, xy) <= 0.20 * diameter
        ]
        if not fixed:
            continue
        for t in groups[uid, xy]:
            if (t, uid) in released or (t, xy) not in patches:
                continue
            neighbor = next((at for at in fixed if abs(t - at) >= 1000), None)
            if neighbor is None:
                continue
            pixels, _, ring = patches[t, xy]
            hits = []
            for nt, center in negatives:
                if (
                    (nt, xy) not in patches
                    or abs(t - nt) < 1000
                    or hits
                    and nt - hits[-1]["video_ms"] < 750
                ):
                    continue
                reference, _, outer = patches[nt, xy]
                fit = _flash_control(pixels, ring, reference, outer)
                if fit:
                    hits.append(dict(video_ms=nt, elsewhere_px=list(center), **fit))
                    if len(hits) == 3:
                        released[t, uid] = dict(
                            video_ms=t,
                            player_uid=uid,
                            center_px=list(xy),
                            stationary_reading_ms=neighbor,
                            negative_observations=hits,
                        )
                        break
    rows = [
        dict(
            row,
            matches={
                uid: m
                for uid, m in row["matches"].items()
                if (row["video_ms"], uid) not in released
            },
        )
        for row in evidence["frames"]
    ]
    return dict(evidence, frames=rows), list(released.values())
