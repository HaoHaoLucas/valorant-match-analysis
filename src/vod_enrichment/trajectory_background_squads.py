"""Alternative for a single disputed off-surface measurement with two short priors.

No changes to raw candidates or association. A replacement is confined to the
original dependency component. Evidence must be independent on both sides,
inside the same visible minimap segment, with a separate opposing mirror.
"""

from bisect import bisect_left, bisect_right
from itertools import combinations, pairwise
from math import dist, isfinite
from statistics import median

import cv2
import numpy as np
from .trajectory_covered_visual import aligned_bank, eligible, registered_crops
from .trajectory_prior_paths import _continuous
from .trajectory_slot_visual import (
    _cover,
    _patch,
    direct_refs,
    native_point,
    plot_point,
    rim,
)
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import valid_point, observer_timeline, carrier_conflict
from .trajectory_v2 import SPEED

ORIGIN = "off-surface-occlusion"
METHOD = "occluded_background_anchor_estimate"
DIRECT = "v2_track_assignment"
PRIOR = "v2_last_or_next_location"
MISSING = "unsupported_identity_prior"


def _player(f, u):
    return next(p for p in f["players"] if p["player_uid"] == u)


def _safe(p):
    return (
        p.get("life_state") == "alive"
        and not p.get("provenance", {}).get("human_confirmed")
        and not any(
            p.get(k)
            for k in (
                "identity_conflict",
                "verified_displacement",
                "verified_life_return",
                "boundary_reason",
                "position_candidates",
                "position_region",
                "rejected_observation_ids",
            )
        )
    )


def _standalone(fs, times, states, i):
    """Two short prior shoulders, exactly one disputed identity root, no external dependants."""
    root = states[i]
    ids = root.get("observation_ids", ())
    if (
        len(ids) != 1
        or root.get("identity_candidates") != [root["player_uid"]]
        or root.get("method") != DIRECT
        or root.get("position_source") != "tracked"
        or root.get("identity_support_ids") != ids
        or root.get("identity_status") != "ambiguous"
        or not _safe(root)
        or not valid_point(root.get("position"))
    ):
        return None
    uid = root["player_uid"]
    a = b = i

    def depends(p):
        return (
            p.get("method") == PRIOR
            and p.get("position_source") == "prior_only"
            and p.get("support_ids") == ids
            and p.get("identity_status") == "ambiguous"
            and not p.get("observation_ids")
            and not p.get("identity_support_ids")
            and p.get("position") == root["position"]
            and _safe(p)
        )

    while a > 0 and depends(states[a - 1]):
        a -= 1
    while b + 1 < len(states) and depends(states[b + 1]):
        b += 1
    if (
        not 0 < a < i < b < len(states) - 1
        or not 100 <= times[i] - times[a] <= 350
        or not 100 <= times[b] - times[i] <= 350
        or any(p.get("break_before") for p in states[a + 1 : b + 1])
        or any(
            states[j].get("method") != MISSING or states[j].get("position") is not None
            for j in (a - 1, b + 1)
        )
    ):
        return None
    if any(
        ids[0] in p.get(k, ())
        for j, f in enumerate(fs)
        for p in f["players"]
        if not (a <= j <= b and p["player_uid"] == uid)
        for k in ("observation_ids", "identity_support_ids", "support_ids")
    ):
        return None
    return a, b


def _surface_candidate(d, surface, reg, scale):
    xy = d.get("center_plot")
    if not valid_point(xy) or not d.get("center_px"):
        return False
    delta = surface.distance_at(xy)
    return (
        isfinite(delta)
        and delta > 4
        and dist(plot_point([v * scale - 0.5 for v in d["center_px"]], reg, scale), xy)
        <= 0.25
    )


def _aliases(obs, stamps, t, ids, uid, team, surface, reg, scale):
    cand = [d for d in obs[t]["detections"] if d["detection_id"] in ids]
    if len(cand) != 1:
        return None
    d = cand[0]
    votes = d.get("visual_identity_scores", {})
    if (
        not _surface_candidate(d, surface, reg, scale)
        or max(votes, key=votes.get, default=None) != uid
        or votes[uid] >= 0.75
        or d.get("visual_team_uid") not in (None, team)
        or uid in d.get("suppressed_uids", ())
        or "pov_uids" in d
        or any(
            d.get(k)
            for k in (
                "named_pov_evidence",
                "shared_uids",
                "native_arc_evidence",
                "mirror_candidate",
                "casualty_evidence",
            )
        )
    ):
        return None
    aliases = []
    for stamp in stamps:
        if abs(stamp - t) > 350:
            continue
        for v in obs[stamp]["detections"]:
            z = v.get("visual_identity_scores", {})
            if (
                v["detection_id"] not in ids
                and max(z, key=z.get, default=None) == uid
                and z[uid] >= 0.75
                and v.get("visual_team_uid") == team
                and uid not in v.get("suppressed_uids", ())
                and "pov_uids" not in v
                and not any(
                    v.get(k)
                    for k in (
                        "shared_uids",
                        "mirror_candidate",
                        "named_pov_evidence",
                        "native_arc_evidence",
                        "casualty_evidence",
                    )
                )
                and _surface_candidate(v, surface, reg, scale)
            ):
                aliases.append((stamp, v))
    if len({stamp for stamp, _ in aliases}) < 2:
        return None
    return [(t, d), *aliases]


def _directish(p):
    return (
        _safe(p)
        and valid_point(p.get("position"))
        and (
            (p.get("method") == DIRECT and len(p.get("observation_ids", ())) == 1)
            or (p.get("method") == "v2_bracket" and len(p.get("support_ids", ())) == 2)
        )
    )


def _whole_group(fs, states, uid, teams, a, b, reg, scale):
    """The complete opposing roster and all four living allies must be separately located."""
    for j in range(a, b + 1):
        pals = []
        for p in fs[j]["players"]:
            u = p["player_uid"]
            if u == uid:
                continue
            if not _directish(p) or (j > a and p.get("break_before")):
                return False
            if teams[u] == teams[uid]:
                pals.append(native_point(p["position"], reg, scale))
        if len(pals) != 4 or max(dist(x, y) for x, y in combinations(pals, 2)) > 36:
            return False
        if (
            min(dist(native_point(states[j]["position"], reg, scale), p) for p in pals)
            < 72
        ):
            return False
    return True


def _opening_refs(timeline, uid, source, before):
    start = timeline[1][0]
    stop = min(start + 9000, before - 1)
    refs = direct_refs(
        timeline,
        uid,
        source["registration"]["rect"],
        source["avatar_diameter_px"],
        start,
        stop,
    )
    if len(refs) != 5 or uid not in refs:
        return {}
    return {
        u: [
            rows[i]
            for i in np.linspace(0, len(rows) - 1, min(12, len(rows)))
            .round()
            .astype(int)
        ]
        for u, rows in refs.items()
    }


def candidates(raw, routes, source, surface, _timeline=None):
    if not eligible(raw, routes, source, surface):
        return
    reg = source["registration"]
    rect = reg["rect"]
    diameter = source["avatar_diameter_px"]
    scale = 18 / diameter
    rough = [
        (i, p["player_uid"])
        for i, f in enumerate(routes["frames"])
        for p in f["players"]
        if p.get("method") == DIRECT
        and p.get("position_source") == "tracked"
        and p.get("identity_status") == "ambiguous"
        and valid_point(p.get("position"))
        and surface.distance_at(p["position"]) > 4
    ]
    if not rough:
        return
    tl = _timeline or observer_timeline(raw, routes)
    fs, times, index, teams, obs, ticks, barriers = tl
    for i, uid in rough:
        t = times[i]
        if t not in obs:
            continue
        states = [_player(f, uid) for f in fs]
        scope = _standalone(fs, times, states, i)
        if not scope:
            continue
        a, b = scope
        if not _whole_group(fs, states, uid, teams, a, b, reg, scale):
            continue
        lo = a
        hi = b

        def unlocated(j):
            return (
                states[j].get("method") == MISSING
                and states[j].get("position") is None
                and _safe(states[j])
                and abs(times[j] - t) <= 5000
            )

        while lo > 0 and unlocated(lo - 1):
            lo -= 1
        while hi + 1 < len(fs) and unlocated(hi + 1):
            hi += 1
        if times[a] - times[lo] < 750 or times[hi] - times[b] < 750:
            continue
        if not _continuous(raw, fs, states, times, lo, hi, barriers, obs, ticks):
            continue
        segment = ticks[bisect_left(ticks, times[lo]) : bisect_right(ticks, times[hi])]
        if (
            not segment
            or obs[t].get("segment_id") is None
            or any(
                obs[q].get("segment_id") != obs[t]["segment_id"]
                or list(obs[q].get("roi_px", ())) != list(rect)
                for q in segment
            )
            or any(q - p > 150 for p, q in pairwise(segment))
        ):
            continue
        aliases = _aliases(
            obs,
            segment,
            t,
            states[i]["observation_ids"],
            uid,
            teams[uid],
            surface,
            reg,
            scale,
        )
        if (
            not aliases
            or dist(aliases[0][1]["center_plot"], states[i]["position"]) > 0.25
        ):
            continue
        extra = {v["detection_id"] for _, v in aliases[1:]}
        if any(
            extra.intersection(p.get(k, ()))
            for f in fs[lo : hi + 1]
            for p in f["players"]
            for k in ("observation_ids", "identity_support_ids", "support_ids")
        ):
            continue
        if any(
            v and v.get("player_uid") == uid and times[lo] <= v["video_ms"] <= times[hi]
            for v in raw.get("spike_carrier_samples", {}).values()
        ):
            continue
        if any(
            (obs[q].get("pov_nameplate") or {}).get("player_uid") == uid
            for q in segment
        ):
            continue
        refs = _opening_refs(tl, uid, source, times[lo])
        if not refs:
            continue
        # Inspect only the two ends of the uninterrupted gap and the existing island.
        stamps = [
            q
            for q in segment
            if q - segment[0] <= 800
            or segment[-1] - q <= 800
            or times[a] <= q <= times[b]
        ]
        yield dict(
            timeline=tl,
            uid=uid,
            a=a,
            b=b,
            i=i,
            lo=lo,
            hi=hi,
            states=states,
            stamps=stamps,
            segment=segment,
            weak=aliases,
            refs=refs,
            scale=scale,
            reg=reg,
        )


def competition(img, bank, centers):
    cy, cx = np.mean([c[0:2][::-1] for c in centers], 0).round().astype(int)
    dy, dx = np.mgrid[-8:9, -8:9]
    disk = dx * dx + dy * dy <= 8**2
    dx, dy = dx[disk][None, :], dy[disk][None, :]
    px, py = np.array(centers, dtype=float).T[:2]
    gy, gx = np.mgrid[-24:25, -22:23]
    gy = gy.ravel() + cy
    gx = gx.ravel() + cx
    distc = np.min(
        (gy[:, None] - py[None, :]) ** 2 + (gx[:, None] - px[None, :]) ** 2, 1
    )
    keep = distc <= 11**2
    gx = gx[keep, None]
    gy = gy[keep, None]
    x, y = gx + dx, gy + dy
    vis = np.ones_like(x, dtype=bool)
    for cx, cy, *_ in centers:
        vis &= (x - cx) ** 2 + (y - cy) ** 2 > 9.25**2
    cnt = vis.sum(1)
    i = cnt >= 18
    if not i.any():
        return {}
    if min(x.min(), y.min()) < 0 or x.max() >= img.shape[1] or y.max() >= img.shape[0]:
        return {}
    pix = img[y[i], x[i]].astype(np.float32)
    cnt = cnt[i]
    vis = vis[i]
    gx = gx[i]
    gy = gy[i]
    res = {}
    for u, templ in bank.items():
        dif = np.abs(pix - templ[10 + dy, 10 + dx])
        loss = ((np.minimum(dif, 95).mean(axis=2) * vis).sum(1) + 8 * 30) / (cnt + 8)
        i = int(np.argmin(loss))
        res[u] = (float(loss[i]), int(gx[i, 0]), int(gy[i, 0]), int(cnt[i]))
    return {
        u: dict(
            loss=round(best, 2),
            margin=round(min(v[0] for a, v in res.items() if a != u) - best, 2),
            xy=[xx, yy],
            n=n,
        )
        for u, (best, xx, yy, n) in res.items()
    }


def _background_margin(img, empty, bank, uid, centers, result):
    """Compare the exposed pixels with the same site once the group has moved away."""
    x, y = result["xy"]
    dy, dx = np.mgrid[-8:9, -8:9]
    mask = dx * dx + dy * dy <= 8**2
    for a, b, *_ in centers:
        mask &= (x + dx - a) ** 2 + (y + dy - b) ** 2 > 9.25**2
    dx, dy = dx[mask], dy[mask]
    if len(dx) < 35:
        return None
    actual = img[y + dy, x + dx].astype(np.float32)
    diff = float(
        np.abs(actual - empty[y + dy, x + dx]).mean()
        - np.abs(actual - bank[uid][10 + dy, 10 + dx]).mean()
    )
    if diff < 10 or float(actual.std()) < 25:
        return None
    return round(diff, 2)


def _peer_points(c, t):
    """Project the four visible teammates to the same pixels as the template search."""
    fs, _, index, *_ = c["timeline"]
    points = {}
    for u in sorted(c["refs"]):
        if u == c["uid"]:
            continue
        p = _player(fs[index[t]], u)
        if not _safe(p) or not valid_point(p.get("position")):
            return {}
        points[u] = native_point(p["position"], c["reg"], c["scale"])
    return points


def _relative(c, t, pals, result):
    """Recompute the offset and reject an unsupported or non-unique cover."""
    fs, times, index, *_ = c["timeline"]
    xy = result["xy"]
    near = min(pals, key=lambda u: dist(pals[u], xy))
    if not _directish(_player(fs[index[t]], near)) or dist(pals[near], xy) > 9:
        return None
    if not times[c["a"]] <= t <= times[c["b"]]:
        nearest = sorted(dist(x, xy) for x in pals.values())
        if (
            nearest[1] - nearest[0] < 2
            or result["loss"] > 20
            or result["n"] < 35
            or result["margin"] < 4
        ):
            return None
        empty = _opposite(c, t)
        if any(
            valid_point(q.get("position"))
            and dist(native_point(q["position"], c["reg"], c["scale"]), xy) <= 20
            for q in fs[index[empty]]["players"]
        ):
            return None
    return near, [float(x - y) for x, y in zip(xy, pals[near], strict=True)]


def _opposite(c, t):
    return c["segment"][-1] if t < c["timeline"][1][c["a"]] else c["segment"][0]


def _sample(c, t, images, bank):
    times = c["timeline"][1]
    uid = c["uid"]
    img = images[t][1]
    centers = []
    pals = _peer_points(c, t)
    if len(pals) != 4:
        return None
    for u, point in pals.items():
        fit = _cover(img, bank[u], point)
        if fit and fit[2] > 0.60:
            centers.append(fit)
        else:
            centers.append((*map(round, point), 0.0))
    if sum(z[2] > 0.60 for z in centers) < 2:
        return None
    res = competition(img, bank, centers).get(uid)
    if not res:
        return None
    relative = _relative(c, t, pals, res)
    if relative is None:
        return None
    res.update(t=t, peer=relative[0], offset=relative[1])
    if times[c["a"]] <= t <= times[c["b"]]:
        return res
    gain = _background_margin(img, images[_opposite(c, t)][1], bank, uid, centers, res)
    if gain is None:
        return None
    res["background_margin"] = gain
    return res


def peer_ids(c, fit, checks):
    """List the exact observations used by both shoulders and every fitted frame."""
    fs, times, index, *_ = c["timeline"]
    peer = fit["peer"]
    for v in fit["before"] + checks + fit["after"]:
        q = _player(fs[index[v["t"]]], peer)
        yield from q.get("observation_ids") or q.get("support_ids", ())
    for t in c["stamps"]:
        if times[c["a"]] <= t <= times[c["b"]]:
            yield from _player(fs[index[t]], peer)["observation_ids"]


def verified_samples(c, track, checks):
    """Rebind recorded template results to their native pixels before refitting.

    The replay has measured losses, pixel counts and margins, not the crops.
    Recompute every geometric condition and reapply the visual thresholds.
    """
    times = c["timeline"][1]
    start, stop = times[c["a"]], times[c["b"]]
    width, height = (round(x * c["scale"]) for x in c["reg"]["rect"][2:])
    samples = []
    for side, rows in enumerate((track.get("before"), checks, track.get("after"))):
        if not isinstance(rows, (tuple, list)) or len(rows) < 3:
            return None
        for row in rows:
            if not isinstance(row, dict):
                return None
            t = row.get("t")
            if (
                t not in c["stamps"]
                or (samples and t <= samples[-1]["t"])
                or (0 if t < start else 2 if t > stop else 1) != side
                or row.get("peer") != track.get("peer")
            ):
                return None
            xy, offset = row.get("xy"), row.get("offset")
            if any(
                not isinstance(v, (tuple, list)) or len(v) != 2 for v in (xy, offset)
            ):
                return None
            if (
                not all(type(x) is int for x in xy)
                or not (8 <= xy[0] < width - 8 and 8 <= xy[1] < height - 8)
                or type(row.get("n")) is not int
                or not 18 <= row["n"] <= 197
            ):
                return None
            scores = [row.get("loss"), row.get("margin"), *offset]
            if side != 1:
                scores.append(row.get("background_margin"))
            if any(type(x) not in (int, float) or not isfinite(x) for x in scores):
                return None
            if (
                not 0 <= row["loss"] < 25
                or row["margin"] < 2
                or side != 1
                and row["background_margin"] < 10
            ):
                return None
            pals = _peer_points(c, t)
            relative = _relative(c, t, pals, row) if len(pals) == 4 else None
            if (
                not relative
                or relative[0] != row["peer"]
                or dist(relative[1], offset) > 1e-6
            ):
                return None
            samples.append(row)
    return samples


def _fit(samples, start, stop):
    """Estimate a stable offset to the same peer on both sides, never a second identity claim."""
    before = [m for m in samples if m["t"] < start]
    after = [m for m in samples if m["t"] > stop]
    if (
        min(len(before), len(after)) < 3
        or len({m["peer"] for m in before + after}) != 1
    ):
        return None

    def anchor(side):
        if side[-1]["t"] - side[0]["t"] < 200 or any(
            not 0 < q["t"] - p["t"] <= 300 for p, q in pairwise(side)
        ):
            return None
        offset = [median(vals) for vals in zip(*(m["offset"] for m in side))]
        if any(dist(offset, m["offset"]) > 3 for m in side):
            return None
        return median(m["t"] for m in side), offset

    first = anchor(before)
    last = anchor(after)
    if first is None or last is None or dist(first[1], last[1]) > 9:
        return None
    return dict(
        peer=before[0]["peer"], first=first, last=last, before=before, after=after
    )


def _offset(fit, t):
    a, pa = fit["first"]
    b, pb = fit["last"]
    return [x + (y - x) * (t - a) / (b - a) for x, y in zip(pa, pb)]


def _clear(raw, c, fit, surface):
    fs, times, index, teams, obs, ticks, barriers = c["timeline"]
    uid, reg, scale = c["uid"], c["reg"], c["scale"]
    u = fit["peer"]
    peers = [_player(f, u) for f in fs]
    lo, hi = index[fit["before"][0]["t"]], index[fit["after"][-1]["t"]]
    if not _continuous(raw, fs, peers, times, lo, hi, barriers, obs, ticks):
        return False
    if any(
        not _directish(peers[j]) or (j > lo and peers[j].get("break_before"))
        for j in range(lo, hi + 1)
    ):
        return False
    roles = {p["player_uid"]: p["agent"].casefold() for p in raw["roster"]}
    mirrors = [k for k, v in roles.items() if k != uid and v == roles[uid]]
    for j in range(lo, hi + 1):
        f = fs[j]
        p = peers[j]
        center = native_point(p["position"], reg, scale)
        near = 0
        for q in f["players"]:
            v = q["player_uid"]
            if v == uid or v == u:
                continue
            if v in mirrors:
                if (
                    not _directish(q)
                    or q.get("identity_status") != "assigned"
                    or dist(native_point(q["position"], reg, scale), center) < 36
                ):
                    return False
            if not valid_point(q.get("position")):
                continue
            distance = dist(native_point(q["position"], reg, scale), center)
            if teams[v] == teams[uid] and distance < 36 and _safe(q):
                near += 1
            if teams[v] != teams[uid] and distance < 21:
                return False
        if near < 2:
            return False
        if times[j] in obs:
            for d in obs[times[j]]["detections"]:
                z = d.get("visual_identity_scores", {})
                if (
                    z.get(uid, 0) >= 0.15
                    and max(z, key=z.get, default=None) == uid
                    and valid_point(d.get("center_plot"))
                    and surface.distance_at(d["center_plot"]) <= 1.5
                    and dist(native_point(d["center_plot"], reg, scale), center) > 18
                ):
                    return False
    return True


def _path(c, fit, samples):
    fs, times, index, teams, obs, ticks, barriers = c["timeline"]
    a, b = c["a"], c["b"]
    scale, reg = c["scale"], c["reg"]
    u = fit["peer"]
    root_times = [t for t in c["stamps"] if times[a] <= t <= times[b]]
    if len(root_times) < 5:
        return None
    points = []
    for t in root_times:
        p = _player(fs[index[t]], u)
        if p.get("method") != DIRECT or p.get("identity_candidates") != [u]:
            return None
        ids = p["observation_ids"]
        ds = [d for d in obs[t]["detections"] if d["detection_id"] in ids]
        if len(ds) != 1 or ds[0].get("visual_identity_scores", {}).get(u, 0) < 0.85:
            return None
        if ds[0].get("visual_team_uid") != teams[u] or ds[0].get("shared_uids"):
            return None
        points.append(
            [
                x + y
                for x, y in zip(
                    native_point(p["position"], reg, scale), _offset(fit, t)
                )
            ]
        )
    # Fit only the existing short run. The rest of the unlocated segment stays untouched.
    start, stop = times[a], times[b]
    diffs = np.array([(t - start) / (stop - start) for t in root_times])
    coeff = np.linalg.lstsq(
        np.column_stack([np.ones_like(diffs), diffs]), np.array(points), rcond=None
    )[0]

    def line_px(t):
        return list(coeff[0] + coeff[1] * (t - start) / (stop - start))

    if any(dist(line_px(t), p) > 8 for t, p in zip(root_times, points)):
        return None

    def path(t):
        return plot_point(line_px(t), reg, scale)

    if dist(path(start), path(stop)) > SPEED * (stop - start):
        return None
    checks = [
        m
        for m in samples
        if start <= m["t"] <= stop
        and m["peer"] == u
        and m["margin"] >= 2
        and m["loss"] < 25
        and dist(line_px(m["t"]), m["xy"]) <= 11
    ]
    if len(checks) < 3 or checks[-1]["t"] - checks[0]["t"] < 150:
        return None
    return path, checks


def _estimate(raw, c, images, surface, report, window):
    uid, reg, scale = c["uid"], c["reg"], c["scale"]
    fs, times, index, teams, obs, ticks, barriers = c["timeline"]
    a, b = c["a"], c["b"]
    stamps = (
        set(c["stamps"])
        | {t for rr in c["refs"].values() for t, d in rr}
        | {t for t, d in c["weak"]}
    )
    width, height = reg["rect"][2:]
    expected = round(height * scale), round(width * scale), 3
    if any(
        t not in images
        or not isfinite(images[t][0])
        or abs(images[t][0] - t) > 1
        or getattr(images[t][1], "shape", None) != expected
        for t in stamps
    ):
        report["status"] = "missing_or_inconsistent_media"
        return []
    bank, refs = aligned_bank(c["refs"], images, scale)
    if len(bank) != 5 or uid not in bank:
        report["status"] = "insufficient_templates"
        return []
    side = int(np.argmax(np.median([rim(p) for p in bank.values()], axis=0)))
    if any(
        rim(p)[side] < 15 or rim(p)[side] < 1.5 * rim(p)[1 - side]
        for p in bank.values()
    ):
        report["status"] = "inconsistent_colours"
        return []
    for t, d in c["weak"]:
        p = _patch(images[t][1], [v * scale - 0.5 for v in d["center_px"]])
        if (
            p is None
            or max(rim(p)) > 5
            or cv2.minMaxLoc(
                cv2.matchTemplate(
                    p[2:19, 2:19], bank[uid][4:17, 4:17], cv2.TM_CCOEFF_NORMED
                )
            )[1]
            >= 0.5
        ):
            report["status"] = "plausible_original_portrait"
            return []
    samples = [v for t in c["stamps"] if (v := _sample(c, t, images, bank))]
    fit = _fit(samples, times[a], times[b])
    if not fit:
        report["status"] = "no_unique_occluder"
        return []
    peer = fit["peer"]
    report.update(
        left_count=len(fit["before"]), right_count=len(fit["after"]), peer=peer
    )
    if not _clear(raw, c, fit, surface):
        report["status"] = "identity_or_boundary_conflict"
        return []
    evidence = _path(c, fit, samples)
    if not evidence:
        report["status"] = "no_local_support"
        return []
    path, checks = evidence
    report.update(
        near_hits=len(checks),
        track=fit,
        checks=checks,
        ref_ids=refs,
        marker_ids=[d["detection_id"] for _, d in c["weak"]],
    )
    ids = list(dict.fromkeys([*refs[uid], *peer_ids(c, fit, checks)]))
    changes = []
    for j in range(a, b + 1):
        old = c["states"][j]
        xy = path(times[j])
        if not valid_point(xy):
            return []
        error = surface.distance_at(xy)
        if error is None or not isfinite(error) or error > 0.75:
            report["status"] = "outside_surface"
            return []
        state = dict(old)
        retire_measurements(old, state)
        state.update(
            position=xy,
            position_source="interpolated",
            identity_status="ambiguous",
            method=METHOD,
            identity_candidates=[uid],
            support_ids=list(ids),
            partial_portrait_pts=[fit["before"][-1]["t"], fit["after"][0]["t"]],
            uncertainty={
                "radius_percent": max(
                    8.0, old.get("uncertainty", {}).get("radius_percent", 0)
                )
            },
        )
        changes.append(
            dict(player_uid=uid, video_ms=times[j], replacement=state, window_id=window)
        )
    if carrier_conflict(raw, uid, changes):
        report["status"] = "carrier_conflict"
        return []
    report["status"] = "proposed"
    return changes


def propose_background_squads(
    raw, routes, *, source, surface, media=None, read=None, _timeline=None
):
    """Submit optional whole groups to central review. Never remove an input detection."""
    out = dict(windows=[], proposals=[], considered=0, proposed=0)
    pending = list(candidates(raw, routes, source, surface, _timeline))
    if not pending:
        return out
    wanted = sorted(
        {t for c in pending for t in c["stamps"]}
        | {t for c in pending for rs in c["refs"].values() for t, d in rs}
        | {t for c in pending for t, d in c["weak"]}
    )
    images = registered_crops(source, media, wanted, pending[0]["scale"], read)
    for c in pending:
        times = c["timeline"][1]
        window = len(out["windows"])
        report = dict(
            player_uid=c["uid"],
            start_ms=times[c["a"]],
            end_ms=times[c["b"]],
            status="insufficient_evidence",
        )
        out["windows"].append(report)
        out["proposals"].extend(_estimate(raw, c, images, surface, report, window))
    out.update(
        considered=len(out["windows"]),
        proposed=sum(r["status"] == "proposed" for r in out["windows"]),
    )
    return out
