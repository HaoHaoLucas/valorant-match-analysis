"""Same-round portrait comparisons normalized to an 18-pixel avatar diameter."""

from itertools import pairwise
from math import dist

import cv2
import numpy as np
from .trajectory_slot_visual import _patch, _cover, rim, plot_point, crop_reader
from .media_digest import media_sha256
from pathlib import Path
from .trajectory_v2 import SPEED


def registered_square(reg):
    """Check that native crop pixels convert to plot units by scale and offset."""
    rect = (reg or {}).get("rect")
    if (
        not rect
        or len(rect) != 4
        or not all(isinstance(v, int) for v in rect)
        or min(rect[:2]) < 0
        or rect[2] <= 0
        or rect[2] != rect[3]
    ):
        return False
    x, y, w, _ = rect
    scale = 100 / w
    try:
        matrix = np.asarray(reg.get("homography"), dtype=float)
    except (TypeError, ValueError):
        return False
    return matrix.shape == (3, 3) and np.allclose(
        matrix, [[scale, 0, -scale * x], [0, scale, -scale * y], [0, 0, 1]], atol=1e-5
    )


def registered_crops(source, media, stamps, scale, read=None):
    """Read sparse groups only, with immutable media and native presentation times."""
    if read is None:
        if not media or not Path(media).is_file():
            return {}
        if media_sha256(media) != source.get("media_sha256"):
            raise ValueError(
                "Covered portrait video does not match the archived detector input"
            )
        read = crop_reader
    groups = []
    for t in sorted(set(stamps)):
        if not groups or t - groups[-1][-1] > 3000:
            groups.append([])
        groups[-1].append(t)
    result = {}
    for group in groups:
        images = read(media, group, source["registration"]["rect"], scale)
        for t in group:
            if t not in images or not abs(images[t][0] - t) <= 0.001:
                return {}
            result[t] = images[t]
    return result


def eligible(raw, routes, source, surface, *, team=None):
    reg = (source or {}).get("registration") or {}
    rect = reg.get("rect") or []
    diameter = (source or {}).get("avatar_diameter_px")
    return (
        surface is not None
        and raw.get("minimap_team_uid") is None
        and routes.get("minimap_team_uid") is None
        and bool(reg.get("homography"))
        and isinstance(diameter, (int, float))
        and 14 <= diameter <= 26
        and diameter == raw.get("avatar_diameter_px")
        and len(rect) == 4
        and all(isinstance(v, int) for v in rect)
        and min(rect[:2]) >= 0
        and min(rect[2:]) >= 4 * diameter
        and bool(source.get("media_sha256"))
        and raw.get("provenance", {}).get("media_sha256") == source["media_sha256"]
        and raw.get("map_uid") == source.get("map_id")
        and raw.get("roster") == routes.get("roster") == source.get("roster")
        and bool(raw.get("roster"))
        and all(
            p.get("agent")
            and (
                p["agent"].casefold() != "yoru"
                or team is not None
                and p.get("team_uid") not in (None, team)
            )
            for p in raw["roster"]
        )
    )


def glyph(img, xy):
    p = _patch(img, xy)
    if p is None:
        return None
    y, x = np.mgrid[-10:11, -10:11]
    r2 = x * x + y * y
    gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    z = gray[r2 <= 25]
    shell = gray[(r2 >= 25) & (r2 < 49)]
    return dict(
        white=float(np.mean(z > 170)),
        black=float(np.mean(shell < 70)),
        deviation=float(z.std()),
        rim=rim(p),
    )


def is_glyph(m):
    return (
        m is not None
        and m["white"] >= 0.25
        and m["black"] >= 0.75
        and m["deviation"] >= 60
    )


def refs12(refs):
    """Bound the number of distinct source frames per player."""
    return {
        u: [
            ss[i]
            for i in np.linspace(0, len(ss) - 1, min(len(ss), 12)).round().astype(int)
        ]
        for u, ss in refs.items()
    }


def aligned_bank(refs, images, scale):
    """Align each known portrait before computing the per-player median."""
    out = {}
    support = {}
    for uid, rs in refs.items():
        examples = []
        for t, d in rs:
            if t not in images or abs(images[t][0] - t) > 1:
                return {}, {}
            p = _patch(images[t][1], [v * scale - 0.5 for v in d["center_px"]], 25)
            if p is not None:
                examples.append((d["detection_id"], p))
        if len(examples) < 5:
            return {}, {}
        base = np.median(np.stack([p for _, p in examples]), 0).astype(np.uint8)
        aligned = []
        for did, patch in examples:
            c = cv2.matchTemplate(patch, base[5:20, 5:20], cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(c)
            if score > 0.65 and 3 <= x <= 7 and 3 <= y <= 7:
                aligned.append((did, patch[y - 3 : y + 18, x - 3 : x + 18]))
        if len(aligned) < 5:
            return {}, {}
        support[uid] = [d for d, p in aligned]
        out[uid] = np.median(np.stack([p for _, p in aligned]), 0).astype(np.uint8)
    return out, support


def measure(img, bank, peer, xy):
    """Compare rival visual identities on the portion outside one occluding portrait."""
    guess = _cover(img, bank[peer], xy)
    if guess is None:
        return None
    x, y, fac = guess
    if (
        min(x, y, img.shape[0] - y, img.shape[1] - x) < 22
        or not np.isfinite(fac)
        or fac < 0.52
    ):
        return None
    dy, dx = np.mgrid[-8:9, -8:9]
    disk = dx * dx + dy * dy <= 8**2
    dx, dy = dx[disk][None, :], dy[disk][None, :]
    gy, gx = np.mgrid[-12:13, -12:13]
    reg = gx * gx + gy * gy <= 12**2
    gx = gx[reg][:, None]
    gy = gy[reg][:, None]
    vx, vy = gx + dx, gy + dy
    vis = vx**2 + vy**2 >= 9.25**2
    cnt = vis.sum(1)
    ii = cnt >= 20
    if not ii.any():
        return None
    cnt = cnt[ii]
    vis = vis[ii]
    pix = img[y + vy[ii], x + vx[ii]].astype(np.float32)
    gx = gx[ii]
    gy = gy[ii]
    res = {}
    for u, templ in bank.items():
        dif = np.abs(pix - templ[10 + dy, 10 + dx])
        loss = ((np.minimum(dif, 95).mean(axis=2) * vis).sum(1) + 8 * 30) / (cnt + 8)
        i = int(np.argmin(loss))
        res[u] = (float(loss[i]), int(x + gx[i, 0]), int(y + gy[i, 0]), int(cnt[i]))
    return {
        u: dict(
            loss=round(best, 2),
            margin=round(min(v[0] for a, v in res.items() if a != u) - best, 2),
            xy=[xx, yy],
            n=n,
            peer_xy=[x, y],
            fac=round(float(fac), 3),
        )
        for u, (best, xx, yy, n) in res.items()
    }


def consistent_witness(row, detection, reg, scale):
    """Reconstruct the local search bounds and visible disk from a recorded match."""
    peer = row.get("peer_xy")
    xy = row.get("xy")
    if (
        any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in (peer, xy))
        or any(type(v) is not int for p in (peer, xy) for v in p)
        or type(row.get("n")) is not int
        or any(
            not isinstance(row.get(k), (int, float)) or not np.isfinite(row[k])
            for k in ("loss", "margin", "fac")
        )
        or not soft(row)
        or row["loss"] < 0
        or row["fac"] > 1
    ):
        return False
    width, height = (round(v * scale) for v in reg["rect"][2:])
    x, y = peer
    if min(x, y, width - x, height - y) < 22:
        return False
    expected = [round(v * scale - 0.5) for v in detection["center_px"]]
    if any(abs(a - b) > 3 for a, b in zip(peer, expected, strict=True)):
        return False
    dx, dy = xy[0] - x, xy[1] - y
    if dx**2 + dy**2 > 12**2:
        return False
    visible = sum(
        i**2 + j**2 <= 8**2 and (i + dx) ** 2 + (j + dy) ** 2 >= 9.25**2
        for i in range(-8, 9)
        for j in range(-8, 9)
    )
    return visible == row["n"]


def soft(v):
    return v["loss"] < 27 and v["margin"] > 5 and v["n"] >= 20 and v["fac"] >= 0.55


def hard(v):
    return soft(v) and v["n"] >= 35 and v["margin"] >= 6


def witness_track(rows, start, stop, reg, scale):
    """Fit only with strong exterior witnesses. Interior samples can veto the line."""
    rows = sorted(
        [
            r
            for r in rows
            if start - 750 <= r["t"] <= stop + 750
            and soft(r)
            and r.get("q", 0) >= 0.80
            and r.get("v", 0) >= 0.90
        ],
        key=lambda r: r["t"],
    )
    if len({r["peer"] for r in rows if hard(r)}) != 1:
        return None
    peer = next(r["peer"] for r in rows if hard(r))
    support = [r for r in rows if r["peer"] == peer]
    if len({r["t"] for r in support}) != len(support):
        return None
    before = [r for r in support if hard(r) and r["t"] < start]
    inside = [r for r in support if hard(r) and start <= r["t"] <= stop]
    after = [r for r in support if hard(r) and r["t"] > stop]
    if min(len(before), len(inside), len(after)) < 3:
        return None
    left, right = before[-1], after[0]
    a, b = left["t"], right["t"]
    if not a < start <= stop < b or start - a > 350 or b - stop > 350:
        return None
    pa, pb = plot_point(left["xy"], reg, scale), plot_point(right["xy"], reg, scale)

    def point(t):
        return [x + (y - x) * (t - a) / (b - a) for x, y in zip(pa, pb)]

    if dist(pa, pb) > SPEED * (b - a):
        return None
    narrow = [r for r in support if a <= r["t"] <= b]
    gaps = [right["t"] - left["t"] for left, right in pairwise(narrow)]
    if not gaps or max(gaps) > 700:
        return None
    errors = [dist(point(r["t"]), plot_point(r["xy"], reg, scale)) for r in narrow]
    if max(errors) > 1.5:
        return None
    return dict(
        peer=peer,
        start=a,
        stop=b,
        from_xy=pa,
        to_xy=pb,
        max_gap=max(gaps),
        max_deviation=max(errors),
        hard_counts=[len(before), len(inside), len(after)],
        narrow_count=len(narrow),
        support=support,
    )


def tail_track(rows, start, stop, reg, scale):
    """Use a dense run of independent witnesses. Never carry it back to the old anchor."""
    strong = sorted(
        [
            r
            for r in rows
            if start <= r["t"] <= stop and hard(r) and r["q"] >= 0.80 and r["v"] >= 0.90
        ],
        key=lambda r: r["t"],
    )
    if len(strong) < 8 or len({r["peer"] for r in strong}) != 1:
        return None
    if len({r["t"] for r in strong}) != len(strong) or strong[-1]["t"] != stop:
        return None
    a, b = strong[0]["t"], strong[-1]["t"]
    gaps = [v["t"] - p["t"] for p, v in pairwise(strong)]
    if b - a < 600 or max(gaps) > 250:
        return None
    pa, pb = (plot_point(r["xy"], reg, scale) for r in (strong[0], strong[-1]))
    if dist(pa, pb) > (b - a) * SPEED:
        return None
    errors = [
        dist(
            plot_point(r["xy"], reg, scale),
            [x + (y - x) * (r["t"] - a) / (b - a) for x, y in zip(pa, pb)],
        )
        for r in strong
    ]
    if max(errors) > 1.5:
        return None
    return dict(
        peer=strong[0]["peer"],
        start=a,
        stop=b,
        from_xy=pa,
        to_xy=pb,
        max_gap=max(gaps),
        max_deviation=max(errors),
        narrow_count=len(strong),
        support=strong,
    )


def is_background(patch, template):
    """Measure independent counterevidence for a short ambiguous detection burst."""
    if patch is None or max(rim(patch)) > 5:
        return False
    score = cv2.minMaxLoc(
        cv2.matchTemplate(patch[2:19, 2:19], template[4:17, 4:17], cv2.TM_CCOEFF_NORMED)
    )[1]
    return np.isfinite(score) and score < 0.35
