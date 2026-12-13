"""Resolve overlapping same-team portraits from native pixels. No reference positions."""

from math import dist, ceil
import numpy as np
from .trajectory_observer_index import _allowed
from .trajectory_surface_evidence import _ordinary
from .trajectory_carrier_visual import yellow
from .trajectory_v2 import SPEED
from .trajectory_surface_evidence import _protected
from .trajectory_edge_sites import reaches_surface
from collections import defaultdict

FIELDS = ("identity_support_ids", "support_ids", "native_neighbor_ids")


def excluded(s, surface, roots):
    downstream = defaultdict(set)
    bad = set(roots)
    for t in s.ot:
        for p in s.tm[t]["players"]:
            ids = p.get("observation_ids", ())
            if not ids:
                continue
            for oid in ids:
                if oid not in s.dets or not reaches_surface(
                    s.dets[oid][1].get("center_plot"), surface
                ):
                    bad.add(oid)
            for key in FIELDS:
                for ref in p.get(key, ()):
                    downstream[ref].update(ids)
    todo = list(bad)
    while todo:
        for oid in downstream[todo.pop()] - bad:
            bad.add(oid)
            todo.append(oid)
    return bad


def disk(r):
    y, x = np.mgrid[-ceil(r) : ceil(r) + 1, -ceil(r) : ceil(r) + 1]
    return x[x * x + y * y <= r * r], y[x * x + y * y <= r * r]


def loss(a, b):
    return np.abs(a - b).mean(-1)


def centered(a):
    return a - a.mean(-1, keepdims=True)


def nccs(p, ref, use):
    n = np.maximum(1.0, use.sum(1))

    def off(v):
        return (v - (v * use[:, :, None]).sum(1)[:, None, :] / n[:, None, None]) * use[
            :, :, None
        ]

    a = off(p)
    b = off(ref[None, :, :])
    return (a * b).sum((1, 2)) / np.sqrt(
        np.maximum(1.0, (a * a).sum((1, 2)) * (b * b).sum((1, 2)))
    )


def locate_front(q, t, u):
    s = q.s
    p = s.player(t, u)
    ids = p.get("observation_ids", ())
    if _protected(p) or not p.get("position") or len(ids) != 1 or u not in q.bank:
        return
    oid = ids[0]
    if not _allowed(s, u, oid) or u not in s.owners[oid]:
        return
    ts, d = s.dets[oid]
    if (
        ts != t
        or not _ordinary(d)
        or d.get("visual_team_uid") != q.team
        or d.get("detector_score", 0) < 0.45
    ):
        return
    c = q.px(d["center_plot"])
    d0 = q.p
    if min(*c, q.w - c[0], q.w - c[1]) < 1.2 * d0:
        return
    dx, dy = disk(0.30 * d0)
    cx = round(c[0]) + dx
    cy = round(c[1]) + dy
    m = q.core & q.bank[u][1]
    if m.sum() < 35:
        return
    x, y = q.x[m], q.y[m]
    patch = q.crops[t][1][cy[:, None] + y, cx[:, None] + x].astype("f")
    r = q.bank[u][0][m]
    err = loss(patch, r).mean(1)
    fit = nccs(patch, r, np.ones(patch.shape[:2], dtype=bool))
    j = np.argmax(fit - 0.012 * err - 0.014 * np.hypot(dx, dy))
    if err[j] > 39 or fit[j] < 0.45:
        return
    return dict(
        uid=u,
        id=oid,
        px=int(cx[j]),
        py=int(cy[j]),
        fit=round(float(fit[j]), 3),
        mae=round(float(err[j]), 1),
        det=round(d["detector_score"], 3),
        vote=round(d["visual_identity_scores"].get(u, 0), 3),
    )


def candidates(q, t, f, front, *, radius=0.43):
    # Keep only visible inner-face pixels, well inside the nominal portrait.
    p = q.p
    dx, dy = disk(0.79 * p)
    msk = dx * dx + dy * dy >= 4
    dx, dy = dx[msk], dy[msk]
    cx = f["px"] + dx
    cy = f["py"] + dy
    core = q.core & q.common
    x, y = q.x[core], q.y[core]
    sx = cx[:, None] + x
    sy = cy[:, None] + y
    valid = (sx >= 0) & (sx < q.w) & (sy >= 0) & (sy < q.w)
    for g in front:
        valid &= (sx - g["px"]) ** 2 + (sy - g["py"]) ** 2 >= (radius * p) ** 2
    im = q.crops[t][1]
    px = im[sy.clip(0, q.w - 1), sx.clip(0, q.w - 1)].astype("f")
    valid &= ~yellow(px.reshape(-1, 3)).reshape(valid.shape)
    n = valid.sum(1)
    take = n >= 8
    if not take.any():
        return
    px, valid, n, cx, cy = px[take], valid[take], n[take], cx[take], cy[take]
    ref = q.template[core]

    def avg(v):
        return (v * valid).sum(1) / n

    d = loss(px, ref)
    err = avg(d)
    chroma = loss(centered(px), centered(ref))
    ce = avg(chroma)
    good = (
        (d <= 25)
        & (chroma <= 16)
        & (np.ptp(px, axis=2) >= 26)
        & (np.ptp(ref, axis=1) >= 26)
    ) & valid
    nch = good.sum(1)
    a = nccs(px, ref, valid)
    rivals = [u for u in q.bank if u != q.uid]
    other = np.stack([avg(loss(px, q.bank[u][0][core])) for u in rivals])
    margin = other.min(0) - err
    score = (
        a
        - 0.016 * err
        - 0.01 * ce
        + 0.006 * np.minimum(25, margin)
        + 0.004 * np.minimum(n, 40)
        + 0.012 * np.minimum(nch, 20)
    )
    possible = (a >= 0.4) & (err <= 40) & (margin >= 1)
    if not possible.any():
        return
    j = np.argmax(np.where(possible, score, -np.inf))
    xy = [(int(v) + 0.5) * 100 / q.w for v in (cx[j], cy[j])]
    return dict(
        t=t,
        peer=f["uid"],
        pos=xy,
        xy=[int(cx[j]), int(cy[j])],
        front=f,
        core=int(n[j]),
        rival=rivals[int(np.argmin(other[:, j]))],
        fit=round(float(a[j]), 3),
        err=round(float(err[j]), 2),
        ce=round(float(ce[j]), 2),
        nch=int(nch[j]),
        lead=round(float(margin[j]), 2),
        score=round(float(score[j]), 3),
    )


def strong(r):
    return (
        r["core"] >= 10
        and r["fit"] >= 0.75
        and r["err"] <= 26
        and r["ce"] <= 14
        and r["nch"] >= 5
        and r["lead"] >= 10
    )


def runs(s, uid, hits):
    """Require repeated independent times on one foreground and plausible motion."""
    groups = defaultdict(list)
    for r in sorted(hits, key=lambda r: r["t"]):
        if not strong(r):
            continue
        peer = r["peer"]
        bucket = groups[peer]
        if bucket and bucket[-1][-1]["t"] == r["t"]:
            continue
        prev = bucket[-1][-1] if bucket else None
        if (
            not prev
            or r["t"] - prev["t"] > 250
            or (dist(r["pos"], prev["pos"]) > SPEED * (r["t"] - prev["t"]) + 1e-6)
        ):
            bucket.append([])
        bucket[-1].append(r)
    out = []
    for peer, chunks in groups.items():
        for series in chunks:
            a, b = series[0]["t"], series[-1]["t"]
            if len(series) < 5 or b - a < 300:
                continue
            times = s.times[s.index[a] : s.index[b] + 1]
            if s.continuous(times, uid) and s.continuous(times, peer):
                out.append(dict(uid=uid, peer=peer, start=a, end=b, witnesses=series))
    return out


def visible_witnesses(q, surface, blocked):
    """Return image evidence only, after validating the supplied reference gallery."""
    if not q.bank or any(blocked.intersection(a[2]) for a in q.bank.values()):
        return []
    s = q.s
    hits = []
    for u, (_, _, ids) in q.bank.items():
        for oid in ids:
            stamp, d = s.dets[oid]
            p = s.player(stamp, u)
            if (
                p.get("method") != "v2_track_assignment"
                or not reaches_surface(d.get("center_plot"), surface)
                or not reaches_surface(p.get("position"), surface)
            ):
                return []
    for t in q.ticks:
        if _protected(s.player(t, q.uid)):
            continue
        front = [
            a
            for u in q.members
            if u != q.uid
            and (a := locate_front(q, t, u))
            and a["id"] not in blocked
            and reaches_surface(s.dets[a["id"]][1]["center_plot"], surface)
        ]
        for a in front:
            r = candidates(q, t, a, front)
            if r and strong(r) and reaches_surface(r["pos"], surface):
                hits.append(r)
    return runs(s, q.uid, hits)
