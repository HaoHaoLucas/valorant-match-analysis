"""Match only exposed pixels against same-round, independently assigned portraits."""

from math import dist, ceil, floor
import warnings
import cv2
import numpy as np
from .alignment import valid_minimap_frame
from .trajectory_covered_visual import registered_crops
from .trajectory_observer_index import _allowed
from .trajectory_slot_visual import rim
from .trajectory_surface_evidence import _ordinary, _protected


def confirmed(scene, t, uid, floor=0.75):
    p = scene.player(t, uid)
    ids = p.get("observation_ids", ())
    if (
        len(ids) != 1
        or not p.get("position")
        or _protected(p)
        or not _allowed(scene, uid, ids[0])
    ):
        return None
    stamp, d = scene.dets[ids[0]]
    votes = d.get("visual_identity_scores", {})
    if (
        stamp == t
        and scene.owners[ids[0]] == [uid]
        and _ordinary(d)
        and d.get("visual_team_uid") == scene.teams[uid]
        and d.get("detector_score", 0) >= 0.60
        and votes.get(uid, 0) >= floor
        and all(score < votes[uid] for who, score in votes.items() if who != uid)
        and dist(p["position"], d["center_plot"]) <= 0.35
    ):
        return d


def ncc(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(
        (a * b).sum() / np.sqrt(max(1.0, float((a * a).sum() * (b * b).sum())))
    )


def yellow(px):
    b, g, r = px.astype(np.float32).T
    return (g > 153) & (r > 143) & (b < 0.72 * np.minimum(g, r))


class Search:
    """Use native pixels. Reject any transform except a registered square crop."""

    def __init__(self, s, site, read=None, *, excluded=frozenset()):
        self.s = s
        self.uid = site["uid"]
        self.team = s.teams[self.uid]
        self.members = [u for u in s.teams if s.teams[u] == self.team]
        self.start, self.end = site["start"], site["end"]
        self.ticks = [t for t in s.ot if self.start <= t <= self.end]
        self.p = s.src["avatar_diameter_px"]
        reg = s.src["registration"]
        x, y, self.w, h = reg["rect"]
        self.D = 100 * self.p / self.w
        self.bank = {}
        self.crops = {}
        scale = 100 / self.w
        try:
            transform = np.asarray(reg["homography"], dtype=float)
        except (TypeError, ValueError):
            return
        if (
            h != self.w
            or transform.shape != (3, 3)
            or not np.allclose(
                transform,
                [[scale, 0, -scale * x], [0, scale, -scale * y], [0, 0, 1]],
                atol=1e-5,
            )
        ):
            return
        stamps = [t for t in s.ot if self.start - 4000 <= t <= self.end + 4000]
        self.crops = registered_crops(s.src, s.src.get("media_path"), stamps, 1, read)
        if not self.crops:
            return
        a = ceil(0.45 * self.p)
        yy, xx = np.mgrid[-a : a + 1, -a : a + 1]
        idx = xx**2 + yy**2 <= (0.45 * self.p) ** 2
        self.x, self.y = xx[idx], yy[idx]
        self.core = self.x**2 + self.y**2 <= (0.35 * self.p) ** 2
        self.occlusion = {
            (t, u): self._occluders(t, u) for t in stamps for u in self.members
        }
        for u in self.members:
            if not any(s.player(t, u).get("life_state") == "alive" for t in self.ticks):
                continue
            refs = []
            samples = []
            unmasked = []
            for t in stamps:
                p = s.player(t, u)
                if (
                    u == self.uid
                    and self.start <= t <= self.end
                    or _protected(p)
                    or p.get("position_source") != "observed"
                    or s.tm[t].get("cut")
                    or not valid_minimap_frame(s.tm[t])
                ):
                    continue
                d = confirmed(s, t, u)
                if not d or d["detection_id"] in excluded:
                    continue
                x, y = self.px(d["center_plot"])
                if min(x, y, self.w - 1 - x, h - 1 - y) < self.p / 2:
                    continue
                values, mask = self._sample(t, (x, y), u)
                samples.append(np.where(mask[:, None], values, np.nan))
                unmasked.append(values)
                refs.append(d["detection_id"])
            if len(samples) < 5:
                self.bank.clear()
                return
            arr = np.stack(samples)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(arr, 0)
                mad = np.nanmedian(np.abs(arr - med), 0).mean(1)
            stable = (np.isfinite(arr[:, :, 0]).sum(0) >= max(2, 0.15 * len(arr))) & (
                mad < 35
            )
            # A permanently occluded competitor remains a possible impostor.
            # Compare its real median crop where no clean template was learned.
            med = np.where(stable[:, None], med, np.median(np.stack(unmasked), 0))
            self.bank[u] = (med, stable, refs)
        if len(self.bank) < 2 or self.uid not in self.bank:
            self.bank.clear()
            return
        # Rank all identities over the same exposed pixels of the stable target template.
        self.common = self.bank[self.uid][1]
        self.template = self.bank[self.uid][0]

    def px(self, xy):
        return tuple(v * self.w / 100 - 0.5 for v in xy)

    def _occluders(self, t, target):
        out = []
        s = self.s
        for u in self.members:
            p = s.player(t, u)
            if u == target or not p.get("position") or p.get("life_state") == "dead":
                continue
            d = confirmed(s, t, u, 0.5)
            if d:
                out.append((u, *self.px(d["center_plot"]), 0.52 * self.p))
            elif p.get("method") == "v2_track_assignment" and p.get("observation_ids"):
                other = s.dets.get(p["observation_ids"][0])
                if other and other[1].get("detector_score", 0) > 0.6:
                    out.append((u, *self.px(p["position"]), 0.49 * self.p))
        if s.spk:
            t0 = min(s.spk, key=lambda x: abs(t - x))
            if abs(t0 - t) < 120:
                out.append((None, *self.px(s.spk[t0]["center"]), 0.41 * self.p))
        return out

    def _mask(self, t, u, x, y):
        good = (x >= 0) & (y >= 0) & (x < self.w - 1) & (y < self.w - 1)
        for _, x0, y0, r in self.occlusion[t, u]:
            good &= (x - x0) ** 2 + (y - y0) ** 2 >= r * r
        return good

    def _sample(self, t, xy, u):
        x, y = xy[0] + self.x, xy[1] + self.y
        frame = self.crops[t][1]
        pixels = (
            cv2.remap(
                frame,
                x.astype("f").reshape(-1, 1),
                y.astype("f").reshape(-1, 1),
                cv2.INTER_LINEAR,
            )
            .reshape(-1, 3)
            .astype("f")
        )
        return pixels, self._mask(t, u, x, y) & ~yellow(pixels)

    def original(self, root):
        t, d = self.s.dets[root]
        return self.original_at(t, d["center_plot"])

    def original_at(self, t, xy):
        center = self.px(xy)
        a, m = self._sample(t, center, self.uid)
        m &= self.bank[self.uid][1]
        if (
            m.sum() < 60
            or min(*center, self.w - 1 - center[0], self.w - 1 - center[1]) < 10
        ):
            return {}
        b = self.template[m]
        crop = cv2.getRectSubPix(self.crops[t][1], (21, 21), center)
        return dict(
            rim=rim(crop),
            mae=float(np.abs(a[m] - b).mean()),
            fit=ncc(a[m], b),
            visible=int(m.sum()),
        )

    def core_at(self, t, xy):
        a, m = self._sample(t, self.px(xy), self.uid)
        m &= self.common & self.core
        if m.sum() < 5:
            return 0, 0.0, 0.0, 0.0
        a, b = a[m], self.template[m]
        return len(a), ncc(a, b), float(a.std(0).mean()), float(np.abs(a - b).mean())

    def at(self, t):
        s = self.s
        centers = [(u, x, y) for u, x, y, _ in self.occlusion[t, self.uid] if u]
        if not centers:
            return []
        # Only inspect nearby pixels, retaining every peer as a competing hypothesis.
        a = floor(0.69 * self.p)
        yy, xx = np.mgrid[-a : a + 1, -a : a + 1]
        circle = (xx * xx + yy * yy >= 4) & (xx * xx + yy * yy <= (0.69 * self.p) ** 2)
        candidates = np.zeros((self.w, self.w), bool)
        for _, x, y in centers:
            if min(x, y, self.w - x, self.w - y) > a + 1:
                candidates[round(y) + yy[circle], round(x) + xx[circle]] = True
        cy, cx = np.nonzero(candidates)
        mask = self.common
        x, y = cx[:, None] + self.x[mask], cy[:, None] + self.y[mask]
        use = self._mask(t, self.uid, x, y)
        im = self.crops[t][1]
        px = im[y.clip(0, self.w - 1), x.clip(0, self.w - 1)].astype("f")
        use &= ~yellow(px.reshape(-1, 3)).reshape(use.shape)
        keep = use.sum(1) >= 25
        if not keep.any():
            return []
        px, use, cx, cy = px[keep], use[keep], cx[keep], cy[keep]
        weights = use[:, :, None].astype("f")
        n = use.sum(1)

        def loss(ref):
            return (np.minimum(100.0, np.abs(px - ref[mask])) * weights).sum((1, 2)) / (
                3 * n
            )

        def residual(p):
            return (p - (p * weights).sum(1)[:, None, :] / n[:, None, None]) * weights

        a, b = residual(px), residual(self.template[mask][None, :, :])
        fit = (a * b).sum((1, 2)) / np.sqrt(
            np.maximum(1.0, (a * a).sum((1, 2)) * (b * b).sum((1, 2)))
        )
        mae = loss(self.template)
        lead = (
            np.min([loss(r[0]) for u, r in self.bank.items() if u != self.uid], 0) - mae
        )
        good = (fit >= 0.65) & (mae <= 38) & (lead >= 5)
        merit = (
            fit - 0.006 * mae + 0.005 * np.minimum(20, lead) + 0.001 * np.minimum(80, n)
        )
        free = [
            d
            for d in s.obs[t]["detections"]
            if not s.owners[d["detection_id"]]
            and _ordinary(d)
            and _allowed(s, self.uid, d["detection_id"])
            and d.get("visual_team_uid") == self.team
            and d.get("detector_score", 0) >= 0.25
        ]
        hits = []
        for j in np.argsort(-merit):
            if not good[j]:
                continue
            xy = [(float(v) + 0.5) * 100 / self.w for v in (cx[j], cy[j])]
            if any(dist(h["pos"], xy) < 0.45 * self.D for h in hits):
                continue
            size, f, sd, _ = self.core_at(t, xy)
            if size < 5 or sd < 25 or f < 0.60:
                continue
            peer = min(centers, key=lambda c: dist(c[1:], (cx[j], cy[j])))[0]
            d = min(free, key=lambda q: dist(q["center_plot"], xy), default=None)
            gap = dist(d["center_plot"], xy) / self.D if d else 1e6
            scores = d.get("visual_identity_scores", {}) if d else {}
            vote = scores.get(self.uid, 0)
            middle = (
                n[j] >= 35
                and size >= 15
                and gap <= 1 / 3
                and vote >= 0.55
                and all(
                    value < vote for name, value in scores.items() if name != self.uid
                )
            )
            if not middle and lead[j] < 8:
                continue
            hits.append(
                dict(
                    t=t,
                    pos=xy,
                    peer=peer,
                    hard=bool(lead[j] >= 8),
                    middle=bool(middle),
                    near=bool(gap <= 0.25),
                    anchor=d["detection_id"] if middle else None,
                    core=size,
                    fit=f,
                    margin=float(lead[j]),
                    visible=int(n[j]),
                )
            )
        return hits
