"""Refine a V2 interpolation with a chain of unclaimed portrait centers.

The observed endpoints remain fixed. Interior centers are spatial evidence
only. The original observation ownership and identity decisions never change.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import dist, inf, sqrt

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .companion_prior import _safe
from .physical_paths import _bad, _SPEED
from .portal_return import _owned
from .recovery_guards import portrait_evidence
from .weak_observation import _grid


@dataclass(frozen=True)
class _Cue:
    t: float
    xy: list
    oid: str
    reward: float
    leading: float


def _brackets(raw, rows, times, uid, evidence):
    def estimated(i):
        p = rows[i][uid]
        return (
            p.get("method") == "v2_bracket"
            and p.get("position_source") == "interpolated"
        )

    for yes, group in groupby(range(len(rows)), estimated):
        if not yes:
            continue
        indices = list(group)
        a, b = indices[0] - 1, indices[-1] + 1
        if a < 0 or b >= len(rows) or times[b] - times[a] < 400:
            continue
        if not all(_owned(rows[i], times[i], uid, evidence) for i in (a, b)):
            continue
        support = {rows[i][uid]["observation_ids"][0] for i in (a, b)}
        if len(support) != 2 or any(
            p.get("observation_ids")
            or not valid_point(p.get("position"))
            or len(p.get("support_ids", ())) != 2
            or set(p["support_ids"]) != support
            for p in (rows[i][uid] for i in indices)
        ):
            continue
        # A route interpolation can hide a measurement or break in the
        # original tracker. Neither may be overwritten by a new estimate.
        if any(
            p.get("break_before")
            or p.get("boundary_reason")
            or (
                i < b
                and (p.get("observation_ids") or p.get("position_source") == "observed")
            )
            for i in range(a + 1, b + 1)
            for p in raw["frames"][i]["players"]
            if p["player_uid"] == uid
        ):
            continue
        yield a, b


def _score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _cues(tick, uid, ev, surface, claimed, left, right):
    t = tick["video_ms"]
    for d in tick["detections"]:
        oid = d["detection_id"]
        xy = d.get("center_plot")
        score = d.get("detector_score", 0)
        if (
            oid in claimed
            or not oid
            or d.get("casualty_evidence")
            or d.get("shared_uids")
            or d.get("mirror_candidate")
            or d.get("visual_team_uid") != ev.teams[uid]
            or not ev.allows(t, oid, uid)
            or not valid_point(xy)
            or not _score(score)
            or score < 0.4
            or surface.distance_at(xy) > 0.55
            or any(
                dist(xy, tip.xy) > 0.8 + _SPEED * abs(t - tip.t)
                for tip in (left, right)
            )
        ):
            continue
        scores = d.get("visual_identity_scores")
        if not isinstance(scores, dict) or not all(map(_score, scores.values())):
            continue
        vote = scores.get(uid, 0)
        if vote <= 0.001:
            continue
        rival = max((v for u, v in scores.items() if u != uid), default=0)
        if rival >= 0.5:
            continue
        reward = score * vote / sqrt(vote + rival)
        yield _Cue(t, xy, oid, reward, vote if vote > rival else 0)


def _chain(left, cues, right):
    """Maximize cumulative visual evidence along one feasible temporal path."""
    if len(cues) < 3:
        return []
    # Two leading readings at one instant cannot disambiguate the target.
    leading = [c.t for c in cues if c.leading >= 0.2]
    if len(leading) != len(set(leading)):
        return []
    nodes = [left, *cues, right]
    score, parent = [0.0], [-1]
    for i, v in enumerate(nodes[1:], 1):
        best, source = -inf, -1
        for k in range(i):
            u = nodes[k]
            dt = v.t - u.t
            if dt <= 0:
                continue
            step = dist(u.xy, v.xy)
            if step > 0.8 + _SPEED * dt:
                continue
            # Penalize excursions above normal running speed. Raster jitter
            # is allowed here and checked against strict limits in the output.
            trial = score[k] + v.reward - 0.05 * max(0, step - 0.005 * dt)
            if trial > best:
                best, source = trial, k
        score.append(best)
        parent.append(source)
    if score[-1] <= 0:
        return []
    path = []
    i = parent[-1]
    while i > 0:
        path.append(nodes[i])
        i = parent[i]
    if len(path) < 3 or path[0].t - path[-1].t < 200:
        return []
    return path[::-1]


def _estimate(surface, times, old, chain):
    stamps = [c.t for c in chain]
    target = np.column_stack(
        [np.interp(times, stamps, [c.xy[i] for c in chain]) for i in range(2)]
    )
    # Smooth deviations from the chord, then pin both observations exactly.
    t = np.asarray(times)
    u = ((t - t[0]) / (t[-1] - t[0]))[:, None]
    chord = old[0] + u * (old[-1] - old[0])
    residual = gaussian_filter1d(
        target - chord, 110 / np.median(np.diff(t)), axis=0, mode="nearest"
    )
    path = chord + residual - (1 - u) * residual[0] - u * residual[-1]
    correction = path - old
    correction[[0, -1]] = 0
    peak = np.linalg.norm(correction, axis=1).max()
    if peak < 0.02:
        return
    # Stay between the two hypotheses, within one typical portrait diameter.
    weight = min(0.5, 4 / peak)
    for scale in (1, 0.75, 0.5, 0.25):
        trial = (old + weight * scale * correction).tolist()
        if all(map(valid_point, trial)) and not _bad(surface, times, trial):
            return trial[1:-1]


def proposals(raw, route, source, *, previous):
    """Propose position-only estimates on complete, unresolved brackets."""
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, observations, _ = _grid(raw, route, source)
    frames = route["frames"]
    ev = portrait_evidence(raw)
    ticks = {x["video_ms"]: x for x in observations}
    reserved = {
        (w["player_uid"], p["video_ms"])
        for w in previous["accepted"]
        for p in w["points"]
    }
    protected_times = {t for _, t in reserved}
    claimed = {
        oid
        for stream in (raw["frames"], frames)
        for f in stream
        for p in f["players"]
        for key in ("observation_ids", "support_ids", "identity_support_ids")
        for oid in p.get(key, ())
    }
    surface = None
    chains = []
    uses = Counter()
    for uid, person in roster.items():
        if not person.get("team_uid") or not person.get("agent"):
            continue
        for a, b in _brackets(raw, rows, times, uid, ev):
            if not all(valid_minimap_frame(f) for f in frames[a : b + 1]):
                continue
            if not _safe(
                raw, frames, rows, times, {uid}, a, b, ev, reserved, uid, a + 1, b - 1
            ):
                continue
            if surface is None:
                surface = load(source, frames)
                if surface is None:
                    return []
            left, right = (
                _Cue(times[i], rows[i][uid]["position"], "", 0, 0) for i in (a, b)
            )
            cues = [
                c
                for t in times[a + 1 : b]
                if t in ticks and t not in protected_times
                for c in _cues(ticks[t], uid, ev, surface, claimed, left, right)
            ]
            path = _chain(left, cues, right)
            if path:
                chains.append((uid, a, b, left, path, right))
                uses.update(c.oid for c in path)
    # Ambiguous evidence cannot establish multiple missing portraits.
    out = []
    for uid, a, b, left, path, right in chains:
        witnesses = [c for c in path if c.leading >= 0.05]
        if (
            any(uses[c.oid] != 1 for c in path)
            or len(witnesses) < 2
            or witnesses[-1].t - witnesses[0].t < 100
            or max(c.leading for c in witnesses) < 0.2
        ):
            continue
        old = np.asarray([rows[i][uid]["position"] for i in range(a, b + 1)])
        estimate = _estimate(surface, times[a : b + 1], old, [left, *path, right])
        if estimate:
            out.append(
                dict(
                    player_uid=uid,
                    start_ms=times[a + 1],
                    end_ms=times[b - 1],
                    reason="unclaimed_portrait_bridge",
                    witness_ms=[c.t for c in witnesses],
                    anchor_ms=[left.t, right.t],
                    evidence_ids=[c.oid for c in path],
                    points=[
                        dict(video_ms=t, position=xy)
                        for t, xy in zip(times[a + 1 : b], estimate, strict=True)
                    ],
                )
            )
    return out
