"""Experimental exclusive association on pre-recovery visual evidence.

The feature extractor has no reference inputs. Fit on separate, reviewed
detection keys only. Shared geometry is not a second exclusive identity.
The returned measurement and interpolation maps never modify the capture.
"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy.special import expit

from src.vod_enrichment import trajectory_v2 as v2
from src.vod_enrichment.alignment import valid_minimap_frame


FEATURES = (
    "portrait_mass", "quality", "other_player", "competing_center",
    "backward", "forward", "two_sided", "near_center", "portrait_motion",
)


def _rivals(scores, axis):
    """For each entry, the best *other* vote along that axis, preserving ties."""
    if scores.shape[axis] < 2:
        return np.zeros_like(scores)
    top = np.partition(scores, -2, axis=axis)
    best = np.take(top, [-1], axis=axis)
    second = np.take(top, [-2], axis=axis)
    return np.where(scores == best, second, best)


def _validate(raw):
    if raw.get("minimap_team_uid") is not None:
        raise ValueError("A full observer minimap is required")
    if (raw["provenance"].get("matched_replay_positions_used") is not False
            or raw["provenance"]["upstream"].get("old_positions_used") is not False
            or "killfeed_evidence" in raw):
        raise ValueError("Expected the unrecovered video evidence")
    if len({tuple(o.get("roi_px") or ()) for o in raw["observations"] if valid_minimap_frame(o)}) > 1:
        raise ValueError("Separate registrations before linking tracks")
    times = {f["video_ms"]: valid_minimap_frame(f) for f in raw["frames"]}
    seen = set()
    for obs in raw["observations"]:
        if times.get(obs["video_ms"]) != valid_minimap_frame(obs):
            raise ValueError("Detector view differs from native frame")
        for det in obs["detections"]:
            if (not valid_minimap_frame(obs) or not det["detection_id"] or det["detection_id"] in seen
                    or "visual_identity_scores" not in det or det.get("shared_uids")):
                raise ValueError("Expected unique, unmodified native detections")
            seen.add(det["detection_id"])


def _features(roster, epochs, batches):
    """At most three sampled neighbors per direction, using their actual PTS."""
    by_frame = []
    for i, samples in batches:
        xy = np.asarray([s.xy for s in samples], dtype=float).reshape(-1, 2)
        quality = np.asarray([s.quality for s in samples], dtype=float)[:, None]
        mass = np.asarray([[s.scores.get(u, 0.0) if epochs[u][i] is not None else 0.0
                            for u in roster] for s in samples], dtype=float).reshape(-1, len(roster))
        by_frame.append((xy, quality, mass))
    for k, (i, samples) in enumerate(batches):
        if not samples:
            continue
        xy, quality, mass = by_frame[k]
        near = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
        np.fill_diagonal(near, np.inf)
        nearby = np.exp(-near.min(axis=1, keepdims=True) / 2)
        sides = []
        for direction in (-1, 1):
            support = np.zeros_like(mass)
            for step in (1, 2, 3):
                index = k + step * direction
                if not 0 <= index < len(batches):
                    break
                j, other = batches[index]
                if not other:
                    continue
                dt = abs(samples[0].time - other[0].time)
                if dt > v2.MAX_SAMPLE_GAP:
                    break
                target, weights, votes = by_frame[index]
                distance = np.linalg.norm(xy[:, None, :] - target[None, :, :], axis=2)
                limit = 1 + v2.SPEED * dt
                kernel = np.where(distance <= limit, np.exp(-distance / limit - dt / v2.MAX_SAMPLE_GAP), 0)
                reachable = (kernel[:, :, None] * (votes * weights)[None, :, :]).max(axis=1)
                same = [epochs[u][i] is not None and epochs[u][i] == epochs[u][j] for u in roster]
                np.maximum(support, reachable * same, out=support)
            sides.append(support)
        left, right = sides
        features = np.stack(np.broadcast_arrays(
            mass, quality, _rivals(mass, 1), _rivals(mass, 0),
            left, right, np.minimum(left, right), nearby, mass * np.maximum(left, right),
        ), axis=-1)
        for sample, row in zip(samples, features, strict=True):
            yield sample, row


def _scores(features, mode, model):
    mass, _, _, _, left, right = features[:, :6].T
    if mode == "visual":
        return mass
    if mode == "motion":
        # Preserve strong portraits. On weak reads, allow motion to provide
        # evidence while keeping the absolute scale of both sources.
        return np.where(mass >= .8, mass, (2 * mass + left + right) / 4)
    if mode != "learned" or model is None or tuple(model["features"]) != FEATURES:
        raise ValueError("Expected visual, motion or a compatible fitted model")
    coefficients = np.asarray(model["coefficients"], dtype=float)
    bias = float(model["intercept"])
    if (coefficients.shape != (len(FEATURES),) or not np.isfinite(coefficients).all()
            or not math.isfinite(bias)):
        raise ValueError("Invalid fitted coefficients")
    probability = expit(features @ coefficients + bias)
    return np.where(mass + left + right > 0, probability, 0.0)


class Association:
    """One immutable evidence grid, reusable by all three exclusive arms."""

    def __init__(self, raw):
        _validate(raw)
        roster, times, _, epochs, views, batches, _ = v2.prepare(raw, pure_scores=True)
        self.roster, self.times, self.epochs = roster, times, epochs
        self.samples = {}
        for sample, features in _features(roster, epochs, batches):
            usable = [epochs[u][sample.index] is not None and
                      (sample.eligible_uids is None or u in sample.eligible_uids) for u in roster]
            self.samples[sample.did] = (features, np.asarray(usable))
        self.tracks = v2.build_tracks(batches, views, epochs)

    def training_pairs(self, detection_id, target):
        """Only call with a positive identity from a verified, unmasked crop."""
        features, usable = self.samples[detection_id]
        labels = np.asarray([u == target for u in self.roster])[usable]
        if not labels.any():
            raise ValueError("No eligible positive identity")
        return features[usable].copy(), labels

    def solve(self, mode, *, model=None, speed_window=2000):
        if not math.isfinite(speed_window) or speed_window < 0:
            raise ValueError("Invalid exclusion window")
        if mode not in ("visual", "motion", "learned") or (mode == "learned") != (model is not None):
            raise ValueError("Only a learned arm takes a model")
        if model is not None:
            _scores(np.empty((0, len(FEATURES))), mode, model)
        scored = {k: (_scores(x, mode, model), mask) for k, (x, mask) in self.samples.items()}
        # Keep V2's additive admission costs, speed limits and shared MILP.
        # Do not run the bracketed group or rule-based motion stages.
        tracks = [v2.Track(samples=t.samples) for t in self.tracks]
        candidates = []
        for k, track in enumerate(tracks):
            total = np.zeros(len(self.roster))
            eligible = np.ones(len(self.roster), dtype=bool)
            mass = 0.0
            for sample in track.samples:
                scores, allowed = scored[sample.did]
                eligible &= allowed
                total += sample.quality * (scores - .22)
                mass += sample.quality
            for j in np.flatnonzero(eligible & (total > .05)):
                uid = self.roster[j]
                track.confidence[uid] = float(total[j] / mass)
                candidates.append((k, uid, float(total[j] - .05)))
        diagnostics = dict(mode=mode, tracks=len(tracks), measurements=len(scored))
        chosen = v2.assign(tracks, candidates, self.epochs, speed_window=speed_window, diagnostics=diagnostics)
        result = defaultdict(dict)
        used = set()
        for k, (uid, margin) in chosen.items():
            for sample in tracks[k].samples:
                i = sample.index
                if sample.did in used or i in result[uid] or self.epochs[uid][i] is None:
                    raise ValueError("Invalid or repeated assignment")
                used.add(sample.did)
                result[uid][i] = dict(
                    position=list(sample.xy), detection_id=sample.did, video_ms=self.times[i],
                    identity_margin=float(margin),
                )
        estimated = defaultdict(dict)
        for uid, positions in result.items():
            order = sorted(positions)
            for a, b in zip(order, order[1:]):
                dt = self.times[b] - self.times[a]
                x, y = positions[a]["position"], positions[b]["position"]
                if (b - a <= 1 or self.epochs[uid][a] != self.epochs[uid][b]
                        or dt > v2.MAX_SAMPLE_GAP or math.dist(x, y) > 2 + v2.SPEED * dt):
                    continue
                for i in range(a + 1, b):
                    fraction = (self.times[i] - self.times[a]) / dt
                    estimated[uid][i] = dict(
                        position=[p + (q - p) * fraction for p, q in zip(x, y, strict=True)],
                        video_ms=self.times[i], source_indices=[a, b],
                    )
        diagnostics.update(assigned=len(used), interpolated=sum(map(len, estimated.values())))
        return dict(measured=dict(result), estimated=dict(estimated), diagnostics=diagnostics)
