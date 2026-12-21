"""Check a single weak opening assignment against the preceding broadcast frames."""

from itertools import pairwise
from math import dist
from pathlib import Path

import cv2
import numpy as np

from .media_digest import media_sha256
from .trajectory_branch_paths import _arbitrate
from .trajectory_covered_visual import registered_square
from .trajectory_hidden_teammate import _conflict
from .trajectory_observer_index import _root
from .trajectory_slot_visual import _patch, crop_reader, rim
from .trajectory_sustained import _coverage, registered_scene


def _hold(s, uid):
    """A single uncolored detection must account for the entire opening hold."""
    start = s.player(s.times[0], uid)
    support = start.get("support_ids", ())
    if start.get("method") != "v2_last_or_next_location" or len(support) != 1:
        return
    oid = support[0]
    if oid not in s.dets or s.owners[oid] != [uid]:
        return
    stamp, detection = s.dets[oid]
    if (
        detection.get("visual_team_uid") is not None
        or not 0 < detection.get("detector_score", 0) < 0.55
        or detection.get("named_pov_evidence")
        or detection.get("shared_uids")
    ):
        return
    span = []
    for t in s.times:
        p = s.player(t, uid)
        if not p.get("position"):
            break
        if p["position"] != start["position"] or (
            p.get("observation_ids") != [oid]
            if t == stamp
            else p.get("support_ids") != [oid] or p.get("observation_ids")
        ):
            return
        span.append(t)
    if (
        stamp not in span
        or not 5000 <= span[-1] - span[0] <= 30000
        or not s.continuous(span, uid)
        or not s.native_span(uid, span)
    ):
        return
    return oid, span


def _convergence(images, templates, center):
    """Require a distinct portrait moving into a persistent foreground icon."""
    foreground = _patch(images[-1], center, 15)
    if foreground is None or any(p is None or p.std() < 12 for p in templates):
        return False
    distances = []
    positions = []
    colors = []
    for frame in images[:-1]:
        patch = _patch(frame, center, 21)
        if (
            patch is None
            or cv2.matchTemplate(patch, foreground, cv2.TM_CCOEFF_NORMED).max() < 0.65
        ):
            return False
        # Once the two portraits touch, the occluded portrait is no longer
        # a reliable template. Still require the foreground in every frame.
        if len(positions) >= len(images) - 4 and distances[-1] <= 16 + 1e-6:
            continue
        # Search the complete minimap. A second strong match would make
        # a local search around the expected endpoint ambiguous.
        scores = np.median(
            [cv2.matchTemplate(frame, p, cv2.TM_CCOEFF_NORMED) for p in templates],
            axis=0,
        )
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        scores[max(0, y - 12) : y + 13, max(0, x - 12) : x + 13] = -1
        if score < 0.70 or scores.max() > score - 0.025:
            return False
        pos = x + 7, y + 7
        positions.append(pos)
        distances.append(dist(pos, center))
        if distances[-1] > 18:
            colors.append(rim(_patch(frame, pos)))
    if (
        len(positions) < 24
        or len(colors) < 8
        or not any(
            sum(c[side] >= 15 and c[1 - side] < 5 for c in colors) >= 0.75 * len(colors)
            for side in (0, 1)
        )
    ):
        return False
    return (
        min(distances[:5]) >= 32
        and distances[-1] <= 16 + 1e-6
        and max(dist(a, b) for a, b in pairwise(positions)) <= 7
        and max(b - a for a, b in pairwise(distances)) < 3
    )


def _buy_window(s, first, start):
    """A seek can land slightly before the requested presentation time."""
    number = s.frames[0].get("round_uid", "").rpartition("-r")[-1]
    if first < 8.4 or not number.isdigit():
        return False
    spans = s.src.get("intervals", {})
    current = str(int(number))
    if current not in spans or abs(spans[current][0] - start) > 100:
        return False
    other = [v for k, v in spans.items() if str(k) != current]
    return not any(
        a <= start and b >= first - 8.4
        for intervals in (
            other,
            *s.src.get("broadcast_replay_intervals_ms", {}).values(),
            s.raw.get("broadcast_replay_intervals_ms", ()),
        )
        for a, b in intervals
    )


def _approach(s, uid, peer, end):
    # Later portraits provide appearance only. No coordinates are propagated
    # through the intervening gap, life boundary or camera cut.
    stamps = []
    for t in s.ot:
        if t > end and (not stamps or t - stamps[-1] >= 350) and _root(s, t, uid):
            stamps.append(t)
            if len(stamps) == 5:
                break
    if len(stamps) < 5:
        return
    media = s.src.get("media_path")
    if not media or not Path(media).is_file():
        return
    if media_sha256(media) != s.src["media_sha256"]:
        raise ValueError("Opening evidence belongs to a different video")
    rect = s.src["registration"]["rect"]
    scale = 18 / s.raw["avatar_diameter_px"]

    def center(t, u):
        return tuple(v * rect[2] * scale / 100 for v in s.player(t, u)["position"])

    start = s.times[0]
    targets = [start + i * 125 for i in range(-32, 1)]
    if not _buy_window(s, targets[0], start):
        return
    frames = crop_reader(media, targets, rect, scale)
    gallery = crop_reader(media, stamps, rect, scale)
    if len(frames) != len(targets) or len(gallery) != len(stamps):
        return
    if (
        any(abs(gallery[t][0] - t) > 0.001 for t in stamps)
        or abs(frames[start][0] - start) > 0.001
    ):
        return
    templates = [_patch(gallery[t][1], center(t, uid), 15) for t in stamps]
    if _convergence([frames[t][1] for t in targets], templates, center(start, peer)):
        return dict(
            pre_roll_pts=[frames[t][0] for t in targets],
            gallery_ids={uid: [s.player(t, uid)["observation_ids"][0] for t in stamps]},
        )


def _plans(s, surface):
    for uid in s.teams:
        agent = s.roster[uid].get("agent")
        if not agent or sum(p.get("agent") == agent for p in s.roster.values()) != 1:
            continue
        hold = _hold(s, uid)
        if not hold:
            continue
        oid, span = hold
        ticks = [t for t in s.ot if t <= span[-1]]
        peers = [v for v in s.teams if v != uid and s.teams[v] == s.teams[uid]]
        if (
            len(peers) != 4
            or len(ticks) < 20
            or not all(
                s.native_span(v, span)
                and s.continuous(span, v)
                and sum(_root(s, t, v) for t in ticks) >= 0.9 * len(ticks)
                for v in peers
            )
        ):
            continue
        still = [
            v
            for v in peers
            if _root(s, span[0], v)
            and all(
                s.player(t, v).get("position")
                and dist(s.player(t, v)["position"], s.player(span[0], v)["position"])
                < 1.5
                for t in span
            )
        ]
        if len(still) != 1:
            continue
        peer = still[0]
        path = _coverage(s, surface, uid, {oid}, span, ticks, peer)
        if (
            not path
            or dist(path[0][0], s.player(span[0], uid)["position"]) < 8
            or any(
                _conflict(s, uid, t, xy, [oid])
                for t, (xy, _) in zip(span, path, strict=True)
            )
        ):
            continue
        evidence = _approach(s, uid, peer, span[-1])
        if evidence:
            yield dict(
                uid=uid,
                kind="reacquired_team_estimate",
                reason="verified_opening_approach",
                start=span[0],
                end=span[-1],
                foreground=[peer],
                anchors=[],
                radius=8,
                rejected_roots=[oid],
                opening=True,
                points=[(t, *p) for t, p in zip(span, path, strict=True)],
                **evidence,
            )


def repair(raw, routes, source, *, surface):
    """Leave the route untouched when pre-roll evidence is unavailable."""
    if (
        source
        and registered_square(source.get("registration"))
        and routes.get("frames")
        and any(
            p.get("method") == "v2_last_or_next_location"
            for p in routes["frames"][0]["players"]
        )
    ):
        scene = registered_scene(raw, routes, source, surface=surface)
        if scene:
            return _arbitrate(scene, list(_plans(scene, surface)), surface=surface)
    return dict(windows=[], applied_cells=0)
