"""Reject a competing Yoru identity only after independent native-pixel checks.

This detector is deliberately specific to the measured 18 px observer avatar
profile. A charge change or a pair of similar portraits alone never selects an
identity. Positions are always recomputed by the ordinary assignment solver.
"""

from bisect import bisect_left, bisect_right
from copy import deepcopy
from itertools import pairwise
from math import dist
from statistics import median
from pathlib import Path

import cv2
import numpy as np

from .trajectory_route_appearance import _crops_at
from .trajectory_route_death_transitions import _features
from .trajectory_static_marks import _visible
from .trajectory_team_paths import observer_timeline, _blocked
from .trajectory_v2 import SPEED
from .trajectory_visual_trials import transform


def _charge_windows(raw, uid):
    counts = []
    for h in raw.get("route_hud", ()):
        matches = [
            p for p in h.get("hud_life", {}).get("slots", ()) if p["player_uid"] == uid
        ]
        if len(matches) != 1 or matches[0].get("identity_status") != "assigned":
            continue
        value = (
            matches[0]
            .get("raw", {})
            .get("abilities", {})
            .get("ability_1", {})
            .get("charges")
        )
        if type(value) is int and value in (0, 1):
            counts.append((h["video_ms"], value))
    if any(x[0] >= y[0] for x, y in pairwise(counts)):
        return []
    return [
        (a[0], b[0], c[0], d[0])
        for a, b, c, d in zip(counts, counts[1:], counts[2:], counts[3:])
        if (a[1], b[1], c[1], d[1]) == (1, 1, 0, 0)
        and c[0] - b[0] <= 2200
        and d[0] - a[0] <= 3000
    ]


def _drops(raw, uid):
    return [(b, c) for _, b, c, _ in _charge_windows(raw, uid)]


def _connected(left, right, obs, team):
    """A prolonged gap in the second portrait needs continuous nearby cover."""
    dt = right[0] - left[0]
    if dt <= 350:
        return True
    if dt > 3500:
        return False
    a, b = left[2]["center_plot"], right[2]["center_plot"]
    support = [left[0]]
    for t, o in obs.items():
        if not left[0] < t < right[0]:
            continue
        w = (t - left[0]) / dt
        center = [x + w * (y - x) for x, y in zip(a, b)]
        if any(
            d.get("visual_team_uid") == team
            and d.get("detector_score", 0) >= 0.65
            and dist(d["center_plot"], center) <= 3
            and not _protected(d)
            for d in o["detections"]
        ):
            support.append(t)
    support.append(right[0])
    return all(b - a <= 350 for a, b in pairwise(support))


def _strong(d, uid, team):
    votes = d.get("visual_identity_scores", {})
    return (
        d.get("visual_team_uid") == team
        and d.get("detector_score", 0) >= 0.65
        and votes.get(uid, 0) >= 0.75
        and votes[uid] - max((s for u, s in votes.items() if u != uid), default=0)
        >= 0.35
        and uid not in d.get("suppressed_uids", ())
    )


def _protected(d):
    return "pov_uids" in d or any(
        d.get(key)
        for key in (
            "named_pov_evidence",
            "native_arc_evidence",
            "native_portrait_evidence",
            "shared_uids",
            "casualty_evidence",
        )
    )


def _fork(raw, timeline, slot, uid):
    frames, times, index, teams, obs, ticks, barriers = timeline
    team = teams[uid]
    states = [f["players"][slot] for f in frames]
    seen = []
    for t in ticks:
        opts = [v for v in obs[t]["detections"] if _strong(v, uid, team)]
        if len(opts) < 2:
            continue
        if len(opts) > 2:
            return None
        p, q = opts
        if dist(p["center_plot"], q["center_plot"]) < 4:
            continue
        state = states[index[t]]
        ids = state.get("observation_ids", ())
        if (
            len(ids) != 1
            or state.get("position_source") not in ("observed", "tracked")
            or state.get("method") != "v2_track_assignment"
            or _protected(p)
            or _protected(q)
        ):
            return None
        if q["detection_id"] in ids:
            p, q = q, p
        if p["detection_id"] not in ids:
            return None
        peers = [p for p in frames[index[t]]["players"] if p["player_uid"] != uid]
        if any(ids[0] in peer.get("observation_ids", ()) for peer in peers):
            return None
        free = not any(
            q["detection_id"] in peer.get("observation_ids", ()) for peer in peers
        )
        seen.append((t, p, q, free))
    if (
        len(seen) < 12
        or not seen[0][-1]
        or not seen[-1][-1]
        or sum(v[-1] for v in seen) < 10
    ):
        return None
    a, b = seen[0][0], seen[-1][0]
    # The four readings and both branches must describe one continuous event.
    drops = [row for row in _charge_windows(raw, uid) if a - 4000 <= row[2] <= b + 650]
    if len(drops) != 1 or drops[0][2] > a:
        return None
    drop = drops[0]
    start = bisect_left(times, drop[0])
    if (
        drop[0] < times[0]
        or drop[-1] > b
        or any(
            not _visible(f)
            for i in range(start, index[a] + 1)
            for f in (frames[i], raw["frames"][i])
        )
        or any(not _visible(obs[t]) for t in ticks if drop[0] <= t < a)
        or not 1000 <= b - a <= 11000
        or max(dist(p["center_plot"], q["center_plot"]) for _, p, q, _ in seen) < 10
        or _blocked(raw, frames, states, times, start, index[b])
        or any(u == uid and drop[0] < t <= b for u, t in barriers)
    ):
        return None
    for left, right in pairwise(seen):
        if not _connected(left, right, obs, team) or any(
            dist(left[j]["center_plot"], right[j]["center_plot"])
            > 1 + SPEED * (right[0] - left[0])
            for j in (1, 2)
        ):
            return None
    primary, alternate = seen[-1][1:3]
    survivors = []
    visible = []
    for t, o in obs.items():
        if not a <= t <= b + 650:
            continue
        if not _visible(o):
            return None
        if t <= b:
            continue
        visible.append(t)
        for det in o["detections"]:
            if not _strong(det, uid, team) or _protected(det):
                continue
            if t - b > 150 and dist(det["center_plot"], primary["center_plot"]) <= 3:
                return None
            if dist(det["center_plot"], alternate["center_plot"]) <= 3 and not any(
                det["detection_id"] in p.get("observation_ids", ())
                for p in frames[index[t]]["players"]
            ):
                survivors.append(t)
    if (
        len(visible) < 7
        or visible[-1] - b < 450
        or any(v - u > 150 for u, v in pairwise([b, *visible]))
    ):
        return None
    return dict(
        uid=uid,
        team=team,
        slot=slot,
        seen=seen,
        drop=drop[1:3],
        charge_window=drop,
        survivors=sorted(set(survivors)),
        start=a,
        end=b,
    )


def candidates(raw, route):
    if (
        raw.get("avatar_diameter_px") != 18
        or raw.get("minimap_team_uid") is not None
        or route.get("minimap_team_uid") is not None
    ):
        return []
    eligible = {m["player_uid"] for m in raw["roster"] if m.get("agent") == "yoru"}
    if not eligible:
        return []
    timeline = observer_timeline(raw, route)
    found = []
    for slot, p in enumerate(route["frames"][0]["players"]):
        uid = p["player_uid"]
        if uid in eligible:
            candidate = _fork(raw, timeline, slot, uid)
            if candidate:
                found.append(candidate)
    return found


def _crop(image, xy, radius):
    x, y = map(round, xy)
    if (
        min(x, y) < radius
        or y + radius >= image.shape[0]
        or x + radius >= image.shape[1]
    ):
        return None
    return image[y - radius : y + radius + 1, x - radius : x + radius + 1]


def _selected(image, point):
    """Require warm ring pixels distributed over at least half the angular bins."""
    tile = _crop(image, point, 14)
    if tile is None:
        return False
    b, g, r = cv2.split(tile.astype(np.int16))
    yy, xx = np.mgrid[-14:15, -14:15]
    rr = np.hypot(xx, yy)
    mask = (
        (r > 175)
        & (g > 145)
        & (r >= g - 3)
        & (r - b > 35)
        & (g - b > 15)
        & (rr >= 7.3)
        & (rr <= 10.7)
    )
    angles = np.arctan2(yy, xx)[mask]
    return (
        int(mask.sum()) >= 12
        and len(set(np.floor((angles + np.pi) / np.pi * 6).astype(int) % 12)) >= 6
    )


def _death_conflict(fork, route, images):
    a, b = fork["start"], fork["end"]
    deaths = [
        e
        for e in route.get("death_events", ())
        if e["player_uid"] == fork["uid"] and 0 < e["video_ms"] - b < 800
    ]
    if len(deaths) != 1 or len(fork["survivors"]) < 3:
        return None
    death = deaths[0]
    tr = death.get("transition") or {}
    primary, alternate = fork["seen"][-1][1:3]
    if (
        not tr
        or death.get("location_source") != "observed_portrait_transition"
        or not death.get("position")
        or not isinstance(tr.get("before_ms"), (int, float))
        or not isinstance(tr.get("after_ms"), (int, float))
        or tr.get("glyph_growth", float("inf")) >= 10
        or tr.get("color") not in ("red", "teal")
        or not tr.get("glyph_center_px")
        or not tr.get("center_px")
        or dist(tr["glyph_center_px"], tr["center_px"]) < 0.4 * 18
        or not a <= tr["before_ms"] <= tr["after_ms"]
        or abs(tr["before_ms"] - b) > 150
        or dist(tr["center_px"], primary["center_px"]) > 9
        or dist(tr["center_px"], alternate["center_px"]) < 18
        or dist(death["position"], primary["center_plot"]) > 2.5
        or dist(death["position"], alternate["center_plot"]) < 4
        or fork["survivors"][-1] - tr["after_ms"] < 100
    ):
        return None
    scores = []
    pair = fork["seen"][-1][1:3]
    for t, image in images.items():
        if death["video_ms"] <= t <= death["video_ms"] + 650:
            xmap = _features(image, 18, tr["color"])[0]
            tiles = [_crop(xmap, det["center_px"], 7) for det in pair]
            if all(v is not None for v in tiles):
                scores.append([float(v.max()) for v in tiles])
    if len(scores) < 6:
        return None
    glyph = [median(v) for v in zip(*scores)]
    if glyph[0] >= 10 or glyph[1] <= 30:
        return None
    return dict(
        kind="selection_and_death_conflict",
        glyph=glyph,
        video_ms=death["video_ms"],
        transition_ms=tr["before_ms"],
        disputed_transition=deepcopy(tr),
        disputed_position=list(death["position"]),
        dead_from_ms=death.get("dead_from_ms"),
        last_survivor_ms=fork["survivors"][-1],
    )


def _partial_match(tile, template, x0, y0, tip, neighbors):
    """Two perpendicular bands must independently imply the same icon center."""
    if min(tile.shape[:2]) < 13:
        return None
    views = []
    for band in (
        np.s_[0:7, 2:15],
        np.s_[2:15, 0:7],
        np.s_[10:17, 2:15],
        np.s_[2:15, 10:17],
    ):
        ref = template[band]
        if np.max(np.std(ref, axis=(0, 1))) < 5:
            return None
        response = cv2.matchTemplate(tile, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        views.append((score, [x + 8 - band[1].start + x0, y + 8 - band[0].start + y0]))
    picks = []
    for j, (v, p) in enumerate(views):
        u, q = views[(j + 1) % 4]
        if min(v, u) < 0.75 or dist(p, q) > 1.5 or dist(p, tip) > 7:
            continue
        if any(dist(c, p) < 9 for c in neighbors):
            picks.append((min(v, u), p, j))
    return max(picks, default=None)


def _reappearance(obs, images, team, template, last_hit):
    """Find a second run of the same partial portrait near a teammate.

    No endpoint can be inferred from the other player's motion. Reject a
    duplicate match or a discontinuity. A separate pass checks *all* native
    frames between the two runs before using these measurements.
    """
    early, _, origin, _ = last_hit
    matches = []
    for t, img in images.items():
        if not 500 <= t - early <= 2400:
            continue
        centers = [
            d["center_px"]
            for d in obs[t]["detections"]
            if d.get("visual_team_uid") == team
            and d.get("detector_score", 0) >= 0.75
            and dist(d["center_px"], origin) <= 27
        ]
        hits = []
        for point in centers:
            cx, cy = map(round, point)
            x0, y0 = max(0, cx - 18), max(0, cy - 18)
            hit = _partial_match(
                img[y0 : cy + 19, x0 : cx + 19], template, x0, y0, point, centers
            )
            if hit and 8 <= dist(hit[1], origin) <= 24:
                hits.append(hit)
        if not hits:
            continue
        best = max(hits)
        if any(dist(h[1], best[1]) > 2 for h in hits):
            return []
        matches.append((t, *best))
    if (
        len(matches) < 3
        or matches[-1][0] - matches[0][0] < 120
        or median(h[1] for h in matches) < 0.8
        or any(b[0] - a[0] > 120 or dist(a[2], b[2]) > 3 for a, b in pairwise(matches))
    ):
        return []
    return matches


def _icons(fork, obs, images):
    uid, team = fork["uid"], fork["team"]
    a = fork["start"]
    icons = []
    for t, img in images.items():
        if not a - 2000 < t < a + 2000:
            continue
        for det in obs[t]["detections"]:
            if not _strong(det, uid, team) or _protected(det):
                continue
            if any(
                dist(det["center_px"], q["center_px"]) <= 16
                for q in obs[t]["detections"]
                if q is not det
            ):
                continue
            icon = _crop(img, det["center_px"], 8)
            if icon is not None:
                icons.append(icon)
    return icons


def _hidden_survivor(fork, obs, images):
    team = fork["team"]
    b = fork["end"]
    icons = _icons(fork, obs, images)
    if len(icons) < 8:
        return None
    template = np.median(np.stack(icons), axis=0).astype(np.uint8)
    tip = fork["seen"][-1][2]["center_px"]
    cx, cy = map(round, tip)
    x0, y0 = max(0, cx - 18), max(0, cy - 18)
    hits = []
    for t, img in images.items():
        if b + 110 < t < b + 680:
            neighbors = [
                d["center_px"]
                for d in obs[t]["detections"]
                if d.get("visual_team_uid") == team
                and d.get("detector_score", 0) >= 0.65
            ]
            match = _partial_match(
                img[y0 : cy + 19, x0 : cx + 19], template, x0, y0, tip, neighbors
            )
            if match:
                hits.append((t, *match))
    if (
        len(hits) < 6
        or hits[-1][0] - hits[0][0] < 300
        or any(dist(p[2], q[2]) > 2.5 or q[0] - p[0] > 150 for p, q in pairwise(hits))
    ):
        return None
    return dict(
        kind="occluded_survivor",
        isolated_icons=len(icons),
        matches=hits,
        reappearance=_reappearance(obs, images, team, template, hits[-1]),
    )


def _last_sightings(template, last, anchors, images):
    """Recheck two independent portrait bands up to the last positive PTS."""
    t0, _, origin, _ = last
    hits = []
    missed = 0
    prev = t0
    for t, image in images:
        if not t0 < t <= t0 + 100 or not 0 < t - prev <= 40:
            return []
        prev = t
        candidates = []
        for point in anchors:
            cx, cy = map(round, point)
            x0, y0 = max(0, cx - 18), max(0, cy - 18)
            hit = _partial_match(
                image[y0 : cy + 19, x0 : cx + 19], template, x0, y0, point, anchors
            )
            if hit:
                if dist(hit[1], origin) > 3:
                    return []
                candidates.append(hit)
        if not candidates:
            missed += 1
            if missed > 1:
                break
            continue
        best = max(candidates)
        if any(dist(h[1], best[1]) > 1.5 for h in candidates):
            return []
        hits.append((t, *best))
    if len(hits) < 3 or hits[0][0] - t0 > 40 or hits[-1][0] - t0 < 40:
        return []
    return hits


def _native_tail(fork, proof, source, raw, route, obs, images):
    # An already verified reappearance may end between the last detector
    # tick and a cut. No measurement on the other side of the cut is used.
    last = proof["reappearance"][-1]
    t0 = last[0]
    anchors = [
        d["center_px"]
        for d in obs[t0]["detections"]
        if d.get("visual_team_uid") == fork["team"]
        and d.get("detector_score", 0) >= 0.75
        and not _protected(d)
        and dist(d["center_px"], last[2]) <= 9
    ]
    if not anchors:
        return []
    times = []
    slot = fork["slot"]
    original = next(f for f in route["frames"] if f["video_ms"] == t0)["players"][slot]
    for f, n in zip(route["frames"], raw["frames"], strict=True):
        t = f["video_ms"]
        if t <= t0:
            continue
        if t > t0 + 100:
            break
        p = f["players"][slot]
        if (
            not _visible(f)
            or not _visible(n)
            or (
                t in obs
                and (
                    not _visible(obs[t])
                    or any(_protected(d) for d in obs[t]["detections"])
                )
            )
            or p.get("life_state") != "alive"
            or p.get("life_segment_id") != original.get("life_segment_id")
            or any(
                p.get(k)
                for k in (
                    "verified_displacement",
                    "verified_life_return",
                    "boundary_reason",
                    "identity_conflict",
                    "break_before",
                )
            )
        ):
            break
        times.append(t)
    if len(times) < 3:
        return []
    icons = _icons(fork, obs, images)
    if len(icons) < 8:
        return []
    template = np.median(np.stack(icons), axis=0).astype(np.uint8)
    crops = _crops_at(Path(source["media_path"]), source["registration"]["rect"], times)
    return _last_sightings(template, last, anchors, crops)


def validate_images(fork, raw, route, images):
    obs = {o["video_ms"]: o for o in raw["observations"]}
    gold = [[], []]
    for t, p, q, _ in fork["seen"]:
        for j, det in enumerate((p, q)):
            if _selected(images[t], det["center_px"]):
                gold[j].append(t)
    if gold[0]:
        return None
    if len(gold[1]) >= 5 and max(gold[1]) - min(gold[1]) >= 250:
        proof = _death_conflict(fork, route, images)
    elif not any(
        e["player_uid"] == fork["uid"]
        and fork["end"] < e["video_ms"] < fork["end"] + 800
        for e in route.get("death_events", ())
    ):
        proof = _hidden_survivor(fork, obs, images)
    else:
        return None
    if proof:
        return dict(
            proof,
            uid=fork["uid"],
            start_ms=fork["start"],
            end_ms=fork["end"],
            charge_drop_ms=fork["drop"],
            survivor_id=fork["seen"][-1][2]["detection_id"],
            dual_ticks=len(fork["seen"]),
            selected_ticks=len(gold[1]),
        )


def _on_incumbent(seen, ticks, t, detection):
    """Only reject a measured fork or its unambiguous, bracketed continuation."""
    i = bisect_left(ticks, t)
    if i == len(ticks):
        return False
    if ticks[i] == t:
        return detection["detection_id"] == seen[i][1]["detection_id"]
    if not i:
        return False
    left, right = seen[i - 1], seen[i]
    dt = right[0] - left[0]
    if dt > 3500:
        return False
    weight = (t - left[0]) / dt
    xy = detection["center_plot"]

    def residual(branch):
        a, b = left[branch]["center_plot"], right[branch]["center_plot"]
        return dist(xy, [x + weight * (y - x) for x, y in zip(a, b)])

    error = residual(1)
    return (
        error <= 2
        and residual(2) - error >= 3
        and all(
            dist(xy, item[1]["center_plot"]) <= 1 + SPEED * abs(item[0] - t)
            and dist(xy, item[2]["center_plot"]) >= 3
            for item in (left, right)
        )
    )


def _continuous_proof(raw, route, fork, proof, images):
    """Limit witnesses to this life. Only the disputed death may end it."""
    uid = fork["uid"]
    start = fork["end"]
    death = proof.get("video_ms")
    end = (
        max((t for t in images if t <= death + 650), default=start)
        if death is not None
        else (proof.get("reappearance") or proof["matches"])[-1][0]
    )
    end = max(end, start + 650)
    frames = route["frames"]
    stamps = [f["video_ms"] for f in frames]
    lo = bisect_left(stamps, start)
    hi = bisect_right(stamps, end)
    slot = fork["slot"]
    segment = frames[lo]["players"][slot].get("life_segment_id")
    if any(
        e["player_uid"] == uid
        and start < e["video_ms"] <= end
        and e["video_ms"] != death
        for e in route.get("death_events", ())
    ):
        return False
    is_dead = False
    for i in range(lo + 1, hi):
        frame = frames[i]
        state = frame["players"][slot]
        t = stamps[i]
        if (
            not _visible(frame)
            or not _visible(raw["frames"][i])
            or t - stamps[i - 1] > 150
            or state.get("life_segment_id") != segment
            or any(
                state.get(k)
                for k in (
                    "verified_life_return",
                    "verified_displacement",
                    "identity_conflict",
                    "camera_gap_estimate",
                    "boundary_reason",
                )
            )
        ):
            return False
        if death is None:
            if state.get("life_state") != "alive" or state.get("break_before"):
                return False
        elif state.get("life_state") == "dead":
            if t < min(death, proof.get("dead_from_ms") or death) - 1:
                return False
            is_dead = True
        elif is_dead:
            return False
    return True


def _registered(det, registration):
    if not registration.get("homography"):
        return False
    return dist(transform(det["center_px"], registration), det["center_plot"]) <= 0.5


def review_decoys(raw, route, source):
    """Return evidence and incumbent IDs. A failed check makes no solver change."""
    forks = candidates(raw, route)
    if not forks:
        return []
    media = raw.get("provenance", {}).get("media_sha256")
    if (
        not media
        or media != source.get("media_sha256")
        or source["avatar_diameter_px"] != 18
    ):
        raise ValueError("Mismatched decoy capture")
    rect = source["registration"]["rect"]
    obs = {o["video_ms"]: o for o in raw["observations"]}
    reports = []
    for fork in forks:
        a, b = fork["start"], fork["end"]
        # A one-frame production cut can fall between detector ticks. Bound
        # the pixel evidence by the native video timeline on both sides.
        lo, hi = a - 2000, b + 3100
        for frame, native in zip(route["frames"], raw["frames"], strict=True):
            t = frame["video_ms"]
            if not lo < t < hi:
                continue
            if (
                _visible(frame)
                and _visible(native)
                and (t not in obs or _visible(obs[t]))
            ):
                continue
            if t < a:
                lo = t
            elif t > b:
                hi = t
                break
            else:
                hi = lo
                break
        if hi <= b or any(t >= hi for t in fork["survivors"]):
            continue
        times = [t for t in obs if lo < t < hi]
        if any(obs[t].get("roi_px") != rect for t in times) or any(
            not _registered(det, source["registration"])
            for t in times
            for det in obs[t]["detections"]
        ):
            continue
        if any(t not in times for t, _, _, _ in fork["seen"]):
            continue
        images = dict(_crops_at(Path(source["media_path"]), rect, times))
        proof = validate_images(fork, raw, route, images)
        if not proof or not _continuous_proof(raw, route, fork, proof, images):
            continue
        if proof.get("reappearance"):
            tail = _native_tail(fork, proof, source, raw, route, obs, images)
            if tail:
                proof["native_sightings"] = tail
        uid = fork["uid"]
        masked = []
        contradicted = False
        dual_ticks = [row[0] for row in fork["seen"]]
        for frame in route["frames"]:
            t = frame["video_ms"]
            if (
                not a <= t <= b
                or t not in obs
                or not _visible(frame)
                or not _visible(obs[t])
            ):
                continue
            row = frame["players"][fork["slot"]]
            if (
                row.get("method") != "v2_track_assignment"
                or row["life_state"] != "alive"
                or row.get("identity_conflict")
                or row.get("verified_displacement")
                or row.get("verified_life_return")
            ):
                continue
            ids = row.get("observation_ids", ())
            if len(ids) != 1 or any(
                ids[0] in p.get("observation_ids", ())
                for p in frame["players"]
                if p is not row
            ):
                continue
            for d in obs[t]["detections"]:
                if (
                    d["detection_id"] == ids[0]
                    and _strong(d, uid, fork["team"])
                    and _on_incumbent(fork["seen"], dual_ticks, t, d)
                ):
                    if _protected(d) or _selected(images[t], d["center_px"]):
                        contradicted = True
                        break
                    masked.append(ids[0])
            if contradicted:
                break
        if contradicted:
            continue
        if {p["detection_id"] for _, p, _, _ in fork["seen"]} <= set(masked):
            reports.append(dict(proof, suppressed_ids=masked))
    return reports


def suppress_decoys(observations, reports):
    """Drop target votes alone. Preserve every detection, rival vote and HUD event."""
    denied = {(r["uid"], did) for r in reports for did in r["suppressed_ids"]}
    if not denied:
        return
    for o in observations:
        for d in o["detections"]:
            for uid in {r["uid"] for r in reports}:
                if (uid, d["detection_id"]) in denied and not _protected(d):
                    for field in ("visual_identity_scores", "identity_scores"):
                        d.get(field, {}).pop(uid, None)
                    d["suppressed_uids"] = sorted(
                        set(d.get("suppressed_uids", ())) | {uid}
                    )


def withhold_conflicting_locations(events, reports):
    """Retain death timing, and archive a disputed location before adding anchors."""
    count = 0
    for r in reports:
        if r["kind"] != "selection_and_death_conflict":
            continue
        for e in events:
            tr = e.get("transition") or {}
            if (
                e["player_uid"] != r["uid"]
                or e["video_ms"] != r["video_ms"]
                or e.get("location_source") != "observed_portrait_transition"
                or not r.get("disputed_position")
                # The same pixel match may have slightly different OpenCV
                # similarity scores across platforms. Bind the two spatial
                # anchors and the transition clock, not the floating score.
                or not r.get("disputed_transition")
                or any(
                    tr.get(k) != r["disputed_transition"].get(k)
                    for k in (
                        "before_ms",
                        "after_ms",
                        "center_px",
                        "glyph_center_px",
                        "color",
                    )
                )
                or e.get("position") != r["disputed_position"]
                or e.get("dead_from_ms") != r.get("dead_from_ms")
                or tr.get("before_ms") != r["transition_ms"]
                or tr.get("glyph_growth", float("inf")) >= 10
                or not tr.get("center_px")
                or not tr.get("glyph_center_px")
                or dist(tr["glyph_center_px"], tr["center_px"]) < 0.4 * 18
            ):
                continue
            e["decoy_conflict"] = {
                k: e.get(k)
                for k in (
                    "position",
                    "transition",
                    "location_source",
                    "position_basis",
                    "last_seen",
                    "marker",
                )
            }
            e.update(
                position=None,
                location_source="unknown",
                position_basis="unknown",
                last_seen=None,
                transition=None,
                marker=None,
            )
            count += 1
    return count
