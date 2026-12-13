"""Measure a living minimap portrait disappearing into a casualty glyph."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_routes import MAX_NATIVE_GAP, SPEED


@lru_cache(maxsize=12)
def _cross_template(radius):
    n = 2 * radius + 5
    kernel = np.zeros((n, n), np.float32)
    width = max(1, round(radius * 0.42))
    cv2.line(kernel, (2, 2), (n - 3, n - 3), 1, width)
    cv2.line(kernel, (2, n - 3), (n - 3, 2), 1, width)
    return cv2.GaussianBlur(kernel, (3, 3), 0.7)


def _crosses(roi, diameter):
    blue, green, red = cv2.split(roi.astype(np.float32))
    channels = {"red": red - (blue + green) / 2, "teal": blue - red}
    peaks = []
    for color, chroma in channels.items():
        hits = []
        for radius in sorted({max(2, round(diameter * f)) for f in (0.21, 0.29)}):
            template = _cross_template(radius)
            if min(chroma.shape) < len(template):
                continue
            corr = cv2.matchTemplate(chroma, template, cv2.TM_CCOEFF_NORMED)
            pad = len(template) // 2
            middle = chroma[pad : pad + corr.shape[0], pad : pad + corr.shape[1]]
            maxima = (
                (corr >= 0.56)
                & (corr >= cv2.dilate(corr, np.ones((5, 5), np.uint8)))
                & (middle > 24)
            )
            for y, x in zip(*np.nonzero(maxima)):
                hits.append((float(corr[y, x]), int(x + pad), int(y + pad)))
        selected = []
        for score, x, y in sorted(hits, reverse=True):
            if all(math.hypot(x - a, y - b) > diameter * 0.38 for a, b in selected):
                selected.append((x, y))
                peaks.append((color, x, y, score))
    return peaks


@lru_cache(maxsize=32)
def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


@lru_cache(maxsize=32)
def _silhouettes(diameter):
    kernels = []
    for r in sorted(
        {max(2, round(diameter * f)) for f in (0.15, 0.20, 0.25, 0.31, 0.37)}
    ):
        n = 2 * r + 5
        kernel = np.zeros((n, n), np.float32)
        for a, b in [((2, 2), (n - 3, n - 3)), ((2, n - 3), (n - 3, 2))]:
            cv2.line(kernel, a, b, 1, max(1, round(r * 0.5)))
        kernel = cv2.GaussianBlur(kernel, (3, 3), 0.7)
        kernel -= kernel.mean()
        kernels.append(kernel / kernel[kernel > 0].sum())
    return kernels


def _features(image, diameter, color):
    b, g, r = cv2.split(image.astype(np.float32))
    if color == "red":
        chroma, team = r - (g + b) * 0.5, r - g
    else:
        chroma, team = b - (g * 0.75 + r * 0.25), g - r
    shape = np.maximum.reduce(
        [cv2.filter2D(chroma, -1, k) for k in _silhouettes(diameter)]
    )
    shape = np.minimum(shape, cv2.GaussianBlur(chroma, (3, 3), 0.8))
    # Local texture is valuable on a white POV arrow and through broadcast flashes.
    texture = sum(np.abs(z - cv2.GaussianBlur(z, (0, 0), 1.8)) for z in (r, g, b)) * 0.7
    return (
        shape,
        np.clip(team - 20, 0, 180),
        np.minimum.reduce([b, g, r]),
        np.maximum.reduce([b, g, r]),
        texture,
    )


def _third_largest(readings):
    """Third-highest finite response per pixel, including ties, in bounded space."""
    top = np.maximum(readings[0], readings[1])
    second = np.minimum(readings[0], readings[1])
    third = np.minimum(second, readings[2])
    if len(readings) == 3:
        return third
    scratch = np.empty_like(top)
    for i in range(2, len(readings)):
        image = readings[i]
        # Update in descending rank number so each test uses the prior rank.
        if i > 2:
            np.minimum(second, image, out=scratch)
            np.maximum(third, scratch, out=third)
        if i + 1 < len(readings):
            np.minimum(top, image, out=scratch)
            np.maximum(second, scratch, out=second)
            np.maximum(top, image, out=top)
    return third


def _changes(images, times, event_ms, diameter, side):
    features = [_features(im, diameter, side) for im in images]
    around = _disk(max(1, round(diameter * 0.13)))
    radius = max(2, round(diameter * 0.37))
    footprint = _disk(radius)
    kernel = footprint.astype(np.float32) / footprint.sum()

    def average(a):
        return cv2.filter2D(a, -1, kernel)

    def loss(a, b):
        return sum(
            np.maximum(0, x - cv2.dilate(y, around)) * w
            for x, y, w in zip(a[1:], b[1:], (0.85, 0.35, 0.35, 1.2), strict=True)
        )

    shapes = [cv2.dilate(f[0], around) for f in features]
    for i in range(2, len(times) - 3):
        if not -1000 < times[i] - event_ms < 420:
            continue
        departure = np.sqrt(
            np.maximum(0, average(loss(features[i], features[i + 1])))
            * np.maximum(0, average(loss(features[i - 1], features[i + 2])))
        )
        departure *= np.clip((average(features[i][1]) + 16) / 29, 0.5, 1)
        stop = bisect_left(times, times[i] + 1350, i + 1)
        if stop - i < 4:
            continue
        # A cross may bloom or slide before settling. Require three later reads
        # and subtract a cross already present before the portrait disappeared.
        later = _third_largest(shapes[i + 1 : stop])
        growth = np.maximum(
            0, later - np.maximum(0, np.minimum(shapes[i - 2], shapes[i - 1])) * 0.85
        )
        result = departure * np.clip(cv2.dilate(growth, footprint) / 16, 0.2, 1.8)
        ys, xs = np.where((result >= cv2.dilate(result, footprint)) & (result >= 2))
        for j in np.argsort(result[ys, xs])[-50:]:
            x, y = int(xs[j]), int(ys[j])
            if not (
                radius <= x < result.shape[1] - radius
                and radius <= y < result.shape[0] - radius
            ):
                continue
            _, strength, _, (dx, dy) = cv2.minMaxLoc(
                growth[y - radius : y + radius + 1, x - radius : x + radius + 1]
            )
            cx, cy = x - radius + dx, y - radius + dy
            if strength < 3:
                continue
            # Equal-strength frames on a static glyph are common. Keep temporal
            # extent as well as peak strength, rather than the first three ties.
            support = [
                k
                for k in range(i + 1, stop)
                if shapes[k][cy, cx] >= later[cy, cx] * 0.8
            ]
            if len(support) < 3:
                continue
            middle = max(support[1:-1], key=lambda k: shapes[k][cy, cx])
            witness = [support[0], middle, support[-1]]
            yield dict(
                i=i,
                x=x,
                y=y,
                color=side,
                score=float(result[y, x]),
                glyph=(cx, cy),
                glyph_growth=float(strength),
                witnesses=sorted(times[k] for k in witness),
            )


def _center(image, x, y, diameter, hint):
    angles = np.arange(24) * 2 * np.pi / 24
    radius = max(2, round(0.43 * diameter))
    xx, yy = np.meshgrid(
        np.arange(x - radius, x + radius + 1), np.arange(y - radius, y + radius + 1)
    )
    xx, yy = xx.ravel(), yy.ravel()

    def ring(r):
        u = np.clip(
            np.rint(xx[:, None] + r * np.cos(angles)).astype(int), 0, image.shape[1] - 1
        )
        v = np.clip(
            np.rint(yy[:, None] + r * np.sin(angles)).astype(int), 0, image.shape[0] - 1
        )
        return image[v, u].astype(np.float32)

    quality = np.zeros(len(xx))
    for r in (0.36 * diameter, 0.42 * diameter, 0.47 * diameter):
        rim = ring(r)
        edge = np.linalg.norm(ring(r + 2) - rim, axis=-1) + 0.4 * np.linalg.norm(
            rim - ring(r - 1.5), axis=-1
        )
        quality = np.maximum(
            quality,
            0.7 * np.median(edge, axis=1) + 0.3 * np.percentile(edge, 25, axis=1),
        )
    quality *= np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / (0.35 * diameter) ** 2)
    if hint is not None:
        quality *= np.exp(
            -0.5 * ((xx - hint[0]) ** 2 + (yy - hint[1]) ** 2) / (0.5 * diameter) ** 2
        )
    j = quality.argmax()
    return int(xx[j]), int(yy[j]), float(quality[j])


def _verify(candidate, images, times, diameter, hint):
    i = candidate["i"]
    u, v, rim = _center(images[i], candidate["x"], candidate["y"], diameter, hint)
    # A cross may take time to become distinct over the departing portrait.
    # A delayed glyph outside that portrait's footprint cannot corroborate it.
    unlinked_glyph = (
        candidate["witnesses"][0] - times[i + 1] > 250
        and math.dist((u, v), candidate["glyph"]) > diameter / 2
    )
    radius = max(3, round(diameter * 0.34))
    patch = visual._patch(images[i], u, v, radius)
    if patch is None:
        return None
    texture = float(np.std(patch.astype(float), axis=(0, 1)).mean())

    def match(j):
        r = radius + round(diameter * 0.55 + abs(times[i] - times[j]) * 0.018)
        box = images[j][max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]
        return float(cv2.matchTemplate(box, patch, cv2.TM_CCOEFF_NORMED).max())

    before = min(match(i - 2), match(i - 1))
    # Rotation or a moving arrow can briefly change the best local match.
    # Reappearance of the same texture in its reachable neighbourhood vetoes
    # the disappearance, including frames after a short occlusion.
    after_indices = {i + 2, i + 3}
    for lag in (250, 400, 600):
        j = bisect_left(times, times[i] + lag, i + 2)
        if j < len(times):
            after_indices.add(j)
    after = max(match(j) for j in after_indices)
    if before < 0.72 or before - after < 0.25 or texture < 9 or rim < 8:
        return None
    score = (
        candidate["score"]
        * np.clip(rim / 45, 0.2, 1.4)
        * np.clip(texture / 26, 0.25, 1.2)
        * np.clip((before - 0.35) * 2, 0.05, 1.2)
        * np.clip((before - after) * 4, 0.025, 1.4)
    )
    return dict(
        center_px=[u, v],
        color=candidate["color"],
        before_ms=times[i],
        after_ms=times[i + 1],
        portrait_witness_ms=[times[i - 2], times[i - 1]],
        absent_witness_ms=[times[j] for j in sorted(after_indices)],
        glyph_witness_ms=candidate["witnesses"],
        glyph_center_px=list(candidate["glyph"]),
        glyph_growth=candidate["glyph_growth"],
        before_match=before,
        after_match=after,
        score=float(score),
        **({"unlinked_glyph": True} if unlinked_glyph else {}),
    )


def _options(event, samples, origin, hint, diameter, registration, surface, prior_samples):
    times = sorted(samples)
    if len(times) < 8 or any(b - a > 125 for a, b in zip(times, times[1:])):
        return []
    images = [samples[t] for t in times]
    strong = bool(event["last_seen"])
    local = np.subtract(hint, origin) if hint is not None else None
    sides = [event["victim_color"]] if event["victim_color"] else ["red", "teal"]
    candidates = []
    for side in sides:
        for c in _changes(images, times, event["video_ms"], diameter, side):
            dt = times[c["i"]] - event["video_ms"]
            distance = math.dist((c["x"], c["y"]), local) if local is not None else 0
            c["score"] *= math.exp(
                -0.5 * (distance / (diameter * (0.6 if strong else 0.95))) ** 2
                - 0.5 * ((dt + 200) / 230) ** 2
            )
            candidates.append(c)
    verified = []
    x0, y0 = registration["rect"][:2]
    prior_crosses = {}
    for c in sorted(candidates, key=lambda c: -c["score"])[:50]:
        p = _verify(c, images, times, diameter, local if strong else None)
        if p is None:
            continue
        earlier = []
        for t in sorted(prior_samples):
            if t >= p["before_ms"] - 150:
                break
            if t not in prior_crosses:
                prior_crosses[t] = _crosses(prior_samples[t], diameter)
            if any(
                side == p["color"] and math.dist((x, y), p["glyph_center_px"]) <= diameter * 0.45
                for side, x, y, _ in prior_crosses[t]
            ):
                earlier.append(t)
        if earlier and earlier[-1] - earlier[0] >= 100 and not p.get("unlinked_glyph"):
            continue
        for key in ("center_px", "glyph_center_px"):
            p[key] = [int(a + b) for a, b in zip(p[key], origin)]
        x, y = p["center_px"]
        position = list(visual.project(registration["homography"], (x + x0, y + y0)))
        if all(0 <= v <= 100 for v in position) and (
            surface is None or surface.distance_at(position) <= 1.5
        ):
            verified.append(dict(p, position=position))
    return sorted(verified, key=lambda p: -p["score"])


def _hint(event, frames, times, index, inverse, origin):
    seen = event["last_seen"]
    pos = seen["position"] if seen else None
    if pos is None:
        # A cut or an empty output splits the route. A recent location can still
        # guide a search on either side; it cannot supply the death coordinate.
        stop = bisect_left(times, event["dead_from_ms"])
        best = None
        for i in range(stop - 1, -1, -1):
            players = frames[i]["players"]
            p = players[index]
            if p["player_uid"] != event["player_uid"]:
                p = next(q for q in players if q["player_uid"] == event["player_uid"])
            age = event["dead_from_ms"] - times[i]
            if age > 3000 or p["life_state"] == "dead":
                break
            if not visual.valid(frames[i]) or p.get("position") is None:
                continue
            if age <= 1100 and unique_named_observation(p, players):
                pos = p["position"]
                break
            # A recent named pixel location is more informative than a later
            # motion prior, which can jump to a group at the loss boundary.
            measured = p.get("position_source") in (
                "observed",
                "tracked",
                "group_shared",
            )
            allowance = (
                1000
                if measured and p.get("identity_status") == "assigned"
                else 500
                if measured
                else 0
            )
            rank = age - allowance
            if best is None or rank < best:
                best, pos = rank, p["position"]
    if pos is not None:
        return np.subtract(visual.project(inverse, pos), origin).tolist()
    return None


def _same_overlay(a, b, center, diameter):
    """Compare map linework around the victim on both sides of a shot change."""
    edges = []
    for im in (a, b):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(gray, 40, 110)
        edge[np.ptp(im, axis=2) > 45] = 0
        cv2.circle(edge, tuple(map(round, center)), round(diameter * 0.85), 0, -1)
        edges.append(edge)
    h, w = edges[0].shape
    stable = 0
    for y in (0, h // 2):
        for x in (0, w // 2):
            slices = [edge[y : y + h // 2, x : x + w // 2] for edge in edges]
            if min(np.count_nonzero(z) for z in slices) < diameter:
                continue
            a1, b1 = slices
            if all(
                np.count_nonzero(u & cv2.dilate(v, _disk(1)))
                >= 0.55 * np.count_nonzero(u)
                for u, v in ((a1, b1), (b1, a1))
            ):
                stable += 1
    return stable >= 3


def _read_options(routes, source, pending, surface):
    """Read registered native regions around candidate portrait disappearances."""
    reg = source["registration"]
    rect = reg["rect"]
    dia = source["avatar_diameter_px"]
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    slots = {p["player_uid"]: j for j, p in enumerate(frames[0]["players"])}
    inverse = np.linalg.inv(reg["homography"])
    groups = []
    requests = {}
    shot_boundaries = []
    for event in pending:
        target = event["video_ms"]
        hint = _hint(
            event, frames, times, slots[event["player_uid"]], inverse, rect[:2]
        )
        if hint is None:
            # Timing and team alone cannot name a disappearance anywhere on the map.
            continue
        radius = round(dia * 2.4)
        width, height = rect[2:]
        x = max(0, round(hint[0]) - radius)
        y = max(0, round(hint[1]) - radius)
        w = min(width - x, 2 * radius + 1)
        h = min(height - y, 2 * radius + 1)
        if min(w, h) < dia * 1.5:
            continue
        # Search contiguous valid intervals independently. A named banner can
        # arrive after an observer cut while the death itself is visible before it.
        samples = None
        previous = None
        # Near a shot boundary retain every other native frame: the portrait and
        # its first death glyph can both be visible for only a fraction of a second.
        lo = bisect_left(times, target - 1200)
        hi = bisect_left(times, target + 1534)
        step = 33 if any(not visual.valid(f) for f in frames[lo:hi]) else 67
        for offset in range(-1200, 1534, step):
            j = bisect_left(times, target + offset)
            if (
                j >= len(times)
                or not event["search_from_ms"] <= times[j] <= event["dead_through_ms"]
                or abs(times[j] - target - offset) >= step
                or not visual.valid(frames[j])
            ):
                continue
            if previous == j:
                continue
            if (
                previous is None
                or times[j] - times[previous] > 125
                or any(not visual.valid(frames[k]) for k in range(previous + 1, j))
            ):
                before_cut = samples
                samples = {}
                if previous is not None and times[j] - times[previous] <= 125:
                    gap = [
                        frames[k]
                        for k in range(previous + 1, j)
                        if not visual.valid(frames[k])
                    ]
                    if gap and all(
                        f.get("validity", {}).get("cut")
                        and f["validity"].get("registration_valid") is True
                        and f["validity"].get("layout_valid") is True
                        for f in gap
                    ):
                        shot_boundaries.append(
                            (event, before_cut, samples, (x, y), hint)
                        )
                groups.append((event, samples, (x, y), hint))
            requests.setdefault(times[j], []).append((samples, x, y, w, h))
            previous = j
    for t, roi in visual._crops_at(source["media_path"], rect, requests):
        for samples, x, y, w, h in requests[t]:
            samples[t] = roi[y : y + h, x : x + w].copy()
    options = {}
    prior_samples = {}
    for event, samples, _, _ in groups:
        prior_samples.setdefault(id(event), {}).update(samples)
    for event, samples, origin, hint in groups:
        options.setdefault(id(event), []).extend(
            _options(event, samples, origin, hint, dia, reg, surface, prior_samples[id(event)])
        )
    for event, before, after, origin, hint in shot_boundaries:
        if len(before) < 3 or len(after) < 4:
            continue
        # A late kill banner can coincide with a full-camera shot change. Only
        # admit the local before/after comparison when the minimap linework
        # around the player remains registered and the glyph persists afterward.
        left, right = max(before), min(after)
        center = np.subtract(hint, origin)
        if not _same_overlay(before[left], after[right], center, dia):
            continue
        for p in _options(
            event, {**before, **after}, origin, hint, dia, reg, surface, prior_samples[id(event)]
        ):
            if (
                p["before_ms"] <= left
                and p["after_ms"] >= right
                and p["glyph_witness_ms"][-1] - p["after_ms"] >= 150
            ):
                p["shot_boundary_ms"] = [left, right]
                options.setdefault(id(event), []).append(p)
    for event in pending:
        seen = event["last_seen"]
        # The pre-casualty solve supplies an independent identity/location
        # witness. A weaker search hint can only narrow the crop, so require
        # the candidate glyph itself to persist into the death window.
        options[id(event)] = [
            p for p in options.get(id(event), ())
            if (
                math.dist(seen["position"], p["position"])
                <= 1.5 + SPEED * abs(seen["video_ms"] - p["before_ms"])
                or (
                    p.get("unlinked_glyph")
                    and abs(seen["video_ms"] - p["before_ms"]) <= 150
                    and math.dist(
                        np.subtract(visual.project(inverse, seen["position"]), rect[:2]),
                        p["center_px"],
                    ) <= dia / 2
                )
                if seen
                else p["glyph_witness_ms"][-1] >= event["video_ms"]
            )
        ]
    return options


def recover(routes, source, events, surface):
    pending = [
        e
        for e in events
        if e["location_source"] in ("unknown", "last_seen_estimate")
    ]
    if not pending:
        return
    options = _read_options(routes, source, pending, surface)
    proposals = []
    dia = source["avatar_diameter_px"]
    for event in pending:
        all_options = options.get(id(event), ())
        opts = sorted(
            (p for p in all_options if not p.get("unlinked_glyph")),
            key=lambda p: -p["score"],
        )
        if not opts:
            _withhold_departed_position(routes, event, all_options)
            continue
        chosen = opts[0]
        rival = next(
            (
                p
                for p in opts
                if math.dist(p["center_px"], chosen["center_px"]) > dia * 0.8
            ),
            None,
        )
        if chosen["score"] < 3 or (rival and rival["score"] > chosen["score"] * 0.82):
            _withhold_departed_position(routes, event, all_options)
            continue
        proposals.append((event, chosen))
    for event, reading in proposals:
        event.update(
            position=list(reading["position"]),
            transition=reading,
            location_source="observed_portrait_transition",
        )


def _withhold_departed_position(routes, event, options):
    """An independently living victim can leave the last visible position."""
    if event["location_source"] != "last_seen_estimate":
        return
    for departure in options:
        if not departure.get("unlinked_glyph") or departure["score"] < 3:
            continue
        first, last = None, None
        previous = departure["after_ms"]
        life_segment = None
        for frame in routes["frames"]:
            t = frame["video_ms"]
            if t <= departure["after_ms"]:
                continue
            if t >= event["dead_from_ms"] or t - previous > MAX_NATIVE_GAP:
                break
            if not visual.valid(frame):
                break
            state = next(p for p in frame["players"] if p["player_uid"] == event["player_uid"])
            segment = state.get("life_segment_id")
            if (
                state.get("verified_displacement")
                or state.get("verified_life_return")
                or state.get("boundary_reason")
                or state["life_state"] == "dead"
                or (life_segment and segment and life_segment != segment)
            ):
                break
            life_segment = segment or life_segment
            previous = t
            if state["life_state"] == "alive" and state.get("life_observed_at_ms") == t:
                first = t if first is None else first
                last = t
        if first is not None and last - first >= 150:
            event.update(
                position=None,
                location_source="unknown",
                predeath_departure=dict(departure, living_hud_ms=[first, last]),
            )
            return


def resolve_shared_claims(events, diameter, teams):
    """Record reciprocal ownership of one visual change before route anchoring."""
    for i, event in enumerate(events):
        a = event.get("transition") or event.get("marker")
        if not a:
            continue
        for other in events[i + 1 :]:
            b = other.get("transition") or other.get("marker")
            if (
                not b
                or teams[event["player_uid"]] != teams[other["player_uid"]]
                or a["color"] != b["color"]
                or event["player_uid"] == other["player_uid"]
                or abs(event["video_ms"] - other["video_ms"]) >= 650
                or math.dist(a["center_px"], b["center_px"]) >= diameter * 0.65
            ):
                continue
            if event.get("transition") and other.get("transition"):
                if abs(a["before_ms"] - b["before_ms"]) >= 140:
                    continue
            elif not (
                event.get("transition")
                or other.get("transition")
                or a.get("late_witness_ms")
                or b.get("late_witness_ms")
            ):
                continue
            for current, peer in ((event, other), (other, event)):
                current["location_source"] = "shared_death_area"
                current["shared_with"] = sorted(
                    set(current.get("shared_with", [])) | {peer["player_uid"]}
                )


def unique_named_observation(state, players):
    if not visual.named_root(state):
        return False
    ids = set(state["observation_ids"])
    return all(
        ids.isdisjoint(p.get("observation_ids") or ())
        for p in players
        if p is not state
    )


def _named_departures(group, options, frames, times, source):
    """Match each departure to a separately observed, still-living named portrait."""
    reg = source["registration"]
    dia = source["avatar_diameter_px"]
    inverse = np.linalg.inv(reg["homography"])
    previous = -math.inf
    comparisons = []
    wanted = set()
    for event in group:
        uid = event["player_uid"]
        pairs = []
        for p in options.get(id(event), ()):
            t = p["before_ms"]
            if (
                not previous < t <= min(event["video_ms"], event["killfeed_first_ms"])
                or p.get("unlinked_glyph")
                or p["score"] < 3
                or p.get("shot_boundary_ms")
            ):
                continue
            first = max(
                bisect_right(times, previous),
                bisect_left(times, max(t - 450, event["search_from_ms"])),
            )
            stop = bisect_right(times, t)
            next_state = None
            for j in range(stop - 1, first - 1, -1):
                f = frames[j]
                if not visual.valid(f) or (
                    j + 1 < stop and times[j + 1] - times[j] > 125
                ):
                    break
                state = next(s for s in f["players"] if s["player_uid"] == uid)
                if state["life_state"] == "dead" or (
                    next_state is not None and next_state.get("break_before")
                ):
                    break
                next_state = state
                if not unique_named_observation(state, f["players"]):
                    continue
                xy = np.subtract(
                    visual.project(inverse, state["position"]), reg["rect"][:2]
                )
                if math.dist(xy, p["center_px"]) <= dia * 0.65:
                    pairs.append(
                        (
                            p,
                            times[j],
                            np.rint(xy).astype(int).tolist(),
                            state["observation_ids"],
                        )
                    )
                    wanted.update((t, times[j]))
        if not pairs:
            return []
        comparisons.append(pairs)
        previous = event["killfeed_first_ms"]
    images = dict(visual._crops_at(source["media_path"], reg["rect"], wanted))
    radius = max(3, round(dia * 0.32))
    assigned = []
    for pairs in comparisons:
        matches = []
        for p, t, xy, ids in pairs:
            if t not in images or p["before_ms"] not in images:
                continue
            face = visual._patch(images[t], *xy, radius)
            box = visual._patch(images[p["before_ms"]], *p["center_px"], radius + 2)
            if face is None or box is None or np.std(face, axis=(0, 1)).mean() < 9:
                continue
            score = float(cv2.matchTemplate(box, face, cv2.TM_CCOEFF_NORMED).max())
            if score >= 0.72:
                witness = dict(
                    video_ms=t,
                    center_px=xy,
                    observation_ids=list(ids),
                    match_score=score,
                )
                matches.append((p, witness, face, box))
        if not matches:
            return []
        matches.sort(key=lambda m: (m[0]["score"], m[1]["match_score"]), reverse=True)
        chosen = matches[0][0]
        if any(
            r["score"] >= chosen["score"] * 0.82
            and (
                abs(r["before_ms"] - chosen["before_ms"]) >= 140
                or math.dist(r["center_px"], chosen["center_px"]) > dia * 0.8
            )
            for r, _, _, _ in matches[1:]
        ):
            return []
        assigned.append(matches[0])
    if any(
        a[0]["after_ms"] >= b[1]["video_ms"]
        or b[0]["before_ms"] - a[0]["before_ms"] < 140
        for a, b in zip(assigned, assigned[1:])
    ):
        return []
    result = []
    for i, (reading, witness, face, _) in enumerate(assigned):
        other = max(
            float(cv2.matchTemplate(box, face, cv2.TM_CCOEFF_NORMED).max())
            for j, (_, _, _, box) in enumerate(assigned)
            if j != i
        )
        if other >= 0.72 or witness["match_score"] - other < 0.12:
            return []
        result.append(
            dict(reading, named_witness=dict(witness, other_departure_match=other))
        )
    return result


def recover_shared_portraits(routes, source, events, surface, teams):
    """Replace shared claims together when the footage distinguishes all their owners."""
    shared = [e for e in events if e["location_source"] == "shared_death_area"]
    if not shared:
        return
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    changed = False
    while shared:
        group = [shared.pop(0)]
        for e in group:
            peers = [
                p
                for p in shared
                if p["player_uid"] in e["shared_with"]
                and e["player_uid"] in p["shared_with"]
                and abs(p["video_ms"] - e["video_ms"]) <= 1000
            ]
            for p in peers:
                group.append(p)
                shared.remove(p)
        members = {e["player_uid"] for e in group}
        if (
            len(members) != len(group)
            or len(group) < 2
            or any(
                e.get("killfeed_first_ms") is None or not e.get("last_seen")
                for e in group
            )
            or any(not members.issuperset(e["shared_with"]) for e in group)
        ):
            continue
        group.sort(key=lambda e: e["killfeed_first_ms"])
        options = _read_options(routes, source, group, surface)
        readings = _named_departures(group, options, frames, times, source)
        if not readings:
            continue
        for event, reading in zip(group, readings, strict=True):
            event["prior_shared_claim"] = dict(
                position=event["position"],
                shared_with=event.pop("shared_with"),
                marker=event["marker"],
                transition=event.get("transition"),
            )
            event.update(
                marker=None,
                transition=reading,
                position=list(reading["position"]),
                location_source="observed_portrait_transition",
            )
        changed = True
    if changed:
        resolve_shared_claims(events, source["avatar_diameter_px"], teams)
