"""Apply bounded refinements to a private candidate without changing production V2."""

import math
from bisect import bisect_left, bisect_right
from itertools import pairwise
from .repair import repair
from .excursions import repair_excursions
from .motion import candidates
from src.vod_enrichment.trajectory_route_surface import registered_artwork
from src.vod_enrichment.trajectory_v2 import SPEED


def anchor_blend(times, prior, current, surface):
    """Taper a reversing peer path into a single smooth bracket near its anchor.

    Input lists start at the shared anchor, proceeding into the repaired part.
    The final sample of the taper is untouched to keep the seam continuous.
    """
    horizon = 4000
    if len(times) < 4 or times[-1] < horizon or not surface:
        return []
    if any(
        p.get("method") != "v2_bracket"
        or p.get("position_source") != "interpolated"
        or not p.get("position")
        for p in prior[1:-1]
    ):
        return []
    supports = prior[1].get("support_ids", [])
    if len(supports) != 2 or any(p.get("support_ids") != supports for p in prior[1:-1]):
        return []
    a = current[0]["position"]
    xy = [p["position"] for p in current]
    radii = [math.dist(a, q) for q in xy]
    # The other player's track passes through the target, then moves away
    # again and is forced back to the target at the last moment.
    if (
        max((r for t, r in zip(times, radii) if 0 < t <= 600), default=0) < 1.5
        or min((r for t, r in zip(times, radii) if 650 <= t < 1800), default=100) > 1.2
    ):
        return []
    result = [a]
    for dt, p, q in zip(times[1:-1], prior[1:-1], xy[1:-1], strict=True):
        base = p["position"]
        if math.dist(q, base) > 6:
            return []
        alpha = dt / horizon
        result.append([x + alpha * (y - x) for x, y in zip(base, q)])
    result.append(xy[-1])
    if any(surface.distance_at(p) > 1.5 for p in result):
        return []
    if any(
        math.dist(p, q) > (tb - ta) * SPEED + 1e-7
        for (ta, p), (tb, q) in pairwise(zip(times, result))
    ):
        return []
    return result[1:-1]


def refine_ends(route, base, source, shared):
    activity = [
        a for a in shared if a["status"] == "applied" and a["end"] - a["start"] >= 9000
    ]
    if not activity:
        return
    surface = registered_artwork(source)
    times = [f["video_ms"] for f in route["frames"]]
    slots = {p["player_uid"]: i for i, p in enumerate(route["frames"][0]["players"])}
    for a in activity:
        slot = slots[a["uid"]]
        for key, direction in [("start", 1), ("end", -1)]:
            t = a[key]
            indices = (
                list(range(bisect_left(times, t), bisect_left(times, t + 4000) + 1))
                if direction == 1
                else list(
                    range(bisect_left(times, t), bisect_right(times, t - 4000) - 2, -1)
                )
            )
            before = [base["frames"][i]["players"][slot] for i in indices]
            after = [route["frames"][i]["players"][slot] for i in indices]
            blend = anchor_blend(
                [abs(times[i] - t) for i in indices], before, after, surface
            )
            if not blend:
                continue
            a.setdefault("taper", {})[key] = len(blend)
            for p, q in zip(after[1:-1], blend, strict=True):
                p["position"] = q
                p["bracket_support_ids"] = before[1]["support_ids"]


def refine(raw, route, source, *, base, shared, detectors):
    if detectors:
        refine_ends(route, base, source, shared)
    changes = repair_excursions(raw, route, source, propose=candidates)
    if detectors:
        changes.extend(repair(raw, route, source=source, alternatives=True))
        from .reacquire import repair_reacquisition

        changes.extend(repair_reacquisition(raw, route, source))
    return changes
