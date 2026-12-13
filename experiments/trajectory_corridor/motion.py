"""Find isolated, implausible runs without discarding nearby credible bends."""

import math

from .excursions import runs, bracket_candidates
from src.vod_enrichment.trajectory_v2 import SPEED


def candidates(states, times):
    """Prefer short repairs between supported turns over cutting across them."""
    groups = runs(states, times)
    info = []
    for g in groups:
        duration = times[g[-1]] - times[g[0]]
        observed = sum(states[i]["position_source"] == "observed" for i in g)
        assigned = sum(states[i]["identity_status"] == "assigned" for i in g)
        info.append((duration, observed, assigned))
    proposals = []

    def point(i):
        return states[i]["position"]

    def credible(k):
        duration, observed, assigned = info[k]
        return duration >= 400 and observed >= 1 and assigned >= 1

    anchors = [k for k in range(len(groups)) if credible(k)]
    for left in anchors:
        a = groups[left][-1]
        for right in range(left + 2, len(groups)):
            b = groups[right][0]
            span = times[b] - times[a]
            if span > 25000:
                break
            if not credible(right) or span < 450:
                continue
            if not any(
                info[k][0] >= 1200 and info[k][1] >= 4 and info[k][2] >= 4
                for k in (left, right)
            ):
                continue
            start, end = point(a), point(b)
            displacement = math.dist(start, end)
            if displacement > min(23, SPEED * span):
                continue
            inner = groups[left + 1 : right]
            if any(info[k][0] > 4000 for k in range(left + 1, right)):
                continue
            # Each displaced run must be separated from both flanks. An
            # intermediate position near either flank is itself a possible turn.
            distance = min(
                min(math.dist(point(i), start), math.dist(point(i), end))
                for g in inner
                for i in (g[0], g[-1])
            )
            if distance < 8 or (
                min(info[left][1], info[right][1]) < 3 and distance < 13
            ):
                continue
            first, last = inner[0][0], inner[-1][-1]
            outward = math.dist(point(first), start)
            inward = math.dist(point(last), end)
            rates = (
                outward / (times[first] - times[a]),
                inward / (times[b] - times[last]),
            )
            excess = outward + inward - displacement
            if excess < 14:
                continue
            sparse = sum(info[k][1] for k in range(left + 1, right)) <= 6
            frozen = all(
                math.dist(point(i), point(first)) <= 2.5 for g in inner for i in g
            )
            fast = max(rates) >= 0.012
            # A lone vote can pull a nearly stationary player far out and
            # back even with enough elapsed time for a plausible speed.
            far_return = (
                distance >= 14
                and excess >= 24
                and displacement <= 10
                and (frozen or sum(len(g) for g in inner) <= 8)
            )
            # Sustained detector votes are protected unless practically static
            # and separated by two sharp changes in direction.
            if not sparse and not (frozen and min(rates) >= 0.009 and excess >= 25):
                continue
            if span > 10000:
                if not (
                    sparse and distance >= 25 and displacement <= 10 and excess >= 45
                ):
                    continue
            elif not (fast or far_return):
                continue
            proposals.append((a, b, max(rates)))
    proposals.extend(bracket_candidates(states, times))
    selected = []
    for a, b, rate in sorted(proposals, key=lambda p: times[p[1]] - times[p[0]]):
        if not any(max(a, i) < min(b, k) for i, k, _ in selected):
            selected.append((a, b, rate))
    yield from sorted(selected)
