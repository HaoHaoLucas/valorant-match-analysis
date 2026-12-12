"""Propose detector-backed alternatives when an isolated assignment redirects a track."""

from itertools import pairwise
import math

from .excursions import runs


def duplicate(groups, times, states, obs, uid, team):
    """Only override sustained votes with sustained concurrent identity evidence."""
    for left, right in pairwise(groups):
        a, b = left[-1], right[0]
        if not (
            times[a] - times[left[0]] >= 2000 and times[right[-1]] - times[b] >= 1000
        ):
            continue
        end = states[b]["position"]
        if times[b] - times[a] > 2500 or math.dist(states[a]["position"], end) < 12:
            continue
        support = []
        for i in reversed(left):
            if times[a] - times[i] > 3000:
                break
            ds = obs.get(times[i], {}).get("detections", [])
            scores = [
                d
                for d in ds
                if d.get("visual_identity_scores", {}).get(uid, 0) >= 0.8
                and d.get("visual_team_uid") == team
                and d.get("detector_score", 0) >= 0.75
            ]
            if not any(
                d["detection_id"] in states[i]["observation_ids"] for d in scores
            ):
                continue
            other = [
                d["detection_id"]
                for d in scores
                if math.dist(d["center_plot"], end) <= 4
                and math.dist(d["center_plot"], states[i]["position"]) >= 10
            ]
            if len(other) == 1:
                support.append((i, other[0]))
        if len(support) < 4 or times[support[0][0]] - times[support[-1][0]] < 300:
            continue
        for i in reversed(left):
            if times[a] - times[i] > 9500:
                break
            if i < support[-1][0] and math.dist(end, states[i]["position"]) <= 6:
                yield i, b, "concurrent", set(k for _, k in support)
                break


def fragments(groups, times, states, obs):
    """Short, distant clusters of weak centers can mimic repeated portraits."""
    strong = {
        k
        for k, g in enumerate(groups)
        if times[g[-1]] - times[g[0]] >= 650
        and sum(states[i]["position_source"] == "observed" for i in g) >= 3
    }

    # A static patch may itself have enough portrait votes to pass the
    # duration threshold. Only high-confidence centers can bound this pass.
    def confidence(i):
        did = states[i]["observation_ids"][0]
        return next(
            (
                d.get("detector_score")
                for d in obs.get(times[i], {}).get("detections", ())
                if d["detection_id"] == did
            ),
            None,
        )

    def quality(g):
        c = [confidence(i) for i in g]
        return sum(x is not None and x >= 0.8 for x in c) / len(g)

    flanks = [
        k
        for k, g in enumerate(groups)
        if (k in strong and quality(g) >= 0.5)
        or (
            len(g) >= 4
            and times[g[-1]] - times[g[0]] >= 250
            and any(states[i]["position_source"] == "observed" for i in g)
            and quality(g) == 1
        )
    ]
    for left, right in pairwise(flanks):
        if right - left < 3:
            continue
        a, b = groups[left][-1], groups[right][0]
        if left not in strong or right not in strong:
            if (left not in strong and right not in strong) or math.dist(
                states[a]["position"], states[b]["position"]
            ) > 4:
                continue
        if not 1500 <= times[b] - times[a] <= 22000:
            continue
        middle = groups[left + 1 : right]
        if any(times[g[-1]] - times[g[0]] > 1500 for g in middle):
            continue
        if any(
            math.dist(states[g[0]]["position"], states[i]["position"]) > 2
            for g in middle
            for i in g
        ):
            continue
        scores = [confidence(i) for g in middle for i in g]
        if (
            any(v is None or v <= 0 for v in scores)
            or sum(v >= 0.8 for v in scores) > len(scores) * 0.1
        ):
            continue
        if not any(
            math.dist(states[g[0]]["position"], states[h[0]]["position"]) >= 7
            for g, h in pairwise(middle)
        ):
            continue
        jumps = []
        for g, h in pairwise(groups[left : right + 1]):
            i, j = g[-1], h[0]
            d = math.dist(states[i]["position"], states[j]["position"])
            if d > 7 and d >= 0.012 * (times[j] - times[i]):
                jumps.append(d)
        if len(jumps) < 2 or sum(jumps) < 23:
            continue
        yield a, b, "fragmented", set()


def proposals(states, times, obs, uid, team):
    groups = runs(states, times)
    yield from duplicate(groups, times, states, obs, uid, team)
    yield from fragments(groups, times, states, obs)
