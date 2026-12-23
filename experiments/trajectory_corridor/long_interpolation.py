"""Offline recovery when an implausible jump pins a player to a persistent map icon.

The alternative track uses team-coloured centres as spatial evidence only.
It does not reassign observations or change identity, life or clock decisions.
"""

from itertools import groupby, pairwise
from math import dist, inf, isfinite

import numpy as np

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import nodes, valid_point

from .mirrored_brackets import _continuous
from .physical_paths import _SPEED, _clear, _repair
from .recovery_guards import relocated_players


def _windows(times, states, valid):
    seen = [
        i for i, p in enumerate(states) if valid[i] and valid_point(p.get("position"))
    ]

    def close(j):
        if j == 0:
            return False
        i, k = seen[j - 1], seen[j]
        return (
            times[k] - times[i] <= 500
            and dist(states[i]["position"], states[k]["position"]) <= 1.2
        )

    for match, group in groupby(range(len(seen)), close):
        if not match:
            continue
        indices = list(group)
        first, last = indices[0] - 1, indices[-1]
        a, b = seen[first], seen[last]
        if last + 1 == len(seen) or not 4000 <= times[b] - times[a] <= 35000:
            continue
        icon = states[a]["position"]
        right = seen[last + 1]
        if times[right] - times[b] > 150 or dist(icon, states[right]["position"]) < 10:
            continue
        left = seen[first - 1] if first else None
        if left is not None:
            if (
                times[a] - times[left] > 150
                or dist(icon, states[left]["position"]) < 10
            ):
                continue
        elif times[a] - times[0] > 750 or times[b] - times[a] > 12000:
            continue
        if all(dist(icon, states[seen[j]]["position"]) <= 1.5 for j in indices):
            yield left, a, b, right


def _evidence(ticks, grid, start, end, icon, exit_xy, uid, teams):
    # A fixed sprite must persist even while this player is elsewhere.
    inside, outside, confirmations = [], [], []
    for tick in ticks:
        t = tick["video_ms"]
        if start <= t <= end and any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            and dist(d["center_plot"], icon) <= 3
            for d in tick["detections"]
        ):
            return False
        if any(dist(d["center_plot"], icon) <= 0.75 for d in tick["detections"]):
            if start <= t <= end:
                inside.append(t)
            elif t < start - 1000 or t > end + 1000:
                outside.append(t)
        if end <= t <= end + 1250:
            # Reuse per-centre eligibility. A marker reserved for another
            # player must not confirm the proposed exit.
            allowed = {
                did
                for _, did, owner, _ in nodes(tick, grid[t], teams[uid], teams, uid)
                if owner is None or owner == uid
            }
            if any(
                d["detection_id"] in allowed
                and d.get("visual_team_uid") == teams[uid]
                and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.65
                and dist(d["center_plot"], exit_xy) <= 3
                for d in tick["detections"]
            ):
                confirmations.append(t)
    return (
        len(inside) >= 20
        and inside[-1] - inside[0] >= 0.5 * (end - start)
        and len(outside) >= 25
        and outside[-1] - outside[0] >= 3000
        and len(confirmations) >= 2
    )


def _candidate_centres(
    ticks, grid, teams, uid, surface, icon, start, end, left, right, relocated
):
    for tick in ticks:
        t = tick["video_ms"]
        if not start <= t <= end:
            continue
        by_id = {d["detection_id"]: d for d in tick["detections"]}
        for xy, did, owner, _ in nodes(tick, grid[t], teams[uid], teams, uid):
            if owner in relocated:
                continue
            det = by_id[did]
            score = det.get("detector_score", 0)
            if (
                det.get("visual_team_uid") != teams[uid]
                or not 0.25 <= score <= 1
                or dist(xy, icon) < 4
                or surface.distance_at(xy) > 0.55
                or dist(xy, right) > 2.5 + _SPEED * (end - t)
                or (left is not None and dist(xy, left) > 2.5 + _SPEED * (t - start))
            ):
                continue
            # Reward independent centres and portrait confidence, but allow a
            # teammate's track to guide a player obscured by the same stack.
            strength = det.get("visual_identity_scores", {}).get(uid, 0)
            yield t, xy, 0.25 + 0.5 * score + 0.2 * (owner is None) + 1.5 * strength


def _costs(candidates, surface, start, left):
    # Minimise motion and skipped evidence over the entire sequence. The
    # centre jitter allowance applies only to proposals before physical checks.
    costs = []
    for i, (t, xy, reward) in enumerate(candidates):
        best = (inf, None)
        if t - start <= 450 and (
            left is None or dist(left, xy) <= 2.5 + _SPEED * (t - start)
        ):
            penalty = (
                0
                if left is None
                else dist(left, xy) ** 2 / (_SPEED * (t - start) + 0.8)
            )
            best = ((t - start) / 150 - reward + penalty, None)
        for k in range(i - 1, -1, -1):
            u, prev, _ = candidates[k]
            dt = t - u
            if dt > 2000:
                break
            if dt < 50 or not isfinite(costs[k][0]):
                continue
            step = dist(xy, prev)
            if step > 1.3 + _SPEED * dt:
                continue
            cost = (
                costs[k][0]
                + step**2 / (_SPEED * dt + 0.8)
                + max(0, dt - 150) / 300
                - reward
            )
            if cost < best[0] and _clear(surface, prev, xy):
                best = (cost, k)
        costs.append(best)
    return costs


def _best_path(candidates, surface, start, end, left, right):
    costs = _costs(candidates, surface, start, left)
    ends = [
        (
            costs[i][0]
            + (end - t) / 150
            + dist(xy, right) ** 2 / (_SPEED * (end - t) + 0.8),
            i,
        )
        for i, (t, xy, _) in enumerate(candidates)
        if end - t <= 450
        and dist(xy, right) <= 2.5 + _SPEED * (end - t)
        and isfinite(costs[i][0])
    ]
    if not ends:
        return []
    optimum, index = min(ends)
    path = []
    while index is not None:
        path.append(candidates[index])
        index = costs[index][1]
    path.reverse()
    # Avoid selecting an equally plausible but spatially separate branch
    # simply because its detections came first.
    reverse = [(-t, xy, reward) for t, xy, reward in reversed(candidates)]
    suffix = _costs(reverse, surface, -end, right)[::-1]
    j = 0
    for (t, xy, reward), (before, _), (after, _) in zip(candidates, costs, suffix):
        if before + after + reward > optimum + 1:
            continue
        while j + 1 < len(path) and path[j + 1][0] <= t:
            j += 1
        if dist(xy, path[j][1]) > 6 and (
            j + 1 == len(path) or dist(xy, path[j + 1][1]) > 6
        ):
            return []
    return path


def _smooth(times, path, surface):
    # Clamp the smoother at the first and last actual measurements. Keep
    # estimates only at valid native video timestamps, never on a cut.
    stamps = [p[0] for p in path]
    xy = np.column_stack(
        [np.interp(times, stamps, [row[1][k] for row in path]) for k in (0, 1)]
    )
    t = np.asarray(times)
    smoothed = []
    for now in times:
        radius = min(1000, now - times[0], times[-1] - now)
        smoothed.append(xy[np.abs(t - now) <= radius].mean(axis=0).tolist())
    return _repair(surface, times, smoothed)


def proposals(raw, route, source):
    """Return estimated tracks for review, leaving all inputs intact."""
    if (
        raw["map_uid"] != route["map_uid"]
        or source["map_id"] != route["map_uid"]
        or raw["roster"] != route["roster"]
        or raw["provenance"] != route["provenance"]["upstream"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or not source.get("media_sha256")
        or source["media_sha256"] != raw["provenance"].get("media_sha256")
    ):
        raise ValueError("Mismatched capture")
    frames = route["frames"]
    if (
        not frames
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    times = [_finite(f["video_ms"]) for f in frames]
    valid = [valid_minimap_frame(f) for f in frames]
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    grid = dict(zip(times, frames))
    ts = [_finite(t["video_ms"]) for t in raw["observations"]]
    rid = frames[0]["round_uid"]
    if (
        len(teams) != len(route["roster"])
        or len(raw["frames"]) != len(frames)
        or any(
            r["round_uid"] != rid
            or f["round_uid"] != rid
            or r["video_ms"] != f["video_ms"]
            or row.keys() != teams.keys()
            or len(row) != len(f["players"])
            for r, f, row in zip(raw["frames"], frames, rows)
        )
        or any(b <= a for stamps in (times, ts) for a, b in pairwise(stamps))
        or any(
            t["round_uid"] != rid or t["video_ms"] not in grid
            for t in raw["observations"]
        )
    ):
        raise ValueError("Inconsistent route grid")
    ticks = [
        t
        for t in raw["observations"]
        if valid_minimap_frame(t) and valid_minimap_frame(grid[t["video_ms"]])
    ]
    surface = None
    out = []
    for uid, team in teams.items():
        if not team:
            continue
        states = [row[uid] for row in rows]
        for left, a, b, right in _windows(times, states, valid):
            lo = left if left is not None else a
            relocated = relocated_players(raw, times[lo], times[right])
            start, end = times[a], times[b]
            if (
                not _continuous(frames, rows, [uid], a, b)
                or len(
                    {
                        s.get("life_segment_id")
                        for s in states[lo : right + 1]
                        if s.get("life_segment_id") is not None
                    }
                )
                > 1
                or any(
                    nonlive_frame(frames[i])
                    or states[i].get("verified_displacement")
                    or states[i].get("life_state") not in ("alive", "unknown")
                    for i in range(lo, right + 1)
                )
                or uid in relocated
            ):
                continue
            icon = states[a]["position"]
            entry = states[left]["position"] if left is not None else None
            exit_xy = states[right]["position"]
            if not _evidence(ticks, grid, start, end, icon, exit_xy, uid, teams):
                continue
            if surface is None:
                surface = load(source, frames)
                if surface is None:
                    return []
            candidates = list(
                _candidate_centres(
                    ticks,
                    grid,
                    teams,
                    uid,
                    surface,
                    icon,
                    start,
                    end,
                    entry,
                    exit_xy,
                    relocated,
                )
            )
            path = _best_path(candidates, surface, start, end, entry, exit_xy)
            if len(path) < (end - start) / 120:
                continue
            stamps = [times[i] for i in range(a, b + 1) if valid[i]]
            # Keep both surrounding observations fixed for physical checks.
            # At a view boundary, infer no motion across the cut.
            first = left is not None and left + 1 == a
            last = b + 1 == right
            if first:
                stamps.insert(0, times[left])
                path.insert(0, (times[left], entry, 0))
            if last:
                stamps.append(times[right])
                path.append((times[right], exit_xy, 0))
            repaired = _smooth(stamps, path, surface)
            if not repaired:
                continue
            xy, bad = repaired
            out.append(
                dict(
                    player_uid=uid,
                    start_ms=start,
                    end_ms=end,
                    reason="stationary_icon_team_path",
                    measured_ticks=len(path) - first - last,
                    repaired_edges=bad,
                    points=[
                        dict(video_ms=t, position=p)
                        for t, p in zip(stamps, xy)
                        if start <= t <= end
                    ],
                )
            )
    return out
