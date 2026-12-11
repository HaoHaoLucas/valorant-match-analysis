"""Experimental point abstention and reachable areas for weak V2 interpolation."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .trajectory_route_appearance import valid
from .trajectory_v2 import MAX_OBSERVER_PRIOR_MS, MAX_SAMPLE_GAP, SPEED


def _walk_graph(mask, scale):
    """Eight-neighbour map distances in plot units, with no diagonal corner cuts."""
    height, width = mask.shape
    nodes = np.arange(mask.size).reshape(mask.shape)
    rows, cols, values = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y = slice(0, height - dy)
        x = slice(max(0, -dx), min(width, width - dx))
        v = slice(dy, height)
        u = slice(max(0, dx), min(width, width + dx))
        ok = mask[y, x] & mask[v, u]
        if dy and dx:
            ok &= mask[y, u] & mask[v, x]
        rows.append(nodes[y, x][ok])
        cols.append(nodes[v, u][ok])
        values.append(np.full(ok.sum(), math.hypot(dy, dx) / scale))
    return coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(mask.size, mask.size)).tocsr()


def _distances(surface):
    """Cache only for this round. Return distances sampled on a 101 x 101 plot grid."""
    graph = None
    grid = np.ones((101, 101), dtype=bool) if surface is None else surface.walk[::surface.scale, ::surface.scale]

    @lru_cache(maxsize=12)
    def distances(point):
        nonlocal graph
        if surface is None:
            y, x = np.ogrid[:101, :101]
            return np.hypot(x - point[0], y - point[1])
        sx, sy = surface.cell(point)
        if not surface.walk[sy, sx]:
            return None
        if graph is None:
            graph = _walk_graph(surface.walk, surface.scale)
        idx = sy * surface.walk.shape[1] + sx
        offset = math.dist(point, (sx / surface.scale, sy / surface.scale))
        field = dijkstra(graph, directed=False, indices=idx).reshape(surface.walk.shape)
        return field[::surface.scale, ::surface.scale] + offset

    return grid, distances


def _quality(player, detection, team):
    uid = player["player_uid"]
    scores = detection.get("visual_identity_scores") or detection.get("identity_scores", {})
    rival = max((value for name, value in scores.items() if name != uid), default=0.)
    if (player.get("identity_conflict") or (team and detection.get("visual_team_uid") not in (None, team))
            or (rival >= .8 and rival > scores.get(uid, 0.))):
        return "conflict"
    if player.get("identity_status") != "assigned" or player.get("position_source") == "group_shared":
        return "ambiguous"
    return "assigned"


def _region(anchors, ages, grid, distances, mapped):
    mask = grid.copy()
    for (_, xy, quality), age in zip(anchors, ages, strict=True):
        if quality != "assigned":
            continue
        field = distances(xy)
        if field is None:
            return None, "off_surface"
        # Same endpoint allowance and speed envelope as the V2 bridge.
        mask &= field <= 1. + SPEED * age
    if not mask.any():
        return None, "empty_intersection"
    if np.array_equal(mask, grid):
        return None, "uninformative"
    rows, edges = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    runs = np.column_stack((rows[::2], edges[::2], edges[1::2] - 1))
    return dict(space="plot_percent", grid_size=101, distance="walk" if mapped else "euclidean",
                runs_y_x0_x1=runs.tolist(), cells=int(mask.sum())), "bounded"


def _proposal(player, time, anchors, ids, field, mapped):
    """Each anchor is (video_ms, plot_xy, quality). No scoring references enter this decision."""
    ages = [abs(time - t) for t, _, _ in anchors]
    trusted = [age for age, (_, _, q) in zip(ages, anchors, strict=True) if q == "assigned"]
    if sum(ages) <= MAX_OBSERVER_PRIOR_MS:
        return None
    # Ambiguous ownership alone is insufficient negative evidence to remove a
    # nearby estimate. Do not use a contradictory endpoint to refresh a hold.
    supported = [age for age, (_, _, q) in zip(ages, anchors, strict=True) if q != "conflict"]
    if supported and min(supported) <= MAX_OBSERVER_PRIOR_MS:
        return None
    if not trusted:
        region, reason = None, "no_trusted_anchor"
    else:
        region, reason = _region(anchors, ages, *field, mapped)
    replacement = dict(player, position=None, position_source=None, observation_ids=[], identity_status="unassigned",
                       method="v3_bracket_region" if region else "v3_bracket_abstain",
                       gap_evidence=dict(support_ids=list(ids), ages_ms=ages, reason=reason,
                                         endpoint_quality=[q for _, _, q in anchors]))
    for key in ("support_ids", "conditional_alive", "uncertainty", "camera_gap_estimate", "plausible_region"):
        replacement.pop(key, None)
    if region:
        replacement["plausible_region"] = region
    return replacement


def propose_gap_regions(raw, routes, *, surface=None):
    """Return window-grouped proposals without editing the input routes or changing break flags."""
    frames = routes["frames"]
    field = _distances(surface)
    teams = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    detections = {(obs["video_ms"], d["detection_id"]): d
                  for obs in raw["observations"] if obs.get("view_valid") and not obs.get("cut")
                  for d in obs["detections"]}
    endpoints = {}
    brackets = defaultdict(list)
    for index, frame in enumerate(frames):
        t = frame["video_ms"]
        for player in frame["players"]:
            uid = player["player_uid"]
            if player["position"] is None or player["life_state"] == "dead":
                continue
            if player.get("method") == "v2_bracket" and player["position_source"] == "interpolated":
                ids = tuple(player.get("support_ids", ()))
                if len(ids) == 2:
                    brackets[uid, ids].append((index, player))
            elif player["position_source"] in ("observed", "tracked", "group_shared") and valid(frame):
                for did in player["observation_ids"]:
                    det = detections.get((t, did))
                    if det is not None:
                        quality = _quality(player, det, teams[uid])
                        endpoints[uid, did] = index, (t, tuple(player["position"]), quality)
    proposals = []
    counts = Counter()
    for (uid, ids), rows in brackets.items():
        left, right = (endpoints.get((uid, did)) for did in ids)
        if not left or not right:
            counts["missing_support_windows"] += 1
            continue
        a, first = left
        b, last = right
        if last[0] - first[0] <= MAX_OBSERVER_PRIOR_MS:
            continue
        # Do not bridge newer post-processing cuts, deaths, revivals or discontinuities.
        if not (a < rows[0][0] <= rows[-1][0] < b and _continuous(frames, uid, a, b)):
            counts["boundary_windows"] += 1
            continue
        window = json.dumps([frames[a]["round_uid"], uid, *ids], separators=(",", ":"))
        before = len(proposals)
        for index, player in rows:
            time = frames[index]["video_ms"]
            replacement = _proposal(player, time, (first, last), ids, field, surface is not None)
            if replacement is not None:
                proposals.append(dict(video_ms=time, player_uid=uid, replacement=replacement, window_id=window))
                counts[replacement["gap_evidence"]["reason"]] += 1
        if len(proposals) > before:
            counts["proposed_windows"] += 1
    return dict(proposals=proposals, summary=dict(counts, proposed_points=len(proposals)))


def _continuous(frames, uid, start, end):
    segment = None
    for i in range(start, end + 1):
        frame = frames[i]
        player = next((p for p in frame["players"] if p["player_uid"] == uid), None)
        if not valid(frame) or not player or player["life_state"] == "dead":
            return False
        if i > start and (player.get("break_before") or player.get("verified_displacement")
                          or frame["round_uid"] != frames[start]["round_uid"]
                          or not 0 < frame["video_ms"] - frames[i - 1]["video_ms"] <= MAX_SAMPLE_GAP):
            return False
        life = player.get("life_segment_id")
        if life is not None:
            if segment is not None and life != segment:
                return False
            segment = life
    return True
