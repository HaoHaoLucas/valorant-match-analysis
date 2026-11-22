"""Use the hash-registered map artwork to reject background and route weak gaps."""
from bisect import bisect_left, bisect_right
from collections import Counter
from heapq import heappop, heappush
import math

import cv2
import numpy as np

from .trajectory_reconstruction import map_image
from .trajectory_route_appearance import named_root, valid


class Surface:
    # Half a plot unit per cell. The official 2D artwork can contain thin borders.
    scale = 2

    def __init__(self, alpha):
        size = 100*self.scale+1
        footprint = cv2.resize(alpha, (size,size), interpolation=cv2.INTER_AREA) > 25
        self.distance = cv2.distanceTransform((~footprint).astype('uint8'), cv2.DIST_L2, 5)/self.scale
        self.walk = self.distance <= .55
        self.counts = Counter()

    def cell(self, xy):
        return tuple(round(v*self.scale) for v in xy)

    def distance_at(self, xy):
        x,y = self.cell(xy)
        return float(self.distance[y,x])

    def bridge(self, start, end, duration, speed):
        length = math.dist(start, end)
        if length < 3 or duration < 250 or self.distance_at(start) > .55 or self.distance_at(end) > .55:
            return None
        samples = np.linspace(start, end, math.ceil(length*self.scale)+1)
        if all(self.distance_at(p) <= .75 for p in samples):
            return None
        src, dst = self.cell(start), self.cell(end)
        limit = duration*speed*self.scale
        queue = [(math.dist(src,dst), 0., src)]
        parents = {}
        costs = {src: 0.}
        while queue:
            lower, cost, node = heappop(queue)
            if lower > limit or cost > costs[node]:
                continue
            if node == dst:
                path = [node]
                while path[-1] != src:
                    path.append(parents[path[-1]])
                points = [start, *[(x/self.scale,y/self.scale) for x,y in reversed(path)], end]
                compact = [points[0]]
                for p in points[1:]:
                    if math.dist(compact[-1],p) > 1e-8:
                        compact.append(p)
                arc = np.concatenate(([0.],np.cumsum([math.dist(a,b) for a,b in zip(compact,compact[1:])])))
                if arc[-1] <= duration*speed+1e-8:
                    self.counts['mapped_detours'] += 1
                    return np.asarray(compact), arc
                break
            x,y = node
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
                nx,ny = x+dx,y+dy
                if not (0 <= nx < self.walk.shape[1] and 0 <= ny < self.walk.shape[0] and self.walk[ny,nx]):
                    continue
                if dx and dy and not (self.walk[y,nx] and self.walk[ny,x]):
                    continue
                other = (nx,ny)
                new = cost + math.hypot(dx,dy)
                if new < costs.get(other,math.inf):
                    costs[other] = new
                    parents[other] = node
                    heappush(queue,(new+math.dist(other,dst),new,other))
        self.counts['unresolved_detours'] += 1
        return None


def registered_artwork(source):
    image = map_image(source)
    if image is None:
        return None
    rgba = cv2.imread(str(image),cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return None
    return Surface(rgba[:,:,3])


def load(source, frames):
    surface = registered_artwork(source)
    if surface is None:
        return None
    roots = [surface.distance_at(p['position']) for f in frames if valid(f) for p in f['players'] if named_root(p)]
    if len(roots) < 10 or np.quantile(roots,.95) > 1.5:
        return None
    return surface


def release_isolated_background(bundle, source, observations, surface):
    """Release an isolated weak binding when its entire icon is outside the registered artwork."""
    rect = (source.get("registration") or {}).get("rect")
    if surface is None or not rect or not source.get("avatar_diameter_px"):
        return bundle, []
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    frames = bundle["frames"]
    times = [f["video_ms"] for f in frames]
    samples = {
        (o.get("round_uid"), o["video_ms"]): o["detections"]
        for o in observations
        if o.get("view_valid") and not o.get("cut") and o.get("detections")
    }
    detections = {}
    for index, f in enumerate(frames):
        points = samples.get((f["round_uid"], f["video_ms"]))
        if valid(f) and points:
            detections[index] = points
    observed = sorted(detections)
    changes = {}
    report = []
    for i in observed:
        frame = frames[i]
        t = times[i]
        for p in frame["players"]:
            if (
                not named_root(p)
                or len(p["observation_ids"]) != 1
                or (p.get("provenance") or {}).get("human_confirmed")
                or p.get("verified_displacement")
            ):
                continue
            xy = p["position"]
            outside = surface.distance_at(xy)
            if outside < max(1.75, 0.5 * diameter + 0.25):
                continue
            key = p["observation_ids"][0]
            row = next((z for z in detections[i] if z.get("detection_id") == key), None)
            if (
                row is None
                or not 0 <= row.get("detector_score", 1) < 0.45
                or not row.get("center_plot")
                or math.dist(row["center_plot"], xy) > 0.1 * diameter
            ):
                continue
            entry = bisect_left(observed, i)
            left = observed[bisect_left(observed, bisect_left(times, t - 650)) : entry]
            right = observed[
                entry + 1 : bisect_left(observed, bisect_right(times, t + 650))
            ]
            if len(left) < 2 or len(right) < 2:
                continue
            if any(
                not valid(f) or f["round_uid"] != frame["round_uid"]
                for f in frames[left[0] : right[-1] + 1]
            ):
                continue
            if any(
                math.dist(d["center_plot"], xy) <= 0.9 * diameter
                for j in left + right
                for d in detections[j]
                if d.get("center_plot")
            ):
                continue
            uid = p["player_uid"]
            changes.setdefault(i, set()).add(uid)
            report.append(
                dict(
                    video_ms=t,
                    player_uid=uid,
                    released_id=key,
                    detector_score=row["detector_score"],
                    distance_outside=outside,
                    neighbor_times_ms=[times[j] for j in left + right],
                )
            )
    if not report:
        return bundle, []
    revised = list(frames)
    for i, uids in changes.items():
        revised[i] = dict(
            frames[i],
            players=[
                dict(
                    p,
                    position=None,
                    position_source=None,
                    identity_status="unassigned",
                    observation_ids=[],
                    identity_candidates=[p["player_uid"]],
                )
                if p["player_uid"] in uids
                else p
                for p in frames[i]["players"]
            ],
        )
    return dict(bundle, frames=revised), report


def constrain_matches(evidence, surface):
    if surface is None:
        return evidence
    frames = []
    for f in evidence['frames']:
        kept = {u:m for u,m in f['matches'].items() if surface.distance_at(m['position']) <= 1.5}
        surface.counts['background_matches_excluded'] += len(f['matches'])-len(kept)
        frames.append({**f,'matches':kept})
    return {**evidence,'frames':frames}


def apply_detour(surface, times, states, a, b, speed):
    if surface is None or b-a < 2:
        return
    path = surface.bridge(states[a]['position'],states[b]['position'],times[b]-times[a],speed)
    if path is None:
        return
    points,arc = path
    for i in range(a+1,b):
        distance = arc[-1]*(times[i]-times[a])/(times[b]-times[a])
        states[i]['position'] = [float(np.interp(distance,arc,points[:,k])) for k in (0,1)]
        states[i]['navigation'] = 'estimated_registered_map_path'
