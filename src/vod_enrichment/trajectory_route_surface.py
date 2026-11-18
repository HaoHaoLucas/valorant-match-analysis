"""Use the hash-registered map artwork to reject background and route weak gaps."""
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
