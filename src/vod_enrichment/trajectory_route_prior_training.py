"""Build map-specific movement priors from aggregated trajectories in separate replay series."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np

from src.team_analysis.minimap import broadcast_projection_version, rib_to_broadcast_plot
from .replay import context, load_replay
from .trajectory_reconstruction import sha
from .trajectory_route_prior import DURATIONS, FRACTIONS
from .trajectory_routes import SPEED


def _sample_track(points):
    """Resample uninterrupted, living motion at one second intervals."""
    run = []
    for point in [*points, None]:
        if run and (
            point is None
            or point[0] > run[-1][1] + 0.001
            or point[0] <= run[-1][0]
            or point[0] - run[-1][0] > 1500
            or np.hypot(point[2] - run[-1][2], point[3] - run[-1][3])
            > SPEED * (point[0] - run[-1][0])
        ):
            if run[-1][0] - run[0][0] >= 4000:
                t, _, x, y = np.asarray(run).T
                grid = np.arange(t[0], t[-1] + 0.0001, 1000)
                yield np.column_stack((np.interp(grid, t, x), np.interp(grid, t, y)))
            run = []
        if point is not None:
            run.append(point)


def _map_tracks(repo, map_id, replay):
    tracks = []
    for rnd in replay["rounds"]:
        if not isinstance(rnd.get("freezetimeEndT"), (float, int)):
            continue
        grouped = defaultdict(list)
        for p in context(map_id, rnd["roundNum"], repo)["positions"]:
            if p["action_ms"] < 0:
                continue
            x, y = rib_to_broadcast_plot(p["x"], p["y"], replay["bounds"], replay["map"])
            if 0 <= x <= 100 and 0 <= y <= 100:
                grouped[p["player_id"]].append(
                    (p["action_ms"], p["valid_until_ms"], x, y)
                )
        for points in grouped.values():
            tracks.extend(_sample_track(points))
    return tracks


def _series_bins(tracks, seconds):
    start, end, residual = [], [], []
    offsets = FRACTIONS * seconds
    lo = offsets.astype(int)
    u = (offsets - lo)[None, :, None]
    for track in tracks:
        n = len(track) - seconds
        if n <= 0:
            continue
        idx = np.arange(n)[:, None]
        v = (1 - u) * track[idx + lo] + u * track[idx + np.minimum(lo + 1, seconds)]
        a, b = track[:n], track[seconds:]
        start.extend(a)
        end.extend(b)
        residual.extend(
            (
                v
                - (1 - FRACTIONS)[None, :, None] * a[:, None]
                - FRACTIONS[None, :, None] * b[:, None]
            )[:, 1:-1]
        )
    if not start:
        return {}
    ends = np.column_stack((start, end))
    offsets = np.reshape(residual, (len(ends), -1))
    # A source gets one vote per origin/destination bin, irrespective of its duration.
    keys, index, counts = np.unique(
        np.floor(ends / 5).astype(np.int16),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    data = np.column_stack((ends, offsets, np.mean(offsets**2, axis=1)))
    sums = np.column_stack([np.bincount(index, weights=col) for col in data.T])
    return {tuple(key): row for key, row in zip(keys, sums / counts[:, None])}


def build(repo, map_ids, output):
    repo, output = Path(repo), Path(output)
    if len({s.split("-m")[0] for s in map_ids}) != len(map_ids) or len(map_ids) < 3:
        raise ValueError("Choose at least three maps from distinct series")
    groups = {s: defaultdict(list) for s in DURATIONS}
    sources = []
    map_name = None
    for mid in map_ids:
        row, replay = load_replay(mid, repo)
        if map_name is not None and replay["map"] != map_name:
            raise ValueError("All prior sources must use the same map")
        map_name = replay["map"]
        sources.append(
            dict(
                map_id=mid,
                series_id=str(row["series_id"]),
                sha256=sha(repo / "exports/vct_2026" / row["rel_path"]),
            )
        )
        tracks = _map_tracks(repo, mid, replay)
        for s, by_cell in groups.items():
            for key, data in _series_bins(tracks, s).items():
                by_cell[key].append(data)
    result = {}
    for s, by_cell in groups.items():
        vals = [
            np.r_[np.mean(v, axis=0), len(v)] for v in by_cell.values() if len(v) >= 3
        ]
        result[f"seconds_{s}"] = np.asarray(vals, dtype=np.float32).reshape(-1, 20)
    if not any(len(v) for v in result.values()):
        raise ValueError("No origin/destination bin has support from three series")
    result["metadata"] = np.array(
        json.dumps(dict(version=1, map_name=map_name, sources=sources,
                        projection=broadcast_projection_version(map_name)))
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "model.npz"
        np.savez_compressed(path, **result)
        path.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-repo", type=Path, required=True)
    parser.add_argument("--map-id", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    build(args.replay_repo, args.map_id, args.output)


if __name__ == "__main__":
    main()
