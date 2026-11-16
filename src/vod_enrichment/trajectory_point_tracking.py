"""Optional point trackers. Coordinates are native crop pixels in (x, y) order.

This module does not bind a point to a player or interpret visibility as life.
Importing it does not import torch, fetch weights, or initialise a GPU.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib
from pathlib import Path
import sys
from typing import Sequence

import numpy as np


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PointQuery:
    query_id: str
    xy: tuple[float, float]
    frame_index: int = 0
    source: str = 'machine_candidate'
    player_uid: str | None = None


@dataclass
class PointTrackFrame:
    frame_index: int
    query_ids: list[str]
    xy: list[list[float]]
    visible: list[bool]
    provenance: dict

    def to_dict(self) -> dict:
        return asdict(self)


def crop_to_frame_xy(points, roi_px: Sequence[float]) -> np.ndarray:
    """Inverse of an unresized [x,y,w,h] crop; preserve subpixel coordinates."""
    if len(roi_px) != 4 or roi_px[2] <= 0 or roi_px[3] <= 0:
        raise ValueError('ROI must be [x,y,width,height] with positive size')
    return np.asarray(points, dtype=np.float32).reshape(-1, 2) + np.asarray(roi_px[:2])


def frame_to_crop_xy(points, roi_px: Sequence[float]) -> np.ndarray:
    return np.asarray(points, dtype=np.float32).reshape(-1, 2) - crop_to_frame_xy([[0, 0]], roi_px)


def _source_path(source_root: str | Path | None, package: str) -> None:
    if source_root is not None:
        path = Path(source_root).resolve()
        if not (path / package).is_dir():
            raise ValueError(f'{path} does not contain package {package}')
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _frame(frame) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Expected uint8 BGR frame [H,W,3]')
    if min(frame.shape[:2]) < 2:
        raise ValueError('Frame dimensions must be at least two pixels')
    return np.ascontiguousarray(frame)


def _queries(queries: Sequence[PointQuery], shape) -> tuple[list[PointQuery], np.ndarray]:
    queries = list(queries)
    if not queries or len({q.query_id for q in queries}) != len(queries):
        raise ValueError('Expected nonempty queries with unique IDs')
    xy = np.asarray([q.xy for q in queries], dtype=np.float32)
    h, w = shape[:2]
    if xy.shape != (len(queries), 2) or not np.isfinite(xy).all():
        raise ValueError('Queries must contain finite xy coordinates')
    if (xy < 0).any() or (xy[:, 0] >= w).any() or (xy[:, 1] >= h).any():
        raise ValueError('Query coordinates must lie inside the native crop')
    return queries, xy


class TapNextPPAdapter:
    """One persistent causal state; call start() to replace the query collection.

    Separate adapters may share weights using ``fork()`` but never share state.
    No overlap is replayed: frame_index must advance by exactly direction.
    """
    backend = 'tapnextpp'

    def __init__(self, checkpoint: str | Path, *, source_root=None, device='cuda',
                 input_resolution=256, expected_sha256: str | None = None):
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.checkpoint_sha256 = file_sha256(checkpoint)
        if expected_sha256 and self.checkpoint_sha256 != expected_sha256:
            raise ValueError('Checkpoint SHA256 mismatch')
        if input_resolution not in (256, 512):
            raise ValueError('Use an official 256 or 512 checkpoint resolution')
        _source_path(source_root, 'tapnet')
        module = importlib.import_module('tapnet.tapnextpp.votsp2026.model')
        self.model = module.TAPNextPP.from_checkpoint(
            checkpoint, device=device, input_resolution=input_resolution,
            compile_model=False, half_precision=False)
        self.metadata = dict(backend=self.backend, checkpoint=str(checkpoint),
                             checkpoint_sha256=self.checkpoint_sha256,
                             input_resolution=input_resolution, device=str(device),
                             coordinate_space='native_crop_xy', color_space='BGR')
        self.reset()

    def reset(self):
        self.state = None
        self.queries = []
        self.frame_index = None
        self.shape = None
        self.direction = 1

    def fork(self) -> 'TapNextPPAdapter':
        """Share eval weights, create an empty independent tracking state."""
        other = object.__new__(type(self))
        other.model = self.model
        other.metadata = dict(self.metadata)
        other.checkpoint_sha256 = self.checkpoint_sha256
        other.reset()
        return other

    def start(self, frame_bgr, queries: Sequence[PointQuery], *, frame_index: int = 0,
              direction: int = 1) -> PointTrackFrame:
        if direction not in (-1, 1):
            raise ValueError('direction must be +1 or -1')
        frame = _frame(frame_bgr)
        queries, xy = _queries(queries, frame.shape)
        if any(q.frame_index != frame_index for q in queries):
            raise ValueError('All start queries must be anchored at frame_index')
        # Reset explicitly, even when query count is unchanged.
        self.reset()
        self.queries, self.direction, self.shape = queries, direction, frame.shape
        positions, visible, state = self.model.track_frame(frame, query_points_xy=xy, state=None)
        self.state, self.frame_index = state, frame_index
        return self._result(positions, visible)

    def step(self, frame_bgr, *, frame_index: int, query_ids=None) -> PointTrackFrame:
        if self.state is None:
            raise ValueError('Call start() before step()')
        if query_ids is not None and list(query_ids) != [q.query_id for q in self.queries]:
            raise ValueError('Query collection changed; call start() to reinitialise state')
        if frame_index != self.frame_index + self.direction:
            raise ValueError('Nonconsecutive frame; reset/replay from the correct state snapshot')
        frame = _frame(frame_bgr)
        if frame.shape != self.shape:
            raise ValueError('Crop geometry changed; call start() to reinitialise state')
        positions, visible, state = self.model.track_frame(frame, state=self.state)
        self.state, self.frame_index = state, frame_index
        return self._result(positions, visible)

    def _result(self, positions, visible) -> PointTrackFrame:
        xy = np.asarray(positions, dtype=np.float32)
        vis = np.asarray(visible, dtype=bool)
        if xy.shape != (len(self.queries), 2) or vis.shape != (len(self.queries),):
            raise RuntimeError('Tracker returned unexpected point dimensions')
        if not np.isfinite(xy).all():
            raise RuntimeError('Tracker returned nonfinite coordinates')
        return PointTrackFrame(self.frame_index, [q.query_id for q in self.queries],
            xy.tolist(), vis.tolist(), dict(self.metadata, direction=self.direction,
            anchor_sources={q.query_id: q.source for q in self.queries},
            anchor_frame_indices={q.query_id: q.frame_index for q in self.queries},
            player_uids={q.query_id: q.player_uid for q in self.queries},
            observation_status='model_estimate', visibility_is_life_state=False))


class CoTracker3OfflineAdapter:
    """Optional difficult-window backend; never falls back to synthetic tracks."""
    backend = 'cotracker3_offline'

    def __init__(self, checkpoint: str | Path, *, source_root=None, device='cuda',
                 expected_sha256: str | None = None):
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.checkpoint_sha256 = file_sha256(checkpoint)
        if expected_sha256 and self.checkpoint_sha256 != expected_sha256:
            raise ValueError('Checkpoint SHA256 mismatch')
        _source_path(source_root, 'cotracker')
        import torch
        module = importlib.import_module('cotracker.predictor')
        self.model = module.CoTrackerPredictor(checkpoint=str(checkpoint), offline=True, v2=False).to(device)
        self.device = device
        self.metadata = dict(backend=self.backend, checkpoint=str(checkpoint),
            checkpoint_sha256=self.checkpoint_sha256, coordinate_space='native_crop_xy',
            device=str(device), support_grid_points=36)

    def track_window(self, frames_bgr, queries: Sequence[PointQuery], *,
                     first_frame_index=0, backward_tracking=True) -> list[PointTrackFrame]:
        import torch
        frames = [_frame(frame) for frame in frames_bgr]
        if not frames or any(f.shape != frames[0].shape for f in frames):
            raise ValueError('Expected nonempty frames with constant geometry')
        queries, xy = _queries(queries, frames[0].shape)
        times = np.asarray([q.frame_index - first_frame_index for q in queries])
        if (times < 0).any() or (times >= len(frames)).any():
            raise ValueError('Query frame outside the supplied window')
        # CoTracker accepts RGB [B,T,3,H,W] floats in [0,255], queries (t,x,y).
        video = torch.from_numpy(np.stack(frames)[..., ::-1].copy()).permute(0, 3, 1, 2)[None].float().to(self.device)
        q = torch.from_numpy(np.column_stack((times, xy)).astype(np.float32))[None].to(self.device)
        with torch.inference_mode():
            tracks, visible = self.model(video, queries=q, backward_tracking=backward_tracking)
        tracks, visible = tracks[0].cpu().numpy(), visible[0].cpu().numpy()
        if not np.isfinite(tracks).all():
            raise RuntimeError('CoTracker returned nonfinite coordinates')
        return [PointTrackFrame(first_frame_index + i, [q.query_id for q in queries],
            tracks[i].tolist(), visible[i].astype(bool).tolist(), dict(self.metadata,
            anchor_sources={q.query_id: q.source for q in queries},
            backward_tracking=backward_tracking, observation_status='model_estimate',
            visibility_is_life_state=False)) for i in range(len(frames))]
