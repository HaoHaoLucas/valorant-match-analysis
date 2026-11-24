"""Local source acquisition and timestamp-preserving decoding."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

from .store import ROOT, atomic_json, locked


def register_asset(path: Path, *, source_url: str | None = None, root: Path = ROOT) -> str:
    path = path.resolve()
    media = (root / "media").resolve()
    if not path.is_relative_to(media):
        raise ValueError("Evidence must be stored under the media directory")
    asset_id = hashlib.sha256(path.relative_to(media).as_posix().encode()).hexdigest()[:24]
    with locked(root / "asset_registry"):
        manifest = root / "assets.json"
        rows = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        rows[asset_id] = {"rel_path": path.relative_to(media).as_posix(), "source_url": source_url,
                          "size_bytes": path.stat().st_size}
        atomic_json(manifest, rows)
    return asset_id


def probe(path: Path) -> dict:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return {"width": stream.width, "height": stream.height,
                "fps": float(stream.average_rate or 0), "time_base": str(stream.time_base),
                "duration_ms": float(container.duration or 0) / 1000}


def acquire(url: str, *, root: Path = ROOT) -> dict:
    """Use normal anonymous video extraction. Authentication failures are explicit."""
    import imageio_ffmpeg
    from yt_dlp import YoutubeDL

    if urlparse(url).scheme != "https" or urlparse(url).hostname not in {"www.youtube.com", "youtube.com", "youtu.be"}:
        raise ValueError("Only discovered HTTPS YouTube sources are supported")
    media = root / "media"
    media.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(media).free < 10 * 1024**3:
        raise OSError("Less than 10 GiB free; source download paused")
    options = {"format": "bv[height>=1080][fps>=30]/bv[fps>=30]/bv", "noplaylist": True,
               "outtmpl": str(media / "%(id)s.%(ext)s"), "continuedl": True,
               "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(), "retries": 2,
               "socket_timeout": 30, "max_filesize": 40 * 1024**3, "quiet": True, "noprogress": True,
               "js_runtimes": {"node": {}}}
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.is_file():
        raise FileNotFoundError("Extractor did not produce a video file")
    metadata = probe(path)
    asset_id = register_asset(path, source_url=url, root=root)
    result = {"asset_id": asset_id, "source_url": url, "title": info.get("title"),
              "upload_date": info.get("upload_date"), "video_id": info["id"], **metadata}
    atomic_json(root / "sources" / f"video-{info['id']}.json", result)
    return result


def frames(path: Path, start_ms: float, end_ms: float, fps: float | None = 5, *, decode_threads: int = 0):
    """Yield actual presentation timestamps; sampling never invents frame times."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if decode_threads:
            stream.thread_count = decode_threads
        container.seek(max(0, int(start_ms / 1000 / float(stream.time_base))), stream=stream, backward=True)
        next_time = start_ms
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts_ms = float(frame.pts * stream.time_base) * 1000
            if pts_ms < start_ms - 0.001:
                continue
            if pts_ms >= end_ms:
                break
            if fps and pts_ms + 0.001 < next_time:
                continue
            yield pts_ms, frame.to_ndarray(format="bgr24")
            if fps:
                next_time = pts_ms + 1000 / fps


def nearest_frame(path: Path, target_ms: float, start_ms: float, end_ms: float,
                  max_delta_ms: float = 50):
    """Decode the nearest real frame on either side of target within one segment."""
    if not all(map(lambda v: isinstance(v, (int, float)),
                   (target_ms, start_ms, end_ms, max_delta_ms))):
        raise ValueError("Frame timestamps must be numeric")
    if not start_ms <= target_ms < end_ms or max_delta_ms < 0:
        raise ValueError("Target must be inside the half-open decode interval")
    candidates = []
    # The small search window bounds decoding; retain real frame PTS rather than
    # inventing a timestamp at the requested instant.
    search_start = max(start_ms, target_ms - max_delta_ms)
    search_end = min(end_ms, target_ms + max_delta_ms + 0.001)
    for pts_ms, image in frames(path, search_start, search_end, fps=None):
        candidates.append((pts_ms, image))
        if pts_ms >= target_ms:
            break
    if not candidates:
        return None
    chosen = min(candidates, key=lambda item: (abs(item[0] - target_ms), item[0]))
    if abs(chosen[0] - target_ms) > max_delta_ms:
        return None
    return chosen


def snapshot(path: Path, video_ms: float, output: Path) -> dict:
    import cv2

    found = next(frames(path, video_ms, video_ms + 2000, fps=None), None)
    if found is None:
        raise ValueError("No frame at requested timestamp")
    pts, frame = found
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), frame):
        raise OSError("Unable to save frame")
    return {"video_ms": pts, "width": frame.shape[1], "height": frame.shape[0]}
