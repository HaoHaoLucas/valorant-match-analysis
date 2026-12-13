"""Collect optional terminal Spike banner evidence from one pinned broadcast round.

Run with --enable --job JOB.json --job-sha256 HEX --output NEW.json.
The job pins the video, frozen route file and name-alias registry by raw SHA-256.
The roster and half-open round interval are embedded in the pinned job. No clock,
normal kill feed, reference events, or player coordinates are consumed.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
from importlib.metadata import version
import math
from pathlib import Path

import orjson

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.media import frames
from src.vod_enrichment.media_digest import media_sha256
from src.vod_enrichment.trajectory_route_killfeed import (
    _aliases,
    _normalized,
    _strip_rect,
    _victim,
)

TAIL_MS = 13_250
STEP_MS = 250


@lru_cache(maxsize=1)
def _glyph():
    """Idealized 21 x 25 bright-edge mask for the small triangular blast emblem."""
    import numpy as np

    a = np.zeros((21, 25), np.float32)
    for y, runs in enumerate(
        (
            (),
            ((0, 8),),
            ((2, 6), (8, 9)),
            ((5, 7), (9, 10)),
            ((5, 7), (9, 10)),
            ((6, 9), (2, 3)),
            ((6, 9), (3, 3)),
            ((6, 8), (3, 3)),
            ((6, 8), (3, 3)),
            ((6, 7), (3, 3)),
            ((6, 7), (1, 2)),
            ((6, 6),),
            ((5, 5),),
            ((4, 5),),
            ((0, 5),),
            ((0, 4),),
            ((2, 3),),
            ((2, 3),),
            ((0, 2),),
            ((0, 1),),
            (),
        )
    ):
        for lo, hi in runs:
            for x in range(lo, hi + 1):
                a[y, 12 + x] = a[y, 12 - x] = 0.45 if x <= 3 and 4 <= y <= 10 else 1.0
    return a


def _features(strip, row):
    """Two same-colour player labels, paired portraits and the central emblem."""
    import cv2
    import numpy as np

    y = round(23 + 39.1 * row)
    patch = strip[y - 13 : y + 14]
    if patch.shape != (27, 450, 3):
        return
    # Native image mask. Its high-frequency pattern is distinct from the circular
    # ring, centered gun silhouette, and other team-coloured status banners.
    white = patch[:, 171:322].min(axis=2).astype(np.float32)
    score = cv2.matchTemplate(white, _glyph(), cv2.TM_CCOEFF_NORMED)
    _, icon, _, (i, j) = cv2.minMaxLoc(score)
    x = 171 + i + 12
    if icon < 0.62 or not 214 <= x <= 300 or abs(j - 3) > 2:
        return
    left = patch[2:25, 2 * x - 365 : x - 17]
    right = patch[2:25, x + 21 : 365]
    if min(left.shape[1], right.shape[1]) < 30:
        return
    color = []
    for lab in (left, right):
        c = lab[:, :, 2].astype(np.float32) - lab[:, :, 1]
        color.append(float(np.median(c)))
    portrait = patch[:, 377:423][:, ::-1].copy()
    band = patch[:, max(0, 2 * x - 435) : 2 * x - 359]
    # OpenCV gives a constant template a perfect CCOEFF_NORMED score.
    # Both portraits need their own texture before a normalized match is valid.
    if band.shape[1] < 46 or np.std(portrait, axis=(0, 1)).mean() < 12:
        return
    _, mirror, _, (best, _) = cv2.minMaxLoc(
        cv2.matchTemplate(band, portrait, cv2.TM_CCOEFF_NORMED)
    )
    if np.std(band[:, best : best + 46], axis=(0, 1)).mean() < 12:
        return
    return dict(
        row=row,
        x=x,
        confidence=float(icon),
        mirror=mirror,
        left_color=color[0],
        right_color=color[1],
    ), (left, right)


def _consistent(g):
    return (
        g["mirror"] >= 0.75
        and g["left_color"] * g["right_color"] > 0
        and min(abs(g["left_color"]), abs(g["right_color"])) >= 20
    )


def _read(t, strip, roster, aliases, recognizer):
    windows = []
    if strip.shape != (240, 450, 3):
        return []
    for row in range(6):
        parts = _features(strip, row)
        if parts and _consistent(parts[0]):
            windows.append(parts)
    if not windows:
        return []
    pairs = [im for _, labels in windows for im in labels]
    labels, _ = recognizer.text_rec(pairs)
    if len(labels) != len(pairs):
        return []
    result = []
    for i, (g, _) in enumerate(windows):
        (a, p), (b, q) = labels[2 * i : 2 * i + 2]
        if (
            not (0.84 <= p <= 1 and 0.84 <= q <= 1)
            or not _normalized(a)
            or _normalized(a) != _normalized(b)
        ):
            continue
        uid = _victim(a, roster, aliases)
        if uid is None or _victim(b, roster, aliases) != uid:
            continue
        result.append(
            dict(
                **g,
                video_ms=t,
                player_uid=uid,
                left_text=a,
                right_text=b,
                left_score=float(p),
                right_score=float(q),
            )
        )
    return result


def _scan(samples, roster, aliases, recognizer):
    """A name can only be confirmed twice within the same live segment."""
    pending = {}
    found = {}
    seen = live = 0
    for t, strip, segment in samples:
        seen += 1
        if segment is None:
            pending.clear()
            continue
        live += 1
        grouped = defaultdict(list)
        for row in _read(t, strip, roster, aliases, recognizer):
            grouped[row["player_uid"]].append(row)
        current = {}
        for uid, votes in grouped.items():
            if len(votes) != 1 or uid in found:
                continue
            row = votes[0]
            row["segment"] = segment
            current[uid] = row
            old = pending.get(uid)
            if (
                old
                and old["segment"] == segment
                and 180 <= t - old["video_ms"] <= 350
                and _normalized(row["left_text"]) == _normalized(old["left_text"])
                and row["left_color"] * old["left_color"] > 0
                and abs(row["x"] - old["x"]) <= 3
            ):
                found[uid] = dict(
                    player_uid=uid,
                    source="paired_spike_banner",
                    first_seen_ms=old["video_ms"],
                    confirmed_ms=t,
                    readings=[old, row],
                )
        pending = current
    if not seen:
        raise ValueError("No decoded tail samples")
    return dict(
        sample_count=seen,
        live_sample_count=live,
        terminal_candidates=list(found.values()),
    )


def _interval(pair):
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(type(t) not in (int, float) or not math.isfinite(t) for t in pair)
        or not 0 <= pair[0] < pair[1]
    ):
        raise ValueError("Expected a positive half-open interval in milliseconds")
    return pair


def _segments(job, route):
    """Index every native frame so a cut between OCR samples still breaks support."""
    a, b = _interval(job["round_ms"])
    rid = job["round_uid"]
    roster = job["roster"]
    upstream = route["provenance"]["upstream"]
    if (
        route.get("map_uid") != rid.rsplit("-r", 1)[0]
        or upstream.get("matched_replay_positions_used") is not False
        or upstream.get("media_sha256") != job["video"]["sha256"]
        or not roster
        or roster != route["roster"]
        or len({p["player_uid"] for p in roster}) != len(roster)
        or any(not p.get("name") or not p.get("player_uid") for p in roster)
    ):
        raise ValueError("Wrong frozen provenance, map or roster")
    replay = [_interval(w) for w in job.get("replay_ms", [])]
    segments = {}
    last = None
    counter = 0
    for frame in route["frames"]:
        t = frame["video_ms"]
        if (
            frame["round_uid"] != rid
            or not a <= t < b
            or (last is not None and t <= last)
            or round(t, 3) in segments
        ):
            raise ValueError("Wrong round or inconsistent native timestamps")
        skip = (
            not valid_minimap_frame(frame)
            or frame.get("cut")
            or frame.get("broadcast_replay")
            or any(lo <= t < hi for lo, hi in replay)
        )
        if (
            skip
            or last is not None
            and (t - last > 100 or any(last < hi and lo <= t for lo, hi in replay))
        ):
            counter += 1
        segments[round(t, 3)] = None if skip else counter
        last = t
    if not segments or next(iter(segments)) - a > 100 or b - last > 100:
        raise ValueError("Route does not cover the round")
    return segments


def _samples(video, interval, rect, segments):
    a, b = interval
    x, y, w, h = rect
    previous = None
    for t, im in frames(video, a, b, fps=1000 / STEP_MS, decode_threads=1):
        if (
            im.shape[:2] != (1080, 1920)
            or round(t, 3) not in segments
            or (previous is not None and t <= previous)
            or not a - 0.001 <= t < b
        ):
            raise ValueError(
                "Video geometry or native timestamps disagree with the route"
            )
        if previous is None and t - a > 100:
            raise ValueError("Missing start of tail")
        previous = t
        yield t, im[y : y + h, x : x + w], segments[round(t, 3)]
    if previous is None or b - previous > 350:
        raise ValueError("Truncated video tail")


def _verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _reader(digest):
    import cv2
    import rapidocr_onnxruntime as ocr

    model = Path(ocr.__file__).parent / "models/ch_PP-OCRv4_rec_infer.onnx"
    _verified(model, digest)
    cv2.setNumThreads(1)
    return ocr.RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1), version(
        "rapidocr-onnxruntime"
    )


def run(job_path, job_sha256, *, enabled=False):
    if not enabled:
        return dict(status="disabled", terminal_candidates=[])
    job = orjson.loads(_verified(job_path, job_sha256))

    def path(key):
        return (job_path.parent / job[key]["path"]).resolve()

    def blob(key):
        return _verified(path(key), job[key]["sha256"])

    a, b = _interval(job["round_ms"])
    rect = _strip_rect(job["killfeed_layout"])
    if not rect or rect[2:] != (450, 240):
        raise ValueError("Expected the registered 450x240 feed layout")
    aliases = _aliases(blob("aliases"))
    payload = blob("route")
    route = orjson.loads(
        gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload
    )
    segments = _segments(job, route)
    video = path("video")
    if media_sha256(video) != job["video"]["sha256"]:
        raise ValueError("Video SHA-256 mismatch")
    reader, engine = _reader(job["recognizer_sha256"])
    interval = [max(a, b - TAIL_MS), b]
    evidence = _scan(
        _samples(video, interval, rect, segments), job["roster"], aliases, reader
    )
    if media_sha256(video) != job["video"]["sha256"]:
        raise ValueError("Video changed while decoding")
    return dict(
        schema="terminal-spike-evidence-v1",
        status="scanned",
        round_uid=job["round_uid"],
        round_ms=job["round_ms"],
        scan_ms=interval,
        sample_step_ms=STEP_MS,
        input_sha256=dict(
            job=job_sha256,
            recognizer=job["recognizer_sha256"],
            **{k: job[k]["sha256"] for k in ("video", "route", "aliases")},
        ),
        ocr_version=engine,
        **evidence,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--job-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    evidence = run(args.job, args.job_sha256, enabled=args.enable)
    with args.output.open("xb") as f:
        f.write(orjson.dumps(evidence, option=orjson.OPT_INDENT_2))


if __name__ == "__main__":
    main()
