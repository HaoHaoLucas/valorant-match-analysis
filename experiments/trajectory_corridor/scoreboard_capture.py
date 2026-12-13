"""Check proposed broadcast round starts from scores and real video PTS.

Scan keyframes once, then sample short windows only when the sparse scan
cannot verify an opening. Never change a supplied start or resolve an
explicit conflict by silently increasing the sampling rate.
"""

import argparse
from math import isfinite
from pathlib import Path
import re

import numpy as np
import orjson

from .evidence_io import publish

from src.vod_enrichment.media_digest import media_sha256
from .scoreboard_ordinal import decide, scan, train_manifest, verify_start


def _headers(video, windows=None):
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        if windows is None:
            stream.codec_context.skip_frame = "NONKEY"
        for start, end in windows if windows is not None else [(0, float("inf"))]:
            if windows is not None:
                container.seek(
                    int(start / float(stream.time_base)), stream=stream, backward=True
                )
            previous = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                t = float(frame.pts * stream.time_base)
                if t < start:
                    continue
                if t >= end:
                    break
                if previous is not None:
                    if t <= previous:
                        raise ValueError("Non-increasing video PTS")
                    if t - previous < (0.15 if windows is None else 0.45):
                        continue
                if (frame.width, frame.height) != (1920, 1080):
                    raise ValueError("Scoreboard needs a registered 1920 by 1080 video")
                previous = t
                yield t, frame.to_ndarray(format="gray")[:82, 775:1145].copy()


def _read(samples, scores, timer):
    if not samples:
        raise ValueError("No scoreboard frames")
    ordered = sorted(samples)
    return scan(
        np.asarray(ordered), np.stack([samples[t] for t in ordered]), scores, timer
    )


def _windows(starts):
    merged = []
    for t in sorted(starts):
        a, b = max(0, t - 5), t + 11
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _checks(report, starts, expected):
    return {k: verify_start(report, t / 1000, expected[k]) for k, t in starts.items()}


def _validate_readings(report):
    active = report["observations"]
    resets = report["reset_observations"]
    readings = sorted(active + resets, key=lambda v: v["index"])
    if (
        len(active) != report["active_frames"]
        or len(readings) > report["recognized_scores"]
        or report["recognized_scores"] > report["header_frames"]
        or any(not 60 <= v["seconds"] <= 99 for v in active)
        or any(not 0 <= v["seconds"] <= 10 for v in resets)
        or any(
            not 0 <= v["index"] < report["header_frames"]
            or not isfinite(v["pts_s"])
            or v["pts_s"] < 0
            or v["layout"] not in ("wide", "compact")
            or any(
                type(v[name]) is not int or v[name] < 0
                for name in ("index", "seconds", "left", "right", "ordinal")
            )
            or v["ordinal"] != 1 + v["left"] + v["right"]
            or not 0 <= v["worst_loss"] <= 0.09
            or not v["min_margin"] >= 0.02
            for v in readings
        )
        or any(
            a["index"] >= b["index"] or a["pts_s"] >= b["pts_s"]
            for a, b in zip(readings, readings[1:])
        )
        or any(
            group != sorted(group, key=lambda v: v["index"])
            for group in (active, resets)
        )
    ):
        raise ValueError("Invalid scoreboard readings")
    decision = decide(active, resets)
    if (
        decision["accepted"] != report["accepted"]
        or decision["rejected"] != report["rejected"]
    ):
        raise ValueError("Scoreboard decisions disagree with readings")


def ordinal_status(report, key, media, start_ms, expected):
    """Recreate a decision under the caller's independent ordinal, never the caption's."""
    entry = report["rounds"][key]
    if (
        report["media_sha256"] != media
        or not report.get("manifest_sha256")
        or entry["start_ms"] != start_ms
    ):
        raise ValueError("Mismatched scoreboard input")
    if expected is None:
        return "unbound"
    _validate_readings(report["coarse"])
    if report.get("refined") is not None:
        _validate_readings(report["refined"])
    coarse = verify_start(report["coarse"], start_ms / 1000, expected)
    refined = report.get("refined")
    state = (
        verify_start(refined, start_ms / 1000, expected)
        if refined is not None and coarse != "ordinal_conflict"
        else coarse
    )
    if entry["status"] != state or entry["coarse"] != coarse:
        raise ValueError("Inconsistent scoreboard decision")
    return state


def opening_ms(report, expected):
    result = report.get("refined") or report["coarse"]
    (start,) = (v["start_s"] for v in result["accepted"] if v["ordinal"] == expected)
    return 1000 * start


def inspect_video(video, starts, scores, timer, *, expected=None):
    """Keep coarse decisions visible. Only unresolved starts may be promoted."""
    if (
        not isinstance(starts, dict)
        or not starts
        or any(
            not re.fullmatch(r"\d+-m\d+-r\d+", k)
            or type(t) not in (int, float)
            or not isfinite(t)
            or t < 0
            for k, t in starts.items()
        )
    ):
        raise ValueError("Expected round IDs and nonnegative video PTS in ms")
    if expected is None:
        expected = {k: int(k.split("-r")[1]) for k in starts}
    if expected.keys() != starts.keys() or len(set(expected.values())) != len(expected):
        raise ValueError("Expected one unique video round per start")
    samples = dict(_headers(video))
    coarse = _read(samples, scores, timer)
    initial = _checks(coarse, starts, expected)
    windows = _windows(
        starts[k] / 1000 for k, v in initial.items() if v == "unverified"
    )
    refined = None
    decision = initial.copy()
    if windows:
        for t, image in _headers(video, windows):
            if t in samples and not np.array_equal(samples[t], image):
                raise ValueError("Conflicting decodes at one PTS")
            samples[t] = image
        refined = _read(samples, scores, timer)
        for k, state in _checks(refined, starts, expected).items():
            if (
                initial[k] == "unverified"
                or initial[k] == "verified"
                and state != "verified"
            ):
                decision[k] = state
    return dict(
        rounds={
            k: dict(start_ms=t, coarse=initial[k], status=decision[k])
            for k, t in starts.items()
        },
        coarse=coarse,
        refined=refined,
        windows_s=windows,
    )


def run(video, manifest, starts, output, *, links=None):
    source = media_sha256(video)
    evidence = media_sha256(manifest)
    scores, timer = train_manifest(manifest)
    config = orjson.loads(starts.read_bytes())
    expected = None
    if links is not None:
        mapping = orjson.loads(links.read_bytes())
        expected = {}
        for key in config:
            link = mapping[key.split("-r")[0]]
            if link["media_sha256"] != source:
                raise ValueError("Video round receipt is for a different source")
            expected[key] = link["video_rounds"][key]
    record = inspect_video(video, config, scores, timer, expected=expected)
    if source != media_sha256(video) or evidence != media_sha256(manifest):
        raise ValueError("Changed scoreboard inputs")
    record.update(media_sha256=source, manifest_sha256=evidence)
    publish(output, orjson.dumps(record))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "manifest", "starts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--links", type=Path)
    run(**vars(parser.parse_args()))
