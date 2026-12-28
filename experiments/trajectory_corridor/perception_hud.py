"""Read compact HUD evidence from native video without consulting routes or replay labels."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.media_digest import media_sha256
from src.vod_enrichment.rings import name_visible
from src.vod_enrichment.trajectory_clock import FrameIndex, _finite
from src.vod_enrichment.trajectory_reconstruction import round_source
from src.vod_enrichment.trajectory_stage1_video import _colour_evidence
from src.vod_enrichment.trajectory_video_hud import _compact_card


def compact_hud_slots(image, source):
    """Reproduce the name-over-HP checks. A grey card alone does not prove death."""
    if source.get("hud_card_profile") != "name_over_hp":
        raise ValueError("Expected name-over-HP layout")
    templates = source.get("name_templates", [])
    roster = source["roster"]
    if (
        len(templates) != 10
        or len(roster) != 10
        or len({p["player_uid"] for p in roster}) != 10
    ):
        raise ValueError("Expected ten distinct named slots")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected native BGR frame")
    if image.shape[:2] != (1080, 1920):
        image = cv2.resize(image, (1920, 1080))
    slots = []
    for i, (member, template) in enumerate(zip(roster, templates, strict=True)):
        named = name_visible(image, template)
        cue, strip = (None, None)
        if named:
            cue, strip = _compact_card(image, template, "left" if i < 5 else "right")
        color = _colour_evidence(strip)["label"] if strip is not None else None
        slots.append(
            dict(
                player_uid=member["player_uid"],
                slot_index=i,
                named=named,
                card=cue,
                color=color,
                life="alive" if color else "unknown",
            )
        )
    return slots


def checked_source(raw, config_path, *, media_path=None):
    """Bind the video, slot templates, media digest and round to the frozen capture."""
    data = Path(config_path).read_bytes()
    provenance = raw["provenance"]
    if hashlib.sha256(data).hexdigest() != provenance["upstream"]["config_sha256"]:
        raise ValueError("Wrong source configuration")
    if not raw["frames"]:
        raise ValueError("Empty native timeline")
    rid = raw["frames"][0]["round_uid"]
    mid, _, number = rid.rpartition("-r")
    sources = json.loads(data)["sources"]
    if mid not in sources or not number.isdecimal():
        raise ValueError("Unmatched round or source")
    source = round_source(sources[mid], int(number))
    path = Path(media_path or source["media_path"])
    producer = provenance["timeline_producer"]
    if (
        mid != raw["map_uid"]
        or mid != source["map_id"]
        or raw["mode"] != "video_only"
        or provenance["matched_replay_positions_used"] is not False
        or producer["life_source"] != "named_health_bar"
        or producer["matched_replay_positions_used"] is not False
        or producer["media_sha256"] != provenance["media_sha256"]
        or str(int(number)) not in source["intervals"]
        or raw["roster"] != source["roster"]
        or any(frame["round_uid"] != rid for frame in raw["frames"])
        or any(row["round_uid"] != rid for row in raw["route_hud"])
        or not (
            media_sha256(path) == source["media_sha256"] == provenance["media_sha256"]
        )
    ):
        raise ValueError("Unmatched native capture")
    return source, path


def native_hud_samples(raw, config_path, *, media_path=None):
    """Decode and check every archived PTS. Yield native frames only at HUD samples.

    The original screen-name matches are kept for a parity check. No life
    states, player positions or killfeed outputs enter the card reader.
    """
    import av

    source, path = checked_source(raw, config_path, media_path=media_path)
    times = FrameIndex(raw["frames"]).times
    samples = {
        _finite(row["video_ms"]): row["hud_life"]["slots"] for row in raw["route_hud"]
    }
    if (
        not samples
        or len(samples) != len(raw["route_hud"])
        or not samples.keys() <= set(times)
    ):
        raise ValueError("Missing, duplicate or non-native HUD times")
    replays = raw.get("broadcast_replay_intervals_ms", ())
    if any(_finite(a) >= _finite(b) for a, b in replays):
        raise ValueError("Invalid replay interval")
    with av.open(str(path)) as stream:
        track = stream.streams.video[0]
        track.thread_count = 1
        stream.seek(
            max(0, int((times[0] - 100) / 1000 / track.time_base)),
            stream=track,
            backward=True,
        )
        i = 0
        for frame in stream.decode(track):
            if frame.pts is None:
                raise ValueError("Missing native timestamp")
            pts = float(frame.pts * track.time_base) * 1000
            if not i and pts < times[0]:
                continue
            if (
                frame.is_corrupt
                or frame.time_base != track.time_base
                or times[i] != pts
                or [frame.width, frame.height] != source["registration"]["native_size"]
            ):
                raise ValueError("Video does not reproduce the frozen timeline")
            if pts in samples:
                if not valid_minimap_frame(raw["frames"][i]) or any(
                    a <= pts < b for a, b in replays
                ):
                    raise ValueError("HUD sample outside a valid image")
                image = frame.to_ndarray(format="bgr24")
                slots = compact_hud_slots(image, source)
                names = [(p["slot_index"], p["player_uid"]) for p in samples[pts]]
                actual = [
                    (p["slot_index"], p["player_uid"]) for p in slots if p["named"]
                ]
                yield (
                    dict(video_ms=pts, names_match=names == actual, slots=slots),
                    image,
                )
            i += 1
            if i == len(times):
                break
        if i != len(times):
            raise ValueError("Incomplete native timeline")
