"""Find where a broadcast clip for one round includes the following team's respawn."""

from collections import defaultdict
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
import math
import re

import numpy as np

from .media import frames as video_frames
from .trajectory_route_appearance import _crops_at, named_root, valid
from .trajectory_route_clock_prefix import read_face


def _brackets(bundle, observations):
    teams = {p["player_uid"]: p.get("team_uid") for p in bundle["roster"]}
    probes = {
        o["video_ms"]: o
        for o in observations
        if o.get("view_valid") and not o.get("cut")
    }
    samples = []
    previous = None
    for frame in bundle["frames"]:
        t = frame["video_ms"]
        if not valid(frame) or previous is not None and t - previous > 300:
            samples.clear()
        previous = t
        if not valid(frame) or t not in probes:
            continue
        roots = {
            p["player_uid"]: p
            for p in frame["players"]
            if named_root(p) and teams.get(p["player_uid"])
        }
        samples.append((t, roots))
        if len(samples) < 4:
            continue
        samples = samples[-4:]
        (t0, first), (lo, old), (hi, new), (t3, later) = samples
        if max(lo - t0, hi - lo, t3 - hi) > 330:
            continue
        stable = {
            uid
            for uid in new.keys() & later.keys()
            if math.dist(new[uid]["position"], later[uid]["position"]) < 3
        }
        jump = sorted(
            uid
            for uid in stable & first.keys() & old.keys()
            if math.dist(first[uid]["position"], old[uid]["position"]) < 4
            and math.dist(old[uid]["position"], new[uid]["position"]) > 15
        )
        if len(jump) < 2:
            continue
        groups = defaultdict(list)
        for uid in stable:
            groups[teams[uid]].append(new[uid]["position"])
        if len(groups) != 2 or min(map(len, groups.values())) < 2:
            continue
        a, b = groups.values()
        if (
            max(math.dist(x, y) for group in (a, b) for x, y in combinations(group, 2))
            > 12
            or min(math.dist(x, y) for x in a for y in b) < 48
        ):
            continue
        ids = [
            new[uid]["observation_ids"][0]
            for uid in jump
            if len(new[uid]["observation_ids"]) == 1
        ]
        centers = {
            row["detection_id"]: row["center_px"]
            for row in probes[hi].get("detections", [])
            if row.get("detection_id") in ids and row.get("center_px")
        }
        if len(centers) >= 2 and len(set(map(tuple, centers.values()))) >= 2:
            yield lo, hi, jump, centers


def _clock_reset(readings, number, hi):
    before = [s for t, r, s in readings if t < hi and r == number and s <= 3]
    after = [(t, r, s) for t, r, s in readings if t > hi and 15 <= s <= 45]
    if not before or len(after) < 2 or not any(r == number + 1 for _, r, _ in after):
        return False
    return all(r in (number, number + 1, None) for _, r, _ in after) and all(
        0 <= a[2] - b[2] <= math.ceil((b[0] - a[0]) / 1000)
        for a, b in zip(after, after[1:])
    )


def _switch_time(source, times, centers):
    rect = source["registration"]["rect"]
    radius = max(3, round(source["avatar_diameter_px"] * 0.45))
    patches = []
    for x, y in centers.values():
        x, y = round(x), round(y)
        if (
            x - radius < 0
            or y - radius < 0
            or x + radius >= rect[2]
            or y + radius >= rect[3]
        ):
            return None
        patches.append(
            (slice(y - radius, y + radius + 1), slice(x - radius, x + radius + 1))
        )
    chips = [
        np.stack([roi[patch].astype(np.float32) for patch in patches])
        for _, roi in _crops_at(source["media_path"], rect, times)
    ]
    if len(chips) < 2:
        return None
    contrast = np.mean(abs(chips[0] - chips[-1]), axis=(1, 2, 3))
    if np.any(contrast < 15):
        return None
    first_spawn = None
    for t, chip in zip(times, chips):
        pre = np.mean(abs(chip - chips[0]), axis=(1, 2, 3)) / contrast
        post = np.mean(abs(chip - chips[-1]), axis=(1, 2, 3)) / contrast
        if np.all(post < 0.38) and np.all(pre > 0.65):
            if first_spawn is None:
                first_spawn = t
        elif first_spawn is not None or not (
            np.all(pre < 0.38) and np.all(post > 0.65)
        ):
            return None
    return first_spawn


def detect(bundle, source, observations):
    timeline = bundle["frames"]
    match = re.search(r"-r(\d+)$", timeline[0]["round_uid"])
    if (
        not match
        or not source.get("avatar_diameter_px")
        or not (source.get("registration") or {}).get("rect")
    ):
        return None
    number = int(match[1])
    ocr = None
    for lo, hi, players, centers in _brackets(bundle, observations):
        if ocr is None:
            if find_spec("rapidocr_onnxruntime") is None:
                return None
            from rapidocr_onnxruntime import RapidOCR

            ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        readings = []
        for t, image in video_frames(
            Path(source["media_path"]),
            max(0, lo - 1250),
            min(timeline[-1]["video_ms"], hi + 3400),
            fps=3,
        ):
            face = read_face(ocr, image)
            if face:
                readings.append((t, face["round_ocr"], face["seconds"]))
        if not _clock_reset(readings, number, hi):
            continue
        times = [f["video_ms"] for f in timeline if lo <= f["video_ms"] <= hi]
        cutoff = _switch_time(source, times, centers)
        if cutoff is None:
            continue
        # A human-confirmed observation from this round needs reconciliation before shortening it.
        if any(
            (p.get("provenance") or {}).get("human_confirmed")
            for f in timeline
            if f["video_ms"] >= cutoff
            for p in f["players"]
        ):
            continue
        return dict(
            next_round_start_ms=cutoff,
            round_number=number,
            player_uids=players,
            spawn_detection_ids=sorted(centers),
            clock_readings=readings,
        )
    return None


def outside_round(frame):
    """Keep the native presentation timestamp without assigning next-round players to this round."""
    players = [
        dict(
            player_uid=p["player_uid"],
            position=None,
            position_source=None,
            identity_status="unassigned",
            identity_candidates=[],
            life_state="unknown",
            life_segment_id=None,
            conditional_alive=False,
            method="outside_round",
            break_before=True,
        )
        for p in frame["players"]
    ]
    return dict(
        frame,
        players=players,
        view_valid=False,
        validity=dict(frame.get("validity") or {}, round_valid=False),
    )
