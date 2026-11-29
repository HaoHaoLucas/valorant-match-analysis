"""Check the visible portrait before retaining distant allied-map interpolation."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from .trajectory_reconstruction_review import _inverse
from .trajectory_route_appearance import _crops_at, _patch, project
from .trajectory_stage1_video import build_tracklets
from .trajectory_v2 import MAX_SAMPLE_GAP
from .trajectory_v2_allied_tracks import _native_observations


def _features(pixels):
    """Compare spatial texture inside the portrait, excluding the team-colored rim."""
    centered = pixels.astype(np.float32)
    centered -= centered.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(centered * centered, axis=(1, 2), keepdims=True))
    # Flat map colors and compression noise cannot corroborate a portrait.
    min_norm = 6 * np.sqrt(centered.shape[1] * centered.shape[2])
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm >= min_norm)


def _disk(radius):
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    inside = x * x + y * y <= radius * radius
    return y[inside], x[inside]


def _witnessed_tracks(raw, named, diameter):
    """A weak pair needs an unbranched detector track with an independent named reading."""
    witnessed = {}
    native = {d["detection_id"] for obs in raw["observations"] for d in obs["detections"]
              if d.get("detector_score") is not None and not d.get("mirror_candidate")
              and not d.get("shared_uids")}
    for track in build_tracklets(_native_observations(raw), max_distance_px=diameter / 3,
                                 max_gap_ms=180):
        # Keep excluded and synthetic centers as competitors when linking, but
        # never use one to connect two real sections.
        sequence = (sample["detection_id"] for sample in track["samples"])
        for is_native, part in groupby(sequence, key=native.__contains__):
            if is_native:
                ids = list(part)
                owners = {owner for did in ids for owner in named.get(did, ())}
                if len(owners) == 1:
                    witness = owners.pop(), ids[0]
                    witnessed.update((did, witness) for did in ids)
    return witnessed


def withhold_unsupported_brackets(routes, source, raw):
    """Veto an existing interpolation only. Never infer a position or an identity."""
    if source.get("minimap_team_uid") is None:
        return 0
    frames = routes["frames"]
    anchors = {}
    pending = []
    epochs = defaultdict(int)
    named = defaultdict(set)
    for i, frame in enumerate(frames):
        time = frame["video_ms"]
        for slot, player in enumerate(frame["players"]):
            if (player.get("break_before") or player.get("identity_conflict")
                    or player["life_state"] == "dead" or player.get("verified_displacement")):
                epochs[slot] += 1
            if player["position_source"] in ("observed", "tracked", "group_shared"):
                for did in player["observation_ids"]:
                    anchors[slot, did] = (time, player, epochs[slot])
                    if player["position_source"] == "observed" and player["identity_status"] == "assigned":
                        named[did].add((slot, epochs[slot]))
            elif player.get("method") == "v2_bracket" and player["position_source"] == "interpolated":
                pending.append((i, slot, player))
    if not pending:
        return 0

    reg = source["registration"]
    inverse = _inverse(reg["homography"])
    rect = reg["rect"]
    diameter = source["avatar_diameter_px"]
    radius = max(2, round(.4 * diameter))
    jitter = max(1, round(.25 * diameter))
    dy, dx = _disk(radius)
    sy, sx = _disk(jitter)
    requests = defaultdict(set)

    def request(time, player, size):
        x, y = project(inverse, player["position"])
        key = (time, round(x - rect[0]), round(y - rect[1]), size)
        requests[time].add(key)
        return key

    checks = []
    tracks = None
    for i, slot, player in pending:
        time = frames[i]["video_ms"]
        ids = player["support_ids"]
        ends = [anchors.get((slot, did)) for did in ids]
        keys = []
        if len(ends) == 2 and all(ends) and ends[0][0] < time < ends[1][0]:
            same_epoch = ends[0][2] == ends[1][2]
            if same_epoch and min(time - ends[0][0], ends[1][0] - time) <= MAX_SAMPLE_GAP:
                continue
            identified = any((slot, epoch) in named.get(did, ())
                             for did, (_, _, epoch) in zip(ids, ends))
            if not identified:
                identified = all(any((slot, epoch) in named.get(did, ())
                                     for did in p.get("identity_support_ids", ()))
                                 for _, p, epoch in ends)
            if same_epoch and not identified:
                if tracks is None:
                    tracks = _witnessed_tracks(raw, named, diameter)
                track = tracks.get(ids[0])
                identified = (track is not None and track[0] == (slot, ends[0][2])
                              and track == tracks.get(ids[1]))
            if same_epoch and identified and all(p["position_source"] != "group_shared" for _, p, _ in ends):
                keys = [request(t, p, radius) for t, p, _ in ends]
                keys.append(request(time, player, radius + jitter))
        checks.append((i, slot, player, keys))

    # One ordered video pass. Retain only tiny windows, never decoded frames.
    patches = {}
    for time, image in _crops_at(source["media_path"], rect, requests):
        for key in requests[time]:
            _, x, y, size = key
            patch = _patch(image, x, y, size)
            if patch is not None:
                if size == radius:
                    patches[key] = _features(patch[None, radius + dy, radius + dx])[0]
                else:
                    patches[key] = patch.copy()

    removed = 0
    for i, slot, player, keys in checks:
        if keys and all(key in patches for key in keys):
            left, right, window = (patches[key] for key in keys)
            mid = radius + jitter
            features = _features(window[mid + sy[:, None] + dy, mid + sx[:, None] + dx])
            # Both endpoints must agree at the same candidate center.
            if np.any(np.minimum((features * left).sum(axis=(1, 2)),
                                 (features * right).sum(axis=(1, 2))) >= .78):
                continue
        for field in ("identity_candidates", "identity_support_ids", "position_candidates",
                      "native_neighbor_ids", "uncertainty", "conditional_alive", "support_ids"):
            player.pop(field, None)
        player.update(position=None, position_source=None, observation_ids=[],
                      identity_status="unassigned", method="unsupported_bracket", break_before=True)
        if i + 1 < len(frames):
            frames[i + 1]["players"][slot]["break_before"] = True
        removed += 1
    return removed
