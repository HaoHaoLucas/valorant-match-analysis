"""Independent masks for optional auxiliary tasks on frozen portrait crops."""

import math

from .visibility_audit import READABILITY, RIM, VISIBILITY, consensus


TASKS = {
    "team_color": tuple(RIM.values()),
    "readability": tuple(READABILITY.values()),
    "visibility": tuple(VISIBILITY.values()),
}


def _point(xy):
    if len(xy) != 2 or not all(type(x) in (int, float) and math.isfinite(x) for x in xy):
        raise ValueError("Expected finite native image coordinates")
    return xy


def isolated_offset_proxy(row, frame):
    """RIB projection relative to the crop center for a unique isolated target.

    This residual includes registration and time uncertainty. It is not a
    ground-truth visual center. Neither a close neighbor nor an offset may
    determine a portrait's class or supply a negative identity label.
    """
    if row.get("identity_source") != "rib_isolated_weak" or row.get("geometry") != "isolated":
        return None
    if not row.get("geometry_eligible") or row.get("identity_weight") != 1:
        return None
    if any(row[k] != frame[k] for k in ("k", "i", "t", "pts", "roi_sha256")):
        raise ValueError("Frame does not match the detection")
    if not all(frame.get(k) is True for k in ("view_valid", "complete", "strict")):
        return None
    candidates = row["position_candidates"]
    if len(candidates) != 1 or candidates[0].get("same_life") is not True:
        return None
    candidate = candidates[0]
    if not candidate["player_uid"] or candidate["player_uid"] != row["identity_target"]:
        return None
    matches = [p for p in frame["players"] if p["player_uid"] == candidate["player_uid"]]
    if len(matches) != 1 or matches[0]["event_index"] != candidate["event_index"]:
        raise ValueError("Expected a unique original snapshot")
    player = matches[0]
    if not all(player.get(k) is True for k in ("alive", "same_life", "isolated")):
        return None
    projection = _point((player["x"], player["y"]))
    center = _point(row["detection_xy"])
    nearby = [d for d in frame["detections"] if math.dist(projection, _point((d["x"], d["y"]))) <= 4]
    if len(nearby) != 1 or nearby[0]["id"] != row["detection_id"]:
        return None
    if (nearby[0]["x"], nearby[0]["y"]) != tuple(center):
        raise ValueError("Detection center changed")
    size = row.get("native_size_px")
    if size is None:
        return None
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(type(v) is not int or v < 1 for v in size) or size[0] != size[1]):
        raise ValueError("Expected a positive square native crop size")
    # Match native_square_crop's integer origin before any classifier resize.
    half = size[0] / 2
    actual = (math.floor(c - half + .5) + half for c in center)
    return tuple(x - c for x, c in zip(projection, actual, strict=True))


def augmented_offset(offset, scale, translation):
    """Invert the output-to-native grid transform before supervising an offset."""
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite scale")
    return tuple((p - d) / scale for p, d in zip(_point(offset), _point(translation), strict=True))


def supervision(row, frame, votes=()):
    """Compute auxiliary labels without ever changing the identity target."""
    if row["cohort"] not in ("fit", "calibration", "dev"):
        raise ValueError("Unregistered experiment cohort")
    if row.get("negative_supervision") is not False:
        raise ValueError("This audit never supplies negative identity labels")
    visual = consensus(row, votes) if votes else {}
    labels = {}
    for name, order in TASKS.items():
        value = visual.get(name)
        labels[name] = order.index(value) if value is not None else None
    labels["offset_proxy"] = isolated_offset_proxy(row, frame)
    train = row["cohort"] == "fit" and row.get("common_eligible") is True
    return {
        "targets": labels,
        "fit_mask": {name: bool(train and value is not None) for name, value in labels.items()},
    }
