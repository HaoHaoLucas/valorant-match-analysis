"""Recover a coarse player area from simultaneous named HUD and minimap Spike evidence."""

import math

import cv2
import numpy as np

from .rings import name_visible
from .trajectory_route_appearance import valid
from .trajectory_visual_trials import transform


# The black inner triangle of the broadcast's white carried-Spike badge.
_BADGE = np.array([[char == "#" for char in row] for row in (
    "....#####....",
    "..###...###..",
    "..##.....##..",
    ".##..##..##..",
    ".##..##..##..",
    ".##..##..##..",
    "..#......##..",
    "..###...##...",
    "...######....",
    ".............",
    ".............",
)], dtype=np.uint8)


def named_carrier(image, roster, templates, card_rects):
    if len(templates) != len(roster) or image.shape[:2] != (1080, 1920):
        return None
    claims = []
    for member, template, rect in zip(roster, templates, card_rects, strict=True):
        x, y, _, _ = rect
        side = image if x < 960 else image[:, ::-1]
        crop = side[max(0, y - 2):y + 25, :33]
        mask = ((crop.min(axis=2) > 135) & (np.ptp(crop, axis=2) < 42)).astype(np.uint8)
        scores = cv2.matchTemplate(mask, _BADGE, cv2.TM_CCOEFF_NORMED)
        # Restrict the search to the badge at the outside corner of the card.
        score = float(scores[3:14, 7:16].max())
        if score >= .63 and name_visible(image, template):
            edge = 0 if x < 960 else 1920 - crop.shape[1]
            claims.append((member["player_uid"], score, [edge, y - 2, crop.shape[1], crop.shape[0]]))
    return claims[0] if len(claims) == 1 else None


def minimap_spike(roi, diameter):
    """Read a compact saturated yellow marker. Ownership comes from the HUD."""
    if not 12 <= diameter <= 24:
        return None
    blue, green, red = cv2.split(roi)
    red, green, blue = (channel.astype(np.int16) for channel in (red, green, blue))
    yellow = ((red > 155) & (green > 145) & (blue < 125)
              & (red - blue > 45) & (green - blue > 40)
              & (np.abs(red - green) < 100))
    expanded = cv2.dilate(yellow.astype(np.uint8), np.ones((3, 3), np.uint8))
    _, labels, statistics, _ = cv2.connectedComponentsWithStats(expanded)
    candidates = []
    for label, (x, y, w, h, area) in enumerate(statistics[1:], 1):
        if not (.40 * diameter <= w <= 1.12 * diameter
                and .40 * diameter <= h <= 1.05 * diameter
                and .15 * diameter**2 <= area <= .70 * diameter**2):
            continue
        mask = (labels[y:y + h, x:x + w] == label) & yellow[y:y + h, x:x + w]
        ys, xs = np.nonzero(mask)
        if len(xs) < .025 * diameter**2:
            continue
        opposite = mask[::-1, ::-1]
        if np.count_nonzero(mask & opposite) >= .90 * len(xs):
            continue
        points = np.column_stack((xs, ys)).astype(np.float32)
        (cx, cy), enclosing_radius = cv2.minEnclosingCircle(points)
        radii = np.hypot(xs - cx, ys - cy)
        angles = np.arctan2(ys - cy, xs - cx)
        octants = ((angles + np.pi) * 4 / np.pi).astype(int) % 8
        if len(np.unique(octants)) == 8 and np.mean(radii > .55 * enclosing_radius) >= .90:
            continue
        # The broadcast marker has dark cut-outs within its yellow outline.
        interior = roi[y + 2:y + h - 2, x + 2:x + w - 2]
        dark = (interior.max(axis=2) < 125).mean()
        if dark >= .04:
            candidates.append((float(x + xs.mean()), float(y + ys.mean())))
    return candidates[0] if len(candidates) == 1 else None


def observe(image, roi, roster, templates, card_rects, source, round_uid, time):
    carrier = named_carrier(image, roster, templates, card_rects)
    if carrier is None:
        return None
    diameter = source["avatar_diameter_px"]
    point = minimap_spike(roi, diameter)
    if point is None:
        return None
    uid, score, badge_rect = carrier
    center = transform(point, source["registration"])
    offset = transform((point[0] + diameter, point[1]), source["registration"])
    offset_y = transform((point[0], point[1] + diameter), source["registration"])
    if not all(0 <= v <= 100 for v in center):
        return None
    return dict(player_uid=uid, center=center,
                radius_percent=max(math.dist(center, offset), math.dist(center, offset_y)),
                video_ms=time, method="named_hud_and_minimap_spike",
                hud_badge_score=score, hud_badge_rect_px=badge_rect,
                minimap_spike_crop_px=list(point),
                evidence_ids=[f"{round_uid}:{time:.6f}:hud-spike:{uid}",
                              f"{round_uid}:{time:.6f}:minimap-spike"])


def apply_regions(routes, samples, scope=None):
    """Publish separately from route points so precision consumers cannot use the center."""
    count = 0
    previous = None
    previous_round = None
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    roots = {}
    for frame in routes["frames"]:
        time = frame["video_ms"]
        player_by_uid = {player["player_uid"]: player for player in frame["players"]}
        sample = samples.get(time)
        if frame["round_uid"] != previous_round:
            previous = None
            roots.clear()
        previous_round = frame["round_uid"]
        if not valid(frame) or frame.get("validity", {}).get("broadcast_replay"):
            previous = None
            roots.clear()
            continue
        for player in frame["players"]:
            uid = player["player_uid"]
            if player["life_state"] != "alive" or player.get("verified_displacement"):
                roots.pop(uid, None)
            elif (player.get("position_source") == "observed"
                  and player.get("identity_status") == "assigned"
                  and player.get("observation_ids") and player.get("position") is not None):
                roots[uid] = (time, player)
        if previous:
            old_player = player_by_uid[previous["player_uid"]]
            if (old_player["life_state"] != "alive" or old_player.get("verified_displacement")
                    or old_player.get("life_segment_id") != previous["life_segment_id"]):
                previous = None
        if sample is None:
            if time in samples:
                previous = None
            continue
        uid = sample["player_uid"]
        player = player_by_uid[uid]
        nearby = []
        max_distance = sample["radius_percent"] * 1.5
        for peer, (seen, root) in roots.items():
            if (peer != uid and teams[peer] == teams[uid] and time - seen <= 100
                    and root.get("life_segment_id") == player_by_uid[peer].get("life_segment_id")):
                distance = math.dist(root["position"], sample["center"])
                if distance <= max_distance:
                    nearby.append((distance, peer, seen, root["observation_ids"]))
        candidate = (bool(nearby) and player["life_state"] == "alive"
                     and (scope is None or uid in scope))
        if candidate:
            distance, peer, seen, ids = min(nearby)
            sample = dict(sample, nearby_teammate=dict(
                player_uid=peer, video_ms=seen, observation_ids=ids,
                distance_percent=distance, limit_percent=max_distance,
                source="assigned_observed_minimap_portrait",
            ))
        if candidate and previous and previous["player_uid"] == uid:
            elapsed = time - previous["video_ms"]
            if (0 < elapsed <= 250 and math.dist(previous["center"], sample["center"])
                    <= 2 + .018 * elapsed and player["position"] is None):
                player["position_region"] = dict(
                    sample, support_ids=sorted(set(previous["evidence_ids"]
                        + previous["nearby_teammate"]["observation_ids"]
                        + sample["nearby_teammate"]["observation_ids"])),
                    radius_basis="one_detected_portrait_diameter",
                )
                count += 1
        previous = dict(sample, life_segment_id=player.get("life_segment_id")) if candidate else None
    return count
