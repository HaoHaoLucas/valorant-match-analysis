"""Check one-sided position estimates against the visible broadcast minimap."""
import math
from collections import defaultdict

import numpy as np

from .trajectory_route_appearance import _crops_at, _patch, valid
from .trajectory_v2 import MAX_SAMPLE_GAP


def checked_core_radius(diameter):
    return max(2, round(diameter * .35))


def _plain_ground(patch):
    # Player portraits have a textured core or a colored team rim. Be conservative
    # around names, effects, dark masks, and map edges.
    if not 24 <= patch.mean() <= 225 or np.ptp(patch, axis=2).max() > 24:
        return False
    # Bare map corridors also have straight walls. A gray portrait still has
    # two-dimensional features after subtracting either row or column averages.
    return any(np.sqrt(np.mean((patch - patch.mean(axis=axis, keepdims=True)) ** 2)) <= 8
               for axis in (0, 1))


def _continuous_ground(core, strips):
    """The core's pattern must extend beyond both sides of a possible local mask."""
    for profile, strip in zip((core.mean(axis=0), core.mean(axis=1)), strips):
        close = np.abs(strip - profile).max(axis=-1) <= 16
        # Each line runs continuously from the core out into the checked surround.
        # Require a majority of lines to match all the way across both margins.
        if close.all(axis=0).mean() >= .5:
            return True
    return False


def _same_surround(anchor, current):
    matched = np.abs(anchor - current).max(axis=1) <= 16
    return matched.mean() >= .2 and current[matched].mean(axis=1).std() >= 12


def _candidate_spans(frames, raw, diameter):
    observations = {o["video_ms"]: o for o in raw.get("observations", ())}
    anchors = {d["detection_id"]: (o, d) for o in observations.values() if o["view_valid"] and not o.get("cut")
               for d in o["detections"] if d.get("detector_score") is not None and d.get("center_px") is not None
               and not d.get("mirror_candidate") and not d.get("shared_uids")}
    spans = []
    previous = {}
    for i, f in enumerate(frames):
        t = f["video_ms"]
        o = observations.get(t)
        if o is None:
            continue
        current = {}
        if valid(f) and o["view_valid"] and not o.get("cut") and o["detections"]:
            for slot, p in enumerate(f["players"]):
                ids = p.get("support_ids", ())
                if (p.get("method") != "v2_last_or_next_location" or p["life_state"] != "alive"
                        or p["position_source"] != "prior_only" or len(ids) != 1 or ids[0] not in anchors):
                    continue
                did = ids[0]
                ao, det = anchors[did]
                if det.get("center_plot") != p["position"]:
                    continue
                at = ao["video_ms"]
                if ao["round_uid"] != o["round_uid"] or abs(t - at) <= MAX_SAMPLE_GAP:
                    continue
                center = det["center_px"]
                # A nearby detection, including a shared one, leaves occupancy unresolved.
                if any(d.get("center_px") is None or math.dist(center, d["center_px"]) <= diameter
                       for d in o["detections"]):
                    continue
                site = tuple(round(c) for c in center)
                key = (slot, did)
                run = previous.get(key, [])
                if run and t - frames[run[-1]]["video_ms"] > 150:
                    run = []
                if not run:
                    spans.append((slot, did, at, site, run))
                run.append(i)
                current[key] = run
        previous = current

    return [span for span in spans if len(span[-1]) >= 3]


def withhold_vacated_priors(routes, raw, source):
    """Withdraw a one-sided estimate only while its native site visibly lacks a portrait."""
    if source.get("minimap_team_uid") is not None or raw.get("minimap_team_uid") is not None:
        return 0
    diameter = source.get("avatar_diameter_px")
    if not diameter or not source.get("media_path") or not source.get("registration"):
        return 0
    frames = routes["frames"]
    spans = _candidate_spans(frames, raw, diameter)
    requests = defaultdict(set)
    for _, _, at, site, run in spans:
        requests[at].add(site)
        for i in range(run[0], run[-1] + 1):
            requests[frames[i]["video_ms"]].add(site)
    if not requests:
        return 0
    patches = {}
    radius = checked_core_radius(diameter)
    outer = max(radius + 1, round(1.5 * diameter))
    # A stable, textured surround helps distinguish empty ground from a gray
    # overlay or an obscured minimap. Sample the annulus outside the portrait.
    grid = np.arange(-outer, outer + 1, max(1, round(diameter / 6)))
    y, x = np.meshgrid(grid, grid, indexing="ij")
    ring = (x*x + y*y > diameter**2) & (x*x + y*y <= outer**2)
    dy, dx = y[ring], x[ring]
    offsets = np.arange(radius + 1, round(diameter) + 1)
    sides = outer + np.concatenate((-offsets, offsets))
    width = slice(outer-radius, outer+radius+1)
    for t, image in _crops_at(source["media_path"], source["registration"]["rect"], requests):
        for site in requests[t]:
            pixels = _patch(image, *site, outer)
            if pixels is not None:
                core = pixels[outer-radius:outer+radius+1, outer-radius:outer+radius+1]
                # Evaluate the strip while decoding, retaining only its result.
                strips = pixels[sides, width], pixels[width, sides].transpose(1, 0, 2)
                continuous = _plain_ground(core) and _continuous_ground(core, strips)
                patches[t, site] = core.copy(), pixels[outer+dy, outer+dx], continuous
    removed = 0
    for slot, did, at, site, run in spans:
        anchor = patches.get((at, site))
        if anchor is None or _plain_ground(anchor[0]):
            continue
        anchor_core, anchor_ring = (a.astype(np.float32) for a in anchor[:2])
        native = set(run)
        first_native = None
        checked = 0
        start = run[0]
        for i in range(run[0], run[-1] + 1):
            f = frames[i]
            player = f["players"][slot]
            pixels = patches.get((f["video_ms"], site))
            if (not valid(f) or player.get("method") != "v2_last_or_next_location"
                    or player.get("support_ids") != [did] or player["life_state"] != "alive"
                    or pixels is None or not pixels[2]
                    or np.abs(anchor_core - pixels[0]).mean() < 25
                    or not _same_surround(anchor_ring, pixels[1])):
                checked = 0
                continue
            if i not in native:
                continue
            if not checked:
                first_native = i
            checked += 1
            if checked < 3:
                continue
            if checked == 3:
                start = first_native
            for j in range(start, i + 1):
                state = frames[j]["players"][slot]
                state.update(position=None, position_source=None, identity_status="unassigned",
                             method="vacated_prior_site", break_before=True, rejected_prior_id=did)
                for field in ("uncertainty", "conditional_alive", "support_ids"):
                    state.pop(field, None)
                if j + 1 < len(frames):
                    frames[j + 1]["players"][slot]["break_before"] = True
                removed += 1
            start = i + 1
    return removed
