"""Independent checks on proposed portrait paths, before releasing any observations."""

from itertools import pairwise
from math import dist, isfinite

from .alignment import valid_minimap_frame
from .trajectory_v2 import SPEED


PARTIAL = "partial-opening"
COVERED = "covered-opening-portraits"
BACKGROUND = "off-surface-occlusion"
REVISIONS = {
    PARTIAL: ("opening_crowd_estimate", "extrapolated"),
    COVERED: ("covered_opening_estimate", "interpolated"),
    BACKGROUND: ("occluded_background_anchor_estimate", "interpolated"),
}
PRIOR = "v2_last_or_next_location"
SLOT = "v2_last_team_slot"
DIRECT = "v2_track_assignment"


def replaceable(old, new, origin):
    """Only an existing ambiguous live estimate may enter visual arbitration."""
    minimum = {PARTIAL: 6, COVERED: 4.5, BACKGROUND: 8}[origin]
    radius = new.get("uncertainty", {}).get("radius_percent", 0)
    if (
        old.get("identity_status") != "ambiguous"
        or old.get("boundary_reason")
        or new.get("identity_candidates") != [old["player_uid"]]
        or not isfinite(radius)
        or radius < max(minimum, old.get("uncertainty", {}).get("radius_percent", 0))
    ):
        return False
    method = old.get("method")
    if method == PRIOR:
        return (
            old.get("position_source") == "prior_only"
            and not old.get("observation_ids")
            and not old.get("identity_support_ids")
            and bool(old.get("support_ids"))
        )
    if origin == COVERED and method == SLOT:
        return old.get("position_source") in (
            "tracked",
            "interpolated",
        ) and not old.get("identity_support_ids")
    return (
        origin == BACKGROUND
        and method == DIRECT
        and old.get("position_source") == "tracked"
        and len(old.get("observation_ids", ())) == 1
        and old.get("identity_support_ids") == old.get("observation_ids")
    )


def _references(native, frames, wanted):
    """Resolve citations against native observations and the unmodified assignments."""
    found = {}
    owners = {}
    shared = {}
    for tick in native.get("observations", ()):
        for d in tick.get("detections", ()):
            oid = d.get("detection_id")
            if oid not in wanted:
                continue
            if oid in found or tick.get("cut") or not valid_minimap_frame(tick):
                return None
            found[oid] = tick, d
    if found.keys() != wanted:
        return None
    for frame in frames:
        for p in frame["players"]:
            for oid in p.get("observation_ids", ()):
                if oid not in found:
                    continue
                if frame["video_ms"] != found[oid][0]["video_ms"]:
                    return None
                claims = (
                    shared if p.get("position_source") == "group_shared" else owners
                )
                if oid in claims:
                    return None
                claims[oid] = p
    return found, owners, shared


def _continuous(frames, native, slots, uid, first, last):
    i, j = slots[first, uid]
    end = slots[last, uid][0]
    if len(native.get("frames", ())) != len(frames):
        return False
    life = frames[i]["players"][j].get("life_segment_id")
    for k in range(i, end + 1):
        f = frames[k]
        raw = native["frames"][k]
        if (
            raw.get("video_ms") != f["video_ms"]
            or raw.get("round_uid") != f["round_uid"]
            or f.get("round_uid") != frames[i].get("round_uid")
            or k > i
            and not 0 < f["video_ms"] - frames[k - 1]["video_ms"] <= 180
        ):
            return False
        for row in (f, raw):
            p = next((p for p in row["players"] if p["player_uid"] == uid), None)
            if (
                row.get("cut")
                or not valid_minimap_frame(row)
                or not p
                or p.get("life_state") != "alive"
                or "life_segment_id" not in p
                or p["life_segment_id"] != life
                or p.get("verified_displacement")
                or p.get("verified_life_return")
                or p.get("provenance", {}).get("human_confirmed")
            ):
                return False
    return True


def _bounds(origin, report, updates, frames, slots):
    (first, uid), new = updates[0]
    last = updates[-1][0][0]
    start, slot = slots[first, uid]
    stop = start + len(updates) - 1
    if stop >= len(frames) - 1:
        return
    after = frames[stop + 1]
    following = after["players"][slot]
    if following.get("player_uid") != uid:
        return
    for k, ((t, who), p) in enumerate(updates):
        if who != uid or slots[t, who] != (start + k, slot):
            return
        old = frames[start + k]["players"][slot]
        if origin == PARTIAL and (
            old.get("support_ids") != [report.get("anchor_id")]
            or not following.get("position")
            or dist(old["position"], following["position"]) > 0.5
        ):
            return
        if k and (old.get("break_before") or p.get("break_before")):
            return
        if origin == BACKGROUND:
            if old.get("break_before") != p.get("break_before"):
                return
        elif not k and not p.get("break_before"):
            return
        if origin == COVERED and old["method"] != report.get("trigger"):
            return
        if p.get("partial_portrait_pts") != new.get("partial_portrait_pts"):
            return
    for ((a, _), pa), ((b, _), pb) in pairwise(updates):
        if dist(pa["position"], pb["position"]) > SPEED * (b - a) + 1e-6:
            return
    if origin == PARTIAL:
        right = report.get("anchor_ms")
        if (
            after["video_ms"] != right
            or any(
                f["players"][slot].get("life_state") != "unknown"
                for f in frames[:start]
            )
            or following.get("break_before")
            or following.get("method") != DIRECT
            or following.get("observation_ids") != [report.get("anchor_id")]
            or not following.get("position")
            or dist(following["position"], updates[-1][1]["position"])
            > SPEED * (right - last) + 1e-6
        ):
            return
        return first, right
    pts = new.get("partial_portrait_pts")
    if (
        not isinstance(pts, (list, tuple))
        or len(pts) != 2
        or any(
            not isinstance(t, (float, int)) or not isfinite(t) or (t, uid) not in slots
            for t in pts
        )
        or following.get("position") is not None
        or not following.get("break_before")
    ):
        return
    a, b = pts
    if origin == COVERED and report.get("trigger") == PRIOR:
        if a != first or b != last:
            return
    elif not (
        a < first <= last < b
        and start
        and frames[start - 1]["players"][slot].get("position") is None
    ):
        return
    return a, b


def opening_witnesses(native, frames, report, updates):
    """Rebuild the mask and nearby-player dependencies before resolving conflicts.

    Nearby detections are contextual evidence only. They must stay assigned to
    the visible player and never become support for the hidden player's identity.
    """
    from .trajectory_prior_paths import _native

    uid = report["player_uid"]
    diam = (native or {}).get("avatar_diameter_px", 0)
    if not 12 <= diam <= 32:
        return None
    start, stop = report["start_ms"], report["anchor_ms"]
    states = {t: new for (t, _), new in updates}
    obs = {
        tick["video_ms"]: tick
        for tick in native["observations"]
        if start <= tick["video_ms"] < stop
    }
    if not obs or obs.keys() - states.keys() or report.get("ticks") != len(obs):
        return None
    hits = {s["video_ms"]: s["detection_id"] for s in report["samples"]}
    if hits.keys() - obs.keys():
        return None
    teams = {p["player_uid"]: p["team_uid"] for p in native["roster"]}
    if uid not in teams:
        return None
    protected = set()
    nearby = []
    radius = round(diam / 2)
    for frame in frames:
        t = frame["video_ms"]
        if t not in obs:
            continue
        tick = obs[t]
        width = tick["roi_px"][2]
        if width <= 0:
            return None
        xy = states[t]["position"]
        has_peer = False
        for p in frame["players"]:
            u = p["player_uid"]
            if (
                u == uid
                or teams.get(u) != teams[uid]
                or p.get("life_state") != "alive"
                or p.get("position_source") not in ("tracked", "observed")
                or p.get("identity_conflict")
            ):
                continue
            d = _native(p, t, obs)
            if (
                d
                and d.get("visual_team_uid") == teams[uid]
                and d.get("detector_score", 0) >= 0.5
                and not d.get("shared_uids")
                and not d.get("casualty_evidence")
                and u not in d.get("suppressed_uids", ())
                and ("pov_uids" not in d or u in d["pov_uids"])
                and dist(p["position"], xy) <= diam * 100 / width
            ):
                has_peer = True
                protected.add(d["detection_id"])
        if has_peer:
            nearby.append(t)
        if t not in hits:
            continue
        centers = {d["detection_id"]: d for d in tick["detections"]}
        center = centers[hits[t]]["center_px"]
        owners = {oid for p in frame["players"] for oid in p.get("observation_ids", ())}
        occluders = {
            oid
            for oid in owners & centers.keys()
            if centers[oid].get("center_px")
            and centers[oid].get("detector_score", 0) >= 0.55
            # The matcher tests a one-pixel shift on both axes.
            and dist(centers[oid]["center_px"], center) <= 2 * radius + 2
        }
        if not occluders:
            return None
        protected.update(occluders)
    if (
        len(nearby) < 0.85 * len(obs)
        or len(nearby) < report.get("nearby_ticks", 0)
        or any(q - p > 350 for p, q in pairwise([start, *nearby, stop]))
    ):
        return None
    return protected


def _pixel_consistent(detection, tick, reg):
    from .trajectory_visual_trials import transform

    xy = detection.get("center_px")
    if (
        not isinstance(xy, (list, tuple))
        or len(xy) != 2
        or not all(isfinite(v) for v in xy)
        or list(tick.get("roi_px", ())) != list(reg["rect"])
        or not 0 <= xy[0] < reg["rect"][2]
        or not 0 <= xy[1] < reg["rect"][3]
    ):
        return False
    return dist(transform(xy, reg), detection["center_plot"]) <= 0.25


def _opening_support(report, updates, found, owners, shared, diameter):
    """Require the unowned centers in order, and the actual first observation after them."""
    uid = report["player_uid"]
    samples = report.get("samples", ())
    if len(samples) < 5 or report.get("evidence") != "unclaimed_partial_portraits":
        return False
    radius = round(diameter / 2)
    disk = sum(
        x * x + y * y <= round(0.875 * radius) ** 2
        for x in range(-radius, radius + 1)
        for y in range(-radius, radius + 1)
    )
    strong = 0
    for s in samples:
        error, margin, pixels = s.get("error"), s.get("margin"), s.get("visible_px")
        if (
            not all(
                isinstance(v, (int, float)) and isfinite(v) for v in (error, margin)
            )
            or not 0 <= error <= 35
            or margin < 10
            or type(pixels) is not int
            or not disk / 3 <= pixels <= disk
        ):
            return False
        strong += error <= 25 and margin >= 15
    if strong < 3:
        return False
    path = [(s.get("video_ms"), s.get("detection_id")) for s in samples]
    path.append((report.get("anchor_ms"), report.get("anchor_id")))
    if any(oid not in found or found[oid][0]["video_ms"] != t for t, oid in path):
        return False
    if not 0 <= path[0][0] - report["start_ms"] <= 150:
        return False
    if any(oid in owners or oid in shared for _, oid in path[:-1]):
        return False
    if owners.get(path[-1][1], {}).get("player_uid") != uid:
        return False
    if path[-2][0] - path[0][0] < 300 or any(
        not 0 < b - a <= 160 for (a, _), (b, _) in pairwise(path[:-1])
    ):
        return False
    if not 0 < path[-1][0] - path[-2][0] <= 4500:
        return False
    i = 0
    for (t, _), p in updates:
        while i + 2 < len(path) and path[i + 1][0] <= t:
            i += 1
        (a, left), (b, right) = path[i : i + 2]
        if p["support_ids"] != [left, right]:
            return False
        fa = found[left][1]["center_plot"]
        fb = found[right][1]["center_plot"]
        f = max(0, t - a) / (b - a)
        xy = [x + f * (y - x) for x, y in zip(fa, fb)]
        # A tracked endpoint can differ slightly from its own measured center.
        if dist(xy, p["position"]) > (0.5 if right == path[-1][1] else 1e-5):
            return False
    return True


def _segment_changes(native, slots, uid, bounds):
    """Global segment counters can also advance when an unrelated player dies."""
    previous = None
    frames = native["frames"]

    def life(frame):
        return {
            p["player_uid"]: (p.get("life_segment_id"), p.get("life_state") == "dead")
            for p in frame["players"]
        }

    for tick in native["observations"]:
        t = tick["video_ms"]
        if not bounds[0] <= t <= bounds[1]:
            continue
        current = tick.get("segment_id")
        if (
            current is None
            or tick.get("cut")
            or not valid_minimap_frame(tick)
            or (t, uid) not in slots
        ):
            return False
        i = slots[t, uid][0]
        if previous:
            old, j = previous
            if i <= j:
                return False
            if old != current:
                changes = sum(
                    life(frames[r]) != life(frames[r - 1]) for r in range(j + 1, i + 1)
                )
                if not changes or current != old + changes:
                    return False
        previous = current, i
    return previous is not None


def _verified_seeds(seeds, found, owners, native, frames, slots, uid, start):
    """Template context may be remote in time. Its frame must still be live and owned."""
    first = slots[start, uid][0]
    for oid, owner in seeds.items():
        stamp = found[oid][0]["video_ms"]
        if (stamp, owner) not in slots or oid not in owners:
            return False
        i, j = slots[stamp, owner]
        player = owners[oid]
        for f in (native["frames"][i], frames[i]):
            p = next((v for v in f["players"] if v["player_uid"] == owner), None)
            if (
                f["video_ms"] != stamp
                or f.get("cut")
                or not valid_minimap_frame(f)
                or f.get("round_uid") != found[oid][0]["round_uid"]
                or not p
                or p.get("life_state") != "alive"
                or p.get("life_segment_id") != player.get("life_segment_id")
                or p.get("verified_life_return")
                or p.get("verified_displacement")
            ):
                return False
        if owner == uid and player.get("life_segment_id") != frames[first]["players"][
            j
        ].get("life_segment_id"):
            return False
    return True


def verified(
    origin, report, updates, routes, slots, native, teams, *, source=None, surface=None
):
    """Accept only complete paths with live raw frames and attributable native support."""
    uid = report["player_uid"]
    team = teams.get(uid)
    frames = routes["frames"]
    if (
        not native
        or team is None
        or any(s.get("minimap_team_uid") is not None for s in (native, routes))
    ):
        return False
    bounds = _bounds(origin, report, updates, frames, slots)
    if (
        not bounds
        or not _continuous(frames, native, slots, uid, *bounds)
        or not _segment_changes(native, slots, uid, bounds)
    ):
        return False
    refs = report.get("templates" if origin == PARTIAL else "ref_ids", {})
    if (
        not isinstance(refs, dict)
        or len(refs) != 5
        or uid not in refs
        or any(
            teams.get(u) != team or len(set(rows)) < 5 or len(rows) != len(set(rows))
            for u, rows in refs.items()
        )
    ):
        return False
    seeds = {oid: u for u, rows in refs.items() for oid in rows}
    if len(seeds) != sum(map(len, refs.values())):
        return False
    wanted = set()
    retired = set()
    for _, p in updates:
        ids = p["support_ids"]
        if len(set(ids)) != len(ids) or len(ids) < 2:
            return False
        wanted.update(ids)
        retired.update(p.get("rejected_observation_ids", ()))
    if retired.intersection(wanted | seeds.keys()):
        return False
    resolved = _references(native, frames, wanted | seeds.keys() | retired)
    if not resolved:
        return False
    found, owners, shared = resolved
    rid = frames[slots[updates[0][0]][0]].get("round_uid")
    if not rid or not _verified_seeds(
        seeds, found, owners, native, frames, slots, uid, bounds[0]
    ):
        return False
    peer = report.get("track", {}).get("peer")
    if origin != PARTIAL and (
        peer == uid
        or teams.get(peer) != team
        or not _continuous(frames, native, slots, peer, *bounds)
    ):
        return False
    registration = (source or {}).get("registration")
    if origin == PARTIAL and (
        source is not None or native.get("provenance", {}).get("media_sha256")
    ):
        from .trajectory_covered_visual import eligible

        if not eligible(native, routes, source, surface):
            return False
    for oid, (tick, d) in found.items():
        t = tick["video_ms"]
        who = owners.get(oid, {}).get("player_uid")
        if (
            tick.get("round_uid") != rid
            or (t, uid) not in slots
            # An uncolored false background detection may be retired. It
            # must never supply a position, a template or a teammate.
            or d.get("visual_team_uid") != team
            and not (
                origin == BACKGROUND
                and oid in retired
                and d.get("visual_team_uid") is None
            )
            or registration
            and not _pixel_consistent(d, tick, registration)
            or (who or uid) in d.get("suppressed_uids", ())
            or ("pov_uids" in d and (who or uid) not in d["pov_uids"])
            or d.get("named_pov_evidence", {}).get("player_uid", who or uid)
            != (who or uid)
            or d.get("casualty_evidence")
            or d.get("shared_uids")
            or d.get("native_arc_evidence")
            or oid in shared
            and (
                who is None
                or teams.get(shared[oid]["player_uid"]) != team
                or who not in shared[oid].get("identity_candidates", ())
            )
        ):
            return False
        raw_frame = native["frames"][slots[t, uid][0]]
        if who and any(
            p["player_uid"] != who and oid in p.get("observation_ids", ())
            for p in raw_frame["players"]
        ):
            return False
        if oid in seeds and (
            who != seeds[oid]
            or owners[oid].get("position_source") != "observed"
            or owners[oid].get("life_state") != "alive"
            or d.get("visual_identity_scores", {}).get(who, 0) < 0.8
        ):
            return False
        if oid in retired and (who != uid or oid in shared):
            return False
    if origin == PARTIAL:
        for sample in report.get("samples", ()):
            oid = sample.get("detection_id")
            if oid not in found:
                return False
            tick, d = found[oid]
            t = tick["video_ms"]
            i = slots[t, uid][0]
            if (
                any(
                    oid in p.get("observation_ids", ())
                    for p in native["frames"][i]["players"]
                )
                or d.get("detector_score", 0) < 0.65
                or max(
                    (
                        v
                        for u, v in d.get("visual_identity_scores", {}).items()
                        if u != uid
                    ),
                    default=0,
                )
                >= 0.80
            ):
                return False
        if surface is not None and any(
            not surface.distance_at(p["position"]) <= 0.75 for _, p in updates
        ):
            return False
        diameter = native.get("avatar_diameter_px", 0)
        return (
            not retired
            and 12 <= diameter <= 32
            and _opening_support(report, updates, found, owners, shared, diameter)
        )
    if origin == COVERED:
        if report.get("trigger") == SLOT:
            if len(retired) < 5 or retired != set(report.get("marker_ids", ())):
                return False
        elif retired or report.get("trigger") != PRIOR:
            return False
    elif len(retired) != 1 or not retired.issubset(report.get("marker_ids", ())):
        return False
    contextual = wanted.difference(refs[uid])
    if (
        len(contextual) < 5
        or not wanted.issuperset(refs[uid])
        or any(set(p["support_ids"]) != wanted for _, p in updates)
        or any(owners.get(i, {}).get("player_uid") != peer for i in contextual)
    ):
        return False
    stamps = {found[i][0]["video_ms"] for i in contextual}
    if not set(bounds) <= stamps or any(
        not bounds[0] - 1500 <= t <= bounds[1] + 1500 for t in stamps
    ):
        return False
    return _matches_fit(
        origin, native, routes, source, surface, report, updates, found, contextual
    )


def _matches_fit(
    origin, native, routes, source, surface, report, updates, found, contextual
):
    """Rebuild each crop-free fit from its witnesses and the untouched route.

    A replay can contain multiple proposals. The proposed coordinates, visible
    owner, shoulders and end time must all follow from the same candidate.
    """
    from . import trajectory_background_squads as background
    from . import trajectory_covered_paths as covered
    from .trajectory_covered_visual import consistent_witness

    provider = background if origin == BACKGROUND else covered
    track = report.get("track", {})
    uid, start, stop = report["player_uid"], report["start_ms"], report["end_ms"]
    for c in provider.candidates(native, routes, source, surface):
        times = c["timeline"][1]
        if c["uid"] != uid or times[c["b"]] != stop:
            continue
        original_start = times[c["a"]]
        if origin == BACKGROUND or report.get("trigger") == SLOT:
            if original_start != start:
                continue
        elif not original_start <= start < stop:
            continue
        if [d["detection_id"] for _, d in c["weak"]] != report.get("marker_ids"):
            continue
        if not all(
            set(report["ref_ids"][u]) <= {d["detection_id"] for _, d in rows}
            for u, rows in c["refs"].items()
        ):
            continue
        if origin == COVERED:
            if c["kind"] != report["trigger"]:
                continue
            rows = track.get("support", ())
            if (
                not rows
                or {r.get("did") for r in rows} != contextual
                or any(
                    r.get("t") != found[r["did"]][0]["video_ms"]
                    or r.get("t") not in c["stamps"]
                    or r.get("uid") != uid
                    or r.get("peer") != track["peer"]
                    or not consistent_witness(
                        r, found[r["did"]][1], c["reg"], c["scale"]
                    )
                    or r.get("q") != found[r["did"]][1]["detector_score"]
                    or r.get("v")
                    != found[r["did"]][1]["visual_identity_scores"].get(track["peer"])
                    for r in rows
                )
            ):
                return False
            fit = covered.witness_track if c["kind"] == SLOT else covered.tail_track
            expected = fit(rows, original_start, stop, c["reg"], c["scale"])
            if not expected or not covered._clear(native, c, expected):
                return False
            bounds = [expected["start"], expected["stop"]]
            if c["kind"] == PRIOR and start != bounds[0]:
                return False

            def position(t):
                return covered._line(expected, t)
        else:
            samples = background.verified_samples(c, track, report.get("checks"))
            if not samples or report.get("peer") != track.get("peer"):
                return False
            fit = background._fit(samples, start, stop)
            if not fit or not background._clear(native, c, fit, surface):
                return False
            check = background._path(c, fit, samples)
            if not check:
                return False
            position, checks = check
            if (
                checks != report.get("checks")
                or fit["peer"] != track["peer"]
                or set(background.peer_ids(c, fit, checks)) != contextual
            ):
                return False
            bounds = [fit["before"][-1]["t"], fit["after"][0]["t"]]
        return all(
            p["partial_portrait_pts"] == bounds
            and dist(position(t), p["position"]) <= 1e-6
            and surface.distance_at(p["position"]) <= 0.75
            for (t, _), p in updates
        )
    return False
