"""Observer-only repairs for persistent teammates and simultaneous portraits.

Recovery is retrospective. Index native detections prior to evaluating any
hypothesis, keep visible teammates' evidence intact, and arbitrate whole windows.
"""

from collections import defaultdict
from math import dist, isfinite
from .alignment import valid_minimap_frame
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_v2 import SPEED
from .trajectory_observer_index import ObserverIndex, _allowed, _is_native, _continuous
from .trajectory_mark_paths import mark_repairs
from .trajectory_group_paths import group_repairs
from .trajectory_dual_paths import dual_repairs
from .trajectory_edge_paths import edge_repairs
from .trajectory_hole_paths import hole_repairs
from .trajectory_landmark_paths import landmark_repairs
from .trajectory_carrier_anchor import repairs as carrier_repairs


# These fields can keep a rejected detection alive across a long tracklet.
_REFERENCES = (
    "support_ids",
    "identity_support_ids",
    "observation_ids",
    "native_neighbor_ids",
)


def _safe_to_replace(
    p, *, opening=False, hole=False, departure=False, retired_prediction=None
):
    return (
        (
            p.get("life_state") == "alive"
            or (
                opening
                and p.get("life_state") == "unknown"
                and p.get("conditional_alive") is True
            )
        )
        and valid_point(p.get("position"))
        and (
            p.get("method")
            in (
                "v2_track_assignment",
                "v2_bracket",
                "v2_last_or_next_location",
                "v2_visible_team_group",
                "v2_registered_edge_approach",
            )
            or hole
            and p.get("method") == "native_portrait_evidence"
            or departure
            and p.get("method") == "native_teleport_portrait_boundary"
            or (
                retired_prediction is not None
                and p.get("method") == "occluded_peer_prediction"
                and p.get("occlusion_anchors") == "bracketed"
                and retired_prediction in p.get("support_ids", ())
            )
        )
        and not p.get("provenance", {}).get("human_confirmed")
        and not any(
            p.get(field)
            for field in (
                "verified_life_return",
                "verified_displacement",
                "native_neighbor_ids",
                "camera_gap_estimate",
                "position_candidates",
                "rejected_observation_ids",
                "identity_conflict",
                "position_region",
            )
        )
    )


def _estimate(
    p, xy, support, method, radius, *, observations=(), related=(), hold=False
):
    """Report ambiguous identity and never transfer a teammate's observation."""
    updated = dict(p)
    for field in (
        "identity_support_ids",
        "navigation",
        "predicted_peer_uid",
        "offset_source",
        "occlusion_anchors",
    ):
        updated.pop(field, None)
    before = p.get("observation_ids", ())
    if before:
        updated["rejected_observation_ids"] = list(before)
    updated.update(
        position=list(xy),
        identity_status="ambiguous",
        identity_candidates=list(dict.fromkeys([p["player_uid"], *related])),
        position_source="tracked"
        if observations
        else "extrapolated"
        if hold
        else "interpolated",
        observation_ids=list(observations),
        support_ids=list(dict.fromkeys(support)),
        method=method,
        uncertainty={"radius_percent": radius},
    )
    return updated


def _join_edges(scene, plan, replacement, retired):
    """Recompute short boundary interpolations without crossing a branch switch."""
    uid = plan["uid"]
    radius = plan["radius"]

    def state(i):
        return replacement.get(i, scene.player(scene.times[i], uid))

    for anchor, step in ((min(replacement), -1), (max(replacement), 1)):
        edge = anchor + step
        while 0 <= edge < len(scene.times) and retired.intersection(
            state(edge).get("support_ids", ())
        ):
            edge += step
        first, last = sorted((anchor, edge))
        if (
            first < 0
            or last >= len(scene.times)
            or scene.times[last] - scene.times[first] > 150
            or not _continuous(scene, scene.times[first : last + 1], uid)
        ):
            return False
        left, right = state(first), state(last)
        if not all(
            _safe_to_replace(scene.player(scene.times[i], uid)) for i in (first, last)
        ):
            return False

        def ids(p):
            return p.get("observation_ids") or p.get("support_ids", ())

        if not ids(left) or not ids(right):
            return False
        close = dist(left["position"], right["position"]) <= radius
        for i in range(first + 1, last):
            old = state(i)
            if (
                not _safe_to_replace(old)
                or old.get("position_source") != "interpolated"
                or old.get("break_before")
                or old.get("observation_ids")
            ):
                return False
            ratio = (
                (scene.times[i] - scene.times[first])
                / (scene.times[last] - scene.times[first])
                if close
                else 0
            )
            xy = [
                x + (y - x) * ratio for x, y in zip(left["position"], right["position"])
            ]
            support = [*ids(left), *(ids(right) if close else ())]
            replacement[i] = _estimate(
                old, xy, support, "alternate_portrait_edge", radius, hold=not close
            )
        if not close:
            replacement[last] = dict(
                right, break_before=True, boundary_reason="ambiguous_dual_identity"
            )
    return True


def _retained_owners(scene, plan, retired):
    """An erroneous attribution may share a real center with a visible teammate."""
    uid = plan["uid"]
    identity = set(plan.get("identity_only_ids", ()))
    if identity and (
        plan["kind"] != "reacquired_team_estimate"
        or plan.get("reason") != "mirrored_overlap"
        or not identity <= retired.intersection(plan.get("attribution_only_ids", ()))
        or any(scene.owners.get(o) != [uid] for o in identity)
    ):
        return False
    retained = set()
    permitted = {}
    missing = retired.difference(scene.dets)
    if missing:
        if plan["kind"] not in ("map_hole_team_estimate", "reacquired_team_estimate"):
            return False
        # A portrait generated during replay is absent from the capture.
        # Require the exact owner, PTS and ID produced by that replay step.
        for t, _, _ in plan["points"]:
            if t not in scene.obs:
                continue
            oid = f"portrait:{t:.6f}:{uid}"
            if oid not in missing:
                continue
            old = scene.player(t, uid)
            if (
                old.get("method") != "native_portrait_evidence"
                or old.get("observation_ids") != [oid]
                or scene.owners[oid] != [uid]
            ):
                return False
            permitted[oid] = set()
        if missing != permitted.keys():
            return False
    for oid in retired - missing:
        t, d = scene.dets[oid]
        if (
            not _is_native(d)
            or not _allowed(scene, uid, oid)
            or any(
                k in d
                for k in (
                    "native_portrait_evidence",
                    "named_pov_evidence",
                    "native_arc_evidence",
                    "pov_uids",
                    "casualty_evidence",
                )
            )
            or d.get("shared_uids")
        ):
            return False
        old = scene.player(t, uid)
        owners = set(scene.owners[oid]) - {uid}
        if owners:
            # Withdraw only the disputed player's attribution. The remaining
            # player keeps the exact same center, references and status.
            attribution = (
                plan["kind"] == "reacquired_team_estimate"
                and oid in plan.get("attribution_only_ids", ())
                and len(owners) == 1
            )
            if (
                (plan["kind"] != "carrier_collision" and not attribution)
                or old.get("position_source") != "group_shared"
                or uid not in scene.owners[oid]
            ):
                return False
            direct = 0
            for v in owners:
                p = scene.player(t, v)
                if (
                    (
                        scene.teams[v] != scene.teams[uid]
                        and not (attribution and plan.get("other_owner") == v)
                    )
                    or not _allowed(scene, v, oid)
                    or (
                        p.get("life_state") != "alive"
                        and not (
                            attribution
                            and plan.get("reason") == "separating_mirror"
                            and plan.get("opening")
                            and plan.get("other_owner") == v
                            and old.get("life_state") == p.get("life_state") == "unknown"
                            and old.get("conditional_alive") is True
                            and p.get("conditional_alive") is True
                            and p.get("position_source") == "group_shared"
                        )
                    )
                    or p.get("identity_conflict")
                    or p.get("observation_ids") != [oid]
                    or not valid_point(p.get("position"))
                    or dist(p["position"], d["center_plot"]) > 0.01
                ):
                    return False
                if p["position_source"] in ("observed", "tracked"):
                    direct += 1
                elif not (
                    p["position_source"] == "group_shared"
                    and (
                        attribution
                        or v == plan["badge_owner"] and oid in plan["badge_ids"]
                    )
                ):
                    return False
            if direct > 1:
                return False
        permitted[oid] = owners
    for f in scene.frames:
        for p in f["players"]:
            v = p["player_uid"]
            if v == uid:
                continue
            for field in _REFERENCES:
                for oid in p.get(field, ()):
                    if oid in identity and field == "identity_support_ids":
                        if not _allowed(scene, v, oid):
                            return False
                        retained.add(oid)
                        continue
                    if oid in permitted and (
                        v not in permitted[oid]
                        or field == "observation_ids"
                        and scene.dets[oid][0] != f["video_ms"]
                    ):
                        return False
    return retained == identity


def _safe_join(left, right, elapsed):
    if (
        right.get("break_before")
        or not left.get("position")
        or not right.get("position")
    ):
        return True
    return dist(left["position"], right["position"]) <= SPEED * elapsed + 1e-6


def _safe_edges(scene, uid, changes):
    """Cover internal holes and both joins, even after repairing split supports."""
    moved = {
        i
        for i, p in changes.items()
        if p.get("position") != scene.player(scene.times[i], uid).get("position")
    }
    for i in moved | {j + 1 for j in moved}:
        if i == 0 or i >= len(scene.times):
            continue
        a = changes.get(i - 1, scene.player(scene.times[i - 1], uid))
        b = changes.get(i, scene.player(scene.times[i], uid))
        if not _safe_join(a, b, scene.times[i] - scene.times[i - 1]):
            return False
    return True


def _revision(scene, plan):
    """Stage a complete proposal. A dangling reference vetoes the whole change."""
    uid = plan["uid"]
    changes = {}
    group = "peer" in plan
    mark = plan.get("visual_mark", False)
    hole = plan["kind"] == "map_hole_team_estimate"
    reacquired = plan["kind"] == "reacquired_team_estimate"
    duplicate = plan["kind"] == "surviving_portrait_estimate"
    held = reacquired or duplicate or plan["kind"] in (
        "off_surface_team_estimate", "detached_team_estimate"
    )
    masked = hole or plan["kind"] in (
        "masked_carrier_relative_estimate",
        "verified_carrier_bracket",
        "landmark_portrait_bracket",
    )
    edge = masked or held or plan["kind"] == "off_surface_local_bracket"
    retired = set(
        plan["rejected_roots"] if group or mark or edge else plan["original_support"]
    )
    radius = plan["radius"]
    if not retired or not _retained_owners(scene, plan, retired):
        return None
    for t, xy, ids in plan["points"]:
        if t not in scene.index or not valid_point(xy) or not ids:
            return None
        i = scene.index[t]
        p = scene.player(t, uid)
        if (
            i in changes
            or not _safe_to_replace(
                p,
                opening=duplicate
                or (mark or hole) and plan["opening"]
                or reacquired and plan.get("opening", False),
                hole=hole or reacquired,
                departure=duplicate and t in plan.get("departure_holds", ()),
                retired_prediction=(
                    next(iter(retired))
                    if reacquired
                    and plan.get("reason") == "weak_prediction_anchor"
                    and len(retired) == 1
                    else None
                ),
            )
            or any(not _allowed(scene, uid, oid) or oid in retired for oid in ids)
            or any(oid not in retired for oid in p.get("observation_ids", ()))
        ):
            return None
        if mark or edge:
            related = sorted({v for oid in ids for v in scene.owners[oid] if v != uid})
            changes[i] = _estimate(
                p,
                xy,
                [*plan["anchors"], *ids],
                plan["kind"] if edge else "portrait_checked_team_path",
                max(radius, (p.get("uncertainty") or {}).get("radius_percent", 0))
                if edge
                else radius,
                related=related,
                hold=(mark and plan["opening"])
                or held
                or (
                    masked and not plan["exposure_ms"][0] <= t <= plan["exposure_ms"][1]
                ),
            )
        elif group:
            support = [*plan["anchors"], *ids]
            changes[i] = _estimate(
                p,
                xy,
                support,
                "persistent_team_bracket",
                radius,
                related=[plan["peer"], plan["witness"]],
            )
        else:
            if p["identity_status"] != "ambiguous":
                return None
            now = [oid for oid in ids if scene.dets[oid][0] == t]
            observed = [oid for oid in now if not scene.owners[oid]]
            related = sorted({v for oid in now for v in scene.owners[oid] if v != uid})
            changes[i] = _estimate(
                p,
                xy,
                ids,
                "alternate_portrait_track",
                radius,
                observations=observed,
                related=related,
            )
    retire_all = hole or reacquired or duplicate or plan["kind"] in (
        "landmark_portrait_bracket", "detached_team_estimate"
    )
    if retire_all and retired != {
        oid for p in changes.values() for oid in p.get("rejected_observation_ids", ())
    }:
        return None
    if not changes or (
        not (group or mark or edge) and not _join_edges(scene, plan, changes, retired)
    ):
        return None
    if carrier_conflict(
        scene.raw,
        uid,
        [dict(video_ms=scene.times[i], replacement=p) for i, p in changes.items()],
    ):
        return None
    for i, t in enumerate(scene.times):
        old = scene.player(t, uid)
        p = changes.get(i, old)
        if retired.intersection(p.get("identity_support_ids", ())):
            kept = [oid for oid in p["identity_support_ids"] if oid not in retired]
            if not kept or not _safe_to_replace(p):
                return None
            changes[i] = p = dict(p, identity_support_ids=kept)
        if any(retired.intersection(p.get(name, ())) for name in _REFERENCES):
            return None
        if i in changes and (
            not valid_minimap_frame(scene.frames[i])
            or any(not _allowed(scene, uid, oid) for oid in p.get("support_ids", ()))
            or old.get("break_before")
            and not p.get("break_before")
            or any(
                old.get(k) != p.get(k)
                for k in ("life_state", "life_segment_id", "life_observed_at_ms")
            )
        ):
            return None
    return changes if _safe_edges(scene, uid, changes) else None


def _arbitrate(scene, plans, *, surface=None):
    """Check all proposals against the same grid before publishing any changes."""
    decisions = []
    staged = []
    slots = defaultdict(set)
    supports = defaultdict(set)
    retired = defaultdict(set)
    templates = defaultdict(set)
    conflicts = set()
    preserved = set()
    for index, plan in enumerate(plans):
        uid = plan["uid"]
        changes = _revision(scene, plan)
        decisions.append({k: v for k, v in plan.items() if k != "points"})
        if not changes:
            decisions[-1]["status"] = "unresolved_support"
            continue
        if surface is not None and any(
            surface.distance_at(p["position"]) > 1.5 for p in changes.values()
        ):
            decisions[-1]["status"] = "outside_surface"
            continue
        for oid in plan.get("calibration_ids", ()):
            templates[oid].add(index)
        for gallery in plan.get("gallery_ids", {}).values():
            for oid in gallery:
                templates[oid].add(index)
        for i, p in changes.items():
            slots[i, uid].add(index)
            for oid in p.get("support_ids", ()):
                supports[oid].add(index)
            for oid in p.get("rejected_observation_ids", ()):
                retired[oid].add(index)
        preserved.update(plan.get("identity_only_ids", ()))
        staged.append((index, uid, changes))
    # A retained identity vote must still exist after concurrent revisions.
    # If a second proposal touches its holder, reject both plans atomically.
    if preserved:
        for (i, uid), writers in slots.items():
            original = scene.player(scene.times[i], uid)
            for oid in preserved.intersection(original.get("identity_support_ids", ())):
                if uid not in scene.owners[oid]:
                    conflicts.update(writers | retired[oid])
    # Two proposals may each join the original track safely but jump when
    # committed together. Validate the new boundary on both sides as well.
    by_index = {index: changes for index, _, changes in staged}
    for (i, uid), current in slots.items():
        previous = slots.get((i - 1, uid))
        if (
            len(current) != 1
            or not previous
            or len(previous) != 1
            or current == previous
        ):
            continue
        left, right = next(iter(previous)), next(iter(current))
        if not _safe_join(
            by_index[left][i - 1],
            by_index[right][i],
            scene.times[i] - scene.times[i - 1],
        ):
            conflicts.update((left, right))
    for owners in (*slots.values(), *supports.values(), *retired.values()):
        if len(owners) > 1:
            conflicts.update(owners)
    for oid in retired.keys() & (supports.keys() | templates.keys()):
        conflicts.update(retired[oid] | supports[oid] | templates[oid])
    count = 0
    for index, uid, changes in staged:
        if index in conflicts:
            decisions[index]["status"] = "conflicting_evidence"
            continue
        for i, p in changes.items():
            scene.frames[i]["players"][scene.slots[uid]] = p
        count += len(changes)
        decisions[index].update(status="accepted", applied_cells=len(changes))
    return dict(windows=decisions, applied_cells=count)


def refine(raw, routes, source, *, surface):
    """Optional final pass. Requires registered full-observer capture evidence."""
    digest = raw.get("provenance", {}).get("media_sha256")
    rect = (source.get("registration") or {}).get("rect") if source else None
    diameter = raw.get("avatar_diameter_px")
    if (
        not source
        or surface is None
        or not digest
        or source.get("avatar_diameter_px") != diameter
        or source.get("media_sha256") != digest
        or source.get("roster") != raw.get("roster")
        or source.get("map_id") != raw.get("map_uid")
        or source.get("minimap_team_uid") is not None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
        or not isinstance(diameter, (int, float))
        or not 12 <= diameter <= 40
        or not rect
        or len(rect) != 4
        or not all(isfinite(v) for v in rect)
        or rect[2] != rect[3]
        or rect[2] <= 0
        or not all(p.get("agent") for p in raw.get("roster", ()))
    ):
        return dict(windows=[], applied_cells=0)
    scene = ObserverIndex(raw, routes, source)
    groups, group_stats = group_repairs(scene)
    twins, twin_stats = dual_repairs(scene)
    marks, mark_stats = mark_repairs(scene, routes, surface)
    edges, edge_stats = edge_repairs(scene, routes, surface, _REFERENCES)
    holes, hole_stats = hole_repairs(scene, routes, surface, _REFERENCES)
    holders, holder_stats = carrier_repairs(scene, surface)
    landmarks, landmark_stats = landmark_repairs(scene, routes, surface, _REFERENCES)
    return dict(
        _arbitrate(
            scene,
            groups + twins + marks + edges + holes + holders + landmarks,
            surface=surface,
        ),
        carrier_windows=holder_stats,
        landmark_windows=landmark_stats,
        map_holes=hole_stats,
        edges=edge_stats,
        groups=group_stats,
        duplicates=twin_stats,
        marks=mark_stats,
    )
