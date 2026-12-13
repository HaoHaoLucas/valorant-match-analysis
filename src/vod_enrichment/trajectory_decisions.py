"""Ordered V2 repair passes and atomic, opt-in alternatives on frozen output."""

from collections import Counter, defaultdict
import math

from .trajectory_alternative_guards import protected_player
from .trajectory_route_appearance import valid
from . import trajectory_occlusion_review as occlusion


_NATIVE_REVISIONS = frozenset({"transient-marks", "transient-opening", "badge-paths"})
_SLOTS = frozenset({"last-slot-portraits", "mirror-slots"})

_REVISIONS = {
    **occlusion.REVISIONS,
    "transient-marks": ("transient_mark_bracket", "interpolated"),
    "badge-paths": ("offmap_badge_path", "extrapolated"),
    "transient-opening": ("transient_opening_estimate", "extrapolated"),
    "short-excursions": ("short_excursion_bracket", "interpolated"),
    "symbol-excursions": ("stationary_excursion_bracket", "interpolated"),
    "opening-paths": ("opening_crowd_estimate", "extrapolated"),
    "opening-priors": ("opening_crowd_estimate", "extrapolated"),
    "moving-priors": ("moving_prior_estimate", "extrapolated"),
    "offmap-paths": ("offmap_reacquisition", "interpolated"),
    "last-slot-portraits": ("occluded_last_slot_estimate", "interpolated"),
    "mirror-slots": ("split_mirror_estimate", "interpolated"),
}


def _survivor_allowed(old, new):
    """Only the explicitly withdrawn, uncorroborated single-anchor prior."""
    xy = new.get("position")
    pts = new.get("partial_portrait_pts", ())
    support = new.get("support_ids", ())
    return (
        old.get("method") == "unsupported_identity_prior"
        and old.get("position") is None
        and old.get("position_source") is None
        and old.get("identity_status") == "unassigned"
        and old.get("break_before") is True
        and old["life_state"] == "alive"
        and not old.get("observation_ids")
        and not any(
            old.get(k)
            for k in (
                "support_ids",
                "identity_support_ids",
                "position_region",
                "boundary_reason",
                "identity_conflict",
                "camera_gap_estimate",
                "native_neighbor_ids",
                "position_candidates",
            )
        )
        and all(
            old.get(k) == new.get(k)
            for k in (
                "player_uid",
                "life_state",
                "life_segment_id",
                "life_source",
                "life_observed_at_ms",
            )
        )
        and new.get("method") == "partial_portrait_bracket"
        and new.get("position_source") == "interpolated"
        and new.get("identity_status") == "ambiguous"
        and not new.get("observation_ids")
        and not new.get("identity_support_ids")
        and not new.get("rejected_observation_ids")
        and new.get("predicted_peer_uid") not in (None, old["player_uid"])
        and len(pts) == 2
        and all(math.isfinite(t) for t in pts)
        and pts[0] < pts[1]
        and len(set(support)) >= 2
        and xy is not None
        and len(xy) == 2
        and all(math.isfinite(v) and 0 <= v <= 100 for v in xy)
    )


def _last_slot(old, new):
    pts = new.get("partial_portrait_pts")
    return (
        old.get("method") == "v2_last_team_slot"
        and old.get("identity_status") == "ambiguous"
        and old.get("position_source") in ("tracked", "interpolated")
        and not old.get("identity_support_ids")
        and not old.get("boundary_reason")
        and not old.get("rejected_observation_ids")
        and new.get("life_observed_at_ms") == old.get("life_observed_at_ms")
        and isinstance(pts, (tuple, list))
        and len(pts) == 2
        and all(isinstance(t, (int, float)) and math.isfinite(t) for t in pts)
        and pts[0] < pts[1]
        and len(set(new.get("support_ids", ()))) >= 2
    )


def _allowed(old, new, origin, retired=()):
    if protected_player(old):
        return False
    if origin == "survivor-paths":
        return _survivor_allowed(old, new)
    if (
        old.get("position") is None
        or old["life_state"] == "dead"
        or (
            old.get("boundary_reason")
            and not (
                origin in _REVISIONS
                and old["boundary_reason"] == "unsupported_prior_reacquisition"
            )
        )
        or old.get("identity_conflict")
        or (
            old.get("break_before")
            and origin != "team-paths"
            and origin not in _REVISIONS
        )
        or (
            old.get("break_before") != new.get("break_before")
            and not (
                origin
                in (
                    "opening-paths",
                    "mirror-slots",
                    "transient-opening",
                    "badge-paths",
                    occlusion.PARTIAL,
                    occlusion.COVERED,
                )
                and new.get("break_before") is True
            )
        )
        or any(
            old.get(k) != new.get(k)
            for k in ("player_uid", "life_state", "life_segment_id", "life_source")
        )
    ):
        return False
    if origin == "regions":
        return (
            old.get("method") == "v2_bracket"
            and old.get("position_source") == "interpolated"
            and new.get("position") is None
            and new.get("position_source") is None
            and not new.get("observation_ids")
            and new.get("identity_status") == "unassigned"
        )
    xy = new.get("position")
    if origin == "opening-paths" and new.get("method") == "unsupported_identity_prior":
        return (
            old["life_state"] == "unknown"
            and old.get("position_source") == "prior_only"
            and old.get("method") == "v2_last_or_next_location"
            and old.get("support_ids")
            and set(old["support_ids"]) <= set(retired)
            and not old.get("observation_ids")
            and not new.get("observation_ids")
            and new.get("position") is None
            and new.get("position_source") is None
            and new.get("break_before") is True
            and new.get("identity_status") == "unassigned"
            and not new.get("support_ids")
            and not new.get("identity_support_ids")
            and not new.get("conditional_alive")
            and not new.get("uncertainty")
        )
    if origin in _REVISIONS:
        if (
            origin in _NATIVE_REVISIONS
            or origin in occlusion.REVISIONS
            or origin == "moving-priors"
        ) and (
            old.get("native_neighbor_ids")
            or old.get("position_candidates")
            or old.get("rejected_observation_ids")
            or old.get("life_observed_at_ms") != new.get("life_observed_at_ms")
        ):
            return False
        if origin == "badge-paths" and (
            old.get("method")
            not in ("v2_track_assignment", "v2_bracket", "v2_last_or_next_location")
            or new.get("identity_candidates") != [old["player_uid"]]
        ):
            return False
        return (
            (
                occlusion.replaceable(old, new, origin)
                if origin in occlusion.REVISIONS
                else _last_slot(old, new)
                if origin in _SLOTS
                else (
                    origin == "transient-marks"
                    and old.get("method") == "v2_registered_edge_approach"
                    and old.get("position_source") == "interpolated"
                    and old.get("support_ids")
                    and not old.get("observation_ids")
                )
                or old.get("method")
                in (
                    "v2_track_assignment",
                    "v2_bracket",
                    "v2_last_or_next_location",
                    "native_portrait_evidence",
                )
            )
            and old["life_state"] == "alive"
            and (
                not old.get("break_before")
                or origin in ("opening-paths", "transient-marks", "badge-paths")
                or origin in _SLOTS
                or origin in occlusion.REVISIONS
                or (
                    origin in ("opening-priors", "offmap-paths", "moving-priors")
                    and old.get("position_source") == "prior_only"
                )
                or old.get("boundary_reason") == "unsupported_prior_reacquisition"
            )
            and (
                origin not in ("opening-priors", "transient-opening", "moving-priors")
                or (
                    old.get("method") == "v2_last_or_next_location"
                    and old.get("position_source") == "prior_only"
                    and not old.get("observation_ids")
                )
            )
            and not old.get("position_region")
            and not old.get("camera_gap_estimate")
            and new.get("boundary_reason") == old.get("boundary_reason")
            and (new.get("method"), new.get("position_source")) == _REVISIONS[origin]
            and new.get("identity_status") == "ambiguous"
            and not new.get("observation_ids")
            and not new.get("identity_support_ids")
            and new.get("rejected_observation_ids", [])
            == old.get("observation_ids", [])
            and not set(new.get("support_ids", ())).intersection(
                old.get("observation_ids", ())
            )
            and new.get("support_ids")
            and xy is not None
            and len(xy) == 2
            and all(math.isfinite(v) and 0 <= v <= 100 for v in xy)
        )
    if origin == "team-paths":
        return (
            old.get("method") == "v2_bracket"
            and new.get("method") == "team_supported_bracket"
            and old["life_state"] == "alive"
            and old.get("identity_status") == new.get("identity_status") == "ambiguous"
            and old.get("position_source")
            == new.get("position_source")
            == "interpolated"
            and not old.get("observation_ids")
            and not new.get("observation_ids")
            and new.get("support_ids")
            and xy is not None
            and len(xy) == 2
            and all(math.isfinite(v) and 0 <= v <= 100 for v in xy)
        )
    return (
        origin == "overlap"
        and old.get("method") in ("v2_track_assignment", "v2_bracket")
        and old["life_state"] == "alive"
        and old.get("identity_status") == new.get("identity_status") == "ambiguous"
        and xy is not None
        and len(xy) == 2
        and all(math.isfinite(v) and 0 <= v <= 100 for v in xy)
    )


def _dependencies(frames, groups, kept_claims, providers, *, native=None):
    """Reject incompatible evidence chains before any window can change the route."""
    used = defaultdict(set)
    templates = defaultdict(set)
    retired = defaultdict(set)
    windows = defaultdict(set)
    conflicts = set()
    for group, updates in groups.items():
        if group[0] not in _REVISIONS and group[0] not in (
            "team-paths",
            "survivor-paths",
        ):
            continue
        if group[0] in occlusion.REVISIONS:
            reports = providers[group[0]].get("windows", ())
            k = group[1]
            if type(k) is int and 0 <= k < len(reports):
                record = reports[k]
                if group[0] == occlusion.PARTIAL:
                    try:
                        context = occlusion.opening_witnesses(
                            native, frames, record, updates
                        )
                    except (KeyError, IndexError, TypeError, ValueError):
                        context = None
                    if not context:
                        conflicts.add(group)
                    for oid in context or ():
                        templates[oid].add(group)
                bank = (
                    record.get("templates")
                    if group[0] == occlusion.PARTIAL
                    else record.get("ref_ids")
                )
                if isinstance(bank, dict):
                    for refs in bank.values():
                        for oid in refs:
                            templates[oid].add(group)
        for key, new in updates:
            windows[group].add(key)
            uid = key[1]
            for oid in new.get("support_ids", ()):
                used[oid].add((group, uid))
            for oid in new.get("rejected_observation_ids", ()):
                retired[group, uid].add(oid)
    for owners in used.values():
        # Context may be shared with an unchanged visible player. Never let
        # two concurrent reconstructions follow the same supporting center.
        if len({uid for _, uid in owners}) > 1:
            conflicts.update(g for g, _ in owners)
    if retired:
        retiring = defaultdict(set)
        for (group, _), ids in retired.items():
            for oid in ids:
                retiring[oid].add(group)
                if oid in used or oid in templates:
                    conflicts.add(group)
                    conflicts.update(other for other, _ in used.get(oid, ()))
                    conflicts.update(templates.get(oid, ()))
        for owners in retiring.values():
            if len(owners) > 1:
                conflicts.update(owners)
        for frame in frames:
            for p in frame["players"]:
                key = frame["video_ms"], p["player_uid"]
                for field in (
                    "support_ids",
                    "identity_support_ids",
                    "native_neighbor_ids",
                    "observation_ids",
                ):
                    for oid in p.get(field, ()):
                        for group in retiring.get(oid, ()):
                            if key in windows[group]:
                                continue
                            owner = kept_claims.get((group, oid))
                            if (
                                not owner
                                or key[1] != owner[1]
                                or (field == "observation_ids" and key != owner)
                            ):
                                conflicts.add(group)
    return conflicts, retired


def _support_index(native, groups):
    """Index the cited detections only. A reused detection ID is ambiguous."""
    from .alignment import valid_minimap_frame

    cited = {
        oid
        for (origin, _), updates in groups.items()
        if origin in _NATIVE_REVISIONS
        for _, player in updates
        for oid in player.get("support_ids", ())
    }
    found = {}
    if not cited or not native:
        return found
    for tick in native.get("observations", ()):
        for det in tick.get("detections", ()):
            oid = det.get("detection_id")
            if oid not in cited:
                continue
            if oid in found or tick.get("cut") or not valid_minimap_frame(tick):
                found[oid] = None
            else:
                found[oid] = (tick, det)
    return found


def _verified_revision(origin, updates, frames, slots, support, teams):
    """Recheck provenance and continuity before committing any changed cell."""
    from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED

    previous = None
    # Closed tracks interpolate across gaps of at most MAX_SAMPLE_GAP. The
    # other paths also cite neighbors from smoothing and the final blend.
    radius_ms = {
        "transient-marks": MAX_SAMPLE_GAP,
        "transient-opening": 375,
        "badge-paths": 500,
    }[origin]
    for (t, uid), player in updates:
        i, j = slots[t, uid]
        ids = player["support_ids"]
        if (
            uid not in teams
            or len(ids) != len(set(ids))
            or player.get("identity_candidates") != [uid]
        ):
            return False
        for oid in ids:
            ref = support.get(oid)
            if not ref:
                return False
            tick, det = ref
            color = det.get("visual_team_uid")
            if (
                tick.get("round_uid") != frames[i].get("round_uid")
                or not abs(tick["video_ms"] - t) <= radius_ms
                or color is not None
                and color != teams[uid]
                or uid in det.get("suppressed_uids", ())
            ):
                return False
        if previous is None and not player.get("break_before"):
            if i == 0:
                return False
            previous = frames[i - 1]["players"][j]
        if previous is not None:
            dt = t - frames[i - 1]["video_ms"]
            if (
                previous.get("player_uid") != uid
                or not previous.get("position")
                or not 0 < dt <= MAX_SAMPLE_GAP
                or math.dist(previous["position"], player["position"])
                > SPEED * dt + 1e-6
            ):
                return False
        previous = player
    if i + 1 >= len(frames):
        return False
    after = frames[i + 1]
    right = after["players"][j]
    dt = after["video_ms"] - t
    return (
        right.get("player_uid") == uid
        and right.get("life_segment_id") == player.get("life_segment_id")
        and right.get("life_state") == "alive"
        and (
            right.get("position") is not None
            # A closed excursion may end just before an unchanged interval
            # with no estimate. Never fill it or connect across that gap.
            or origin == "transient-marks"
            and right.get("break_before") is True
            and right.get("method")
            in ("expired_observer_prior", "unsupported_identity_prior")
        )
        and valid(after)
        and 0 < dt <= MAX_SAMPLE_GAP
        and (
            right.get("break_before")
            or math.dist(right["position"], player["position"]) <= SPEED * dt + 1e-6
        )
    )


def _complete_slot_window(provider, window, updates):
    """Never leave a prefix or suffix of a rejected mark connected to a new path."""
    windows = provider.get("windows", ())
    if type(window) is not int or not 0 <= window < len(windows):
        return False
    report = windows[window]
    first = updates[0][0]
    last = updates[-1][0]
    return (
        report.get("status") == "proposed"
        and (report.get("start_ms"), report.get("player_uid")) == first
        and (report.get("end_ms"), report.get("player_uid")) == last
    )


def _replaceable_prior(frames, slots, group, updates):
    for key, new in updates:
        if key not in slots:
            return False
        i, j = slots[key]
        if not valid(frames[i]) or not _allowed(frames[i]["players"][j], new, group[0]):
            return False
    return True


class Decisions:
    """Keep the V2 order. Alternative windows see the same finalized V2 states."""

    def __init__(self, routes, audit):
        self.routes = routes
        self.audit = audit

    def apply(self, stage, function, *args, **kwargs):
        result = function(*args, **kwargs)
        if self.audit:
            self.audit.snapshot(stage, self.routes)
        return result

    def alternatives(self, providers, *, native=None, source=None, surface=None):
        frames = self.routes["frames"]
        slots = {
            (frame["video_ms"], p["player_uid"]): (i, j)
            for i, frame in enumerate(frames)
            for j, p in enumerate(frame["players"])
        }
        groups = defaultdict(list)
        claims = Counter()
        reports = {}
        for name, report in providers.items():
            reports[name] = {
                k: v for k, v in report.items() if k not in ("proposals", "windows")
            }
            if self.audit:
                self.audit.emit(
                    "provider",
                    provider=name,
                    report=reports[name],
                    windows=report.get("windows", []),
                )
            for p in report["proposals"]:
                key = p["video_ms"], p["player_uid"]
                groups[name, p["window_id"]].append((key, p["replacement"]))
                claims[key] += 1
        kept_claims = {}
        unverifiable = set()
        for group, updates in groups.items():
            name, window = group
            if name != "short-excursions":
                continue
            from .trajectory_short_excursions import verified_carrier_claims

            windows = providers[name].get("windows", ())
            if type(window) is not int or not 0 <= window < len(windows):
                unverifiable.add(group)
                continue
            report = windows[window]
            if (
                report.get("evidence") == "stationary"
                and report.get("original_shared_ids") == []
            ):
                continue
            owners = verified_carrier_claims(native, self.routes, report, updates)
            if not owners:
                unverifiable.add(group)
                continue
            for oid, key in owners.items():
                if not claims[key]:
                    kept_claims[group, oid] = key
        conflicts, retired = _dependencies(
            frames, groups, kept_claims, providers, native=native
        )
        conflicts.update(unverifiable)
        corroborating = set()
        if "opening-priors" in providers and "moving-priors" in providers:
            from .trajectory_prior_agreement import corroborated_openings

            pairs = corroborated_openings(
                native, self.routes, surface, providers, groups, claims, conflicts
            )
            for moving, opening in pairs.items():
                if all(
                    _replaceable_prior(frames, slots, group, groups[group])
                    for group in (moving, opening)
                ):
                    corroborating.add(moving)
                    claims.subtract(key for key, _ in groups[moving])
        support = _support_index(native, groups)
        teams = {
            p["player_uid"]: p.get("team_uid") for p in self.routes.get("roster", ())
        }
        accepted = {}
        breaks = set()
        reasons = Counter()
        # Conflicting hypotheses are rejected as whole windows, independent of provider order.
        for (origin, window), updates in groups.items():
            reason = None
            balance = Counter()
            previous = None
            following_breaks = set()
            for key, new in updates:
                if key not in slots or claims[key] != 1:
                    reason = "missing_or_conflicting_slot"
                    break
                i, j = slots[key]
                old = frames[i]["players"][j]
                if not valid(frames[i]) or not _allowed(
                    old, new, origin, retired.get(((origin, window), key[1]), ())
                ):
                    reason = "protected"
                    break
                # Withdrawing a point also changes the next slot. Include that
                # side effect in the atomic review, even across roster reordering.
                if new.get("position") is None and i + 1 < len(frames):
                    after = slots.get((frames[i + 1]["video_ms"], key[1]))
                    if after is None:
                        reason = "missing_or_conflicting_slot"
                        break
                    player = frames[after[0]]["players"][after[1]]
                    if not player.get("break_before") and protected_player(player):
                        reason = "protected"
                        break
                    following_breaks.add(after)
                if origin == "badge-paths":
                    if (
                        (previous is None and not new.get("break_before"))
                        or previous is not None
                        and (
                            previous != (i - 1, j)
                            or bool(new.get("break_before"))
                            != bool(old.get("break_before"))
                            or old.get("break_before")
                            and old.get("boundary_reason")
                            != "unsupported_prior_reacquisition"
                        )
                    ):
                        reason = "unbracketed_badge"
                        break
                    previous = (i, j)
                if origin in ("transient-marks", "transient-opening"):
                    if (
                        previous is not None
                        and (previous != (i - 1, j) or new.get("break_before"))
                    ) or (
                        origin == "transient-opening"
                        and previous is None
                        and not new.get("break_before")
                    ):
                        reason = "unbracketed_mark"
                        break
                    previous = (i, j)
                if origin == "last-slot-portraits":
                    left, right = new["partial_portrait_pts"]
                    if (
                        not left < key[0] < right
                        or (left, key[1]) not in slots
                        or (right, key[1]) not in slots
                        or new["partial_portrait_pts"]
                        != updates[0][1]["partial_portrait_pts"]
                        or (
                            previous is not None
                            and (previous != (i - 1, j) or old.get("break_before"))
                        )
                    ):
                        reason = "unbracketed_last_slot"
                        break
                    previous = (i, j)
                if origin == "mirror-slots":
                    left, right = new["partial_portrait_pts"]
                    if (
                        not left < key[0] <= right
                        or (left, key[1]) not in slots
                        or (right, key[1]) not in slots
                        or new.get("break_before") is not (previous is None)
                        or (previous is not None and previous != (i - 1, j))
                        or len(set(new["support_ids"])) != 4
                        or (
                            key == updates[-1][0]
                            and i + 1 < len(frames)
                            and frames[i + 1]["players"][j].get("position") is not None
                            and not frames[i + 1]["players"][j].get("break_before")
                        )
                    ):
                        reason = "unbracketed_mirror"
                        break
                    previous = (i, j)
                if origin == "survivor-paths":
                    left, right = new["partial_portrait_pts"]
                    if (
                        not left <= key[0] <= right
                        or new.get("break_before") is not (previous is None)
                        or (previous is not None and previous != (i - 1, j))
                    ):
                        reason = "unbracketed_survivor"
                        break
                    previous = (i, j)
                if origin in _REVISIONS:
                    for did in new.get("rejected_observation_ids", ()):
                        balance[i, did] += 1
                for sign, state in ((-1, old), (1, new)):
                    for did in state.get("observation_ids", ()):
                        balance[i, did] += sign
            if (
                reason is None
                and (
                    origin in _SLOTS
                    or origin in _NATIVE_REVISIONS
                    or origin in occlusion.REVISIONS
                )
                and not _complete_slot_window(providers[origin], window, updates)
            ):
                reason = "incomplete_slot_window"
            if (
                reason is None
                and origin in _NATIVE_REVISIONS
                and not _verified_revision(
                    origin, updates, frames, slots, support, teams
                )
            ):
                reason = "invalid_native_support"
            if (
                reason is None
                and origin in occlusion.REVISIONS
                and not occlusion.verified(
                    origin,
                    providers[origin]["windows"][window],
                    updates,
                    self.routes,
                    slots,
                    native,
                    teams,
                    source=source,
                    surface=surface,
                )
            ):
                reason = "invalid_occlusion_support"
            if reason is None and any(balance.values()):
                reason = "unbalanced_observations"
            if reason is None and (origin, window) in conflicts:
                reason = "conflicting_evidence"
            if reason is None and (origin, window) in corroborating:
                reason = "corroborates_opening"
            if self.audit:
                self.audit.emit(
                    "decision",
                    provider=origin,
                    window=window,
                    decision=reason or "accepted",
                    size=len(updates),
                )
            reasons[reason or "accepted"] += 1
            if reason is None:
                accepted.update((slots[k], new) for k, new in updates)
                breaks.update(following_breaks)
                if origin in _REVISIONS or origin in ("team-paths", "survivor-paths"):
                    report = reports[origin]
                    report["applied_cells"] = report.get("applied_cells", 0) + len(
                        updates
                    )
                    count = sum(
                        len(p.get("rejected_observation_ids", ())) for _, p in updates
                    )
                    report["retired_observations"] = (
                        report.get("retired_observations", 0) + count
                    )
        for (i, j), player in accepted.items():
            frames[i]["players"][j] = dict(player)
            if player.get("position") is None:
                breaks.add((i, j))
        for i, j in breaks:
            frames[i]["players"][j]["break_before"] = True
        if self.audit:
            self.audit.snapshot("final_decision", self.routes)
        return dict(
            providers=reports,
            window_decisions=dict(reasons),
            applied_cells=len(accepted),
        )
