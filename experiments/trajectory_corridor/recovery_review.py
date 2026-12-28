"""Combine independent visual position hypotheses without changing a frozen V2 capture."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import orjson

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import valid_point

from . import (
    anchor_outlier,
    carrier_marker,
    carrier_path,
    companion_prior,
    coverage_contact,
    cross_round_guard,
    crowd_edge,
    crowd_pair,
    drift_prior,
    false_portrait,
    fast_contact,
    fifth_portrait,
    global_assignment,
    group_motion,
    long_interpolation,
    mid_match_marker,
    mirror_path_evidence,
    moving_opening,
    occluded_return,
    occlusion_evidence,
    opening_bootstrap,
    opening_contacts,
    opening_marker,
    opening_overlap,
    overlap_ownership,
    portal_return,
    portrait_bridge,
    portrait_prior,
    prior_reentry,
    relocation_destination,
    repeated_portrait,
    return_detections,
    split_interpolation,
    static_marker,
    surface_companion,
    surface_portrait,
    surface_stationary,
    sustained_overlap,
    triple_stack,
    vacated_site,
    weak_observation,
)
from .evidence_io import publish
from .track_arbitration import extend_tracks, reconcile_priors

PRE_CARRIER_RULES = (companion_prior, coverage_contact, portrait_bridge)
CORROBORATION_RULES = (
    opening_marker,
    mid_match_marker,
    group_motion,
    relocation_destination,
    return_detections,
)
FOLLOWUP_RULES = (*PRE_CARRIER_RULES, *CORROBORATION_RULES)
EXTENDED_RULES = (
    triple_stack,
    anchor_outlier,
    drift_prior,
    false_portrait,
    portrait_prior,
    vacated_site,
    fifth_portrait,
    moving_opening,
)
OVERLAP_RULES = (sustained_overlap, opening_overlap)
MOBILITY_RULES = (portal_return, fast_contact)
CONTACT_RULES = (static_marker, repeated_portrait, crowd_pair, crowd_edge)
SURFACE_RULES = (surface_companion, surface_portrait, surface_stationary)
ADDITIONAL_RULES = (
    opening_bootstrap,
    occluded_return,
    prior_reentry,
    split_interpolation,
)
RULES = (
    mirror_path_evidence,
    occlusion_evidence,
    overlap_ownership,
    long_interpolation,
    global_assignment,
    weak_observation,
    opening_contacts,
    *ADDITIONAL_RULES,
    *SURFACE_RULES,
    *CONTACT_RULES,
    *MOBILITY_RULES,
    *OVERLAP_RULES,
    *EXTENDED_RULES,
    *FOLLOWUP_RULES,
)


def rule_names():
    """Names used for leave-one-out replays. Carrier evidence is optional."""
    return tuple(rule.__name__.rsplit(".", 1)[-1] for rule in (*RULES, carrier_path))


def _selection(rules, omit):
    omitted = frozenset(omit)
    unknown = omitted.difference(rule_names())
    if unknown:
        raise ValueError(f"Unknown review rules: {sorted(unknown)}")
    return tuple(
        rule for rule in rules if rule.__name__.rsplit(".", 1)[-1] not in omitted
    )


def _check_capture(raw, route, source, uid):
    if raw.get("minimap_team_uid") is not None:
        raise ValueError("Recovery requires a full observer minimap")
    frames = route["frames"]
    roster = route["roster"]
    if (
        not frames
        or not roster
        or route["map_uid"] != raw["map_uid"]
        or source["map_id"] != route["map_uid"]
        or source["roster"] != roster
        or raw["roster"] != roster
        or raw["provenance"]["media_sha256"] != source["media_sha256"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or route["provenance"].get("matched_replay_positions_used")
        or raw["provenance"] != route["provenance"]["upstream"]
        or len(raw["frames"]) != len(frames)
    ):
        raise ValueError("Capture, route and recording configuration do not match")
    ids = {p["player_uid"] for p in roster}
    if len(ids) != len(roster):
        raise ValueError("Duplicate player")
    times = set()
    last = float("-inf")
    for f, original in zip(frames, raw["frames"]):
        t = _finite(f["video_ms"])
        if (
            t <= last
            or original["video_ms"] != t
            or f["round_uid"] != uid
            or original["round_uid"] != uid
            or valid_minimap_frame(f) != valid_minimap_frame(original)
            or len(f["players"]) != len(ids)
            or {p["player_uid"] for p in f["players"]} != ids
        ):
            raise ValueError("Inconsistent native frames")
        times.add(t)
        last = t
    last = float("-inf")
    for tick in raw["observations"]:
        t = _finite(tick["video_ms"])
        if t <= last or t not in times or tick["round_uid"] != uid:
            raise ValueError("Unmatched detector tick")
        last = t


def resolve(route, windows):
    """Preserve prior reviewed positions, abstaining on ties within either tier."""
    frames = {f["video_ms"]: f for f in route["frames"]}
    claims = defaultdict(dict)
    for i, w in enumerate(windows):
        uid = w["player_uid"]
        if not w["points"]:
            raise ValueError("Empty hypothesis")
        for point in w["points"]:
            t = _finite(point["video_ms"])
            f = frames.get(t)
            if not f or not valid_minimap_frame(f):
                raise ValueError("Not a live native frame")
            player = next((p for p in f["players"] if p["player_uid"] == uid), None)
            xy = point["position"]
            if (
                not player
                or player["life_state"] not in ("alive", "unknown")
                or not valid_point(xy)
                or any(isinstance(x, bool) for x in xy)
            ):
                raise ValueError("Invalid position hypothesis")
            slot = claims[uid, t]
            if i in slot:
                raise ValueError("Duplicate timestamp in hypothesis")
            slot[i] = tuple(xy)
    rejected = set()
    for slot in claims.values():
        if len(set(slot.values())) == 1:
            continue
        prior = {
            i
            for i in slot
            if windows[i].get("rule") in ("mirror_path_evidence", "occlusion_evidence")
        }
        if prior and len({slot[i] for i in prior}) == 1:
            rejected.update(slot.keys() - prior)
        else:
            rejected.update(slot)
    return dict(
        accepted=[w for i, w in enumerate(windows) if i not in rejected],
        conflicts=[w for i, w in enumerate(windows) if i in rejected],
    )


def review(
    raw, route, source, round_uid, *, carrier=None, guard_round_crossings=False,
    position_tracks=(), omit=(),
):
    """Reconsider dependent proposals and conflicts on every omission."""
    omitted = frozenset(omit)
    selected = _selection(RULES, omitted)
    _check_capture(raw, route, source, round_uid)
    windows, additions, surface, contact, mobility = [], [], [], [], []
    overlap, extended, dependent = [], [], []
    for rule in selected:
        if rule in FOLLOWUP_RULES:
            continue
        if rule in (fifth_portrait, moving_opening):
            dependent.append(rule)
            continue
        proposals = (
            rule.evaluate(raw, route, source, physical=True)
            if rule is mirror_path_evidence
            else rule.proposals(raw, route, source)
        )
        target = additions if rule in ADDITIONAL_RULES else windows
        if rule in SURFACE_RULES:
            target = surface
        elif rule in CONTACT_RULES:
            target = contact
        elif rule in MOBILITY_RULES:
            target = mobility
        elif rule in OVERLAP_RULES:
            target = overlap
        elif rule in EXTENDED_RULES:
            target = extended
        for proposal in proposals:
            target.append(dict(proposal, rule=rule.__name__.split(".")[-1]))
    previous = extend_review(route, resolve(route, windows), additions)
    previous = extend_review(route, previous, surface)
    previous = extend_review(route, previous, contact)
    previous = extend_review(route, previous, mobility)
    previous = extend_review(route, previous, overlap)
    for rule in dependent:
        for proposal in rule.proposals(raw, route, source, previous=previous):
            extended.append(dict(proposal, rule=rule.__name__.split(".")[-1]))
    previous = extend_review(route, previous, extended)
    # Reserve the established review, including optional named Spike positions,
    # before considering off-map artifacts or ambiguous group estimates.
    for rule in (*PRE_CARRIER_RULES, carrier_path, *CORROBORATION_RULES):
        if rule is carrier_path:
            if carrier is None or "carrier_path" in omitted:
                continue
            refinements = carrier_path.proposals(
                raw, route, source, previous=previous, carrier=carrier
            )
        elif rule in selected:
            refinements = [
                dict(proposal, rule=rule.__name__.split(".")[-1])
                for proposal in rule.proposals(raw, route, source, previous=previous)
            ]
        else:
            continue
        previous = extend_review(route, previous, refinements)
    if guard_round_crossings or position_tracks:
        previous["invalidated_positions"] = cross_round_guard.inspect_crossings(
            raw, route, previous=previous
        )
    if position_tracks:
        extended = extend_tracks(raw, route, previous, position_tracks)
        return reconcile_priors(raw, route, extended)
    return previous


def extend_review(route, previous, additions):
    """Reserve previously accepted slots before comparing new alternatives."""
    if not additions:
        return previous
    reserved = {
        (w["player_uid"], p["video_ms"])
        for w in previous["accepted"]
        for p in w["points"]
    }
    eligible, withheld = [], []
    for w in additions:
        if any((w["player_uid"], p["video_ms"]) in reserved for p in w["points"]):
            withheld.append(w)
        else:
            eligible.append(w)
    result = resolve(route, eligible)
    return dict(
        accepted=previous["accepted"] + result["accepted"],
        conflicts=previous["conflicts"] + withheld + result["conflicts"],
    )


def _from_review(path, expected, pins, receipt):
    """Reuse named Spike measurements only from a pinned review of this capture."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Carrier review digest mismatch")
    previous = orjson.loads(data)
    if (
        previous.get("capture") != pins
        or previous.get("round_uid") != receipt["round_uid"]
        or previous.get("config_sha256") != receipt["config_sha256"]
        or previous.get("media_sha256") != receipt["media_sha256"]
        or previous.get("matched_replay_positions_used")
        or not isinstance(previous.get("carrier_evidence"), dict)
    ):
        raise ValueError("Expected carrier evidence from the same V2 capture")
    evidence = previous["carrier_evidence"]
    return carrier_marker.CarrierEvidence(
        round_uid=evidence["round_uid"],
        media_sha256=evidence["media_sha256"],
        rect=tuple(evidence["rect"]),
        readings=tuple(tuple(row) for row in evidence["readings"]),
    )


def export(
    run,
    config,
    output,
    *,
    carrier_video=None,
    carrier_review=None,
    carrier_review_sha256=None,
    spatial_profile=None,
    stabilize_motion=False,
    visual_calibration=False,
    guard_round_crossings=False,
    position_tracks=None,
    omit=(),
):
    """Publish a separate review file. Only use complete, immutable V2 captures."""
    omit = frozenset(omit)
    _selection(RULES, omit)
    if (carrier_review is None) != (carrier_review_sha256 is None):
        raise ValueError("Carrier review and SHA-256 must be supplied together")
    if carrier_review is not None and carrier_video is not None:
        raise ValueError("Choose one source of carrier measurements")
    if stabilize_motion and spatial_profile is None:
        raise ValueError("Motion stabilization requires a spatial profile")
    if visual_calibration and not stabilize_motion:
        raise ValueError("Visual calibration requires motion stabilization")
    pins = {}

    def read(path):
        data = path.read_bytes()
        pins[path.name] = sha256(data).hexdigest()
        return orjson.loads(data)

    receipt = read(run / "receipt.json")
    route = read(run / "routes.json")
    raw = read(run / "raw.json")
    data = config.read_bytes()
    if (
        receipt["pipeline"] != "v2"
        or receipt["routes_sha256"] != pins["routes.json"]
        or receipt["config_sha256"] != sha256(data).hexdigest()
        or receipt["media_sha256"] != raw["provenance"]["media_sha256"]
    ):
        raise ValueError("Unverified V2 artifacts")
    source = orjson.loads(data)["sources"][route["map_uid"]]
    tracks = ()
    if position_tracks is not None:
        proposal_bytes = position_tracks.read_bytes()
        bundle = orjson.loads(proposal_bytes)
        if (
            bundle["round_uid"] != receipt["round_uid"]
            or bundle["capture"] != pins
            or bundle.get("matched_replay_positions_used") is not False
            or not isinstance(bundle["tracks"], list)
        ):
            raise ValueError("Position estimates must match the exact video-only capture")
        tracks = bundle["tracks"]
    carrier = None
    if carrier_video is not None and "carrier_path" not in omit:
        _check_capture(raw, route, source, receipt["round_uid"])
        carrier = carrier_marker.capture(carrier_video, raw, source)
    if carrier_review is not None and "carrier_path" not in omit:
        carrier = _from_review(carrier_review, carrier_review_sha256, pins, receipt)
    result = review(
        raw,
        route,
        source,
        receipt["round_uid"],
        carrier=carrier,
        guard_round_crossings=guard_round_crossings,
        position_tracks=tracks,
        omit=omit,
    )
    if omit:
        result["omitted_review_rules"] = sorted(omit)
    if position_tracks is not None:
        result["position_tracks_sha256"] = sha256(proposal_bytes).hexdigest()
    if carrier is not None:
        result["carrier_evidence"] = carrier
        if carrier_review is not None:
            result["carrier_review_sha256"] = carrier_review_sha256
    if spatial_profile is not None:
        profile = spatial_profile.read_bytes()
        if visual_calibration:
            from .visual_calibration import calibrate as refine_visual

            points = refine_visual(
                raw, route, source, orjson.loads(profile), previous=result
            )
        else:
            from .spatial_calibration import calibrate

            options = {"stabilize": True} if stabilize_motion else {}
            points = calibrate(
                raw, route, source, orjson.loads(profile), previous=result, **options
            )
        result["spatial_calibration"] = dict(
            profile_sha256=sha256(profile).hexdigest(),
            points=[
                dict(player_uid=uid, video_ms=t, position=xy)
                for (uid, t), xy in sorted(points.items())
            ],
        )
        if visual_calibration:
            result["spatial_calibration"]["method"] = "visual_stabilized_v1"
        elif stabilize_motion:
            result["spatial_calibration"]["method"] = "motion_stabilized_v1"
    record = dict(
        round_uid=receipt["round_uid"],
        capture=pins,
        config_sha256=receipt["config_sha256"],
        media_sha256=receipt["media_sha256"],
        position_estimates=True,
        **result,
    )
    digest = publish(output, orjson.dumps(record))
    return dict(
        sha256=digest,
        accepted=len(result["accepted"]),
        conflicts=len(result["conflicts"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--omit", action="append", choices=rule_names(), default=[],
        help="Omit one offline proposal module. Repeat for combined ablations.",
    )
    parser.add_argument(
        "--spatial-profile",
        type=Path,
        help="Frozen spatial calibration JSON from separate development series",
    )
    parser.add_argument(
        "--carrier-video",
        type=Path,
        help="Original 720p name-over-HP recording for independent Spike evidence",
    )
    parser.add_argument(
        "--carrier-review",
        type=Path,
        help="Reuse the Spike evidence in a pinned review of the same capture",
    )
    parser.add_argument("--carrier-review-sha256")
    parser.add_argument(
        "--stabilize-motion",
        action="store_true",
        help="Use temporal stabilization with --spatial-profile",
    )
    parser.add_argument(
        "--visual-calibration",
        action="store_true",
        help="Refine --stabilize-motion with visual weights from --spatial-profile",
    )
    parser.add_argument(
        "--position-tracks",
        type=Path,
        help="Video-only, independently splittable position estimates for this capture",
    )
    parser.add_argument(
        "--guard-round-crossings",
        action="store_true",
        help="Withhold interpolations that cross into the next round",
    )
    print(orjson.dumps(export(**vars(parser.parse_args()))).decode())
