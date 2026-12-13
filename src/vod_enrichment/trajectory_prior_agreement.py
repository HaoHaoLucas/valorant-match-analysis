"""Resolve equal opening masks only when both paths follow the same visible group."""

from math import dist

from .trajectory_moving_priors import measured, propose_moving_priors
from .trajectory_observer_index import ObserverIndex
from .trajectory_prior_paths import propose_prior_paths
from .trajectory_team_paths import observer_timeline


def _matches(group, groups, providers, expected):
    name, window = group
    windows = providers[name].get("windows", ())
    return (
        type(window) is int
        and 0 <= window < min(len(windows), len(expected["windows"]))
        and windows[window] == expected["windows"][window]
        and groups[group]
        == [
            ((p["video_ms"], p["player_uid"]), p["replacement"])
            for p in expected["proposals"]
            if p["window_id"] == window
        ]
    )


def _witness(scene, peer, t, end, shared):
    for oid in shared:
        stamp, _ = scene.dets[oid]
        if stamp >= end or abs(stamp - t) > 250:
            continue
        det = measured(scene, peer, stamp, strong=True)
        if det and det["detection_id"] == oid:
            return True
    return False


def _agree(scene, first, second, opening, moving):
    end = first["end_ms"]
    uid = first["player_uid"]
    peer = second["companion"]
    if (
        second["end_ms"] != end
        or second["player_uid"] != uid
        or first.get("support") != "crowd"
        or not first["direct"].get(peer)
    ):
        return False
    width = scene.obs[end]["roi_px"][2]
    diameter = scene.raw["avatar_diameter_px"] * 100 / width
    # The endpoint is already shared by construction. Require a separately
    # measured teammate close to each PTS, even across a hole in the mask.
    for ((t, _), crowd), (_, follow) in zip(opening, moving, strict=True):
        if dist(crowd["position"], follow["position"]) > diameter:
            return False
        shared = set(crowd["support_ids"]).intersection(follow["support_ids"])
        if not _witness(scene, peer, t, end, shared):
            return False
    return True


def corroborated_openings(
    native, routes, surface, providers, groups, claims, conflicts
):
    """Return moving -> crowd window pairs. All other collisions keep the veto."""
    if native is None or surface is None:
        return {}
    eligible = {}
    for group, updates in groups.items():
        if group[0] not in ("opening-priors", "moving-priors") or group in conflicts:
            continue
        keys = tuple(key for key, _ in updates)
        if len(set(keys)) == len(keys) and all(claims[k] == 2 for k in keys):
            eligible[group[0], keys] = group
    pairs = [
        (opening, eligible["moving-priors", keys])
        for (origin, keys), opening in eligible.items()
        if origin == "opening-priors" and ("moving-priors", keys) in eligible
    ]
    if not pairs:
        return {}
    # Only replay the rare tie. Neither the submitted path nor its receipt
    # alone proves that the full, unmodified window passed both providers.
    timeline = observer_timeline(native, routes)
    first = propose_prior_paths(native, routes, surface=surface, _timeline=timeline)
    second = propose_moving_priors(native, routes, surface=surface, _timeline=timeline)
    scene = ObserverIndex(native, routes, timeline=timeline)
    return {
        moving: opening
        for opening, moving in pairs
        if _matches(opening, groups, providers, first["opening-priors"])
        and _matches(moving, groups, providers, second)
        and _agree(
            scene,
            first["opening-priors"]["windows"][opening[1]],
            second["windows"][moving[1]],
            groups[opening],
            groups[moving],
        )
    }
