"""Find complete stationary tracks contradicted by a named carrier badge."""

from collections import defaultdict
from math import dist, isfinite
from statistics import median

import numpy as np

from .trajectory_covered_visual import registered_square
from .trajectory_observer_index import _allowed, _root, _is_native
from .trajectory_team_paths import valid_point
from .trajectory_transient_marks import _side
from .trajectory_visual_trials import transform


class Rejected(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Rejected(reason)


def native_pixel(scene, xy):
    return (
        isinstance(xy, (list, tuple))
        and len(xy) == 2
        and all(
            isinstance(v, (int, float))
            and isfinite(v)
            and 0 <= v < scene.src["registration"]["rect"][2]
            for v in xy
        )
    )


def _valid(s, t, u, b):
    stamp = f"{s.tm[t]['round_uid']}:{t:.6f}"
    return (
        b
        and b.get("player_uid") == u
        and 0 < b.get("radius_percent", 0) <= 8
        and b.get("video_ms") == t
        and b.get("method") == "named_hud_and_minimap_spike"
        and 0.63 <= b.get("hud_badge_score", 0) <= 1
        and b.get("evidence_ids")
        == [f"{stamp}:hud-spike:{u}", f"{stamp}:minimap-spike"]
        and native_pixel(s, b.get("minimap_spike_crop_px"))
        and valid_point(b.get("center"))
        and dist(
            transform(b["minimap_spike_crop_px"], s.src["registration"]), b["center"]
        )
        < 0.01
    )


def _offset(s, d, b):
    return [
        (x - a) / s.raw["avatar_diameter_px"]
        for x, a in zip(d["center_px"], b["minimap_spike_crop_px"], strict=True)
    ]


def _profile(s, u):
    # Other carriers only. A mistaken target observation cannot become its own calibration.
    samples = []
    for t, b in sorted(s.spk.items()):
        v = b.get("player_uid")
        if (
            v == u
            or v not in s.teams
            or t not in s.obs
            or not _valid(s, t, v, b)
            or not s.continuous([t], v)
            or s.teams[v] != s.teams[u]
            or not _root(s, t, v)
        ):
            continue
        oid = s.player(t, v)["observation_ids"][0]
        d = s.dets[oid][1]
        if (
            d["detector_score"] >= 0.80
            and native_pixel(s, d.get("center_px"))
            and dist(transform(d["center_px"], s.src["registration"]), d["center_plot"])
            < 0.01
        ):
            samples.append(
                dict(t=t, delta=_offset(s, d, b), ids=[oid, *b["evidence_ids"]])
            )
    if len(samples) < 8 or samples[-1]["t"] - samples[0]["t"] < 1000:
        return None
    offset = [median(z["delta"][i] for z in samples) for i in (0, 1)]
    if (
        dist(offset, [0, 0]) < 0.25
        or dist(offset, [0, 0]) > 0.75
        or sum(dist(offset, z["delta"]) <= 0.20 for z in samples) < 0.9 * len(samples)
    ):
        return None
    return dict(offset=offset, calibration=samples)


def _retired(s, u, run, uses):
    pts = [s.player(t, u) for t in run]
    if any(dist(p["position"], pts[0]["position"]) > 1.0 for p in pts):
        return None
    roots = {oid for p in pts for oid in p.get("observation_ids", ())}
    refs = {
        oid
        for p in pts
        for k in ("identity_support_ids", "support_ids")
        for oid in p.get(k, ())
    }
    if not roots or not refs <= roots:
        return None
    for oid in roots:
        if oid not in s.dets or s.owners.get(oid) != [u] or uses[oid] != {u}:
            return None
        t, d = s.dets[oid]
        if (
            not run[0] <= t <= run[-1]
            or oid not in s.player(t, u).get("observation_ids", ())
            or d.get("detector_score", 1) >= 0.75
            or not _is_native(d)
            or not _allowed(s, u, oid)
            or dist(s.player(t, u)["position"], d["center_plot"]) > 0.01
            or any(
                d.get(k)
                for k in (
                    "named_pov_evidence",
                    "native_portrait_evidence",
                    "shared_uids",
                )
            )
        ):
            return None
    return sorted(roots)


def _islands(s, f, u):
    """A cut, bad view or conflicting state cannot justify a shorter stretch of the same island."""
    run = []
    for t in s.times:
        p = s.player(t, u)
        xy = p.get("position")
        ok = (
            valid_point(xy)
            and f.distance_at(xy) >= 1.5
            and p.get("method")
            in ("v2_track_assignment", "v2_last_or_next_location", "v2_bracket")
        )
        if run and not ok:
            yield run
            run = []
        if ok:
            run.append(t)
    if run:
        yield run


def candidates(s, f):
    """Auto-select entire stationary off-map runs. No decoding on ineligible rounds."""
    src = s.src or {}
    diameter = s.raw.get("avatar_diameter_px")
    rect = (src.get("registration") or {}).get("rect")
    if (
        f is None
        or not s.spk
        or src.get("map_id") != s.raw.get("map_uid")
        or src.get("minimap_team_uid") is not None
        or src.get("hud_card_profile", "standard") != "standard"
        or not src.get("media_sha256")
        or len(src.get("name_templates") or []) != len(s.teams)
        or not isinstance(diameter, (int, float))
        or not 12 <= diameter <= 24
        or not registered_square(src.get("registration"))
        or rect[2] < 4 * diameter
        or s.raw.get("minimap_team_uid") is not None
        or src.get("avatar_diameter_px") != diameter
        or s.raw.get("mode") != "video_only"
        or s.raw.get("provenance", {}).get("matched_replay_positions_used") is not False
        or src["media_sha256"] != s.raw["provenance"]["media_sha256"]
        or src.get("roster") != s.raw["roster"]
    ):
        return []
    active = {b.get("player_uid") for b in s.spk.values()} & s.teams.keys()
    active = {
        s.owners[oid][0]
        for oid, (_, d) in s.dets.items()
        if d.get("detector_score", 1) < 0.75
        and len(s.owners.get(oid, ())) == 1
        and s.owners[oid][0] in active
        and valid_point(d.get("center_plot"))
        and f.distance_at(d["center_plot"]) >= 1.5
    }
    if not active:
        return []
    uses = defaultdict(set)
    for frame in s.frames:
        for p in frame["players"]:
            for key in (
                "observation_ids",
                "identity_support_ids",
                "support_ids",
                "native_neighbor_ids",
            ):
                for oid in p.get(key, ()):
                    uses[oid].add(p["player_uid"])
    out = []
    for u in sorted(active):
        profile = None
        for run in _islands(s, f, u):
            a, b = run[0], run[-1]
            if (
                b - a < 400
                or sum(
                    a <= t <= b and v.get("player_uid") == u for t, v in s.spk.items()
                )
                < 3
            ):
                continue
            ticks = [t for t in run if t in s.obs]
            if (
                len(ticks) < 12
                or len({s.obs[t].get("segment_id") for t in ticks}) != 1
                or not s.continuous(run, u)
                or any(
                    s.raw["frames"][s.index[t]].get("cut")
                    or s.player(t, u).get("boundary_reason")
                    for t in run
                )
            ):
                continue
            # Never split an island to work around one protected state.
            xy = s.player(a, u)["position"]
            if any(
                valid_point(q) and dist(q, xy) <= 1
                for i in (s.index[a] - 1, s.index[b] + 1)
                if 0 <= i < len(s.times)
                for q in (s.player(s.times[i], u).get("position"),)
            ):
                continue
            retired = _retired(s, u, run, uses)
            side = _side(s.raw, s.teams, u, a, b)
            if not retired or side is None:
                continue
            profile = profile or _profile(s, u)
            if not profile or any(a <= v["t"] <= b for v in profile["calibration"]):
                continue
            out.append(
                dict(
                    kind="offmap",
                    uid=u,
                    start=a,
                    stop=b,
                    profile=profile,
                    retired=retired,
                    times=ticks,
                    side=2 * side,
                    uses=uses,
                )
            )
    return out


def references(job):
    pool = job["profile"]["calibration"]
    return [
        pool[i]
        for i in np.rint(np.linspace(0, len(pool) - 1, min(16, len(pool)))).astype(int)
    ]
