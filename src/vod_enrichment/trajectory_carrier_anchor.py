"""Build complete holder estimates from strong unassigned boxes.

Marker pixels, HUD and weak boxes can veto a path but never supply a position.
"""

from bisect import bisect_left
from itertools import pairwise
from math import dist
from pathlib import Path

from .media_digest import media_sha256
from .trajectory_carrier_sites import (
    Rejected,
    candidates,
    need,
    references,
    native_pixel,
)
from .trajectory_carrier_pixels import capture, exact_images, _frames
from .trajectory_observer_index import _allowed, _is_native
from .trajectory_team_paths import valid_point
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED
from .trajectory_visual_trials import transform


def _evidence(s, f, j, read, expected):
    """Build ordinary direct anchors. Unique other boxes are reserved for validation."""
    u = j["uid"]
    side = j["side"]
    team = s.teams[u]
    d0 = s.raw["avatar_diameter_px"]
    reg = s.src["registration"]
    native = {}
    anchors = []
    # A low detector score alone cannot retire a real portrait or an old high vote.
    for old in j["retired"]:
        t, d = s.dets[old]
        a = read[t]["features"].get(old)
        need(
            a
            and a[0] <= 20
            and a[2] <= 20
            and max(a[1], a[3]) <= 3
            and a[-1] < 20
            and dist(expected[t], d["center_px"]) > 2 * d0
            and f.distance_at(d["center_plot"]) >= 1.5,
            "credible_old_portrait",
        )
    for t in j["times"]:
        row = s.obs[t]
        need(
            row["roi_px"] == reg["rect"] and not row.get("pov_nameplate"),
            "layout_or_observer",
        )
        ranks = []
        for d in row["detections"]:
            oid = d["detection_id"]
            need(
                s.dets.get(oid) == (t, d) and 0 <= d.get("detector_score", -1) <= 1,
                "unaligned_detection",
            )
            if d["detector_score"] < 0.25 and not j["uses"].get(oid):
                continue
            if d.get("visual_team_uid") not in (team, None) and not any(
                s.teams.get(v) == team for v in s.owners.get(oid, ())
            ):
                continue
            need(
                valid_point(d.get("center_plot"))
                and native_pixel(s, d.get("center_px"))
                and dist(transform(d["center_px"], reg), d["center_plot"]) < 0.01,
                "registration",
            )
            error = dist(d["center_px"], expected[t]) / d0
            if (
                d.get("detector_score", 0) >= 0.60
                and d.get("visual_identity_scores", {}).get(u, 0) >= 0.70
                and error > 0.75
            ):
                raise Rejected("credible_target_elsewhere")
            ranks.append((error, oid, d))
        ranks.sort(key=lambda q: q[0])
        need(len(ranks) >= 2, "insufficient_same_side_choices")
        err, oid, d = ranks[0]
        votes = d.get("visual_identity_scores", {})
        need(
            err <= 0.20
            and d.get("visual_team_uid") == team
            and not j["uses"].get(oid)
            and not s.owners.get(oid)
            and _is_native(d)
            and _allowed(s, u, oid)
            and not any(
                d.get(k)
                for k in (
                    "named_pov_evidence",
                    "shared_uids",
                    "native_portrait_evidence",
                    "suppressed_uids",
                )
            )
            and f.distance_at(d["center_plot"]) <= 0.75,
            "no_free_native_support",
        )
        need(
            u in votes
            and all(0 <= v <= 1 and (w == u or v < 0.75) for w, v in votes.items()),
            "rival_identity",
        )
        attr = read[t]["features"].get(oid)
        need(
            attr
            and attr[side] >= 15
            and attr[side + 1] >= 2
            and attr[side] >= 1.5 * attr[2 - side]
            and attr[-1] >= 20,
            "no_visible_arc",
        )
        if d["detector_score"] >= 0.73:
            need(
                ranks[1][0] - err >= 0.20 and attr[side] >= 22 and attr[side + 1] >= 3,
                "conflicted_direct",
            )
            anchors.append((t, oid, d["center_plot"]))
        native[t] = (oid, ranks)
    need(len(anchors) >= 0.80 * len(native) and len(anchors) >= 12, "too_few_direct")
    return native, anchors


def _bracket(points, t):
    n = bisect_left(points, t, key=lambda v: v[0])
    if n < len(points) and points[n][0] == t:
        return [points[n]]
    return points[max(0, n - 1) : n + 1]


def _interpolated(near, t):
    if len(near) == 1:
        return near[0][2]
    (a, _, p), (b, _, q) = near
    return [x + (y - x) * (t - a) / (b - a) for x, y in zip(p, q)]


def _geometry(s, f, j, ts, expected, native, anchors):
    reg = s.src["registration"]
    diam = s.raw["avatar_diameter_px"]
    ticklist = [(t, oid, None) for t, (oid, opts) in native.items()]
    pts = []
    trace = []
    radius = 1.0
    bridges = []
    for a, b in pairwise(anchors):
        gap = b[0] - a[0]
        need(dist(a[2], b[2]) <= SPEED * gap + 1e-6, "anchor_overspeed")
        if gap > MAX_SAMPLE_GAP:
            # Dedicated validation only, never a relaxed direct anchor or an unconstrained gap.
            ticks = [t for t in native if a[0] < t < b[0]]
            need(
                gap <= 2 * MAX_SAMPLE_GAP
                and len(ticks) >= 6
                and all(y - x <= 100 for x, y in pairwise([a[0], *ticks, b[0]])),
                "unsupported_long_gap",
            )
            bridges.append(
                dict(
                    start=a[0], stop=b[0], weak_witnesses=[native[t][0] for t in ticks]
                )
            )
    for t in ts:
        near = _bracket(anchors, t)
        xy = _interpolated(near, t)
        p = transform(xy, reg, inverse=True)
        dt = min(abs(t - a[0]) for a in near)
        need(
            (len(near) == 2 or dt <= 75)
            and valid_point(xy)
            and f.distance_at(xy) <= 0.75,
            "edge_or_surface",
        )
        need(dist(expected[t], p) <= 0.20 * diam, "item_vs_fit")
        need(
            all(
                q["player_uid"] == j["uid"]
                or not valid_point(q.get("position"))
                or dist(q["position"], xy) >= 1.4
                for q in s.tm[t]["players"]
            ),
            "peer_collision",
        )
        radius = max(radius, 1 + dt * SPEED)
        witness = []
        for a, oid, _ in _bracket(ticklist, t):
            need(abs(a - t) <= 75, "stale_box")
            opts = native[a][1]
            by_fit = sorted(
                (dist(p, q["center_px"]) / diam, name) for _, name, q in opts
            )
            need(
                by_fit[0][1] == oid and by_fit[1][0] - by_fit[0][0] >= 0.20,
                "nearer_teammate",
            )
            free = [
                name for error, name in by_fit if error <= 1 and not j["uses"].get(name)
            ]
            need(free == [oid], "multiple_residuals")
            error = dist(s.dets[oid][1]["center_px"], expected[t]) / diam
            need(error <= 0.20, "residual_vs_item")
            witness.append((a, oid, error, by_fit[1][0] - by_fit[0][0]))
        need(bool(witness), "no_native_witness")
        pts.append((t, xy, [a[1] for a in near]))
        trace.append((t, dist(expected[t], p) / diam, witness))
    return pts, trace, bridges, radius


def proposal(s, f, job, read):
    """For replay on the same frozen ObserverIndex and pixel bundle, never after a commit."""
    from .trajectory_branch_paths import _safe_to_replace, _revision

    need(any(job == j for j in candidates(s, f)), "expired_job")
    need(job["kind"] == "offmap" and job["retired"], "not_a_closed_mark")
    ts = s.times[s.index[job["start"]] : s.index[job["stop"]] + 1]
    need(all(_safe_to_replace(s.player(t, job["uid"])) for t in ts), "protected_player")
    expected, rejected = _frames(s, f, job, read, ts)
    boxes, anchors = _evidence(s, f, job, read, expected)
    pts, proof, long, radius = _geometry(s, f, job, ts, expected, boxes, anchors)
    plan = dict(
        uid=job["uid"],
        kind="verified_carrier_bracket",
        carrier_uid=job["uid"],
        start=ts[0],
        end=ts[-1],
        anchors=[anchors[0][1], anchors[-1][1]],
        radius=radius,
        calibration_ids=[v["ids"][0] for v in job["profile"]["calibration"]],
        points=pts,
        rejected_roots=job["retired"],
        exposure_ms=[anchors[0][0], anchors[-1][0]],
    )
    changes = _revision(s, plan)
    need(
        changes
        and set(changes) == {s.index[t] for t in ts}
        and all(
            changes[s.index[t]].get("break_before")
            == s.player(t, job["uid"]).get("break_before")
            for t in ts
        ),
        "incomplete_or_rejected",
    )
    return plan, dict(
        discarded_markers=rejected, bridges=long, trace=proof, direct=anchors
    )


def repairs(s, f, *, decoder=exact_images):
    """Produce proposals for the ordinary all-plan arbitration step without editing a slot."""
    plans = []
    reports = []
    jobs = candidates(s, f)
    if jobs and decoder is exact_images:
        media = s.src.get("media_path")
        if not media or not Path(media).is_file():
            return [], [dict(status="rejected", reason="missing_media")]
        if media_sha256(media) != s.src["media_sha256"]:
            raise ValueError("Carrier video does not match the archived detector input")
    for j in jobs:
        report = {k: j[k] for k in ("uid", "start", "stop")}
        try:
            rows = capture(s, j, decoder)
            p, e = proposal(s, f, j, rows)
        except Rejected as error:
            report.update(status="rejected", reason=str(error))
        except OSError:
            report.update(status="rejected", reason="unreadable_media")
        else:
            plans.append(p)
            report.update(
                status="proposed",
                n=len(p["points"]),
                direct=len(e["direct"]),
                bridges=e["bridges"],
                discarded_markers=e["discarded_markers"],
                calibration=[r["ids"] for r in references(j)],
            )
        reports.append(report)
    return plans, reports
