"""Optional observer-only alternatives for weak opening marks covered by another portrait.

Metadata filters run before decoding. Inputs are never mutated. A slot replacement
must cover the entire isolated run. A prior suffix starts at a new visual witness
and preserves both original measurements and all earlier dependencies.
"""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist

import numpy as np

from .trajectory_covered_visual import (
    aligned_bank,
    eligible,
    registered_crops,
    glyph,
    is_background,
    is_glyph,
    measure,
    refs12,
    soft,
    tail_track,
    witness_track,
)
from .trajectory_last_slot_portraits import _located_mirror
from .trajectory_prior_paths import _continuous
from .trajectory_slot_visual import (
    _patch,
    direct_refs,
    native_point,
    plot_point,
    rim,
)
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import carrier_conflict, observer_timeline, valid_point

ORIGIN = "covered-opening-portraits"
SLOT = "v2_last_team_slot"
PRIOR = "v2_last_or_next_location"
METHOD = "covered_opening_estimate"


def _member(frame, uid):
    return next(p for p in frame["players"] if p["player_uid"] == uid)


def _ranges(fs):
    if not fs:
        return
    start = fs[0]["video_ms"]
    for slot, member in enumerate(fs[0]["players"]):

        def segment(i):
            p = fs[i]["players"][slot]
            m = p.get("method")
            if m == SLOT:
                return SLOT, None
            ids = p.get("support_ids", ())
            if (
                m == PRIOR
                and len(ids) == 1
                and p.get("position_source") == "prior_only"
            ):
                return PRIOR, ids[0]
            return None, None

        limit = bisect_right(fs, start + 11000, key=lambda f: f["video_ms"])
        for (method, _), run in groupby(range(limit), key=segment):
            if method is None:
                continue
            idx = list(run)
            a, b = idx[0], idx[-1]
            t = fs[a]["video_ms"]
            duration = fs[b]["video_ms"] - t
            if t > start + 5000:
                continue
            if method == SLOT and 150 <= duration <= 2500:
                yield member["player_uid"], a, b, method
            if method == PRIOR and 1000 <= duration <= 5000 and b + 1 < len(fs):
                yield member["player_uid"], a, b, method


def _weak_detection(p, t, obs, team, reg, scale):
    uid = p["player_uid"]
    ids = p.get("observation_ids", ())
    ds = [d for d in obs.get(t, {}).get("detections", ()) if d["detection_id"] in ids]
    if len(ids) != 1 or len(ds) != 1 or not valid_point(p.get("position")):
        return None
    d = ds[0]
    if (
        d.get("visual_team_uid") != team
        or not d.get("center_px")
        or not valid_point(d.get("center_plot"))
        or dist(d["center_plot"], p["position"]) > 0.25
        or dist(
            plot_point([v * scale - 0.5 for v in d["center_px"]], reg, scale),
            p["position"],
        )
        > 0.25
        or uid in d.get("suppressed_uids", ())
        or "pov_uids" in d
        or any(
            d.get(k)
            for k in (
                "shared_uids",
                "native_arc_evidence",
                "named_pov_evidence",
                "casualty_evidence",
                "mirror_candidate",
            )
        )
    ):
        return None
    return d


def _protected(p):
    return (
        p.get("identity_status") != "ambiguous"
        or p.get("life_state") != "alive"
        or p.get("provenance", {}).get("human_confirmed")
        or any(
            p.get(k)
            for k in (
                "position_region",
                "rejected_observation_ids",
                "position_candidates",
                "boundary_reason",
                "verified_life_return",
                "identity_conflict",
                "verified_displacement",
            )
        )
    )


def _moving(fs, times, obs, states, team, a, b, reg, scale):
    weak = []
    for i in range(a, b + 1):
        p, t = states[i], times[i]
        if (
            _protected(p)
            or p.get("method") != SLOT
            or p.get("identity_support_ids")
            or not valid_point(p.get("position"))
            or p.get("position_source") not in ("tracked", "interpolated")
            or (i > a and p.get("break_before"))
        ):
            return None
        if not p.get("observation_ids"):
            continue
        d = _weak_detection(p, t, obs, team, reg, scale)
        scores = (d or {}).get("visual_identity_scores", {})
        if (
            not d
            or scores.get(p["player_uid"], 1) > 0.01
            or max(scores.values(), default=1) >= 0.10
        ):
            return None
        weak.append((t, d))
    if (
        len(weak) < 5
        or weak[0][0] != times[a]
        or weak[-1][0] != times[b]
        or any(right[0] - left[0] > 150 for left, right in pairwise(weak))
        or dist(weak[0][1]["center_px"], weak[-1][1]["center_px"]) * scale < 9
    ):
        return None
    old = {d["detection_id"] for _, d in weak}
    uid = states[a]["player_uid"]
    if any(
        old.intersection(p.get(k, ()))
        for i, f in enumerate(fs)
        for p in f["players"]
        if p["player_uid"] != uid or not a <= i <= b
        for k in ("observation_ids", "support_ids", "identity_support_ids")
    ):
        return None
    return weak


def _burst(times, obs, ticks, index, states, team, a, b, reg, scale):
    """An isolated two-frame burst must precede a genuine expiring prior."""
    if (
        a == 0
        or b + 1 >= len(states)
        or states[b + 1].get("method") != "expired_observer_prior"
    ):
        return None
    last = states[a - 1]
    ids = last.get("identity_support_ids", ())
    if (
        len(ids) != 2
        or len(set(ids)) != 2
        or states[a].get("support_ids") != last.get("observation_ids")
    ):
        return None
    if any(
        _protected(p)
        or p.get("method") != PRIOR
        or p.get("position_source") != "prior_only"
        or p.get("observation_ids")
        or p.get("identity_support_ids")
        or p.get("break_before")
        or not valid_point(p.get("position"))
        or p["position"] != last.get("position")
        or p.get("support_ids") != last.get("observation_ids")
        for p in states[a : b + 1]
    ):
        return None
    j = bisect_left(ticks, times[a - 1])
    if (
        j < 1
        or j >= len(ticks)
        or ticks[j] != times[a - 1]
        or ticks[j] - ticks[j - 1] > 150
    ):
        return None
    weak = []
    for t in ticks[j - 1 : j + 1]:
        p = states[index[t]]
        if (
            _protected(p)
            or p.get("method") != "v2_track_assignment"
            or p.get("position_source") != "tracked"
            or set(p.get("identity_support_ids", ())) != set(ids)
        ):
            return None
        d = _weak_detection(p, t, obs, team, reg, scale)
        if not d or d["detection_id"] not in ids:
            return None
        scores = d.get("visual_identity_scores", {})
        if (
            max(scores, key=scores.get, default=None) != p["player_uid"]
            or scores[p["player_uid"]] >= 0.85
        ):
            return None
        detections = obs[t]["detections"]
        if (
            len(detections) < 20
            or sum(
                max(v.get("visual_identity_scores", {}).values(), default=1) < 0.15
                for v in detections
            )
            < 8
        ):
            return None
        weak.append((t, d))
    if (
        min(max(d["visual_identity_scores"].values()) for _, d in weak) >= 0.15
        or len({d["detection_id"] for _, d in weak}) != 2
        or dist(weak[0][1]["center_px"], weak[1][1]["center_px"]) * scale > 9
    ):
        return None
    return weak


def candidates(raw, routes, source, surface, _timeline=None, *, kinds=(SLOT, PRIOR)):
    """Metadata-only candidate generation. No access to media or external labels."""
    if not eligible(raw, routes, source, surface):
        return
    reg = source["registration"]
    rect = reg["rect"]
    diameter = source["avatar_diameter_px"]
    scale = 18 / diameter
    timeline = _timeline
    agents = {p["player_uid"]: p["agent"].casefold() for p in raw["roster"]}
    for uid, a, b, kind in _ranges(routes["frames"]):
        if kind not in kinds or uid not in agents:
            continue
        if kind == SLOT and sum(x == agents[uid] for x in agents.values()) != 1:
            continue
        timeline = timeline or observer_timeline(raw, routes)
        fs, times, index, teams, obs, ticks, barriers = timeline
        states = [_member(f, uid) for f in fs]
        if kind == SLOT:
            weak = _moving(fs, times, obs, states, teams[uid], a, b, reg, scale)
            lo = bisect_left(times, times[a] - 750)
            hi = bisect_right(times, times[b] + 750) - 1
            if not weak or any(
                states[i].get("position") is not None
                for i in range(lo, hi + 1)
                if not a <= i <= b
            ):
                continue
        else:
            weak = _burst(
                times, obs, ticks, index, states, teams[uid], a, b, reg, scale
            )
            if not weak:
                continue
            lo = index[weak[0][0]]
            hi = b
        if not _continuous(raw, fs, states, times, lo, hi, barriers, obs, ticks):
            continue
        if any(
            s and s.get("player_uid") == uid and times[lo] <= s["video_ms"] <= times[hi]
            for s in raw.get("spike_carrier_samples", {}).values()
        ):
            continue
        stamps = ticks[bisect_left(ticks, times[lo]) : bisect_right(ticks, times[hi])]
        if any(
            list(obs[t].get("roi_px", ())) != list(rect)
            or obs[t].get("pov_nameplate", {}).get("player_uid") == uid
            for t in stamps
        ):
            continue
        refs = refs12(
            direct_refs(timeline, uid, rect, diameter, times[0], times[0] + 32000)
        )
        if len(refs) != 5 or uid not in refs:
            continue
        if any(times[lo] <= t <= times[hi] for t, _ in refs[uid]):
            continue
        yield dict(
            uid=uid,
            a=a,
            b=b,
            kind=kind,
            states=states,
            timeline=timeline,
            weak=weak,
            refs=refs,
            stamps=stamps,
            reg=reg,
            scale=scale,
            agents=agents,
        )


def _rows(candidate, images, bank):
    uid = candidate["uid"]
    scale = candidate["scale"]
    fs, _, index, teams, obs, _, _ = candidate["timeline"]
    out = []
    for t in candidate["stamps"]:
        frame = fs[index[t]]
        if candidate["kind"] == PRIOR and index[t] < candidate["a"]:
            continue
        for p in frame["players"]:
            peer = p["player_uid"]
            if (
                peer == uid
                or peer not in bank
                or p.get("method") != "v2_track_assignment"
                or p.get("life_state") != "alive"
                or p.get("identity_conflict")
                or p.get("verified_displacement")
                or len(p.get("observation_ids", ())) != 1
            ):
                continue
            d = next(
                (
                    d
                    for d in obs[t]["detections"]
                    if d["detection_id"] == p["observation_ids"][0]
                ),
                None,
            )
            if (
                d is None
                or not d.get("center_px")
                or d.get("detector_score", 0) < 0.8
                or d.get("visual_identity_scores", {}).get(peer, 0) < 0.9
                or d.get("visual_team_uid") != teams[peer]
                or d.get("shared_uids")
                or peer in d.get("suppressed_uids", ())
            ):
                continue
            result = measure(
                images[t][1], bank, peer, [v * scale - 0.5 for v in d["center_px"]]
            )
            if result and soft(result[uid]):
                out.append(
                    dict(
                        t=t,
                        uid=uid,
                        peer=peer,
                        did=d["detection_id"],
                        v=d["visual_identity_scores"][peer],
                        q=d["detector_score"],
                        **result[uid],
                    )
                )
    return out


def _line(track, t):
    fraction = (t - track["start"]) / (track["stop"] - track["start"])
    return [x + (y - x) * fraction for x, y in zip(track["from_xy"], track["to_xy"])]


def _clear(raw, candidate, track):
    fs, times, index, teams, obs, ticks, barriers = candidate["timeline"]
    uid = candidate["uid"]
    scale = candidate["scale"]
    reg = candidate["reg"]
    agents = candidate["agents"]
    u = track["peer"]
    peers = [_member(f, u) for f in fs]
    lo, hi = index[track["start"]], index[track["stop"]]
    if not _continuous(raw, fs, peers, times, lo, hi, barriers, obs, ticks):
        return False
    if candidate["kind"] == PRIOR:
        # A putative carrier overlap must be corroborated by the named HUD badge.
        marks = [
            s
            for s in raw.get("spike_carrier_samples", {}).values()
            if s
            and times[lo] <= s["video_ms"] <= times[hi]
            and s.get("method") == "named_hud_and_minimap_spike"
        ]
        if (
            len(marks) < 3
            or any(s.get("player_uid") != u for s in marks)
            or max(s["video_ms"] for s in marks) - min(s["video_ms"] for s in marks)
            < 400
        ):
            return False
    native = {
        d["detection_id"]: (t, d)
        for t in ticks[
            bisect_left(ticks, times[lo] - 200) : bisect_right(ticks, times[hi] + 200)
        ]
        for d in obs[t]["detections"]
    }
    for i in range(lo, hi + 1):
        p = peers[i]
        if (
            not valid_point(p.get("position"))
            or (i > lo and p.get("break_before"))
            or not _located_mirror(p, times[i], teams[u], native)
        ):
            return False
        near = native_point(_line(track, times[i]), reg, scale)
        if dist(near, native_point(p["position"], reg, scale)) > 9:
            return False
        if (
            candidate["a"] <= i <= candidate["b"]
            and dist(near, native_point(candidate["states"][i]["position"], reg, scale))
            < 36
        ):
            return False
        for q in fs[i]["players"]:
            other = q["player_uid"]
            if other in (uid, u) or q.get("life_state") == "dead":
                continue
            if not valid_point(q.get("position")) or dist(
                near, native_point(q["position"], reg, scale)
            ) < (21 if teams[other] != teams[uid] else 12):
                return False
            if agents[other] == agents[uid] and (
                q.get("life_state") != "alive"
                or q.get("identity_conflict")
                or not _located_mirror(q, times[i], teams[other], native)
            ):
                return False
    return True


def _evaluate(raw, c, images, record):
    uid = c["uid"]
    scale = c["scale"]
    kind = c["kind"]
    _, times, _, _, _, _, _ = c["timeline"]
    frames = set(c["stamps"]) | {t for rs in c["refs"].values() for t, _ in rs}
    if any(
        t not in images or not np.isfinite(images[t][0]) or abs(images[t][0] - t) > 1
        for t in frames
    ):
        record["status"] = "missing_or_wrong_pts"
        return None
    width, height = c["reg"]["rect"][2:]
    expected = (round(height * scale), round(width * scale), 3)
    if any(getattr(images[t][1], "shape", None) != expected for t in frames):
        record["status"] = "wrong_registered_crop"
        return None
    bank, support = aligned_bank(c["refs"], images, scale)
    if len(bank) != 5 or uid not in bank:
        record["status"] = "no_templates"
        return None
    sign = int(np.argmax(np.median([rim(p) for p in bank.values()], axis=0)))
    if any(
        rim(p)[sign] < 15 or rim(p)[sign] < 1.5 * rim(p)[1 - sign]
        for p in bank.values()
    ):
        record["status"] = "inconsistent_portrait_colours"
        return None
    for t, d in c["weak"]:
        xy = [v * scale - 0.5 for v in d["center_px"]]
        im = images[t][1]
        if (kind == SLOT and not is_glyph(glyph(im, xy))) or (
            kind == PRIOR and not is_background(_patch(im, xy), bank[uid])
        ):
            record["status"] = "counterevidence_missing"
            return None
    rows = _rows(c, images, bank)
    fit = witness_track if kind == SLOT else tail_track
    track = fit(rows, times[c["a"]], times[c["b"]], c["reg"], scale)
    if not track:
        record["status"] = "no_unique_covered_track"
        return None
    if not _clear(raw, c, track):
        record["status"] = "conflicting_track_or_boundary"
        return None
    record.update(
        track=track,
        ref_ids=support,
        marker_ids=[d["detection_id"] for _, d in c["weak"]],
    )
    return track


def _replacements(raw, c, surface, track, record, window):
    times = c["timeline"][1]
    index = c["timeline"][2]
    uid = c["uid"]
    a = c["a"] if c["kind"] == SLOT else index[track["start"]]
    b = c["b"]
    ids = list(
        dict.fromkeys([r["did"] for r in track["support"]] + record["ref_ids"][uid])
    )
    changes = []
    for i in range(a, b + 1):
        old = c["states"][i]
        xy = _line(track, times[i])
        if not valid_point(xy):
            return []
        error = surface.distance_at(xy)
        if error is None or not np.isfinite(error) or error > 0.75:
            return []
        p = dict(old)
        retire_measurements(old, p)
        p.update(
            position=xy,
            position_source="interpolated",
            identity_status="ambiguous",
            identity_candidates=[uid],
            method=METHOD,
            support_ids=list(ids),
            partial_portrait_pts=[track["start"], track["stop"]],
            uncertainty={
                "radius_percent": max(
                    4.5, old.get("uncertainty", {}).get("radius_percent", 0)
                )
            },
        )
        if i == a:
            p["break_before"] = True
        changes.append(
            dict(player_uid=uid, video_ms=times[i], replacement=p, window_id=window)
        )
    if carrier_conflict(raw, uid, changes):
        return []
    return changes


def propose_covered_paths(
    raw,
    routes,
    *,
    surface,
    source,
    media=None,
    read=None,
    _timeline=None,
    kinds=(SLOT, PRIOR),
):
    """Return isolated alternative windows and full replacement groups for central review."""
    out = dict(windows=[], proposals=[], considered=0, proposed=0)
    pending = list(candidates(raw, routes, source, surface, _timeline, kinds=kinds))
    if not pending:
        return out
    stamps = sorted(
        {t for c in pending for t in c["stamps"]}
        | {t for c in pending for refs in c["refs"].values() for t, d in refs}
    )
    images = registered_crops(source, media, stamps, pending[0]["scale"], read)
    for c in pending:
        times = c["timeline"][1]
        window = len(out["windows"])
        record = dict(
            player_uid=c["uid"],
            trigger=c["kind"],
            start_ms=times[c["a"]],
            end_ms=times[c["b"]],
            status="insufficient_evidence",
        )
        out["windows"].append(record)
        track = _evaluate(raw, c, images, record)
        if track is None:
            continue
        changed = _replacements(raw, c, surface, track, record, window)
        if not changed:
            record["status"] = "surface_or_carrier_conflict"
            continue
        record.update(
            status="proposed",
            start_ms=changed[0]["video_ms"],
            end_ms=changed[-1]["video_ms"],
        )
        out["proposals"].extend(changed)
    out.update(
        considered=len(pending),
        proposed=sum(w["status"] == "proposed" for w in out["windows"]),
    )
    return out
