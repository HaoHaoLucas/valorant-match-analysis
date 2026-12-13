"""Short, closed detours to a stationary symbol or the verified carrier's icon."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist
from statistics import median

from .alignment import valid_minimap_frame
from .trajectory_team_paths import (
    _blocked,
    _updates,
    carrier_conflict,
    nodes,
    observer_timeline,
    path_is_unique,
    solve,
    valid_point,
)
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED


def _runs(states, times):
    groups = []
    for i, p in enumerate(states):
        if (
            p.get("method") != "v2_track_assignment"
            or p.get("position_source") not in ("observed", "tracked")
            or not p.get("position")
            or len(p.get("observation_ids", ())) != 1
        ):
            continue
        if groups:
            j = groups[-1][-1]
            dt = times[i] - times[j]
            if (
                dt <= MAX_SAMPLE_GAP
                and dist(p["position"], states[j]["position"]) <= 1 + SPEED * dt
            ):
                groups[-1].append(i)
                continue
        groups.append([i])
    return groups


def _windows(states, times):
    groups = _runs(states, times)
    for left, middle, right in zip(groups, groups[1:], groups[2:]):
        a, first, last, b = left[-1], middle[0], middle[-1], right[0]
        if (
            min(len(left), len(middle), len(right)) < 8
            or times[a] - times[left[0]] < 650
            or times[right[-1]] - times[b] < 650
            or not 2000 <= times[b] - times[a] <= 9000
            or dist(states[a]["position"], states[b]["position"]) >= 10
            or not any(states[i]["identity_status"] == "assigned" for i in (a, b))
        ):
            continue

        def fast(i, j):
            length = dist(states[i]["position"], states[j]["position"])
            return length > 7 and length >= 0.012 * (times[j] - times[i])

        if fast(a, first) and fast(last, b):
            yield a, b


def _owners(frame):
    claims = {}
    for p in frame["players"]:
        for did in p.get("observation_ids", ()):
            claims.setdefault(did, []).append(p)
    return claims


def _protected(det):
    return any(
        k in det
        for k in (
            "named_pov_evidence",
            "pov_uids",
            "casualty_evidence",
            "native_portrait_evidence",
            "native_arc_evidence",
        )
    ) or bool(det.get("shared_uids"))


def _evidence(t, det, claims, uid):
    votes = det.get("visual_identity_scores", {})
    score = votes.get(uid, 0)
    ranked = sorted(votes, key=lambda u: (-votes[u], u))[:2]
    return dict(
        video_ms=t,
        detection_id=det["detection_id"],
        center=det["center_plot"],
        owners=sorted(p["player_uid"] for p in claims),
        owner_status={p["player_uid"]: p.get("identity_status") for p in claims},
        owner_sources={p["player_uid"]: p.get("position_source") for p in claims},
        identity_candidates=sorted(
            {u for p in claims for u in p.get("identity_candidates", ())}
        ),
        detector_score=det.get("detector_score", 0),
        target_score=score,
        visual_candidates=[(u, votes[u]) for u in ranked],
        margin=score - max((v for u, v in votes.items() if u != uid), default=0),
    )


def _carrier_at(state, t, uid, peer, detections, owners):
    """A badge must locate the retained player on this native frame."""
    if not valid_point(state.get("position")) or state.get("life_state") != "alive":
        return False
    grouped = (
        state.get("method") == "v2_visible_team_group"
        and state.get("position_source") == "interpolated"
    )
    if grouped and (
        set(state.get("identity_candidates", ())) != {uid, peer}
        or state.get("identity_status") != "ambiguous"
    ):
        return False
    if state.get("method") == "v2_bracket" or grouped:
        ids = state.get("support_ids", ())
        if (
            state.get("observation_ids")
            or len(ids) != 2
            or state.get("position_source") != "interpolated"
            or any(did not in detections for did in ids)
        ):
            return False
        stamps = [detections[did][0] for did in ids]
        if not (min(stamps) < t < max(stamps) and max(stamps) - min(stamps) <= 350):
            return False
    elif state.get("method") in ("v2_track_assignment", "v2_visible_team_group"):
        ids = state.get("observation_ids", ())
        if len(ids) != 1 or ids[0] not in detections or detections[ids[0]][0] != t:
            return False
    else:
        return False
    for did in ids:
        stamp, det = detections[did]
        if grouped and {p["player_uid"] for p in owners[stamp].get(did, ())} != {
            uid,
            peer,
        }:
            return False
        if (
            peer in det.get("suppressed_uids", ())
            or not valid_point(det.get("center_plot"))
            or dist(state["position"], det["center_plot"])
            > 0.5 + SPEED * abs(stamp - t)
            or not any(p["player_uid"] == peer for p in owners[stamp].get(did, ()))
        ):
            return False
    return True


def _reason(
    states, uid, a, b, times, detections, owners, teams, carrier, report, frames
):
    measured = []
    for i in range(a + 1, b):
        p = states[i]
        if p.get("method") not in ("v2_track_assignment", "v2_bracket") or not p.get(
            "position"
        ):
            return None
        if p.get("method") == "v2_bracket":
            if p.get("observation_ids"):
                return None
            continue
        if len(p.get("observation_ids", ())) != 1:
            return None
        did = p["observation_ids"][0]
        t = times[i]
        if did not in detections or detections[did][0] != t:
            return None
        det = detections[did][1]
        if (
            _protected(det)
            or det.get("visual_team_uid") != teams[uid]
            or dist(det["center_plot"], p["position"]) > 0.5
        ):
            return None
        row = _evidence(t, det, owners[t].get(did, ()), uid)
        if any(teams[u] != teams[uid] for u in row["owners"]) or any(
            p.get("life_state") != "alive"
            or p.get("identity_conflict")
            or p.get("verified_life_return")
            or p.get("verified_displacement")
            or p.get("position_region")
            or p.get("camera_gap_estimate")
            for p in owners[t].get(did, ())
        ):
            return None
        measured.append(row)
    if not measured:
        return None
    center = [median(r["center"][axis] for r in measured) for axis in (0, 1)]
    radius = max(dist(r["center"], center) for r in measured)
    scores = [r["detector_score"] for r in measured]
    report.update(
        center=center,
        radius=radius,
        median_detector=median(scores),
        measurements=measured,
    )
    peers = [set(r["owners"]) - {uid} for r in measured]
    if all(not group for group in peers):
        # A precise trajectory with strong center evidence may be a genuine stationary player.
        if (
            radius > 0.30
            or median(scores) > 0.70
            or max(scores) > 0.80
            or any(
                r["detector_score"] >= 0.7 and r["target_score"] >= 0.8
                for r in measured
            )
            or measured[-1]["video_ms"] - measured[0]["video_ms"] < 1200
        ):
            return None
        return "stationary"
    # Never retire exclusive strong evidence. The same co-owner must hold every disputed box.
    others = set.intersection(*peers)
    if len(others) != 1 or any(group != others for group in peers):
        return None
    (peer,) = others
    slot = next(
        i for i, p in enumerate(frames[a]["players"]) if p["player_uid"] == peer
    )
    for row in measured:
        did = row["detection_id"]
        claims = owners[row["video_ms"]][did]
        coowner = next(p for p in claims if p["player_uid"] == peer)
        if (
            len(claims) != 2
            or coowner.get("observation_ids") != [did]
            or not valid_point(coowner.get("position"))
            or dist(coowner["position"], row["center"]) > 0.5
            or peer in detections[did][1].get("suppressed_uids", ())
            or not (
                (
                    coowner.get("method") == "v2_track_assignment"
                    and coowner.get("position_source") in ("observed", "tracked")
                    and coowner.get("identity_status") == "assigned"
                )
                or (
                    coowner.get("method")
                    in ("v2_visible_team_group", "v2_track_assignment")
                    and coowner.get("position_source") == "group_shared"
                    and coowner.get("identity_status") == "ambiguous"
                    and set(coowner.get("identity_candidates", ())) == {uid, peer}
                )
            )
        ):
            return None
    witnesses = []
    seen = set()
    seen_times = set()
    conflicts = []
    for i in range(a + 1, b):
        t = times[i]
        sample = carrier.get(t)
        if not sample or not measured[0]["video_ms"] <= t <= measured[-1]["video_ms"]:
            continue
        if (
            sample.get("method") != "named_hud_and_minimap_spike"
            or sample.get("video_ms") != t
            or sample.get("player_uid") != peer
            or not sample.get("evidence_ids")
            or seen.intersection(sample["evidence_ids"])
            or sample.get("hud_badge_score", 0) < 0.63
            or not valid_point(sample.get("center"))
            or not 0 < sample.get("radius_percent", 0) <= 8
        ):
            return None
        seen.update(sample["evidence_ids"])
        seen_times.add(t)
        kept = frames[i]["players"][slot]
        if not _carrier_at(kept, t, uid, peer, detections, owners):
            return None
        error = max(dist(p["position"], sample["center"]) for p in (kept, states[i]))
        if error > 1.5 * sample["radius_percent"]:
            conflicts.append(t)
        if error <= sample["radius_percent"]:
            witnesses.append(
                dict(
                    video_ms=t,
                    evidence_ids=sample["evidence_ids"],
                    center=sample["center"],
                    radius=sample["radius_percent"],
                    hud_score=sample["hud_badge_score"],
                )
            )
    if (
        len(witnesses) < max(5, 0.85 * len(seen_times))
        or witnesses[-1]["video_ms"] - witnesses[0]["video_ms"] < 500
        or witnesses[0]["video_ms"] - measured[0]["video_ms"] > 250
        or measured[-1]["video_ms"] - witnesses[-1]["video_ms"] > 250
        or any(y["video_ms"] - x["video_ms"] > 350 for x, y in pairwise(witnesses))
        or (len(conflicts) >= 3 and conflicts[-1] - conflicts[0] >= 200)
    ):
        return None
    report.update(carrier_uid=peer, carrier_witnesses=witnesses)
    return "shared_carrier"


def _edges(a, b, states, times, detections, owners, uid, team):
    edges = []
    for i in (a, b):
        did = states[i]["observation_ids"][0]
        t = times[i]
        pair = detections.get(did)
        if not pair or pair[0] != t:
            return []
        det = pair[1]
        if (
            det.get("visual_team_uid") != team
            or not valid_point(det.get("center_plot"))
            or dist(det["center_plot"], states[i]["position"]) > 0.5
            or det.get("detector_score", 0) < 0.75
            or _protected(det)
            or uid in det.get("suppressed_uids", ())
        ):
            return []
        edges.append(_evidence(t, det, owners[t].get(did, ()), uid))
    if not any(
        row["owner_status"].get(uid) == "assigned"
        and row["target_score"] >= 0.7
        and row["margin"] >= 0.15
        and row["owners"] == [uid]
        for row in edges
    ):
        return []
    return edges


def _enough(rows, start, end):
    # Require independent target evidence on both sides, before allowing a shared middle.
    good = [
        r
        for r in rows
        if not r["owners"] and r["detector_score"] >= 0.75 and r["margin"] >= 0.15
    ]
    strong = [r["video_ms"] for r in good if r["target_score"] >= 0.8]
    moderate = [r["video_ms"] for r in good if r["target_score"] >= 0.55]
    return (
        len(set(strong)) >= 6
        and max(strong) - min(strong) >= 1000
        and min(strong) - start <= 900
        and end - max(strong) <= 900
        and sum(t - start <= 900 for t in set(moderate)) >= 2
        and sum(end - t <= 900 for t in set(moderate)) >= 2
    )


def propose_short_excursions(raw, routes, *, surface, _timeline=None):
    reports, proposals = [], []
    out = dict(windows=reports, proposals=proposals)
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return out
    frames, times, index, teams, obs, ticks, barriers = _timeline or observer_timeline(
        raw, routes
    )
    carrier = {
        float(t): v for t, v in raw.get("spike_carrier_samples", {}).items() if v
    }
    if len(carrier) != sum(
        bool(v) for v in raw.get("spike_carrier_samples", {}).values()
    ):
        return out
    slots = {p["player_uid"]: j for j, p in enumerate(frames[0]["players"])}
    pending = []
    for slot, member in enumerate(frames[0]["players"]):
        uid = member["player_uid"]
        states = [f["players"][slot] for f in frames]
        for a, b in _windows(states, times):
            start, end = times[a], times[b]
            rec = dict(player_uid=uid, start_ms=start, end_ms=end, status="boundary")
            key = len(reports)
            reports.append(rec)
            span = ticks[bisect_left(ticks, start) : bisect_right(ticks, end)]
            if (
                len(span) < 8
                or span[0] != start
                or span[-1] != end
                or _blocked(raw, frames, states, times, a, b)
                or any(u == uid and start < t <= end for u, t in barriers)
                or any(
                    obs[t].get("cut") or not valid_minimap_frame(obs[t]) for t in span
                )
            ):
                continue
            owners = {t: _owners(frames[index[t]]) for t in span}
            detections = {
                d["detection_id"]: (t, d) for t in span for d in obs[t]["detections"]
            }
            if len(detections) != sum(len(obs[t]["detections"]) for t in span):
                raise ValueError("Duplicate detection id")
            edges = _edges(a, b, states, times, detections, owners, uid, teams[uid])
            if not edges:
                rec["status"] = "unverified_edges"
                continue
            rec["edges"] = edges
            rec["status"] = "protected_measurements"
            reason = _reason(
                states,
                uid,
                a,
                b,
                times,
                detections,
                owners,
                teams,
                carrier,
                rec,
                frames,
            )
            if reason is None:
                continue
            rec["evidence"] = reason
            rec["original_shared_ids"] = [
                r["detection_id"] for r in rec["measurements"] if len(r["owners"]) > 1
            ]

            def edge(i):
                return times[i], [
                    (states[i]["position"], states[i]["observation_ids"][0], uid, True)
                ]

            layers = [edge(a)]
            evidence = {}
            disputed = {row["detection_id"] for row in rec["measurements"]}
            for t in span[1:-1]:
                options = []
                for xy, did, _, close in nodes(
                    obs[t], frames[index[t]], teams[uid], teams, uid
                ):
                    det = detections[did][1]
                    claims = owners[t].get(did, [])
                    if (
                        did in disputed
                        or _protected(det)
                        or det.get("visual_team_uid") != teams[uid]
                        or dist(xy, rec["center"]) < 3
                        or surface.distance_at(xy) > 1.5
                        or any(
                            p.get("position_source") != "group_shared"
                            or p["player_uid"] == uid
                            or teams[p["player_uid"]] != teams[uid]
                            or p.get("identity_conflict")
                            or p["life_state"] != "alive"
                            or p.get("verified_displacement")
                            or p.get("verified_life_return")
                            for p in claims
                        )
                    ):
                        continue
                    row = _evidence(t, det, claims, uid)
                    evidence[did] = row
                    options.append(
                        (xy, did, row["owners"][0] if row["owners"] else None, close)
                    )
                layers.append((t, options))
            layers.append(edge(b))
            rec["status"] = "insufficient_unclaimed_evidence"
            if not _enough(evidence.values(), start, end):
                continue
            path = solve(layers)
            if len(path) < 0.95 * len(layers) or len(path) < 3:
                rec["status"] = "disconnected"
                continue
            chosen = [evidence[did] for t, xy, did, who, close in path[1:-1]]
            rec.update(
                ticks=len(layers),
                hits=len(path),
                unclaimed=sum(not row["owners"] for row in chosen),
                alternative_shared_ids=[
                    r["detection_id"] for r in chosen if r["owners"]
                ],
            )
            # Extra check before/after the first/last occlusion on the actual connected path.
            first_shared = next(
                (i for i, r in enumerate(chosen) if r["owners"]), len(chosen)
            )
            last_shared = next(
                (i for i in range(len(chosen) - 1, -1, -1) if chosen[i]["owners"]), -1
            )
            open_evidence = [
                r for r in chosen[:first_shared] if r["video_ms"] - start <= 900
            ]
            end_evidence = [
                r for r in chosen[last_shared + 1 :] if end - r["video_ms"] <= 900
            ]

            def edge_witness(rows):
                return [
                    r["detection_id"]
                    for r in rows
                    if r["detector_score"] >= 0.75
                    and r["target_score"] >= 0.55
                    and r["margin"] >= 0.15
                ]

            rec.update(
                opening_ids=edge_witness(open_evidence),
                closing_ids=edge_witness(end_evidence),
            )
            if not all(
                len(ids) >= 2
                and any(evidence[did]["target_score"] >= 0.80 for did in ids)
                for ids in (rec["opening_ids"], rec["closing_ids"])
            ):
                rec["status"] = "weak_unclaimed_edge"
                continue
            # Strong endpoint votes do not license switching to a sustained
            # unowned portrait of another teammate across the middle.
            rec["unclaimed_target_votes"] = sum(
                not r["owners"]
                and r["detector_score"] >= 0.75
                and r["target_score"] >= 0.55
                and r["margin"] >= 0.15
                for r in chosen
            )
            if (
                not _enough(chosen, start, end)
                or 2 * rec["unclaimed_target_votes"] < rec["unclaimed"]
                or rec["unclaimed"] < 0.45 * len(chosen)
                or median(row["detector_score"] for row in chosen) < 0.80
            ):
                continue
            width = obs[start].get("roi_px", [0, 0, 0])[2]
            diameter = raw.get("avatar_diameter_px", 0) * 100 / width if width else 0
            if not 0 < diameter <= 8 or not path_is_unique(
                layers, path, diameter, uid, obs, teams, span[1:-1], rec
            ):
                continue
            involved = {
                u for r in rec["measurements"] + chosen + edges for u in r["owners"]
            } - {uid}
            if any(
                teams[u] != teams[uid]
                or _blocked(
                    raw, frames, [f["players"][slots[u]] for f in frames], times, a, b
                )
                or any(v == u and start < t <= end for v, t in barriers)
                for u in involved
            ):
                rec["status"] = "peer_boundary"
                continue
            updates = _updates(states, times, index, path, a, b, key, surface)
            if not updates:
                rec["status"] = "off_map"
                continue
            if carrier_conflict(raw, uid, updates):
                rec["status"] = "carrier_conflict"
                continue
            for update in updates:
                p = update["replacement"]
                prior = states[index[update["video_ms"]]]
                retire_measurements(prior, p)
                new_owners = {
                    u
                    for did in p["support_ids"]
                    for u in evidence.get(did, {}).get("owners", ())
                }
                for did in p["support_ids"]:
                    row = evidence.get(did, {})
                    new_owners.update(
                        u
                        for u in row.get("identity_candidates", ())
                        if teams.get(u) == teams[uid]
                    )
                    new_owners.update(
                        u
                        for u, score in row.get("visual_candidates", ())
                        if score >= 0.55 and teams.get(u) == teams[uid]
                    )
                p.update(
                    position_source="interpolated",
                    method="short_excursion_bracket",
                    identity_candidates=sorted({uid} | new_owners),
                )
            rec.update(status="proposed", alternative=chosen)
            pending.append((rec, updates))
    for rec, updates in pending:
        if any(
            other is not rec
            and teams[other["player_uid"]] == teams[rec["player_uid"]]
            and max(other["start_ms"], rec["start_ms"])
            < min(other["end_ms"], rec["end_ms"])
            for other, _ in pending
        ):
            rec["status"] = "competing_window"
        else:
            proposals.extend(updates)
    out.update(
        considered=len(reports),
        proposed=sum(rec["status"] == "proposed" for rec in reports),
    )
    return out


def verified_carrier_claims(raw, routes, report, updates):
    """Rebuild the only exception to cross-player retirement from native evidence.

    A rejected claim on a common centre can leave its original carrier in place.
    Unrelated peers and mismatched detection timestamps never inherit that right.
    """
    if (
        not raw
        or report.get("status") != "proposed"
        or report.get("evidence") != "shared_carrier"
    ):
        return {}
    frames, times, index, teams, obs, ticks, barriers = observer_timeline(raw, routes)
    uid = report.get("player_uid")
    a = index.get(report.get("start_ms"))
    b = index.get(report.get("end_ms"))
    if (
        uid not in teams
        or a is None
        or b is None
        or a >= b
        or [k for k, _ in updates] != [(times[i], uid) for i in range(a + 1, b)]
    ):
        return {}
    slot = next(j for j, p in enumerate(frames[0]["players"]) if p["player_uid"] == uid)
    states = [f["players"][slot] for f in frames]
    span = ticks[bisect_left(ticks, times[a]) : bisect_right(ticks, times[b])]
    peer = report.get("carrier_uid")
    if (
        not peer
        or peer == uid
        or teams.get(peer) != teams[uid]
        or len(span) < 8
        or span[0] != times[a]
        or span[-1] != times[b]
        or any(obs[t].get("cut") or not valid_minimap_frame(obs[t]) for t in span)
        or any(
            f.get("cut") for i in range(a, b + 1) for f in (frames[i], raw["frames"][i])
        )
        or any(u in (peer, uid) and times[a] < t <= times[b] for u, t in barriers)
    ):
        return {}
    peer_slot = next(
        j for j, p in enumerate(frames[0]["players"]) if p["player_uid"] == peer
    )
    if any(
        _blocked(raw, frames, rows, times, a, b)
        for rows in (states, [f["players"][peer_slot] for f in frames])
    ):
        return {}
    owners = {t: _owners(frames[index[t]]) for t in span}
    detections = {d["detection_id"]: (t, d) for t in span for d in obs[t]["detections"]}
    badges = [v for v in raw.get("spike_carrier_samples", {}).values() if v]
    carrier = {
        float(t): v for t, v in raw.get("spike_carrier_samples", {}).items() if v
    }
    if len(carrier) != len(badges) or len(detections) != sum(
        len(obs[t]["detections"]) for t in span
    ):
        return {}
    verified = {}
    if (
        _reason(
            states,
            uid,
            a,
            b,
            times,
            detections,
            owners,
            teams,
            carrier,
            verified,
            frames,
        )
        != "shared_carrier"
    ):
        return {}
    if any(
        report.get(k) != verified[k]
        for k in ("carrier_uid", "measurements", "carrier_witnesses")
    ):
        return {}
    claims = {
        r["detection_id"]: (r["video_ms"], verified["carrier_uid"])
        for r in verified["measurements"]
    }
    if list(claims) != report.get("original_shared_ids"):
        return {}
    return claims
