"""Reconstruct a hidden teammate only when the original excursion has independent counterevidence."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from math import dist
from .trajectory_observer_index import _root, _score, _allowed, _continuous, _is_native
from .trajectory_team_paths import valid_point, solve


def _carrier_roots(scene, uid, roots, diameter):
    """Count distinct independent readings, not all boxes within their time radius."""
    badges = defaultdict(set)
    samples = defaultdict(dict)
    seen = set()
    for x, sp in sorted(scene.spk.items()):
        owner = sp.get("player_uid")
        ids = sp.get("evidence_ids", ())
        if (
            owner == uid
            or scene.teams.get(owner) != scene.teams[uid]
            or sp.get("video_ms") != x
            or x not in scene.index
            or sp.get("method") != "named_hud_and_minimap_spike"
            or sp.get("hud_badge_score", 0) < 0.63
            or not valid_point(sp.get("center"))
            or not 0 < sp.get("radius_percent", 0) <= 1.25 * diameter
            or len(set(ids)) < 2
            or len(ids) != len(set(ids))
            or seen.intersection(ids)
        ):
            continue
        current = scene.player(x, owner)
        if current.get("life_state") != "alive" or current.get("identity_conflict"):
            continue
        hits = []
        for t, oid in roots:
            if (
                abs(t - x) > 150
                or dist(sp["center"], scene.dets[oid][1]["center_plot"])
                > sp["radius_percent"]
            ):
                continue
            left, right = sorted((scene.index[x], scene.index[t]))
            if _continuous(scene, scene.times[left : right + 1], owner):
                hits.append(oid)
        if hits:
            seen.update(ids)
            badges[owner].update(hits)
            samples[owner][x] = ids
    strong = [
        u for u, ts in samples.items() if len(ts) >= 4 and max(ts) - min(ts) >= 250
    ]
    if len(strong) != 1:
        return None, set(), []
    carrier = strong[0]
    return (
        carrier,
        badges[carrier],
        [v for ids in samples[carrier].values() for v in ids],
    )


def _peer_path(scene, uid, peer, ticks, native_times, roots):
    """Connect the target's flanks via verified peer observations only."""
    dependent = [
        i
        for i, t in enumerate(native_times)
        if any(
            roots.intersection(scene.player(t, uid).get(field, ()))
            for field in ("observation_ids", "support_ids")
        )
    ]
    if (
        not dependent
        or dependent[0] == 0
        or dependent[-1] == len(native_times) - 1
        or len(dependent) != dependent[-1] - dependent[0] + 1
    ):
        return []
    start, end = native_times[dependent[0] - 1], native_times[dependent[-1] + 1]
    if (
        scene.player(start, uid).get("method") == "unsupported_identity_prior"
        and scene.player(start, uid).get("position") is None
        and scene.player(native_times[dependent[0]], uid).get("break_before")
    ):
        start = native_times[0]
    ticks = [t for t in ticks if start <= t <= end]
    if not ticks or ticks[0] != start or ticks[-1] != end:
        return []
    # Join the very last untouched measurement, which can be a weak but
    # physically close track between the strong flank and the excursion.
    for t in (start, end):
        old = scene.player(t, uid)
        ids = old.get("observation_ids", ())
        if len(ids) != 1 or not _allowed(scene, uid, ids[0]):
            return []
        pts, d = scene.dets[ids[0]]
        if (
            pts != t
            or not _is_native(d)
            or not valid_point(old.get("position"))
            or old.get("position_source") not in ("observed", "tracked")
            or dist(old["position"], d["center_plot"]) > 0.01
        ):
            return []
    layers = []
    for t in ticks:
        who = uid if t in (start, end) else peer
        options = []
        if who == uid or _root(scene, t, who, peer=True):
            p = scene.player(t, who)
            oid = p["observation_ids"][0]
            if _allowed(scene, uid, oid):
                options.append((p["position"], oid, who, True))
        layers.append((t, options))
    # Identity anchors are sparser than detector ticks. Mid-gap motion still
    # obeys the V2 speed bound and must have two independently visible peers.
    path = solve(layers, max_gap=1000)
    if len(path) < 0.70 * len(layers):
        return []
    points = []
    j = 1
    for i in dependent:
        t = native_times[i]
        while t > path[j][0]:
            j += 1
        a, x, aid = path[j - 1][:3]
        b, y, bid = path[j][:3]
        xy = [v + (w - v) * (t - a) / (b - a) for v, w in zip(x, y)]
        points.append([t, xy, [bid] if t == b else [aid, bid]])
    return points


def group_repairs(scene):
    radius = (
        scene.raw["avatar_diameter_px"] * 100 / scene.src["registration"]["rect"][2]
    )
    accepted = []
    stats = Counter()
    for uid in scene.slots:
        good = [t for t in scene.ot if _root(scene, t, uid)]
        for i, (left, right) in enumerate(pairwise(good)):
            if not 2200 <= right - left <= 16000:
                continue
            stats["candidate_gaps"] += 1
            if (
                i < 2
                or i + 3 >= len(good)
                or left - good[i - 2] > 600
                or good[i + 3] - right > 600
            ):
                stats["thin_flank"] += 1
                continue
            ticks = scene.ot[
                bisect_left(scene.ot, left) : bisect_right(scene.ot, right)
            ]
            native_times = scene.times[scene.index[left] : scene.index[right] + 1]
            flank_times = scene.times[
                scene.index[good[i - 2]] : scene.index[good[i + 3]] + 1
            ]
            if (
                not _continuous(scene, flank_times, uid, allow_tracker_break=True)
                or len(
                    {
                        scene.obs[t].get("segment_id")
                        for t in flank_times
                        if t in scene.obs
                    }
                )
                != 1
            ):
                stats["boundary"] += 1
                continue

            def pos(t, x=uid):
                return scene.player(t, x).get("position")

            peers = [
                peer_uid
                for peer_uid in scene.slots
                if peer_uid != uid and scene.teams[peer_uid] == scene.teams[uid]
            ]
            witness = []
            for peer_uid in peers:
                if not all(
                    pos(t, peer_uid) and dist(pos(t), pos(t, peer_uid)) <= radius
                    for t in (left, right)
                ):
                    continue
                if not _continuous(scene, native_times, peer_uid) or not all(
                    pos(t, peer_uid) for t in native_times
                ):
                    continue
                observed = [t for t in ticks if _root(scene, t, peer_uid, peer=True)]
                if (
                    len(observed) < 0.75 * len(ticks)
                    or max(t - s for s, t in pairwise([left, *observed, right])) > 1000
                    or any(
                        dist(pos(t, peer_uid), pos(s, peer_uid)) > radius
                        for t, s in pairwise(ticks)
                    )
                ):
                    continue
                # A second team member must stay close, with direct measurements too.
                for companion in peers:
                    if companion == peer_uid or not _continuous(
                        scene, native_times, companion
                    ):
                        continue
                    near = [
                        t
                        for t in ticks
                        if pos(t, companion)
                        and dist(pos(t, peer_uid), pos(t, companion)) <= 1.3 * radius
                    ]
                    if len(near) >= 0.90 * len(ticks) and sum(
                        _root(scene, t, companion, peer=True) for t in near
                    ) >= 0.22 * len(ticks):
                        witness.append((len(observed), len(near), peer_uid, companion))
            if not witness:
                stats["no_persistent_pair"] += 1
                continue
            _, _, peer_uid, companion = max(witness)
            far = [
                t
                for t in ticks[1:-1]
                if pos(t) and dist(pos(t), pos(t, peer_uid)) > 3.5 * radius
            ]
            if len(far) < max(10, len(ticks) * 0.30):
                stats["no_excursion"] += 1
                continue
            roots = [
                (t, did)
                for t in far
                for did in scene.player(t, uid).get("observation_ids", [])
            ]
            if not roots or any(did not in scene.dets for _, did in roots):
                stats["unindexed"] += 1
                continue
            root_ids = {did for _, did in roots}
            # A duplicate group root may look just like the hidden target. Verify the carrier.
            carrier, carrier_ids, badge_evidence = _carrier_roots(
                scene, uid, roots, radius
            )
            weak_roots = [
                did
                for t, did in roots
                if scene.player(t, uid)["position_source"] != "group_shared"
            ]
            if not weak_roots:
                stats["only_shared"] += 1
                continue
            strong_alt = []
            veto = False
            for t in ticks[1:-1]:
                for det in scene.obs[t]["detections"]:
                    oid = det["detection_id"]
                    if (
                        det.get("visual_team_uid") != scene.teams[uid]
                        or det.get("detector_score", 0) < 0.55
                        or _score(det, uid) < 0.8
                    ):
                        continue
                    if dist(det["center_plot"], pos(t, peer_uid)) <= 1.5 * radius:
                        continue
                    if oid in carrier_ids and carrier in scene.owners[oid]:
                        continue
                    if oid in root_ids:
                        veto = True
                    strong_alt.append((t, det["center_plot"]))
            # Repeated independent target evidence off the proposed group is a veto.
            for t, pt in strong_alt:
                if (
                    len(
                        {
                            s
                            for s, p in strong_alt
                            if abs(t - s) <= 250 and dist(p, pt) < radius
                        }
                    )
                    >= 3
                ):
                    veto = True
            if veto:
                stats["protected_identity"] += 1
                continue
            if (
                carrier
                and len(carrier_ids) >= max(4, len(roots) * 0.5)
                and all(did in carrier_ids for did in weak_roots)
                and any(carrier in scene.owners[did] for did in carrier_ids)
            ):
                cause = "carrier_collision"
            elif (
                sum(
                    scene.player(t, uid)["position_source"] == "prior_only" for t in far
                )
                > 0.50 * len(far)
                and any(
                    len(scene.obs[t]["detections"]) >= 2 * len(scene.slots)
                    for t, did in roots
                )
                and sum(
                    len(scene.obs[t]["detections"]) >= 1.5 * len(scene.slots)
                    for t, did in roots
                )
                >= 0.5 * len(roots)
                and all(
                    (
                        scene.dets[did][1].get("detector_score", 0) < 0.55
                        or _score(scene.dets[did][1], uid) < 0.8
                    )
                    for t, did in roots
                )
            ):
                cause = "detector_clutter"
            else:
                stats["weak_explanation"] += 1
                continue
            changed = _peer_path(scene, uid, peer_uid, ticks, native_times, root_ids)
            if not changed or not set(far).issubset({t for t, _, _ in changed}):
                stats["incomplete_support"] += 1
                continue
            anchors = [
                scene.player(t, uid)["observation_ids"][0] for t in (left, right)
            ]
            accepted.append(
                dict(
                    uid=uid,
                    peer=peer_uid,
                    witness=companion,
                    kind=cause,
                    start=left,
                    end=right,
                    anchors=anchors,
                    rejected_roots=sorted(root_ids),
                    badge_owner=carrier,
                    badge_ids=sorted(carrier_ids),
                    badge_evidence_ids=badge_evidence,
                    radius=radius,
                    points=changed,
                )
            )
            stats["accepted"] += 1
    return accepted, dict(stats)
