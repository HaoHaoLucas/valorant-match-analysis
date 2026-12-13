"""Collect optional native-pixel observations before the final round assignment."""

from collections import defaultdict
import math

from . import trajectory_route_appearance as appearance
from . import trajectory_route_arcs as arcs
from .trajectory_round_team_mapping import mapped_detail
from .trajectory_visual_trials import transform


def unsupported_times(routes, observations):
    """Sample only visible, non-dead gaps longer than one second per player."""
    ticks = {
        o["video_ms"] for o in observations if o["view_valid"] and not o.get("cut")
    }
    targets = defaultdict(set)
    frames = routes["frames"]
    visible_team = routes.get("minimap_team_uid")
    for k, member in enumerate(routes["roster"]):
        if visible_team is not None and member.get("team_uid") != visible_team:
            continue
        run = []

        def finish():
            if run and run[-1] - run[0] > 1000:
                last = -math.inf
                for t in run:
                    if t in ticks and t - last >= 199:
                        targets[t].add(member["player_uid"])
                        last = t
            run.clear()

        segment = None
        for f in frames:
            p = f["players"][k]
            t = f["video_ms"]
            if p["player_uid"] != member["player_uid"]:
                raise ValueError("Route writer reordered the round roster")
            if (
                p.get("verified_displacement")
                or (
                    segment is not None
                    and p.get("life_segment_id") not in (None, segment)
                )
                or (run and t - run[-1] > 350)
            ):
                finish()
            if p.get("life_segment_id") is not None or p["life_state"] == "dead":
                segment = p.get("life_segment_id")
            if (
                appearance.valid(f)
                and not f.get("validity", {}).get("broadcast_replay")
                and p["life_state"] != "dead"
                and not p.get("identity_conflict")
                and p["position_source"] not in ("tracked", "observed", "group_shared")
            ):
                run.append(t)
            else:
                finish()
        finish()
    return targets


def supplement(
    raw, routes, source, surface, *, lookback=False, overlap_arcs=False, mapping=None,
    reject_portrait=None, excluded_seeds=(),
):
    targets = unsupported_times(routes, raw["observations"])
    observations = {o["video_ms"]: o for o in raw["observations"]}
    diameter = source["avatar_diameter_px"]
    added = dict(
        target_ticks=len(targets), lookback_added=0, lookback_confirmed=0, arcs_added=0
    )
    if lookback and targets:
        kwargs = {"excluded_seeds": excluded_seeds} if excluded_seeds else {}
        bank = appearance.search(raw, source, timestamps=targets, **kwargs)
        for frame in bank["frames"]:
            t = frame["video_ms"]
            items = observations[t]["detections"]
            for uid, m in frame["matches"].items():
                if (
                    uid not in targets[t]
                    or m["similarity"] < 0.85
                    or m["identity_margin"] < 0.12
                    or surface
                    and surface.distance_at(m["position"]) > 1.5
                ):
                    continue
                if reject_portrait and reject_portrait(uid, m["position"]):
                    continue
                nearby = [
                    d
                    for d in items
                    if math.dist(d["center_px"], m["center_px"]) < diameter * 0.65
                ]
                roots = bank["exemplars"][m["exemplar"]]["support"]
                if nearby:
                    if (
                        len(nearby) != 1
                        or math.dist(nearby[0]["center_px"], m["center_px"])
                        > diameter * 0.30
                    ):
                        continue
                    det = nearby[0]
                    scores = det["identity_scores"]
                    if (
                        uid in det.get("suppressed_uids", ())
                        or any(v >= 0.5 for u, v in scores.items() if u != uid)
                        or scores.get(uid, 0) >= m["similarity"]
                    ):
                        continue
                    scores[uid] = m["similarity"]
                    if "visual_identity_scores" in det:
                        det["visual_identity_scores"][uid] = m["similarity"]
                    added["lookback_confirmed"] += 1
                else:
                    det = dict(
                        detection_id=f"portrait:{t:.6f}:{uid}",
                        center_px=m["center_px"],
                        center_plot=m["position"],
                        identity_scores={uid: m["similarity"]},
                    )
                    items.append(det)
                    added["lookback_added"] += 1
                det["native_portrait_evidence"] = dict(
                    similarity=m["similarity"],
                    identity_margin=m["identity_margin"],
                    location_margin=m["location_margin"],
                    exemplar_observation_ids=roots,
                )
    if overlap_arcs and targets:
        hints = {
            f["video_ms"]: [
                p["position"]
                for p in f["players"]
                if p["player_uid"] in targets[f["video_ms"]]
                and p["position"] is not None
                and (p.get("uncertainty") or {}).get("radius_percent", 999) <= 12
            ]
            for f in routes["frames"]
            if f["video_ms"] in targets
        }
        for t, roi in appearance._crops_at(
            source["media_path"],
            source["registration"]["rect"],
            [t for t, h in hints.items() if h],
        ):
            items = observations[t]["detections"]
            centers = [
                dict(id=d["detection_id"], center_px=d["center_px"]) for d in items
            ]
            # Estimates only choose where to inspect pixels. Only a measured arc can enter the solver.
            origins = [
                c
                for c, d in zip(centers, items)
                if any(math.dist(d["center_plot"], xy) <= 5 for xy in hints[t])
            ]
            if not origins:
                continue
            findings = [
                h
                for color in ("teal", "red")
                for h in arcs.propose(roi, centers, color, origins, diameter)
            ]
            bindings = (
                mapped_detail(observations[t], {}, mapping)["team_bindings"]
                if mapping
                else {}
            )
            teams = {p.get("team_uid") for p in raw["roster"]}
            mapped = {c: bindings.get(c, {}).get("team_uid") for c in ("red", "teal")}
            resolved = (
                len(teams) == 2 and None not in teams and set(mapped.values()) == teams
            )
            visible_team = raw.get("minimap_team_uid")
            for h in sorted(findings, key=lambda hit: -hit["score"]):
                if visible_team is not None and (not resolved or mapped[h["color"]] != visible_team):
                    continue
                xy = h["center_px"]
                position = transform(xy, source["registration"])
                if (
                    not all(0 <= v <= 100 for v in position)
                    or surface
                    and surface.distance_at(position) > 1.5
                    or any(
                        math.dist(xy, d["center_px"]) < diameter * 0.5 for d in items
                    )
                ):
                    continue
                items.append(
                    dict(
                        detection_id=f"arc:{t:.6f}:{len(items)}",
                        center_px=xy,
                        center_plot=position,
                        identity_scores={},
                        native_arc_evidence=dict(h, team_uid=mapped[h["color"]])
                        if resolved
                        else h,
                    )
                )
                added["arcs_added"] += 1
    return added


def death_observations(raw, events, diameter):
    """Only the last native living portrait can supply a new assigned position."""
    frames = {f["video_ms"]: f for f in raw["frames"]}
    batches = {o["video_ms"]: o for o in raw["observations"]}
    count = 0
    for event in events:
        transition = event.get("transition")
        if (
            event.get("location_source") != "observed_portrait_transition"
            or not transition
        ):
            continue
        t = transition["before_ms"]
        f = frames[t]
        uid = event["player_uid"]
        p = next(p for p in f["players"] if p["player_uid"] == uid)
        if (
            not appearance.valid(f)
            or f.get("validity", {}).get("broadcast_replay")
            or p["life_state"] == "dead"
            or f["round_uid"] != event["round_uid"]
        ):
            continue
        obs = batches.setdefault(
            t,
            dict(
                round_uid=f["round_uid"],
                video_ms=t,
                view_valid=True,
                cut=False,
                detections=[],
            ),
        )
        nearby = [
            d
            for d in obs["detections"]
            if math.dist(d["center_px"], transition["center_px"]) < diameter * 0.65
        ]
        if nearby:
            if (
                len(nearby) != 1
                or math.dist(nearby[0]["center_px"], transition["center_px"])
                > diameter * 0.3
            ):
                continue
            det = nearby[0]
            if uid in det.get("suppressed_uids", ()) or any(
                u != uid and v >= 0.5 for u, v in det["identity_scores"].items()
            ):
                continue
            det["identity_scores"][uid] = 1.0
            if "visual_identity_scores" in det:
                det["visual_identity_scores"][uid] = 1.0
        else:
            det = dict(
                detection_id=f"last-portrait:{uid}:{t:.6f}",
                center_px=transition["center_px"],
                center_plot=transition["position"],
                identity_scores={uid: 1.0},
            )
            obs["detections"].append(det)
        det["casualty_evidence"] = dict(
            player_uid=uid,
            before_ms=t,
            after_ms=transition["after_ms"],
            glyph_witness_ms=transition["glyph_witness_ms"],
        )
        count += 1
    raw["observations"] = [batches[t] for t in sorted(batches)]
    return count
