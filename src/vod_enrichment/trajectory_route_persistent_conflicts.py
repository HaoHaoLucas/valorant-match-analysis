"""Recheck a recurring stationary detection against a moving, time-supported portrait."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import math

import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_route_camera_portraits import CameraPortraits
from .trajectory_route_portrait_sequences import _epochs


def _agent(name):
    return "".join(c for c in (name or "").casefold() if c.isalnum())


def _resources(bundle, observations, diameter):
    frames = {f["video_ms"]: f for f in bundle["frames"] if visual.valid(f)}
    rows = {}
    weak, seeds = defaultdict(list), defaultdict(list)
    for obs in observations:
        t = obs["video_ms"]
        f = frames.get(t)
        if not f or obs.get("round_uid") != f["round_uid"] or not obs.get("view_valid"):
            continue
        owners = defaultdict(list)
        for p in f["players"]:
            for key in p.get("observation_ids", []):
                owners[key].append(p)
            if p.get("shared_observation_id"):
                owners[p["shared_observation_id"]].append(p)
        free = []
        for d in obs.get("detections", []):
            k = d["detection_id"]
            if not d.get("center_px") or not d.get("center_plot"):
                continue
            row = dict(
                time=t,
                id=k,
                center=d["center_px"],
                xy=d["center_plot"],
                det=d.get("detector_score", 0),
            )
            if (
                not owners[k]
                and row["det"] >= 0.82
                and all(0 <= v <= 100 for v in row["xy"])
            ):
                free.append(row)
            if len(owners[k]) != 1:
                continue
            state = owners[k][0]
            if not visual.named_root(state) or state["observation_ids"] != [k]:
                continue
            uid = state["player_uid"]
            if row["det"] >= 0.83:
                seeds[uid].append(row)
            elif row["det"] <= 0.72 and not (state.get("provenance") or {}).get(
                "human_confirmed"
            ):
                weak[uid].append(row)
        rows[t] = free
    recurring = {}
    teams = {p["player_uid"]: p.get("team_uid") for p in bundle["roster"]}
    # A second detector box can follow the edge of a clearly named teammate.
    # Require an independently bound strong center for that teammate in the same sample.
    by_time = defaultdict(list)
    for peer, records in seeds.items():
        for row in records:
            if row["det"] >= 0.85:
                by_time[row["time"]].append((peer, row))
    for uid, records in weak.items():
        near = []
        for i, a in enumerate(records):
            for b in records[i + 1 :]:
                if b["time"] - a["time"] > 1200:
                    break
                if math.dist(a["center"], b["center"]) <= 0.35 * diameter:
                    near.extend((a, b))
        candidates = {r["time"]: r for r in near}
        for at, r in candidates.items():
            if r["det"] > 0.55 or not teams.get(uid):
                continue
            peers = [
                (peer, q)
                for peer, q in by_time[at]
                if uid != peer
                and teams.get(peer) == teams[uid]
                and 0.25 * diameter
                <= math.dist(q["center"], r["center"])
                <= 0.80 * diameter
            ]
            if len(peers) == 1:
                r["adjacent_peer"], r["peer_center"] = peers[0]
        if candidates and (
            len(seeds[uid]) >= 3
            or sum("adjacent_peer" in r for r in candidates.values()) >= 4
        ):
            recurring[uid] = candidates
    return rows, recurring, seeds


def _similarity(row, gallery, diameter):
    ranks = []
    for exemplar in gallery:
        if (
            abs(row["time"] - exemplar["time"]) <= 2000
            or math.dist(row["center"], exemplar["center"]) <= 1.75 * diameter
        ):
            continue
        if exemplar["color"] == row["color"]:
            ranks.append((float(exemplar["vector"] @ row["vector"]), exemplar))
    hits = []
    for score, e in sorted(ranks, key=lambda p: -p[0]):
        if all(abs(e["time"] - h[1]["time"]) >= 500 for h in hits):
            hits.append((score, e))
        if len(hits) == 3:
            return hits
    return []


def _run_changes(run, weak, gallery, uid, diameter):
    if len(run) < 4 or run[-1]["time"] - run[0]["time"] < 600:
        return []
    pairs = []
    for row in run:
        old = weak.get(row["time"])
        if (
            not old
            or not old.get("vector_ok")
            or old.get("color") != row["color"]
            or old.get("score", 0) < 0.90
            or old.get("color_score", 0) < 0.90
            or _agent(old.get("agent")) != _agent(row["agent"])
            or row["det"] - old["det"] < 0.15
            or math.dist(old["center"], row["center"]) < 2 * diameter
        ):
            continue
        old_hits = _similarity(old, gallery, diameter)
        if len(old_hits) == 3 and old_hits[0][0] < 0.38:
            pairs.append((row, old))
    result = []
    for row, old in pairs:
        if not any(
            alt is not old
            and math.dist(alt["center"], old["center"]) <= 0.35 * diameter
            for _, alt in pairs
        ):
            continue
        result.append(
            dict(
                video_ms=row["time"],
                player_uid=uid,
                previous_id=old["id"],
                detection_id=row["id"],
                position=row["xy"],
                method="repeated_competing_portrait",
                witness_ids=[r["id"] for r in run],
                exemplar_ids=[r["id"] for _, r in row["hits"]],
            )
        )
    return result


def _edge_conflicts(times, free, conflicts, uid, agents, epochs, diameter):
    """A distant, better centered face competes with a repeatable second box on a teammate."""
    runs = []
    run = []
    for at in times:
        old = conflicts.get(at)
        if not old or "adjacent_peer" not in old:
            continue
        peer = old["peer_center"]
        if (
            not old.get("vector_ok")
            or not peer.get("vector_ok")
            or _agent(peer.get("agent")) != agents[old["adjacent_peer"]]
            or agents[uid] == agents[old["adjacent_peer"]]
            or peer["score"] < 0.97
            or peer["color_score"] < 0.94
            or peer["color"] != old.get("color")
            or old.get("color_score", 0) < 0.94
        ):
            continue
        options = [
            q
            for q in free[at]
            if q.get("vector_ok")
            and q["det"] >= 0.88
            and _agent(q.get("agent")) == agents[uid]
            and q["score"] >= 0.99
            and q["margin"] >= 0.94
            and q["color_score"] >= 0.95
            and q["color"] == peer["color"]
            and q["det"] - old["det"] >= 0.32
            and math.dist(q["center"], old["center"]) > 3 * diameter
        ]
        if len(options) != 1:
            if run:
                runs.append(run)
            run = []
            continue
        q = options[0]
        offset = np.subtract(old["center"], peer["center"])
        if run:
            last, prev, initial = run[-1]
            if (
                at - last["time"] > 1000
                or old["adjacent_peer"] != prev["adjacent_peer"]
                or epochs.get((at, uid)) != epochs.get((last["time"], uid))
                or math.dist(offset, run[0][2]) > 0.25 * diameter
                or math.dist(q["center"], last["center"]) > 0.75 * diameter
                or q["color"] != last["color"]
            ):
                runs.append(run)
                run = []
        run.append((q, old, offset))
    if run:
        runs.append(run)
    for run in runs:
        if len(run) < 4 or run[-1][0]["time"] - run[0][0]["time"] < 600:
            continue
        for row, old, _ in run:
            yield dict(
                video_ms=row["time"],
                player_uid=uid,
                previous_id=old["id"],
                detection_id=row["id"],
                position=row["xy"],
                method="competing_center_on_teammate",
                witness_ids=[r["id"] for r, _, _ in run],
                exemplar_ids=[],
                peer_uid=old["adjacent_peer"],
                peer_detection_id=old["peer_center"]["id"],
            )


def resolve(bundle, source, manifest, observations):
    diameter = source.get("avatar_diameter_px")
    if not diameter:
        return bundle, []
    rows, weak, seeds = _resources(bundle, observations, diameter)
    if not weak:
        return bundle, []
    times = sorted(rows)
    required = defaultdict(dict)
    wanted = {}
    for uid, conflicts in weak.items():
        window = set()
        for t in conflicts:
            window.update(
                times[bisect_left(times, t - 1200) : bisect_right(times, t + 1200)]
            )
        wanted[uid] = sorted(window)
        for r in [
            *seeds[uid],
            *conflicts.values(),
            *(r["peer_center"] for r in conflicts.values() if "peer_center" in r),
            *(r for t in window for r in rows[t]),
        ]:
            required[r["time"]][r["id"]] = r
    radius = round(0.47 * diameter)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = xx * xx + yy * yy < (0.89 * radius) ** 2
    model = CameraPortraits(manifest)
    for t, roi in visual._crops_at(
        source["media_path"], source["registration"]["rect"], required
    ):
        for r in model.classify(roi, diameter, list(required[t].values())):
            chip = visual._patch(roi, *map(round, r["center"]), radius)
            if chip is not None and r.get("agent"):
                r.update(vector=visual._unit_vector(chip, mask), vector_ok=True)
    agents = {p["player_uid"]: _agent(p.get("agent")) for p in bundle["roster"]}
    epochs = _epochs(bundle["frames"], set(weak))
    proposed = []
    for uid, conflicts in weak.items():
        gallery = [
            r
            for r in seeds[uid]
            if r.get("vector_ok")
            and _agent(r["agent"]) == agents[uid]
            and r["score"] >= 0.99
            and r["readable"] >= 0.8
            and r["color_score"] >= 0.9
        ]
        run = []
        for t in wanted[uid]:
            options = []
            for r in rows[t]:
                if (
                    not r.get("vector_ok")
                    or _agent(r["agent"]) != agents[uid]
                    or r["score"] < 0.985
                    or r["color_score"] < 0.90
                    or r["readable"] >= 0.8
                ):
                    continue
                hits = _similarity(r, gallery, diameter)
                if len(hits) == 3 and hits[1][0] >= 0.50:
                    options.append(dict(r, hits=hits))
            if len(options) != 1:
                if len(options) > 1:
                    proposed.extend(
                        _run_changes(run, conflicts, gallery, uid, diameter)
                    )
                    run = []
                continue
            q = options[0]
            if run and (
                t - run[-1]["time"] > 610
                or math.dist(q["center"], run[-1]["center"]) > diameter
                or q["color"] != run[-1]["color"]
                or epochs[t, uid] != epochs[run[-1]["time"], uid]
            ):
                proposed.extend(_run_changes(run, conflicts, gallery, uid, diameter))
                run = []
            run.append(q)
        proposed.extend(_run_changes(run, conflicts, gallery, uid, diameter))
    seen = {(r["player_uid"], r["video_ms"]) for r in proposed}
    claimed = {r["detection_id"] for r in proposed}
    for uid, conflicts in weak.items():
        proposed.extend(
            r
            for r in _edge_conflicts(
                wanted[uid], rows, conflicts, uid, agents, epochs, diameter
            )
            if (uid, r["video_ms"]) not in seen and r["detection_id"] not in claimed
        )
    claims = defaultdict(list)
    for p in proposed:
        claims[p["detection_id"]].append(p)
    changes = {
        (p["video_ms"], p["player_uid"]): p
        for p in proposed
        if len(claims[p["detection_id"]]) == 1
    }
    if not changes:
        return bundle, []
    frames = []
    for f in bundle["frames"]:
        players = []
        for p in f["players"]:
            c = changes.get((f["video_ms"], p["player_uid"]))
            players.append(
                dict(p, position=c["position"], observation_ids=[c["detection_id"]])
                if c
                else p
            )
        frames.append(dict(f, players=players))
    return dict(bundle, frames=frames), list(changes.values())
