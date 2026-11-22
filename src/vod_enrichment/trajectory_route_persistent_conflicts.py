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
    for uid, records in weak.items():
        near = []
        for i, a in enumerate(records):
            for b in records[i + 1 :]:
                if b["time"] - a["time"] > 1200:
                    break
                if math.dist(a["center"], b["center"]) <= 0.35 * diameter:
                    near.extend((a, b))
        if near and len(seeds[uid]) >= 3:
            recurring[uid] = {r["time"]: r for r in near}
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
