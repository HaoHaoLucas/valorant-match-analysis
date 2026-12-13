"""Reference-assisted endpoint substitutions. No production module imports this experiment."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.trajectory_attribution.audit import checkpoint
from experiments.trajectory_attribution.validation import align, segment
from src.vod_enrichment.trajectory_clock import RoundClock, MAX_FRAME_ERROR_MS
from src.team_analysis.minimap import rib_to_broadcast_plot
from src.vod_enrichment.trajectory_v2 import SPEED, MAX_OBSERVER_PRIOR_MS, prepare

METHODS = {"v2_track_assignment", "v2_bracket", "v2_last_or_next_location"}
ARMS = ("straight", "identity", "center", "joint", "perfect")


def timeline(rep, rnd, sync):
    tracks = defaultdict(list)
    states = defaultdict(list)
    for pid, seq in rnd["playerStates"].items():
        states[pid].extend(
            (p["t"], 0, p["alive"]) for p in seq if isinstance(p.get("alive"), bool)
        )
    for e in rnd["events"]:
        if e["type"] == "snapshot" and e["t"] >= rnd["freezetimeEndT"]:
            p = e["pos"]
            xy = rib_to_broadcast_plot(p["x"], p["y"], rep["bounds"], rep["map"])
            tracks[str(e["actorId"])].append((e["t"], xy))
        elif e["type"] == "kill":
            states[str(e["targetId"])].append((e["t"], 1, False))
    for seq in [*tracks.values(), *states.values()]:
        seq.sort()
    clocks = {pid: [k for k, _ in seq] for pid, seq in tracks.items()}

    clock = RoundClock.from_sync(sync)

    def reference(pts):
        refs = {}
        t = clock.rib_ms(pts)
        if not clock.contains(t):
            return refs
        for pid, seq in tracks.items():
            j = bisect_left(clocks[pid], t)
            if not 0 < j < len(seq):
                continue
            (ta, a), (tb, b) = seq[j - 1 : j + 1]
            prior = [alive for stamp, _, alive in states[pid] if stamp <= ta]
            if (
                not prior
                or not prior[-1]
                or not 0 < tb - ta <= 1500
                or any(not alive for stamp, _, alive in states[pid] if ta < stamp <= tb)
            ):
                continue
            alpha = (t - ta) / (tb - ta)
            refs[pid] = [(1 - alpha) * x + alpha * y for x, y in zip(a, b)]
        return refs

    return reference


def match(refs, boxes, radius):
    """Maximum number of one-to-one hits, minimum distance among equal-cardinality solutions."""
    if not refs or not boxes:
        return {}
    pids, ids = sorted(refs), sorted(boxes)
    d = np.array([[math.dist(refs[p], boxes[b]) for b in ids] for p in pids])
    rows, cols = linear_sum_assignment(
        np.where(d <= radius, d, (min(d.shape) + 1) * radius)
    )
    return {pids[i]: ids[j] for i, j in zip(rows, cols) if d[i, j] <= radius}


def alternatives(pid, did, old, refs, boxes, mapping):
    """Keep original geometry when the requested retained-box intervention is infeasible."""
    selected = mapping.get(pid)
    actual = next((who for who, d in mapping.items() if d == did), None)
    return dict(
        straight=old,
        identity=boxes[selected] if selected else old,
        center=refs[actual] if actual else old,
        joint=refs[pid] if selected else old,
        perfect=refs[pid],
        switched=selected is not None and selected != did,
        missing=selected is None,
        original_owner=actual,
        replacement=selected,
    )


def score(xy, r):
    return dict(
        error=math.dist(xy, r["ref"]),
        residual=min(
            segment(xy, r["before"], r["ref"]), segment(xy, r["ref"], r["after"])
        ),
    )


def bridge(endpoints, t, points):
    if len(points) == 1:
        return points[0]
    a, b = (e[0] for e in endpoints)
    if not a <= t <= b or a == b:
        raise ValueError("Invalid bracket")
    alpha = (t - a) / (b - a)
    return [(1 - alpha) * x + alpha * y for x, y in zip(*points)]


def votes(d):
    return d.get("visual_identity_scores", d.get("identity_scores", {}))


def clear(d, uid):
    scores = votes(d)
    p = scores.get(uid, 0)
    return (
        p >= 0.8
        and p - max((v for k, v in scores.items() if k != uid), default=0) >= 0.25
    )


def evidence(old, new, uid, refs, boxes, pid, radius):
    """Assess spatial ambiguity without treating a nearest neighbour as a human label."""
    near = [did for did, xy in boxes.items() if math.dist(xy, refs[pid]) <= radius]
    close_players = [
        p
        for p, xy in refs.items()
        if p != pid and math.dist(xy, refs[pid]) <= 2 * radius
    ]

    def reading(d):
        if d is None:
            return None
        scores = votes(d)
        value = scores.get(uid, 0)
        return dict(
            value=value,
            first=value > max([v for u, v in scores.items() if u != uid], default=0),
            strong=clear(d, uid),
        )

    return dict(
        near=len(near),
        isolated=len(near) == 1 and not close_players,
        original=reading(old),
        alternative=reading(new),
    )


def risk(raw):
    """Two video-only alarms. Evaluate without changing the native assignments."""
    _, times, _, epochs, _, batches, _ = prepare(raw, pure_scores=True)
    obs = raw["observations"]
    index = {o["video_ms"]: k for k, o in enumerate(obs)}
    valid = [{s.did for s in samples} for _, samples in batches]
    teams = {p["player_uid"]: p["team_uid"] for p in raw["roster"]}

    @lru_cache(None)
    def probe(t, uid, did):
        j = index[t]
        i = batches[j][0]
        epoch = epochs[uid][i]
        if epoch is None or did not in valid[j]:
            return None
        d = next(d for d in obs[j]["detections"] if d["detection_id"] == did)
        xy = d["center_plot"]
        stance = []
        competitor = False
        for direction in (-1, 1):
            witnesses = []
            k = j
            while 0 <= k < len(obs) and abs(obs[k]["video_ms"] - t) <= 1200:
                f = batches[k][0]
                if epochs[uid][f] != epoch:
                    break
                dt = abs(times[f] - t)
                candidates = [
                    q
                    for q in obs[k]["detections"]
                    if q["detection_id"] in valid[k]
                    and q.get("visual_team_uid") in (None, teams[uid])
                    and clear(q, uid)
                ]
                if k == j:
                    competitor = any(
                        math.dist(q["center_plot"], xy) > 3 for q in candidates
                    )
                elif len(candidates) == 1:
                    point = candidates[0]["center_plot"]
                    if not witnesses or dt - witnesses[-1][0] >= 150:
                        witnesses.append((dt, math.dist(point, xy) > 2 + dt * SPEED))
                    if len(witnesses) >= 2:
                        break
                k += direction
            stance.append(
                "unknown"
                if len(witnesses) < 2
                else "conflict"
                if all(x[1] for x in witnesses)
                else "support"
                if not any(x[1] for x in witnesses)
                else "mixed"
            )
        return dict(
            competition=competitor,
            backward=stance[0],
            forward=stance[1],
            bilateral=stance == ["conflict", "conflict"],
            unilateral="conflict" in stance,
            strong=clear(d, uid),
        )

    return probe


def summarize(rows):
    def counts(seq, arm):
        bad = [r for r in seq if r[arm]["residual"] > 10]
        return dict(
            n=len(seq),
            accurate=sum(r[arm]["error"] <= 3 for r in seq),
            severe=len(bad),
            groups=len({r["group"] for r in bad}),
            rounds=len({r["key"] for r in bad}),
            made_severe=sum(r["straight"]["residual"] <= 10 for r in bad),
            lost_accurate=sum(
                r["straight"]["error"] <= 3 and r[arm]["error"] > 3 for r in seq
            ),
        )

    result = {}
    subsets = {
        "paired": rows,
        "severe": [r for r in rows if r["baseline"]["residual"] > 10],
        "bracket": [
            r
            for r in rows
            if r["source"] == "interpolated" and r["baseline"]["residual"] > 10
        ],
        "interior": [
            r for r in rows if r["age"] > 1000 and r["baseline"]["residual"] > 10
        ],
    }
    for name, seq in subsets.items():
        result[name] = {arm: counts(seq, arm) for arm in ("baseline", *ARMS)}
    return result


def alarms(rows):
    result = {}
    for label in ("competition", "unilateral", "bilateral"):
        flagged = [r for r in rows if any(d and d[label] for d in r["probes"])]
        result[label] = dict(
            points=len(flagged),
            severe=sum(r["baseline"]["residual"] > 10 for r in flagged),
            accurate=sum(r["baseline"]["error"] <= 3 for r in flagged),
            groups=len({r["group"] for r in flagged if r["baseline"]["residual"] > 10}),
        )
    return result


def study(root, catalog, output):
    data = root / "trajectory-gap-blind-20261212/samples.jsonl.gz"
    archive = root / "trajectory-long-gap-a-native-20261211/initial-evidence.tar"
    paths = {
        r["map_id"]: catalog.parent / r["rel_path"]
        for r in map(json.loads, catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    rows = defaultdict(list)
    with gzip.open(data) as stream:
        for r in map(json.loads, stream):
            if r["method"] not in METHODS or r["scope"] is not None:
                continue
            if (
                r["method"] == "v2_last_or_next_location"
                and abs(r["pts"] - r["ends"][0][0]) > MAX_OBSERVER_PRIOR_MS
            ):
                continue
            rows[r["key"]].append(r)
    output.mkdir(parents=True, exist_ok=False)
    all_rows, matched = [], defaultdict(list)
    pins = {}
    with tarfile.open(archive) as f:
        keys = sorted(
            {k.split("/")[-2] for k in f.getnames() if k.endswith("/raw.json.gz")}
        )
        for key in keys:
            if not rows[key]:
                continue
            mid, n = key.split("-r")
            raw, meta = checkpoint(f, key)
            raw["visual_relocations"] = meta["returns"]
            if raw["frames"][0]["round_uid"] != key:
                raise ValueError("Unexpected checkpoint round")
            payload = paths[mid].read_bytes()
            rep = json.loads(payload)["replayData"]
            (rnd,) = [r for r in rep["rounds"] if r["roundNum"] == int(n)]
            sync = align(rnd["events"], meta["feed"]["events"])
            pins[key] = dict(
                checkpoint=meta["initial_sha256"],
                replay=hashlib.sha256(payload).hexdigest(),
                sync=sync,
            )
            refs = lru_cache(None)(timeline(rep, rnd, sync)) if sync else lambda _: {}
            snapshots = defaultdict(list)
            for event in rnd["events"]:
                if event["type"] == "snapshot":
                    p = event["pos"]
                    snapshots[str(event["actorId"])].append(
                        (
                            event["t"],
                            rib_to_broadcast_plot(
                                p["x"], p["y"], rep["bounds"], rep["map"]
                            ),
                        )
                    )
            detections = {
                d["detection_id"]: d
                for o in raw["observations"]
                for d in o["detections"]
                if o["view_valid"] and not o.get("cut")
            }
            boxes = {
                o["video_ms"]: {
                    d["detection_id"]: d["center_plot"] for d in o["detections"]
                }
                for o in raw["observations"]
                if o["view_valid"] and not o.get("cut")
            }
            probe = risk(raw)
            cache = {}
            for r in rows[key]:
                pid, ids, ends = r["pid"], r["ids"], r["ends"]
                if not sync:
                    raise ValueError("Unaligned ledger")
                clock = RoundClock.from_sync(sync)
                stamp, point = min(
                    snapshots[pid], key=lambda s: abs(clock.video_ms(s[0]) - r["pts"])
                )
                if (
                    abs(clock.video_ms(stamp) - r["pts"]) > MAX_FRAME_ERROR_MS
                    or math.dist(point, r["ref"]) > 1e-5
                ):
                    raise ValueError("Mismatched scoring reference")
                original = score(r["pos"], r)
                if (
                    abs(original["error"] - r["err"]) > 1e-5
                    or abs(original["residual"] - r["residual"]) > 1e-5
                ):
                    raise ValueError("Changed baseline")
                if len(ends) != len(ids) or not 1 <= len(ends) <= 2:
                    raise ValueError("Invalid support")
                row = dict(
                    key=key,
                    name=r["name"],
                    pid=pid,
                    group=json.dumps([key, pid, ids]),
                    source=r["source"],
                    pts=r["pts"],
                    age=min(abs(r["pts"] - e[0]) for e in ends),
                    baseline=dict(error=r["err"], residual=r["residual"]),
                    probes=[],
                )
                missing = set()
                for did, (t, status, xy) in zip(ids, ends, strict=True):
                    old = boxes.get(t, {}).get(did)
                    if old is None or math.dist(old, xy) > 0.01:
                        missing.add("unmatched")
                    elif (info := probe(t, mid + "-" + pid, did)) is not None:
                        row["probes"].append(info)
                    else:
                        missing.add("ineligible")
                    if pid not in refs(t):
                        missing.add("no_reference")
                row["exclude"] = sorted(missing)
                all_rows.append(row)
                if missing:
                    continue
                for radius in (1.5, 2.5, 4.0):
                    choices = []
                    for did, (t, status, xy) in zip(ids, ends, strict=True):
                        if (t, radius) not in cache:
                            cache[t, radius] = match(refs(t), boxes[t], radius)
                        c = alternatives(
                            pid, did, xy, refs(t), boxes[t], cache[t, radius]
                        )
                        c.update(video_ms=t, did=did)
                        if radius == 2.5:
                            c.update(
                                evidence(
                                    detections[did],
                                    detections.get(c["replacement"]),
                                    mid + "-" + pid,
                                    refs(t),
                                    boxes[t],
                                    pid,
                                    radius,
                                )
                            )
                        choices.append(c)
                    result = dict(row, ends=choices)
                    for arm in ARMS:
                        result[arm] = score(
                            bridge(ends, r["pts"], [c[arm] for c in choices]), r
                        )
                    matched[radius].append(result)
            print(key, len(rows[key]), flush=True)
    report = dict(
        ledger=hashlib.sha256(data.read_bytes()).hexdigest(),
        sources=pins,
        total=len(all_rows),
        severe=sum(r["baseline"]["residual"] > 10 for r in all_rows),
        exclusions=dict(
            Counter(",".join(r["exclude"]) for r in all_rows if r["exclude"])
        ),
        alarms=alarms(all_rows),
        radii={str(k): summarize(v) for k, v in matched.items()},
    )
    for name, seq in [("all", all_rows), ("paired", matched[2.5])]:
        with gzip.open(output / (name + ".jsonl.gz"), "wt", encoding="utf-8") as stream:
            for r in seq:
                print(json.dumps(r, allow_nan=False), file=stream)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "catalog", "output"):
        parser.add_argument(name, type=Path)
    study(**vars(parser.parse_args()))
