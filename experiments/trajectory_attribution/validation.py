"""Evaluate frozen cross-series broadcast routes using independent RIB snapshots."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from src.team_analysis.minimap import rib_to_broadcast_plot
from src.vod_enrichment.trajectory_route_appearance import valid


def align(events, feed):
    deaths, detections = defaultdict(list), defaultdict(list)
    for e in events:
        if e["type"] == "kill":
            deaths[str(e["targetId"])].append(e["t"])
    for e in feed:
        detections[e["player_uid"].rsplit("-", 1)[-1]].append(e["video_ms"])
    pairs = [
        (times[0], detections[pid][0])
        for pid, times in deaths.items()
        if len(times) == len(detections[pid]) == 1
    ]
    if len(pairs) < 2:
        return None
    offset = median(v - t for t, v in pairs)
    good = [t for t, v in pairs if abs(v - t - offset) <= 500]
    if len(set(good)) < 2:
        return None
    return dict(
        offset=offset,
        first=min(good),
        last=max(good),
        inliers=len(good),
        pairs=len(pairs),
    )


def segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = dx * dx + dy * dy
    q = max(0, min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / d)) if d else 0
    return math.dist(p, (a[0] + dx * q, a[1] + dy * q))


def compare(replay, rnd, frames, sync):
    times = [f["video_ms"] for f in frames]
    if any(t >= u for t, u in zip(times, times[1:])):
        raise ValueError("Expected increasing video time")
    snaps, deaths = defaultdict(list), defaultdict(set)
    for e in rnd["events"]:
        if e["type"] == "snapshot" and e["t"] >= rnd["freezetimeEndT"]:
            p = e["pos"]
            xy = rib_to_broadcast_plot(p["x"], p["y"], replay["bounds"], replay["map"])
            snaps[str(e["actorId"])].append((e["t"], xy))
        elif e["type"] == "kill":
            deaths[str(e["targetId"])].add(e["t"])
    for pid, sequence in snaps.items():
        sequence.sort()
        states = sorted(
            [
                (s["t"], 0, s["alive"])
                for s in rnd["playerStates"].get(pid, [])
                if isinstance(s.get("alive"), bool)
            ]
            + [(t, 1, False) for t in deaths[pid]]
        )
        for (ta, a), (tb, b), (tc, c) in zip(sequence, sequence[1:], sequence[2:]):
            if not (
                sync["first"] <= tb <= sync["last"]
                and 0 < tb - ta <= 1500
                and 0 < tc - tb <= 1500
            ):
                continue
            previous = [alive for t, _, alive in states if t <= ta]
            if (
                not previous
                or not previous[-1]
                or any(not alive for t, _, alive in states if ta < t <= tc)
            ):
                continue
            t = tb + sync["offset"]
            i = bisect_left(times, t)
            if i == len(times) or (i and t - times[i - 1] < times[i] - t):
                i -= 1
            f = frames[i]
            if abs(times[i] - t) > 75 or not valid(f):
                continue
            (p,) = [
                p for p in f["players"] if p["player_uid"].rsplit("-", 1)[-1] == pid
            ]
            row = dict(
                pid=pid,
                pts=times[i],
                rib_ms=tb,
                eligible=1,
                available=0,
                accurate=0,
                severe=0,
                identity=p["identity_status"],
                source=p.get("position_source"),
                life=p["life_state"],
            )
            xy = p.get("position")
            if xy is not None and p["life_state"] != "dead":
                err = math.dist(xy, b)
                residual = min(segment(xy, a, b), segment(xy, b, c))
                row.update(
                    available=1,
                    accurate=int(err <= 3),
                    severe=int(residual > 10),
                    err=err,
                    residual=residual,
                )
            yield row


def check_source(raw, route, context, key, frozen=None):
    mid, round_id = key.split("-r")
    source = raw["provenance"]
    if (
        route["map_uid"] != mid
        or raw["map_uid"] != mid
        or any(f["round_uid"] != key for f in route["frames"])
        or source.get("matched_replay_positions_used") is not False
        or source != route["provenance"]["upstream"]
    ):
        raise ValueError(f"Unexpected route source for {key}")
    if frozen:
        window = frozen["new_windows_262_m1_seconds"][str(int(round_id))]
        actual = context["source"]["intervals"][str(int(round_id))]
        if source["media_sha256"] != frozen["source_hashes"][
            "262-full.mp4"
        ] or actual != [x * 1000 for x in window]:
            raise ValueError(f"Unexpected holdout for {key}")
    if (
        raw["roster"] != route["roster"]
        or not raw["frames"]
        or len(raw["frames"]) != len(route["frames"])
        or any(
            a["video_ms"] != b["video_ms"] or valid(a) != valid(b)
            for a, b in zip(raw["frames"], route["frames"])
        )
    ):
        raise ValueError(f"Unexpected sampling grid for {key}")


def evaluate(catalog, blind, work, routes, output, fresh_routes=None):
    freeze = work / "validation-freeze.json"
    registry = json.loads(freeze.read_bytes())
    keys = {k: "external_archive" for k in registry["earlier_windows"]}
    keys.update(
        {
            f"262-m1-r{int(n):03d}": "fresh_rounds"
            for n in registry["new_windows_262_m1_seconds"]
        }
    )
    maps = {
        r["map_id"]: r["rel_path"]
        for line in catalog.read_bytes().splitlines()
        if (r := json.loads(line))["map_id"] in {key.split("-r")[0] for key in keys}
    }
    totals = defaultdict(Counter)
    results = {}
    output.mkdir(parents=True, exist_ok=True)
    for key, cohort in keys.items():
        mid, index = key.split("-r")
        source = catalog.parent / maps[mid]
        root = work if cohort == "fresh_rounds" else blind / "corrected"
        folder = root / "initial" / key
        base = fresh_routes if cohort == "fresh_rounds" and fresh_routes else routes
        route = base / (key + ".routes.json.gz")
        if not (folder / "context.json").is_file() or not route.is_file():
            results[key] = dict(cohort=cohort, status="missing")
            continue
        context = json.loads((folder / "context.json").read_bytes())
        checkpoint = gzip.decompress((folder / "raw.json.gz").read_bytes())
        if hashlib.sha256(checkpoint).hexdigest() != context["initial_sha256"]:
            raise ValueError(f"Checkpoint changed for {key}")
        data = json.loads(gzip.decompress(route.read_bytes()))
        check_source(
            json.loads(checkpoint),
            data,
            context,
            key,
            registry if cohort == "fresh_rounds" else None,
        )
        del checkpoint
        receipt = json.loads((base / (key + ".json")).read_bytes())
        if "routes" in receipt:
            canonical = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
            if hashlib.sha256(canonical).hexdigest() != receipt["routes"]:
                raise ValueError(f"Route mismatch for {key}")
        elif (
            receipt["routes_sha256"] != hashlib.sha256(route.read_bytes()).hexdigest()
            or receipt["checkpoint_sha256"] != context["initial_sha256"]
        ):
            raise ValueError(f"Input/output mismatch for {key}")
        replay = json.loads(source.read_bytes())["replayData"]
        (rnd,) = [r for r in replay["rounds"] if r["roundNum"] == int(index)]
        sync = align(rnd["events"], context["feed"]["events"])
        row = dict(
            cohort=cohort,
            sync=sync,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            routes_sha256=hashlib.sha256(route.read_bytes()).hexdigest(),
            checkpoint_sha256=context["initial_sha256"],
        )
        results[key] = row
        if not sync:
            row.update(status="unaligned")
            continue
        cells = list(compare(replay, rnd, data["frames"], sync))
        counts = {
            k: sum(c[k] for c in cells)
            for k in ["eligible", "available", "accurate", "severe"]
        }
        row.update(status="scored" if cells else "no_overlap", **counts)
        totals[cohort].update(counts)
        (output / (key + ".cells.json")).write_text(json.dumps(cells), encoding="utf-8")
    report = dict(
        freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest(),
        totals=totals,
        status=Counter(r["status"] for r in results.values()),
        windows=results,
    )
    print(report["status"], dict(totals))
    (output / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog", "blind", "work", "routes", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--fresh-routes", type=Path)
    evaluate(**vars(parser.parse_args()))
