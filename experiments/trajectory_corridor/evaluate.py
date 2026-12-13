"""Paired evaluation on archived detector observations and frozen V2 routes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import tarfile
import json
import math
import orjson
from experiments.trajectory_attribution.validation import align, compare
from src.vod_enrichment.trajectory_v2 import withhold_expired_observer_priors


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def prepare_controls(base, output, paths):
    native = base / "trajectory-long-gap-a-native-20261211"
    selected = json.loads((native / "one-sided-final.json").read_bytes())["selected"]
    with tarfile.open(native / "one-sided-initial.tar") as tar:
        for r in selected:
            key = r["key"]
            folder = output / key
            folder.mkdir()
            for fn in ["raw.json.gz", "context.json"]:
                (folder / fn).write_bytes(tar.extractfile(f"initial/{key}/{fn}").read())
            mid, num = key.split("-r")
            payload = paths[mid].read_bytes()
            meta = orjson.loads((folder / "context.json").read_bytes())
            rnd = next(
                r
                for r in orjson.loads(payload)["replayData"]["rounds"]
                if r["roundNum"] == int(num)
            )
            sync = align(rnd["events"], meta["feed"]["events"])
            if not sync:
                raise ValueError(key)
            pin = dict(
                cohort="one_sided",
                raw=meta["initial_sha256"],
                replay=sha(payload),
                route=r["routes_sha256"],
                sync=sync,
            )
            (folder / "pin.json").write_text(json.dumps(pin))


def prepare(base, output):
    native = base / "trajectory-long-gap-a-native-20261211"
    pins = json.loads((native / "route-provenance.json").read_bytes())
    study = json.loads(
        (base / "trajectory-endpoint-study/checked/report.json").read_bytes()
    )
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(native / "initial-evidence.tar") as tar:
        items = {
            tuple(m.name.split("/")[-2:]): m for m in tar.getmembers() if m.isfile()
        }
        for key, info in study["sources"].items():
            folder = output / key
            folder.mkdir()
            for fn in ["raw.json.gz", "context.json"]:
                (folder / fn).write_bytes(tar.extractfile(items[key, fn]).read())
            pin = dict(
                cohort="archive",
                raw=info["checkpoint"],
                replay=info["replay"],
                route=pins[key]["route_sha256"],
                sync=info["sync"],
            )
            (folder / "pin.json").write_text(json.dumps(pin))
    v3 = base / "trajectory-evidence-v3"
    work = v3 / "attribution"
    for key, info in json.loads((work / "scored/validation.json").read_bytes())[
        "windows"
    ].items():
        if info["status"] != "scored":
            continue
        fresh = info["cohort"] == "fresh_rounds"
        source = (
            (work if fresh else base / "trajectory-gap-blind-20261212/corrected")
            / "initial"
            / key
        )
        folder = output / key
        folder.mkdir()
        for fn in ["raw.json.gz", "context.json"]:
            (folder / fn).write_bytes((source / fn).read_bytes())
        data = (
            (work / "fresh-routes" if fresh else v3 / "baseline")
            / (key + ".routes.json.gz")
        ).read_bytes()
        if sha(data) != info["routes_sha256"]:
            raise ValueError(key)
        (folder / "routes.gz").write_bytes(data)
        pin = dict(
            cohort=info["cohort"],
            raw=info["checkpoint_sha256"],
            replay=info["source_sha256"],
            route=sha(gzip.decompress(data)),
            sync=info["sync"],
        )
        (folder / "pin.json").write_text(json.dumps(pin))


def load_round(folder):
    key = folder.name
    pin = orjson.loads((folder / "pin.json").read_bytes())
    orig = (
        folder / "routes.gz"
        if pin["cohort"] not in ("archive", "one_sided")
        else folder.parent.parent / "inputs" / (key + ".gz")
    )
    raw = gzip.decompress((folder / "raw.json.gz").read_bytes())
    route = gzip.decompress(orig.read_bytes())
    meta = orjson.loads((folder / "context.json").read_bytes())
    if (
        sha(raw) != pin["raw"]
        or meta["initial_sha256"] != pin["raw"]
        or sha(route) != pin["route"]
    ):
        raise ValueError(key)
    r = orjson.loads(raw)
    d = orjson.loads(route)
    if (
        r["provenance"].get("matched_replay_positions_used") is not False
        or r["roster"] != d["roster"]
        or len(r["frames"]) != len(d["frames"])
        or any(
            a["round_uid"] != key
            or b["round_uid"] != key
            or a["video_ms"] != b["video_ms"]
            for a, b in zip(r["frames"], d["frames"])
        )
    ):
        raise ValueError(key)
    r["visual_relocations"] = meta["returns"]
    return pin, r, d, meta


def measure(job):
    from .repair import repair

    folder, replay, output = job
    key = folder.name
    pin, raw, route, meta = load_round(folder)
    payload = replay.read_bytes()
    if sha(payload) != pin["replay"]:
        raise ValueError(key)
    rep = orjson.loads(payload)["replayData"]
    rnd = next(r for r in rep["rounds"] if r["roundNum"] == int(key.split("-r")[1]))
    if align(rnd["events"], meta["feed"]["events"]) != pin["sync"]:
        raise ValueError(key)
    if pin["cohort"] in ("archive", "one_sided"):
        # Captures predate derived observations. Recover their timestamps from the
        # frozen direct assignments for expiration only, never for path search.
        times = {
            d["detection_id"] for o in raw["observations"] for d in o["detections"]
        }
        extra = [
            dict(
                video_ms=f["video_ms"],
                view_valid=True,
                detections=[dict(detection_id=did)],
            )
            for f in route["frames"]
            for p in f["players"]
            if p["position_source"] in ("observed", "tracked")
            for did in p["observation_ids"]
            if did not in times
        ]
        withhold_expired_observer_priors(
            route, dict(raw, observations=raw["observations"] + extra)
        )

    def cells():
        return list(compare(rep, rnd, route["frames"], pin["sync"]))

    before = cells()
    original = orjson.dumps(route)
    audit = repair(raw, route, source=meta["source"])
    if any(a["status"] == "applied" for a in audit):
        previous = orjson.loads(original)
        route["provenance"]["experimental_repair"] = dict(
            method="visual_team_corridor", base_sha256=sha(original)
        )
        viewer = []
        for rec in audit:
            if rec["status"] != "applied":
                continue
            uid = rec["uid"]
            slot = next(
                i
                for i, p in enumerate(route["frames"][0]["players"])
                if p["player_uid"] == uid
            )
            seq = []
            for left, right in zip(previous["frames"], route["frames"], strict=True):
                t = left["video_ms"]
                if not rec["start"] <= t <= rec["end"]:
                    continue
                p = left["players"][slot]
                q = right["players"][slot]
                if rec["start"] < t < rec["end"]:
                    assert (
                        q["identity_status"] == "ambiguous" and not q["observation_ids"]
                    )
                    assert q["life_state"] == p["life_state"] == "alive"
                    assert (
                        q["method"]
                        in ("visual_team_corridor", "bounded_excursion_bridge")
                        and len(q["support_ids"]) == 2
                    )
                seq.append([t, p["position"], q["position"]])
            jumps = sum(
                math.dist(a[2], b[2]) > 1e-7 + 0.018 * (b[0] - a[0])
                for a, b in zip(seq, seq[1:])
            )
            if jumps:
                raise ValueError("Repaired segment exceeds motion limit")
            rec.update(jumps=jumps, frames=len(seq) - 2)
            viewer.append(
                dict(
                    uid=uid,
                    name=next(
                        p["name"] for p in route["roster"] if p["player_uid"] == uid
                    ),
                    map_digest=meta["source"]["registration"]["overview_sha256"],
                    seq=seq,
                )
            )
        (output / (key + ".view")).write_bytes(orjson.dumps(viewer))
        candidate = orjson.dumps(route)
        pin["candidate_sha256"] = sha(candidate)
        (output / (key + ".routes.json.gz")).write_bytes(
            gzip.compress(candidate, compresslevel=2, mtime=0)
        )
    elif orjson.dumps(route) != original:
        raise ValueError("Unexpected side effect")
    after = cells()
    changed = []
    counts = Counter(eligible=len(before))
    for p, q in zip(before, after, strict=True):
        if (p["pid"], p["pts"]) != (q["pid"], q["pts"]):
            raise ValueError("Sampling grid changed")
        for k in ["available", "accurate", "severe"]:
            counts[k] += p[k]
            counts["new_" + k] += q[k]
            counts["lost_" + k] += int(p[k] > q[k])
            counts["gained_" + k] += int(p[k] < q[k])
        if p != q:
            changed.append([p, q])
    (output / (key + ".json")).write_bytes(
        orjson.dumps(dict(pin=pin, counts=counts, changes=changed, audit=audit))
    )
    return key, pin["cohort"], counts


def main():
    parser = argparse.ArgumentParser()
    for k in ["work", "catalog", "output"]:
        parser.add_argument(k, type=Path)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    cache = args.work / "cache"
    if args.prepare:
        prepare(args.work.parent, cache)
    paths = {
        r["map_id"]: args.catalog.parent / r["rel_path"]
        for r in map(json.loads, args.catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    if args.prepare:
        prepare_controls(args.work.parent, cache, paths)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [
        (folder, paths[folder.name.split("-r")[0]], args.output)
        for folder in sorted(cache.iterdir())
        if not args.keys or folder.name in args.keys
    ]
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(4) as pool:
        for key, cohort, counts in pool.map(measure, jobs):
            totals[cohort].update(counts)
            print(
                key,
                counts["severe"],
                counts["new_severe"],
                counts["new_accurate"] - counts["accurate"],
                counts["new_available"] - counts["available"],
                flush=True,
            )
    (args.output / "summary.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
