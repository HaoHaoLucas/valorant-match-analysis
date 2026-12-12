"""Evaluate the restricted retained-observation input across a frozen round inventory."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import gzip
import re
import orjson
from .evaluate import sha
from .repair import repair
from .excursions import repair_excursions
from src.vod_enrichment.trajectory_v2 import withhold_expired_observer_priors
from experiments.trajectory_attribution.validation import align, compare


def retained(route):
    """Only recover measured centers. A missing detector tick cannot be recovered."""
    observations = []
    frames = route["frames"]
    for frame in frames:
        stamp = frame["video_ms"]
        pattern = frame["round_uid"] + f":{stamp:.6f}:"
        ds = {}
        for p in frame["players"]:
            ids = p.get("observation_ids", [])
            if (
                p.get("position_source") not in ("observed", "tracked")
                or p.get("method") != "v2_track_assignment"
                or len(ids) != 1
                or not p.get("position")
            ):
                continue
            did = ids[0]
            if not did.startswith(pattern) or not did[len(pattern) :].isdigit():
                continue
            if did in ds:
                raise ValueError("Duplicate retained owner")
            ds[did] = dict(detection_id=did, center_plot=p["position"])
        if ds:
            observations.append(
                dict(
                    video_ms=stamp,
                    view_valid=frame["view_valid"],
                    cut=frame.get("validity", {}).get("cut", False),
                    detections=list(ds.values()),
                )
            )
    return dict(
        roster=route["roster"],
        frames=frames,
        asset_id=route["asset_id"],
        observations=observations,
        coordinate_space=route["coordinate_space"],
    )


def expire(route, raw):
    # The original archive contains post-solver detections and synthetic
    # portrait observations. Expiration needs their PTS, never their positions.
    anchors = {}
    needed = set()
    for f in route["frames"]:
        for p in f["players"]:
            if p.get("position_source") in ("observed", "tracked"):
                for did in p.get("observation_ids", ()):
                    anchors[did] = f["video_ms"]
            if (
                p.get("method") == "v2_last_or_next_location"
                and p.get("position_source") == "prior_only"
            ):
                needed.update(p["support_ids"])
    native = {f"{f['video_ms']:.6f}": f["video_ms"] for f in route["frames"]}
    for did in needed - anchors.keys():
        stamps = [s for s in did.split(":") if s in native]
        if len(stamps) != 1:
            raise ValueError(f"Missing support time {did}")
        anchors[did] = native[stamps[0]]
    times = [
        dict(video_ms=anchors[k], view_valid=True, detections=[dict(detection_id=k)])
        for k in needed
    ]
    withhold_expired_observer_priors(route, dict(raw, observations=times))


def inputs(folder, pin):
    key = folder.name
    data = orjson.loads((folder / "done.json").read_bytes())

    def checked(name):
        payload = (folder / name).read_bytes()
        if sha(payload) != data["files"][name]:
            raise ValueError(key + " " + name)
        return payload

    feed = orjson.loads(checked("feed.json"))
    receipt = orjson.loads(checked("receipt.json"))
    payload = gzip.decompress(checked("routes.json.gz"))
    if sha(payload) != pin or receipt["routes_sha256"] != pin:
        raise ValueError("Changed route " + key)
    route = orjson.loads(payload)
    if not (
        receipt["pipeline"] == "v2"
        and receipt["round_uid"] == feed["round_uid"] == key
        and route["provenance"]["upstream"]["media_sha256"] == receipt["media_sha256"]
        and route["provenance"]["upstream"].get("matched_replay_positions_used")
        is False
        and len(route["frames"]) == receipt["native_frames"]
        and all(f["round_uid"] == key for f in route["frames"])
        and not receipt.get("minimap_team_uid")
    ):
        raise ValueError("Unexpected provenance " + key)
    return route, feed, dict(registration=receipt["registration"])


def score(before, after):
    counts = Counter(eligible=len(before))
    changes = []
    for p, q in zip(before, after, strict=True):
        if (p["pid"], p["rib_ms"], p["pts"]) != (q["pid"], q["rib_ms"], q["pts"]):
            raise ValueError("grid")
        for label in ("accurate", "available", "severe"):
            counts[label] += p[label]
            counts["new_" + label] += q[label]
            counts["lost_" + label] += int(p[label] > q[label])
            counts["gained_" + label] += int(q[label] > p[label])
        if p != q:
            changes.append((p, q))
    counts["changed"] = len(changes)
    return counts, changes


def archived_observations(directory, route, *, archive=None):
    folder = (
        archive if archive is not None else directory.parent / "additional"
    ) / directory.name
    data = gzip.decompress((folder / "raw.json.gz").read_bytes())
    raw = orjson.loads(data)
    current, previous = [
        orjson.loads((p / "receipt.json").read_bytes()) for p in (directory, folder)
    ]
    for field in (
        "round_uid",
        "media_sha256",
        "config_sha256",
        "models_sha256",
        "registration",
        "native_frames",
        "minimap_team_uid",
    ):
        if current[field] != previous[field]:
            raise ValueError((directory.name, field))
    if (
        raw["provenance"].get("matched_replay_positions_used") is not False
        or raw["roster"] != route["roster"]
        or raw["asset_id"] != route["asset_id"]
    ):
        raise ValueError("Unexpected visual evidence")
    for o in raw["observations"]:
        prefix = f"{directory.name}:{o['video_ms']:.6f}:"
        o["detections"] = [
            d
            for d in o["detections"]
            if d["detection_id"].startswith(prefix)
            and d["detection_id"][len(prefix) :].isdigit()
        ]
    return raw, sha(data)


def run(job):
    directory, entry, reference, destination, mode = job
    key = directory.name
    route, feed, source = inputs(directory, entry["route"])
    raw = retained(route)
    expire(route, raw)
    if mode == "detector":
        raw, entry["detector_sha256"] = archived_observations(directory, route)
    payload = reference.read_bytes()
    rep = orjson.loads(payload)["replayData"]
    rnd = next(r for r in rep["rounds"] if r["roundNum"] == int(key.split("-r")[1]))
    sync = align(rnd["events"], feed["events"])
    pin = dict(entry, replay=sha(payload), sync=sync)

    def cells():
        return list(compare(rep, rnd, route["frames"], sync)) if sync else []

    before = cells()
    audit = (
        repair_excursions(raw, route, source)
        if mode == "excursion"
        else repair(raw, route, source=source)
    )
    after = cells()
    counts, changes = score(before, after)
    applied = [a for a in audit if a["status"] == "applied"]
    counts.update(
        rounds=1,
        scored_rounds=int(bool(before)),
        aligned=int(bool(sync)),
        applied=len(applied),
        changed_rounds=int(bool(changes)),
    )
    if applied:
        route["provenance"]["experimental_repair"] = dict(
            arm=mode, archived_route_sha256=entry["route"]
        )
        candidate = orjson.dumps(route)
        pin["candidate_sha256"] = sha(candidate)
        (destination / (key + ".routes.json.gz")).write_bytes(
            gzip.compress(candidate, compresslevel=1, mtime=0)
        )
    record = dict(pin=pin, counts=counts, changes=changes, audit=audit)
    (destination / (key + ".json")).write_bytes(orjson.dumps(record))
    return key, entry["cohort"], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["archive", "lock", "catalog", "output"]:
        parser.add_argument(k, type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument(
        "--mode", choices=["excursion", "detector", "retained"], default="excursion"
    )
    parser.add_argument("--additional", type=Path)
    args = parser.parse_args()
    lock = orjson.loads(args.lock.read_bytes())
    paths = {
        r["map_id"]: args.catalog.parent / r["rel_path"]
        for r in map(orjson.loads, args.catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    jobs = []
    if args.mode == "detector" and not args.additional:
        parser.error("Specify the preselected detector round list")
    extra = (
        set(orjson.loads(args.additional.read_bytes())["keys"])
        if args.additional
        else None
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for key, cohort in lock["cohorts"].items():
        if not re.fullmatch(r"\d+-m\d+-r\d+", key):
            raise ValueError(key)
        if args.development and cohort != "development":
            continue
        if extra is not None and key not in extra:
            continue
        jobs.append(
            (
                args.archive / key,
                dict(cohort=cohort, route=lock["sha"][key]),
                paths[key.split("-r")[0]],
                args.output,
                args.mode,
            )
        )
    if not jobs or (extra is not None and len(extra) != len(jobs)):
        raise ValueError("Missing rounds")
    totals = defaultdict(Counter)
    series = defaultdict(Counter)
    with ProcessPoolExecutor(3) as executor:
        for key, cohort, counts in executor.map(run, jobs):
            totals[cohort].update(counts)
            series[cohort + ":" + key.split("-")[0]].update(counts)
            print(key, cohort, counts["applied"], counts["changed"], flush=True)
    result = dict(
        lock=sha(args.lock.read_bytes()),
        mode=args.mode,
        additional=sha(args.additional.read_bytes()) if args.additional else None,
        totals=totals,
        series=series,
    )
    (args.output / "summary.json").write_bytes(
        orjson.dumps(result, option=orjson.OPT_INDENT_2)
    )


if __name__ == "__main__":
    main()
