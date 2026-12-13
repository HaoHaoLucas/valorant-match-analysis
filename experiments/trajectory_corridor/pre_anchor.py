"""Audit all additional rounds before the first aligned kill, including missed cases."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path

import orjson

from src.vod_enrichment.trajectory_clock import shifted as shift_sync
from experiments.trajectory_attribution.validation import align, compare
from .expanded import inputs, retained, expire, score, sha
from .supplement import support


def assess(before, after):
    """Gate both arms by the other players on the unmodified trajectory."""
    score(before, after)
    ordered = sorted(before, key=lambda r: r["rib_ms"])
    times = [r["rib_ms"] for r in ordered]
    selected = []
    for i, p in enumerate(before):
        t = p["rib_ms"]
        band = ordered[bisect_left(times, t - 100) : bisect_right(times, t + 100)]
        _, _, ok = support(band, p)
        if ok:
            selected.append(i)
    counts, changes = score([before[i] for i in selected], [after[i] for i in selected])
    counts.update(considered=len(before), scored_rounds=int(bool(selected)))
    residual = [after[i] for i in selected if after[i]["severe"]]
    return dict(counts=counts, changes=changes, remaining=residual)


def run(job):
    folder, record, reference, expected = job
    key = folder.name
    pin = orjson.loads(record.read_bytes())["pin"]
    if (pin["route"], pin["cohort"]) != expected:
        raise ValueError(key)
    route, feed, _ = inputs(folder, pin["route"])
    payload = reference.read_bytes()
    if sha(payload) != pin["replay"]:
        raise ValueError(key)
    replay = orjson.loads(payload)["replayData"]
    rnd = next(r for r in replay["rounds"] if r["roundNum"] == int(key.split("-r")[1]))
    sync = align(rnd["events"], feed["events"])
    if sync != pin["sync"]:
        raise ValueError(key)
    if not sync:
        return key, dict(counts=dict(unaligned=1))
    expire(route, retained(route))

    def cells(data):
        return [
            p
            for p in compare(replay, rnd, data["frames"], shift_sync(sync, first=0))
            if p["rib_ms"] < sync["first"]
        ]

    before = cells(route)
    after = before
    if "candidate_sha256" in pin:
        candidate = gzip.decompress(record.with_suffix(".routes.json.gz").read_bytes())
        if sha(candidate) != pin["candidate_sha256"]:
            raise ValueError(key)
        after = cells(orjson.loads(candidate))
    return key, assess(before, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "lock", "results", "catalog", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    paths = {
        r["map_id"]: args.catalog.parent / r["rel_path"]
        for r in map(orjson.loads, args.catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    lock = args.lock.read_bytes()
    summary = orjson.loads((args.results / "summary.json").read_bytes())
    if (
        summary["lock"] != sha(lock)
        or summary["additional"]
        or summary["mode"] != "excursion"
    ):
        raise ValueError("Expected the complete frozen excursion run")
    frozen = orjson.loads(lock)
    jobs = [
        (
            args.archive / key,
            args.results / (key + ".json"),
            paths[key.split("-r")[0]],
            (frozen["sha"][key], cohort),
        )
        for key, cohort in frozen["cohorts"].items()
        if cohort != "development"
    ]
    total = Counter(rounds=len(jobs))
    rounds = {}
    with ProcessPoolExecutor(3) as pool:
        for key, result in pool.map(run, jobs):
            rounds[key] = result
            total.update(result["counts"])
            if len(rounds) % 25 == 0:
                print(len(rounds), flush=True)
    print(total)
    with args.output.open("xb") as fp:
        fp.write(
            orjson.dumps(
                dict(lock=sha(lock), totals=total, rounds=rounds),
                option=orjson.OPT_INDENT_2,
            )
        )


if __name__ == "__main__":
    main()
