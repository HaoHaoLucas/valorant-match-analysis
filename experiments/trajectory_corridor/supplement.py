"""Supplemental off-anchor scoring. Never used during proposal generation."""

from pathlib import Path
import argparse
import gzip
import orjson
from collections import Counter
from .expanded import inputs, retained, expire, score
from .evaluate import sha
from src.vod_enrichment.trajectory_clock import shifted as shift_sync
from experiments.trajectory_attribution.validation import compare


def support(base, p):
    pid = p["pid"]
    # Pick each peer's temporally nearest snapshot within the same 100 ms band.
    peers = {}
    for row in base:
        other = row["pid"]
        if other == pid or abs(row["rib_ms"] - p["rib_ms"]) > 100:
            continue
        if other not in peers or abs(peers[other]["rib_ms"] - p["rib_ms"]) > abs(
            row["rib_ms"] - p["rib_ms"]
        ):
            peers[other] = row
    agree = sum(r["accurate"] for r in peers.values())
    ok = agree >= 6 and agree >= 0.75 * len(peers)
    return peers, agree, ok


def checked_cells(rep, rnd, route, proposed, sync, window, delta):
    start, end = window["start"], window["end"]
    pid = window["uid"].rsplit("-", 1)[1]
    shifted = shift_sync(sync, delta, first=0, last=rnd["durationMs"])
    base = list(compare(rep, rnd, route["frames"], shifted))
    changed = list(compare(rep, rnd, proposed["frames"], shifted))
    rows = []
    for p, q in zip(base, changed, strict=True):
        if (p["pid"], p["pts"], p["rib_ms"]) != (q["pid"], q["pts"], q["rib_ms"]):
            raise ValueError("Unpaired")
        if (
            p["pid"] != pid
            or not start < p["pts"] < end
            or sync["first"] <= p["rib_ms"] <= sync["last"]
        ):
            continue
        peers, agree, ok = support(base, p)
        rows.append(dict(base=p, after=q, peers=len(peers), agree=agree, eligible=ok))
    return rows


def evaluate(archive, results, catalog, out):
    paths = {
        r["map_id"]: catalog.parent / r["rel_path"]
        for r in map(orjson.loads, catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    report = []
    totals = {dt: Counter() for dt in (-500, 0, 500)}
    for file in sorted(results.glob("*.routes.json.gz")):
        key = file.name.split(".")[0]
        record = orjson.loads((results / (key + ".json")).read_bytes())
        pin = record["pin"]
        if pin["cohort"] == "development":
            continue
        route, _, _ = inputs(archive / key, pin["route"])
        expire(route, retained(route))
        candidate = gzip.decompress(file.read_bytes())
        mid, n = key.split("-r")
        payload = paths[mid].read_bytes()
        if sha(candidate) != pin["candidate_sha256"] or sha(payload) != pin["replay"]:
            raise ValueError(key)
        proposed = orjson.loads(candidate)
        rep = orjson.loads(payload)["replayData"]
        rnd = next(r for r in rep["rounds"] if r["roundNum"] == int(n))
        for a in record["audit"]:
            if a["status"] != "applied":
                continue
            uid = a["uid"]
            rec = dict(key=key, uid=uid, start=a["start"], end=a["end"], cases={})
            report.append(rec)
            if not pin["sync"]:
                continue
            for shift in totals:
                rows = checked_cells(rep, rnd, route, proposed, pin["sync"], a, shift)
                filtered = [r for r in rows if r["eligible"]]
                c, _ = score(
                    [r["base"] for r in filtered], [r["after"] for r in filtered]
                )
                c["considered"] = len(rows)
                totals[shift].update(c)
                rec["cases"][shift] = dict(counts=c, rows=rows)
            print(key, uid, rec["cases"][0]["counts"])
    out.write_bytes(
        orjson.dumps(
            dict(totals=totals, windows=report),
            option=orjson.OPT_NON_STR_KEYS | orjson.OPT_INDENT_2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "results", "catalog", "out"):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
