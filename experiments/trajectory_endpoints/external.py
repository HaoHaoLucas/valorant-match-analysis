"""Check the unmodified video-only alarms against the archived validation windows."""

import argparse
from collections import defaultdict
import hashlib
import json
import gzip
from pathlib import Path

from experiments.trajectory_attribution.validation import check_source, compare, align
from experiments.trajectory_evidence.checkpoints import initial
from experiments.trajectory_endpoints.study import (
    alarms,
    risk,
    METHODS,
    ARMS,
    alternatives,
    bridge,
    evidence,
    match,
    score,
    timeline,
)
from src.team_analysis.minimap import rib_to_broadcast_plot


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def severe_case(raw, replay, rnd, sync, cell, ids):
    """Localize already known severe errors. Do not pool these selected cases with controls."""
    ref = timeline(replay, rnd, sync)
    pid = cell["pid"]
    snaps = sorted(
        (
            e["t"],
            rib_to_broadcast_plot(
                e["pos"]["x"], e["pos"]["y"], replay["bounds"], replay["map"]
            ),
        )
        for e in rnd["events"]
        if e["type"] == "snapshot" and str(e["actorId"]) == pid
    )
    (i,) = [j for j, (t, xy) in enumerate(snaps) if t == cell["rib_ms"]]
    target = dict(before=snaps[i - 1][1], ref=snaps[i][1], after=snaps[i + 1][1])
    detected = {
        d["detection_id"]: o for o in raw["observations"] for d in o["detections"]
    }
    choices = []
    for did in ids:
        o = detected[did]
        t = o["video_ms"]
        refs = ref(t)
        if pid not in refs:
            return dict(status="missing_reference")
        by_id = {d["detection_id"]: d for d in o["detections"]}
        boxes = {k: d["center_plot"] for k, d in by_id.items()}
        c = alternatives(pid, did, boxes[did], refs, boxes, match(refs, boxes, 2.5))
        c.update(
            evidence(
                by_id[did],
                by_id.get(c["replacement"]),
                raw["map_uid"] + "-" + pid,
                refs,
                boxes,
                pid,
                2.5,
            )
        )
        choices.append(dict(c, video_ms=t, did=did))
    result = dict(status="paired", ends=choices)
    for arm in ARMS:
        result[arm] = score(
            bridge(
                [(c["video_ms"],) for c in choices],
                cell["pts"],
                [c[arm] for c in choices],
            ),
            target,
        )
    return result


def probe_round(key, raw, route, cells, replay, rnd, sync):
    probe = risk(raw)
    index = {
        d["detection_id"]: o["video_ms"]
        for o in raw["observations"]
        for d in o["detections"]
    }
    frames = {f["video_ms"]: f for f in route["frames"]}
    for r in cells:
        if not r["available"]:
            continue
        uid = raw["map_uid"] + "-" + r["pid"]
        (player,) = [p for p in frames[r["pts"]]["players"] if p["player_uid"] == uid]
        ids = player.get("support_ids") or player["observation_ids"]
        supported = player["method"] in METHODS
        probes = (
            [probe(index[did], uid, did) if did in index else None for did in ids]
            if supported
            else []
        )
        row = dict(
            key=key,
            uid=uid,
            pts=r["pts"],
            group=json.dumps([key, uid, ids]),
            method=player["method"],
            baseline=dict(error=r["err"], residual=r["residual"]),
            probes=probes,
            complete=bool(probes) and all(probes),
        )
        if row["complete"] and r["severe"]:
            row["case"] = severe_case(raw, replay, rnd, sync, r, ids)
        yield row


def run(root, catalog, output):
    base = root / "trajectory-evidence-v3"
    work = base / "attribution"
    scored = work / "scored"
    registry = json.loads((scored / "validation.json").read_bytes())
    freeze = work / "validation-freeze.json"
    if digest(freeze) != registry["freeze_sha256"]:
        raise ValueError("Invalid freeze")
    paths = {
        r["map_id"]: catalog.parent / r["rel_path"]
        for r in map(json.loads, catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    groups = defaultdict(list)
    output.mkdir(parents=True, exist_ok=False)
    for key, info in registry["windows"].items():
        if info["status"] != "scored":
            continue
        cohort = info["cohort"]
        fresh = cohort == "fresh_rounds"
        folder = (
            (work if fresh else root / "trajectory-gap-blind-20261212/corrected")
            / "initial"
            / key
        )
        path = (work / "fresh-routes" if fresh else base / "baseline") / (
            key + ".routes.json.gz"
        )
        mid, n = key.split("-r")
        source = paths[mid]
        context = json.loads((folder / "context.json").read_bytes())
        if (
            digest(path) != info["routes_sha256"]
            or digest(source) != info["source_sha256"]
            or context["initial_sha256"] != info["checkpoint_sha256"]
        ):
            raise ValueError("Changed source " + key)
        raw, meta, _ = initial(folder)
        data = json.loads(gzip.decompress(path.read_bytes()))
        check_source(
            raw, data, context, key, json.loads(freeze.read_bytes()) if fresh else None
        )
        raw["visual_relocations"] = meta["returns"]
        replay = json.loads(source.read_bytes())["replayData"]
        (rnd,) = [r for r in replay["rounds"] if r["roundNum"] == int(n)]
        sync = align(rnd["events"], context["feed"]["events"])
        cells = list(compare(replay, rnd, data["frames"], sync))
        if sync != info["sync"] or cells != json.loads(
            (scored / (key + ".cells.json")).read_bytes()
        ):
            raise ValueError("Changed reference scores " + key)
        groups[cohort].extend(probe_round(key, raw, data, cells, replay, rnd, sync))
        print(key, len(cells), flush=True)
    report = dict(
        validation_sha256=digest(scored / "validation.json"), status=registry["status"]
    )
    for cohort, rows in groups.items():
        eligible = [r for r in rows if r["complete"]]
        if len(rows) != registry["totals"][cohort]["available"]:
            raise ValueError("Changed denominator")
        report[cohort] = dict(
            total=len(rows),
            complete=len(eligible),
            severe=sum(r["baseline"]["residual"] > 10 for r in rows),
            eligible_severe=sum(r["baseline"]["residual"] > 10 for r in eligible),
            alarms=alarms(eligible),
        )
        with gzip.open(
            output / (cohort + ".jsonl.gz"), "wt", encoding="utf-8"
        ) as stream:
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=stream)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "catalog", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
