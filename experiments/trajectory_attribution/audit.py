"""Audit severe samples on archived checkpoint evidence, before broadcast repairs."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import tarfile
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from src.vod_enrichment import trajectory_v2 as v


def remaining(path):
    by_round = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["residual"] <= 10:
                continue
            if r["method"] == "v2_last_or_next_location":
                time = r["ends"][0][0]
                p = dict(
                    method=r["method"],
                    position_source=r["source"],
                    support_ids=r["ids"],
                )
                raw = dict(
                    minimap_team_uid=r["scope"],
                    frames=[
                        dict(
                            video_ms=time,
                            view_valid=True,
                            players=[dict(life_state="unknown")],
                        )
                    ],
                    observations=[
                        dict(
                            video_ms=time,
                            view_valid=True,
                            detections=[dict(detection_id=r["ids"][0])],
                        )
                    ],
                )
                if v.withhold_expired_observer_priors(
                    dict(frames=[dict(video_ms=r["pts"], players=[p])]), raw
                ):
                    continue
            by_round[r["key"]][r["pid"], tuple(r["ids"])].append(r)
    return by_round


def build(raw, key):
    roster, times, rows, epochs, views, batches, anchors = v.prepare(
        raw, pure_scores=True
    )
    v.apply_identity_conflicts(raw, batches, epochs, anchors, v.MAX_SAMPLE_GAP, v.SPEED)
    v.bracketed_groups(batches, epochs, anchors, roster)
    tracks = v.build_tracks(batches, views, epochs)
    candidates = v.frame_candidates(
        tracks, roster, epochs, anchors, additive=True, weighted=True
    )
    # The frozen diagnostic corpus has one known pathological clique-presolve case.
    # Use the same objective and constraints. Record this exception on every affected trace.
    milp = v.milp

    def optimize(*args, options, **kwargs):
        return milp(*args, options={**options, "presolve": False}, **kwargs)

    with patch.object(v, "milp", optimize if key == "134-m3-r008" else milp):
        chosen = v.assign(tracks, candidates, epochs, speed_window=2000)
    options = defaultdict(dict)
    for k, uid, score in candidates:
        options[k][uid] = score
    admission = {
        s.did: (k, options[k], chosen.get(k, (None,))[0], s.members)
        for k, track in enumerate(tracks)
        for s in track.samples
    }
    return admission, {
        t: {u: e[i] is not None for u, e in epochs.items()} for i, t in enumerate(times)
    }


def checkpoint(archive, key):
    data = gzip.decompress(archive.extractfile(f"initial/{key}/raw.json.gz").read())
    meta = json.load(archive.extractfile(f"initial/{key}/context.json"))
    if hashlib.sha256(data).hexdigest() != meta["initial_sha256"]:
        raise ValueError(f"Corrupt detector archive for {key}")
    if (
        meta["scope"] is not None
        or meta["scoring"] != "weighted_sum"
        or meta["speed_window"] != 2000
    ):
        raise ValueError(f"Unsupported historical configuration for {key}")
    return json.loads(data), meta


def nearest(times, time):
    i = bisect_left(times, time)
    return min(times[max(0, i - 1) : i + 1], key=lambda t: abs(t - time))


def inspect_point(time, ref, uid, team, times, obs, admission, live, *, isolated=None):
    t = nearest(times, time)
    frame = obs[t]
    out = dict(time=time, detector_pts=t, reference=ref, isolated=isolated)
    if ref is None or abs(t - time) > 75:
        return dict(out, stage="unlinked")
    if not frame.get("view_valid") or frame.get("cut") or not live[t][uid]:
        return dict(out, stage="view_or_life")
    close = [d for d in frame["detections"] if math.dist(d["center_plot"], ref) <= 2.5]
    out["nearby"] = len(close)
    if not close:
        return dict(out, stage="no_retained_center")
    if len(close) != 1 or isolated is False:
        return dict(out, stage="crowd")
    (d,) = close
    did = d["detection_id"]
    scores = d.get("visual_identity_scores", d.get("identity_scores", {}))
    out.update(
        detection_id=did,
        xy=d["center_plot"],
        team=d.get("visual_team_uid"),
        expected_team=team,
        uid_score=scores.get(uid, 0),
        top_uid=max(scores, key=scores.get, default=None),
    )
    if did not in admission:
        return dict(out, stage="no_track")
    k, options, owner, members = admission[did]
    out.update(track=k, candidates=options, owner=owner, members=sorted(members))
    if members:
        stage = "shared"
    elif out["team"] and out["team"] != team:
        stage = "team_disagreement"
    elif uid not in options:
        stage = "uid_not_admitted" if out["top_uid"] == uid else "portrait_disagreement"
    elif owner != uid:
        stage = "unclaimed" if owner is None else "other_owner"
    else:
        stage = "owned"
    return dict(out, stage=stage)


def diagnose(ends, points):
    # These are observable symptoms at the first auditable stage, never inferred detector causes.
    if any(not e["same_anchor"] for e in ends):
        return "unmatched_archived_anchor"
    errors = [e.get("endpoint_error") for e in ends]
    if all(e is not None and e <= 3 for e in errors):
        return "unsupported_motion_between_accurate_anchors"
    bad = [e["probe"]["stage"] for e in ends if e.get("endpoint_error", 0) > 3]
    if bad:
        return "anchor:" + "+".join(sorted(set(bad)))
    return "sample:" + "+".join(sorted({p["stage"] for p in points}))


def ownership(ends):
    """Separate upstream identity votes from propagated ownership at verified support IDs."""
    if any(not e["same_anchor"] for e in ends):
        return "unmatched_anchor"
    by_error = sorted(
        (e for e in ends if e.get("endpoint_error", 0) > 3),
        key=lambda e: e["endpoint_error"],
        reverse=True,
    )
    if not by_error:
        if all("endpoint_error" in e for e in ends):
            return "motion_only"
        return "unverified_endpoint"
    return by_error[0]["support_stage"]


def inspect_support(d, uid, selected):
    if d is None:
        return dict(support_stage="unmatched_anchor")
    votes = d.get("visual_identity_scores", d.get("identity_scores", {}))
    best = max(votes.values(), default=0)
    score = votes.get(uid, 0)
    if selected != uid:
        stage = "ownership_changed"
    elif score == best and score > 0 and sum(v == best for v in votes.values()) == 1:
        stage = "visual_top_uid"
    elif best > 0 and score < best:
        stage = "track_overrides_visual"
    else:
        stage = "track_without_unique_vote"
    return dict(
        support_stage=stage,
        target_vote=score,
        highest_vote=best,
        top_uids=[u for u, value in votes.items() if value == best and value > 0],
        team_vote=d.get("visual_team_uid"),
    )


def audit(artifacts, output):
    ledger = artifacts / "trajectory-gap-blind-20261212/samples.jsonl.gz"
    by_round = remaining(ledger)
    chain = artifacts / "trajectory-chain-npIWz9DX"
    archive = artifacts / "trajectory-long-gap-a-native-20261211/initial-evidence.tar"
    previous = {
        (r["round"], tuple(json.loads(r["support_ids"]))): r["assisted_stage"]
        for r in csv.DictReader(
            (chain / "gap-attribution.csv").read_text().splitlines()
        )
    }
    refs = {
        (r["key"], r["pid"], e["pts"]): e
        for line in (chain / "endpoint-trace.jsonl").read_bytes().splitlines()
        if (r := json.loads(line))["bad"]
        for e in r["ends"]
    }
    probes = output / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    result = []
    with tarfile.open(archive) as f:
        for key, groups in sorted(by_round.items()):
            print(key, flush=True)
            raw, meta = checkpoint(f, key)
            raw["visual_relocations"] = meta["returns"]
            admission, live = build(raw, key)
            teams = {p["player_uid"]: p["team_uid"] for p in raw["roster"]}
            obs = {o["video_ms"]: o for o in raw["observations"]}
            times = sorted(obs)
            centers = {
                (t, d["detection_id"]): d
                for t, o in obs.items()
                for d in o["detections"]
            }
            details = []
            for (pid, ids), group in groups.items():
                r = group[0]
                uid = raw["map_uid"] + "-" + pid
                points = [
                    inspect_point(
                        s["pts"], s["ref"], uid, teams[uid], times, obs, admission, live
                    )
                    for s in group
                ]
                ends = []
                for did, (t, status, xy) in zip(ids, r["ends"], strict=True):
                    e = refs[key, pid, t]
                    det = centers.get((t, did))
                    actual = det["center_plot"] if det else None
                    selected = admission.get(did, (0, 0, None))[2]
                    same = actual is not None and math.dist(actual, xy) <= 0.01
                    p = inspect_point(
                        t,
                        e.get("reference"),
                        uid,
                        teams[uid],
                        times,
                        obs,
                        admission,
                        live,
                        isolated=e.get("isolated"),
                    )
                    ends.append(
                        dict(
                            **e,
                            detection_id=did,
                            same_anchor=same,
                            probe=p,
                            checkpoint_center=actual,
                            checkpoint_owner=selected,
                            **inspect_support(det, uid, selected),
                        )
                    )
                info = dict(
                    key=key,
                    name=r["name"],
                    uid=uid,
                    source=r["source"],
                    count=len(group),
                    first=min(s["pts"] for s in group),
                    last=max(s["pts"] for s in group),
                    old=previous[key, ids],
                    first_observable=diagnose(ends, points),
                    ownership=ownership(ends),
                    support_ids=list(ids),
                    sample_stages=dict(Counter(p["stage"] for p in points)),
                )
                result.append(info)
                details.append(
                    dict(
                        **info,
                        samples=points,
                        endpoints=ends,
                        forced_no_presolve=key == "134-m3-r008",
                        initial_sha256=meta["initial_sha256"],
                    )
                )
            (probes / (key + ".json")).write_text(
                json.dumps(details, indent=2), encoding="utf-8"
            )
    summary = dict(
        groups=len(result),
        severe=sum(i["count"] for i in result),
        rounds=len(by_round),
        stages=Counter(i["first_observable"] for i in result),
        ownership=Counter(i["ownership"] for i in result),
        records=result,
    )
    print(summary["stages"])
    (output / "groups.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    audit(**vars(parser.parse_args()))
