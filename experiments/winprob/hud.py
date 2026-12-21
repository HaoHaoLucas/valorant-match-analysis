"""Offline HUD experiment. A reading is usable only after its entire time window."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from src.lightgbm.protocol import KEYS, file_digest
from src.vod_enrichment.alignment import segments_from

from .data import load, read, write
from .evaluation import compare, deployed_oof, selection

try:
    from orjson import loads as decode
except ImportError:
    from json import loads as decode

METRICS = ("ult_fraction", "ready", "ability_charges")
FEATURES = [f"{side}_{m}_{stat}" for side in ("atk", "def") for m in METRICS for stat in ("sum", "observed")]
MIN_CONFIDENCE = 0.9
MAX_AGE_MS = 2000.0


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def usable_resource(item):
    score = item.get("confidence")
    return (
        item.get("reason") in (None, "")
        and item.get("source", "video") == "video"
        and (item.get("verified") is True or (finite(score) and MIN_CONFIDENCE <= score <= 1.0))
    )


def resources(slot):
    ult = slot.get("ultimate") or {}
    if usable_resource(ult):
        have, need = ult.get("points"), ult.get("required")
        if finite(have) and finite(need) and 0 < need and 0 <= have <= need:
            yield "ult_fraction", have / need
        if type(ult.get("ready")) is bool:
            yield "ready", float(ult["ready"])
    abilities = slot.get("abilities") or {}
    values = [
        v["charges"]
        for v in abilities.values()
        if v and v.get("ability_id") and usable_resource(v) and finite(v.get("charges")) and v["charges"] >= 0
    ]
    if values:
        yield "ability_charges", sum(values)


def observation_time(item, alignment, *, segments=None):
    win = item.get("action_window") or {}
    if item.get("phase") != "live" or not win:
        return None, "not_live_or_unmapped"
    bounds = [alignment, win]
    segment_error = 0.0
    if alignment.get("segments"):
        if segments is None:
            segments = segments_from(alignment["segments"])
        pts = item.get("video_ms")
        if not finite(pts):
            return None, "not_live_or_unmapped"
        segment = next((s for s in segments if s.video_start_ms <= pts < s.video_end_ms), None)
        if segment is None or segment.kind != "live":
            return None, "not_live_or_unmapped"
        if not finite(win.get("action_ms")) or abs(segment.action_time(pts) - win["action_ms"]) > 1e-6:
            return None, "window_center_mismatch"
        bounds.append(vars(segment))
        segment_error = segment.error_ms
    delays = [d["latency_uncertainty_ms"] for d in bounds if d.get("latency_uncertainty_ms") is not None]
    fits = [d["clock_fit_error_ms"] for d in bounds if d.get("clock_fit_error_ms") is not None]
    if not delays or any(not finite(v) or v < 0 for v in delays):
        return None, "unknown_latency"
    if any(not finite(v) or v < 0 for v in fits):
        return None, "invalid_clock_error"
    if not (alignment.get("same_layout_replay_fully_verified") is True or item.get("verified_live") is True):
        return None, "unverified_live_segment"
    end, t, error = win.get("end_ms"), win.get("action_ms"), win.get("error_ms")
    minimum_error = max(segment_error, max(delays) + max(fits, default=0.0))
    if (
        not all(finite(v) for v in (end, t, error))
        or t < 0
        or error < 0
        or error + 1e-6 < minimum_error
        or end + 1e-6 < t + error
    ):
        return None, "unbounded_window"
    return max(end, t + error), None


def identity_conflict(slot):
    # The merge producer canonicalizes slot.agent even when the observed portrait disagrees.
    method = slot.get("identity_method")
    if not isinstance(method, str) or not method or "conflict" in method:
        return True
    fields = {"agent", "identity", "name", "team", "team_uid", "player_uid", "rib_player_id"}
    return any(item.get("field") in fields for item in slot.get("differences") or [])


def project_round(doc, rows, audit):
    """Never backfill, interpolate, use corrected future slots or read winner/kill history."""
    counts = Counter(p.get("player_uid") for p in doc["roster"])
    members = {
        p["player_uid"]: p
        for p in doc["roster"]
        if p.get("player_uid")
        and counts[p["player_uid"]] == 1
        and p.get("roster_status") == "sources_agree"
        and p.get("rib_team") in ("A", "B")
    }
    times = rows.action_ms.to_numpy(float)
    attack = rows.attacker.iat[0]
    samples = []
    segments = segments_from(doc["alignment"].get("segments") or [])
    for item in doc["timeline"]:
        audit["frames"] += 1
        available, reason = observation_time(item, doc["alignment"], segments=segments)
        if reason:
            audit[reason] += 1
            continue
        slots = item.get("slots", [])
        freq = Counter(s.get("player_uid") for s in slots)
        for slot in slots:
            uid = slot.get("player_uid")
            player = members.get(uid)
            if (
                not player
                or freq[uid] != 1
                or slot.get("correction")
                or identity_conflict(slot)
                or player.get("agent") != slot.get("agent")
                or player.get("team_uid") != slot.get("team_uid")
            ):
                audit["ambiguous_slots"] += 1
                continue
            side = "atk" if player["rib_team"] == attack else "def"
            for key, value in resources(slot):
                samples.append((available, uid, side, key, value))
    out = np.full((len(rows), len(FEATURES)), np.nan, np.float32)
    if samples:
        audit["accepted_readings"] += len(samples)
        samples.sort(key=lambda x: x[0])
        last, j = {}, 0
        for i in np.argsort(times):
            while j < len(samples) and samples[j][0] <= times[i]:
                end, uid, side, key, value = samples[j]
                last[uid, key] = (end, side, value)
                j += 1
            values = Counter()
            for (_, key), (end, side, value) in last.items():
                if times[i] - end <= MAX_AGE_MS:
                    values[f"{side}_{key}_sum"] += value
                    values[f"{side}_{key}_observed"] += 1
            if values:
                out[i] = [values[k] for k in FEATURES]
    return out


def project(run, inputs):
    frame = load(run)
    by_round = frame.groupby(KEYS[:2], sort=False).indices
    hashes = read(run / "rib" / "inputs.json")["maps"]
    audit, statuses, seen, tables = Counter(), Counter(), {}, []
    for path in inputs:
        manifest = read(path)
        if file_digest(path.parent / "run-manifest.json") != manifest["manifest_sha256"]:
            raise ValueError("HUD manifest digest mismatch")
        for record in manifest["rounds"]:
            mid, rn = record["map_id"], int(record["round_num"])
            key = mid, rn
            if key not in by_round:
                audit["outside_development_rounds"] += 1
                continue
            if key in seen:
                if seen[key] != record["sha256"]:
                    raise ValueError("conflicting duplicate HUD round")
                continue
            if hashes[mid] != manifest["sources"][mid]["rib_sha256"]:
                raise ValueError("HUD analysis uses a different replay")
            child = (path.parent / record["path"]).resolve()
            if not child.is_relative_to(path.parent.resolve()):
                raise ValueError("invalid HUD evidence path")
            blob = child.read_bytes()
            if hashlib.sha256(blob).hexdigest() != record["sha256"]:
                raise ValueError("HUD evidence digest mismatch")
            doc = decode(blob)
            del blob
            if (doc["map_id"], doc["round_num"]) != key:
                raise ValueError("wrong HUD round")
            seen[key] = record["sha256"]
            statuses[doc["alignment"]["status"]] += 1
            rows = frame.iloc[by_round[key]]
            values = project_round(doc, rows, audit)
            del doc
            out = rows[KEYS].copy()
            out[FEATURES] = values
            tables.append(out)
            print(f"HUD {mid} r{rn}, covered {np.isfinite(values[:, 0]).sum()}/{len(rows)}", flush=True)
    data = pd.concat(tables) if tables else pd.DataFrame(columns=KEYS + FEATURES)
    have = data[FEATURES].notna().all(axis=1)
    path = run / "hud" / "reads.parquet"
    path.parent.mkdir(exist_ok=True)
    data.loc[have].to_parquet(path, index=False)
    write(
        path.with_suffix(".json"),
        {
            "inputs": [file_digest(p) for p in inputs],
            "manifest": file_digest(run / "manifest.json"),
            "sha256": file_digest(path),
            "alignment_status": dict(statuses),
            "audit": dict(audit),
            "series": sorted(set(frame.series_id.loc[data.index])),
            "rounds": len(seen),
            "inspected_ticks": len(data),
            "covered_ticks": int(have.sum()),
            "min_confidence": MIN_CONFIDENCE,
            "max_age_ms": MAX_AGE_MS,
        },
    )


def matched(frame, base, x):
    """A fixed tree offset plus an L2-regularized correction from earlier HUD folds."""
    folds = frame.validation_fold.fillna(0).to_numpy(int)
    available = np.isfinite(x).all(axis=1) & frame.tier.eq("VCT").to_numpy() & (folds > 0)
    pred = np.full(len(frame), np.nan)
    trace = []
    for fold in sorted(set(folds[available])):
        tr, va = available & (folds < fold), available & (folds == fold)
        if not tr.any() or frame.y[tr].nunique() < 2:
            continue
        if frame.start_date[tr].max() >= frame.start_date[va].min():
            raise ValueError("HUD folds are not forward")
        rows = frame.loc[tr]
        weights = 1.0 / rows.groupby(KEYS[:2]).y.transform("size").to_numpy(float)
        offset = logit(np.clip(base[tr], 1e-6, 1 - 1e-6))
        y = rows.y.to_numpy(float)

        def objective(beta):
            z = offset + x[tr] @ beta
            return (
                np.sum(weights * (np.logaddexp(0, z) - y * z)) + 0.5 * beta @ beta,
                x[tr].T @ (weights * (expit(z) - y)) + beta,
            )

        fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise ValueError("failed HUD fit")
        start = time.perf_counter()
        pred[va] = expit(logit(np.clip(base[va], 1e-6, 1 - 1e-6)) + x[va] @ fit.x)
        trace.append(
            {
                "fold": int(fold),
                "fit": int(tr.sum()),
                "eval": int(va.sum()),
                "predict_s": time.perf_counter() - start,
            }
        )
    return pred, trace


def evaluate(run, base, *, joint=False, rib_reference=None):
    frame = load(run)
    path = run / "hud" / "reads.parquet"
    stats = read(path.with_suffix(".json"))
    if stats["sha256"] != file_digest(path) or stats["manifest"] != file_digest(run / "manifest.json"):
        raise ValueError("stale HUD table")
    table = pd.read_parquet(path)
    x = frame[KEYS].merge(table, on=KEYS, how="left", validate="one_to_one")[FEATURES].to_numpy(float)
    if np.isfinite(x).all(axis=1).sum() != len(table):
        raise ValueError("HUD reads outside grid")
    ref = deployed_oof(run, base, frame)
    pred, trace = matched(frame, ref, x)
    mask = selection(frame) & np.isfinite(pred)
    report = {
        "base": base,
        "base_sha256": file_digest(run / "oof" / f"{base}.parquet"),
        "timing": trace,
        "matched_ticks": int(mask.sum()),
        "population": int(selection(frame).sum()),
        "projection": stats,
    }
    if mask.any():
        paired = frame.loc[mask, ["series_id", *KEYS, "y"]].copy()
        paired["candidate_p"] = pred[mask]
        paired["reference_p"] = ref[mask]
        report.update(series=int(paired.series_id.nunique()), rounds=len(paired.drop_duplicates(KEYS[:2])))
        report.update(compare(frame[mask], pred[mask], ref[mask]))
        if joint:
            rib = deployed_oof(run, rib_reference, frame)
            only_hud, _ = matched(frame, rib, x)
            if not np.array_equal(selection(frame) & np.isfinite(only_hud), mask):
                raise ValueError("HUD cohort differs between A and B")
            paired["rib_p"], paired["hud_only_p"] = rib[mask], only_hud[mask]
            report["against_rib"] = compare(frame[mask], pred[mask], rib[mask])
            report["against_hud_only"] = compare(frame[mask], pred[mask], only_hud[mask])
        ledger = path.parent / ("joint.parquet" if joint else "comparison.parquet")
        paired.to_parquet(ledger, index=False)
        report["ledger_sha256"] = file_digest(ledger)
        report["status"] = "development_only"
    else:
        report.update(
            status="no_verified_windows" if not len(table) else "no_earlier_training_fold", passes=False
        )
    write(run / "hud" / ("joint.json" if joint else "comparison.json"), report)
    print(report["status"], int(mask.sum()), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+")
    parser.add_argument("--base")
    args = parser.parse_args()
    if args.inputs:
        project(args.run, args.inputs)
    if args.base:
        evaluate(args.run, args.base)
