"""Paired deltas with whole-series resampling for one locked cohort at a time."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson

from .evidence_io import publish

from .archive_contract import unique_rounds
from .expanded import sha
from .matched_archive import summarize


def effect(rows, field, *, seed=2026, repeats=10000):
    """Percentage-point change in the pooled rate. Unknowns stay in the denominator."""
    if (
        not rows
        or field not in ("available", "accurate", "severe")
        or not 1 <= repeats <= 100000
    ):
        raise ValueError(
            "Expected series, a paired metric and a bounded resample count"
        )
    ids = sorted(rows)
    n = []
    diff = []
    gains = losses = 0
    for sid in ids:
        r = rows[sid]
        total = r["eligible"]
        before, after = r.get(field, 0), r.get("new_" + field, 0)
        gain, loss = r.get("gained_" + field, 0), r.get("lost_" + field, 0)
        if not (
            0 <= loss <= before <= total
            and 0 <= gain <= total - before
            and after - before == gain - loss
        ):
            raise ValueError("Inconsistent paired metrics for " + sid)
        n.append(total)
        diff.append(after - before)
        gains += gain
        losses += loss
    count = sum(n)
    result = dict(
        eligible=count,
        series=len(ids),
        scored_series=sum(v > 0 for v in n),
        increased=[s for s, d in zip(ids, diff) if d > 0],
        decreased=[s for s, d in zip(ids, diff) if d < 0],
        gained=gains,
        lost=losses,
        delta_pp=100 * sum(diff) / count if count else None,
        interval_pp=None,
        valid_resamples=0,
    )
    if result["scored_series"] < 2:
        return result
    # Resample aligned and unaligned series together. Drop only empty resamples.
    rng = np.random.default_rng(seed)
    denominator = np.asarray(n, dtype=np.int64)
    numerator = np.asarray(diff, dtype=np.int64)
    draws = []
    for offset in range(0, repeats, 1000):
        pick = rng.integers(len(ids), size=(min(1000, repeats - offset), len(ids)))
        nn = denominator[pick].sum(axis=1)
        dd = numerator[pick].sum(axis=1)
        valid = nn > 0
        draws.extend(100 * dd[valid] / nn[valid])
    if draws:
        result.update(
            interval_pp=np.quantile(draws, [0.025, 0.975]).tolist(),
            valid_resamples=len(draws),
        )
    return result


def analyze(scored, *, seed=2026, repeats=10000):
    unique_rounds(scored["rounds"])
    groups = defaultdict(list)
    videos = {}
    for key, data in scored["rounds"].items():
        series = key.split("-")[0]
        media = data["media_sha256"]
        if not media or videos.setdefault(media, series) != series:
            raise ValueError("Series share a video. Use independent source groups.")
        groups[series].append(data)
    rows = {s: summarize(v) for s, v in groups.items()}
    if (
        not rows
        or rows != scored["series"]
        or summarize(scored["rounds"].values()) != scored["summary"]
    ):
        raise ValueError("Series or summary counts do not match the rounds")
    effects = {}
    for name in scored["summary"]:
        effects[name] = {
            field: effect(
                {s: v[name] for s, v in rows.items()}, field, seed=seed, repeats=repeats
            )
            for field in ("accurate", "available", "severe")
        }
    return dict(
        freeze=scored["freeze"],
        seed=seed,
        repeats=repeats,
        unit="series",
        effects=effects,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.scored.read_bytes()
    summary = analyze(orjson.loads(data))
    publish(
        args.output,
        orjson.dumps(dict(summary, score_sha256=sha(data)), option=orjson.OPT_INDENT_2),
    )
