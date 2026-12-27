"""Offline visibility and rim-color audit on independently reviewed native crops.

The sample unit is a detection, not its nearest player. The labels describe
only the visible subject. A missing or conflicting read gives no supervision.
"""

from collections import Counter
import math
import re

import numpy as np


VISIBILITY = {"C": "clear", "P": "partial", "S": "severe", "N": "no_portrait"}
READABILITY = {"Y": "readable", "U": "unreadable"}
RIM = {"r": "red", "t": "teal"}
FLAGS = {"w": "white_highlight", "o": "overlap", "s": "symbol", "e": "effect"}


def _read(code):
    if not isinstance(code, str) or not re.fullmatch(r"[CPSN?][YU?][rt?][wose]{0,4}", code):
        raise ValueError("Invalid visibility, readability, color or flags")
    status, readable, color, *flags = code
    if len(set(flags)) != len(flags) or (status == "N" and (readable, color) != ("U", "?")):
        raise ValueError("A non-portrait has no team color and cannot be readable")
    return {
        "visibility": VISIBILITY.get(status),
        "readability": READABILITY.get(readable),
        "team_color": RIM.get(color),
        "flags": {FLAGS[key] for key in flags},
    }


def _key(row):
    """Do not carry review decisions over to a new time or different pixels."""
    did, pts, digest = row["detection_id"], row["pts"], row["pixel_hash"]
    if (not isinstance(did, str) or not did
            or type(pts) not in (int, float) or not math.isfinite(pts) or pts < 0
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("Expected a detection ID, native PTS and BGR crop SHA-256")
    return did, pts, digest


def consensus(sample, votes):
    """Require independent agreement for each visual field separately."""
    key = _key(sample)
    if len(votes) != 2:
        raise ValueError("Two independent reads required")
    readers = [v["reader"] for v in votes]
    if (not all(isinstance(r, str) and r.strip() for r in readers)
            or readers[0].strip() == readers[1].strip()):
        raise ValueError("Two distinct readers required")
    if any(_key(v) != key for v in votes):
        raise ValueError("Review does not match native time, detection or crop")
    a, b = (_read(v["code"]) for v in votes)
    labels = {}
    for name in ("visibility", "readability", "team_color"):
        labels[name] = a[name] if a[name] == b[name] else None
    labels["flags"] = sorted(a["flags"] & b["flags"])
    # An unresolved read is never evidence about a player's identity or a
    # background negative. Keep the RIB position record in a separate table.
    return labels


def _prob(v):
    if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError("Expected a finite probability")
    return v


def classify(row, *, policy):
    """Compare visual votes with the pinned model heads, before association.

    A classifier exceeding its gate on an unreadable portrait is not by
    itself a proven identity error. Count non-portrait false accepts separately.
    """
    p = _prob(row["readability_probability"])
    read_gate = p >= _prob(policy["readability_threshold"])
    scores = row["identity_probabilities"]
    if (not isinstance(scores, dict) or len(scores) < 2
            or not all(isinstance(label, str) and label for label in scores)
            or abs(sum(_prob(x) for x in scores.values()) - 1) > 1e-5):
        raise ValueError("Expected a complete identity distribution")
    (agent, top), (_, second) = sorted(scores.items(), key=lambda a: (-a[1], a[0]))[:2]
    passes_score = top >= _prob(policy["score_threshold"])
    passes_margin = top - second >= _prob(policy["margin_threshold"])
    accepted = bool(read_gate and passes_score and passes_margin and agent not in ("unknown", "non_player"))
    color = row["predicted_color"]
    if color not in (None, "red", "teal") or row["team_color"] not in (None, "red", "teal"):
        raise ValueError("Invalid rim-color label")
    visibility, readability = row["visibility"], row["readability"]
    if visibility not in (*VISIBILITY.values(), None) or readability not in (*READABILITY.values(), None):
        raise ValueError("Invalid visibility or readability label")
    if visibility == "no_portrait" and (readability != "unreadable" or row["team_color"] is not None):
        raise ValueError("A non-portrait must remain unreadable and colorless")
    color_known = row["team_color"] is not None
    readable = readability == "readable"
    unreadable = readability == "unreadable"
    return {
        "readable": readable if readability else None,
        "readability_true_positive": read_gate if readable else None,
        "readability_false_positive": read_gate if unreadable else None,
        "readable_accept": accepted if readable else None,
        "unreadable_accept": accepted if unreadable else None,
        "nonportrait_accept": accepted if visibility == "no_portrait" else None,
        "color_coverage": color is not None if color_known else None,
        "color_agreement": color == row["team_color"] if color_known and color is not None else None,
        "color_yield": color == row["team_color"] if color_known else None,
        "readability_brier": (p - int(readable)) ** 2 if readability else None,
    }


def series_summary(rows, field, *, repetitions=20_000, seed=20261228):
    """Event-weighted mean and percentile interval, resampling whole series.

    Resample the series with an evaluable denominator for this metric.
    Report unsupported series separately. The interval describes sensitivity
    to the sampled series and does not remove selection or reader bias.
    """
    support = Counter()
    totals = Counter()
    excluded = set()
    for row in rows:
        series, value = row["series"], row[field]
        if not isinstance(series, str) or not series:
            raise ValueError("A series ID is required")
        if value is None:
            excluded.add(series)
            continue
        if type(value) not in (int, bool, float):
            raise ValueError("Expected a boolean, probability or squared probability error")
        totals[series] += _prob(float(value))
        support[series] += 1
    n, total = sum(support.values()), sum(totals.values())
    keys = sorted(support)
    interval = None
    if len(keys) >= 2:
        if type(repetitions) is not int or repetitions <= 0:
            raise ValueError("Expected a positive resample count")
        rng = np.random.default_rng(seed)
        index = rng.integers(len(keys), size=(repetitions, len(keys)))
        num = np.array([totals[k] for k in keys])[index].sum(axis=1)
        den = np.array([support[k] for k in keys])[index].sum(axis=1)
        interval = np.percentile(num / den, [2.5, 97.5]).tolist()
    return dict(total=total, count=n, mean=total / n if n else None, ci95=interval,
                series=len(keys), unsupported_series=sorted(excluded - support.keys()),
                by_series={k: [totals[k], support[k]] for k in keys})
